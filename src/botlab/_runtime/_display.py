"""Local display server: streams robot state over a loopback-only WebSocket.

The token URL printed by the native runner carries a metadata text frame and
little-endian float32 ``[time, *qpos, *qvel]`` state frames. Browser origins and
exact token paths are checked, and binding to anything but 127.0.0.1 is refused.
Loopback pages are allowed by shape; the one hosted page a bridged run is
driven from (``botlab run --native --web-url``, ``BOTLAB_DISPLAY_ALLOWED_ORIGIN``)
is allowed on top of that, exactly.

The browser also sends JSON commands (parameters, reset, play/pause, raw input
state) on the same socket. They are validated here against a strict schema and
queued for the control loop, which drains them at every step boundary — a bad
command closes the connection instead of being dropped silently.

Runner facts the page renders from (the plan's command nodes, the claimed
keys, the current command readback) are intro frames: published by the control
loop when they change, replayed to every page right after meta so a
reconnected page needs no request.
"""

import json
import os
import queue
import secrets
import threading
from urllib.parse import urlsplit

import numpy as np
from websockets.exceptions import ConnectionClosed

from .._websocket import serve

_LOOPBACK_HOST = "127.0.0.1"
_MAX_TEXT_FRAME_BYTES = 64 * 1024
_MAX_COMMAND_FRAME_BYTES = 64 * 1024
_MAX_COMMAND_QUEUE = 256
_MAX_METRICS = 1024
_MAX_DIAGNOSTICS = 200
_MAX_DIAGNOSTIC_KEYS = 32
_MAX_KEY_CODES = 64
_MAX_KEY_CODE_LENGTH = 32
_MAX_GAMEPADS = 4
_MAX_GAMEPAD_AXES = 16
_MAX_GAMEPAD_BUTTONS = 32
_MAX_TOUCH_BUTTONS = 32
_MAX_TOUCH_BUTTON_ID_LENGTH = 128
_RESET_PLACEMENTS = ("initial", "nearby")


class DisplayCommandError(ValueError):
    """An inbound browser command failed schema validation."""


def _finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DisplayCommandError(f"{label} must be a number")
    number = float(value)
    if not np.isfinite(number):
        raise DisplayCommandError(f"{label} must be finite")
    return number


def _finite_vector(value, length, label):
    if not isinstance(value, list) or len(value) != length:
        raise DisplayCommandError(f"{label} must be an array of {length} numbers")
    return [_finite_number(item, f"{label}[{index}]") for index, item in enumerate(value)]


def _non_negative_integer(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DisplayCommandError(f"{label} must be a non-negative integer")
    return value


def _optional_id(message):
    request_id = message.get("id")
    if request_id is None:
        return None
    if isinstance(request_id, bool) or not isinstance(request_id, (str, int)) or (
        isinstance(request_id, str) and len(request_id) > 128
    ):
        raise DisplayCommandError("id must be a string or integer")
    return request_id


def _exact_keys(message, required, optional=()):
    allowed = {"type", *required, *optional, "id"}
    unknown = set(message) - allowed
    if unknown:
        raise DisplayCommandError(
            "unknown fields: " + ", ".join(sorted(unknown))
        )
    missing = [key for key in required if key not in message]
    if missing:
        raise DisplayCommandError("missing fields: " + ", ".join(missing))


def _parse_gamepads(message):
    """``navigator.getGamepads()`` snapshot: every pad, connected or not, with
    the fields the command pipeline reads (joymap sticks, mode buttons)."""
    pads = message["pads"]
    if not isinstance(pads, list) or len(pads) > _MAX_GAMEPADS:
        raise DisplayCommandError(
            f"gamepad.pads must be an array of at most {_MAX_GAMEPADS} gamepads"
        )
    normalized = []
    for pad_index, pad in enumerate(pads):
        label = f"gamepad.pads[{pad_index}]"
        if not isinstance(pad, dict):
            raise DisplayCommandError(f"{label} must be an object")
        _exact_keys({**pad, "type": "gamepad"}, ("id", "index", "connected", "axes", "buttons"))
        pad_id = pad["id"]
        if not isinstance(pad_id, str) or not pad_id or len(pad_id) > 256:
            raise DisplayCommandError(f"{label}.id must be a non-empty string")
        index = _non_negative_integer(pad["index"], f"{label}.index")
        if index >= _MAX_GAMEPADS:
            raise DisplayCommandError(f"{label}.index must be a gamepad index 0..{_MAX_GAMEPADS - 1}")
        if not isinstance(pad["connected"], bool):
            raise DisplayCommandError(f"{label}.connected must be a boolean")
        axes = pad["axes"]
        if not isinstance(axes, list) or len(axes) > _MAX_GAMEPAD_AXES:
            raise DisplayCommandError(
                f"{label}.axes must be an array of at most {_MAX_GAMEPAD_AXES} numbers"
            )
        buttons = pad["buttons"]
        if not isinstance(buttons, list) or len(buttons) > _MAX_GAMEPAD_BUTTONS:
            raise DisplayCommandError(
                f"{label}.buttons must be an array of at most {_MAX_GAMEPAD_BUTTONS} buttons"
            )
        parsed_buttons = []
        for button_index, button in enumerate(buttons):
            button_label = f"{label}.buttons[{button_index}]"
            if not isinstance(button, dict):
                raise DisplayCommandError(f"{button_label} must be an object")
            _exact_keys(
                {**button, "type": "button"}, ("pressed", "value")
            )
            if not isinstance(button["pressed"], bool):
                raise DisplayCommandError(f"{button_label}.pressed must be a boolean")
            parsed_buttons.append({
                "pressed": button["pressed"],
                "value": _finite_number(button["value"], f"{button_label}.value"),
            })
        normalized.append({
            "id": pad_id,
            "index": index,
            "connected": pad["connected"],
            "axes": [_finite_number(axis, f"{label}.axes[{i}]") for i, axis in enumerate(axes)],
            "buttons": parsed_buttons,
        })
    return normalized


def _parse_command(raw):
    """Validate one inbound text frame; returns the normalized command."""
    if not isinstance(raw, str):
        raise DisplayCommandError("commands must be JSON text frames")
    try:
        message = json.loads(raw)
    except json.JSONDecodeError as error:
        raise DisplayCommandError(f"command is not valid JSON: {error}") from error
    if not isinstance(message, dict):
        raise DisplayCommandError("command must be a JSON object")
    kind = message.get("type")
    if kind == "parameter":
        _exact_keys(message, ("name", "value"))
        name = message["name"]
        if not isinstance(name, str) or not name or len(name) > 256:
            raise DisplayCommandError("parameter.name must be a non-empty string")
        return {
            "type": kind,
            "id": _optional_id(message),
            "name": name,
            "value": _finite_number(message["value"], "parameter.value"),
        }
    if kind == "reset":
        # ``nearby`` is the respawn placement: keep the robot's current XY and
        # find the nearest collision-free spot (the editor's respawn key).
        _exact_keys(message, (), ("placement",))
        placement = message.get("placement")
        if placement is not None and placement not in _RESET_PLACEMENTS:
            raise DisplayCommandError(
                "reset.placement must be one of " + ", ".join(_RESET_PLACEMENTS)
            )
        return {
            "type": kind,
            "id": _optional_id(message),
            "placement": placement if placement is not None else "initial",
        }
    if kind == "play":
        _exact_keys(message, ("playing",))
        playing = message["playing"]
        if not isinstance(playing, bool):
            raise DisplayCommandError("play.playing must be a boolean")
        return {"type": kind, "id": _optional_id(message), "playing": playing}
    if kind == "drag":
        # Playing drag: the page's spring force on a body (MuJoCo world frame)
        # for the next control step's substeps; no further ``drag`` = release.
        _exact_keys(message, ("bodyID", "force", "point"))
        return {
            "type": kind,
            "id": _optional_id(message),
            "bodyID": _non_negative_integer(message["bodyID"], "drag.bodyID"),
            "force": _finite_vector(message["force"], 3, "drag.force"),
            "point": _finite_vector(message["point"], 3, "drag.point"),
        }
    if kind == "place":
        # Paused drag: shift a body (mocap or root free joint) by ``offset``.
        _exact_keys(message, ("bodyID", "offset"))
        return {
            "type": kind,
            "id": _optional_id(message),
            "bodyID": _non_negative_integer(message["bodyID"], "place.bodyID"),
            "offset": _finite_vector(message["offset"], 3, "place.offset"),
        }
    return _parse_input_command(message)


def parse_input_snapshot(messages):
    """A whole group of page controls sent at once: only physical input, at
    most one sample per source (keys / gamepad / touch), in source order.

    An external driver of one control step (``ControllerInput.commands``)
    receives the same messages the presentation page sends and validates them
    here rather than trusting them. The samples carry no request ``id``: an
    input snapshot is not acknowledged.
    """
    if not isinstance(messages, (list, tuple)) or len(messages) > 3:
        raise DisplayCommandError("controls must be an array of at most three input samples")
    samples = {}
    for message in messages:
        if not isinstance(message, dict):
            raise DisplayCommandError("each input sample must be an object")
        sample = _parse_input_command(message)
        if sample["type"] in samples:
            raise DisplayCommandError("duplicate input sample")
        sample.pop("id")
        samples[sample["type"]] = sample
    return tuple(samples.values())


def _parse_input_command(message):
    """Validate one physical-input command (keys / gamepad / touch)."""
    kind = message.get("type")
    if kind == "keys":
        _exact_keys(message, ("pressed",))
        pressed = message["pressed"]
        if not isinstance(pressed, list) or len(pressed) > _MAX_KEY_CODES or any(
            not isinstance(code, str) or not code or len(code) > _MAX_KEY_CODE_LENGTH
            for code in pressed
        ):
            raise DisplayCommandError(
                "keys.pressed must be an array of key codes "
                f"(at most {_MAX_KEY_CODES} of at most {_MAX_KEY_CODE_LENGTH} characters)"
            )
        return {"type": kind, "id": _optional_id(message), "pressed": sorted(set(pressed))}
    if kind == "gamepad":
        _exact_keys(message, ("pads",))
        return {
            "type": kind,
            "id": _optional_id(message),
            "pads": _parse_gamepads(message),
        }
    if kind == "touch":
        # The presentation page's virtual joystick: ``active`` once the user
        # has touched it (released buttons keep writing 0), ``pressed`` the
        # held button ids (``accelerator`` / ``turnLeft`` / ``turnRight`` or
        # ``${axis}:${direction}`` for declared bindings).
        _exact_keys(message, ("active", "pressed"))
        active = message["active"]
        if not isinstance(active, bool):
            raise DisplayCommandError("touch.active must be a boolean")
        pressed = message["pressed"]
        if not isinstance(pressed, list) or len(pressed) > _MAX_TOUCH_BUTTONS or any(
            not isinstance(button_id, str) or not button_id
            or len(button_id) > _MAX_TOUCH_BUTTON_ID_LENGTH
            for button_id in pressed
        ):
            raise DisplayCommandError(
                "touch.pressed must be an array of button ids "
                f"(at most {_MAX_TOUCH_BUTTONS} of at most {_MAX_TOUCH_BUTTON_ID_LENGTH} characters)"
            )
        return {
            "type": kind,
            "id": _optional_id(message),
            "active": active,
            "pressed": sorted(set(pressed)),
        }
    raise DisplayCommandError(f"unknown command type: {kind!r}")


def _parse_origin(origin):
    """An ``Origin`` header value → ``(normalized, hostname)`` where
    ``normalized`` is ``scheme://host[:port]`` the way browsers serialize it
    (host lowercased, default port dropped), or ``(None, None)`` when the
    value is not exactly an origin: no path, query, fragment or credentials,
    a real port."""
    try:
        parsed = urlsplit(origin)
        port = parsed.port
        hostname = parsed.hostname
    except ValueError:
        return None, None
    if (parsed.scheme not in ("http", "https") or hostname is None
            or parsed.username is not None or parsed.password is not None
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment
            or (port is not None and not 1 <= port <= 65535)):
        return None, None
    host = hostname.lower()
    if ":" in host:  # an IPv6 literal
        host = f"[{host}]"
    default_port = 443 if parsed.scheme == "https" else 80
    suffix = "" if port is None or port == default_port else f":{port}"
    return f"{parsed.scheme}://{host}{suffix}", host


def _allowed_browser_origin(origin, extra_origins=None):
    """Whether a page may open the display socket: a loopback page always
    (the editor the CLI serves), plus each origin in ``extra_origins`` — the
    hosted BotLab page a ``--web-url`` run bridges, exactly and only that."""
    # Native WebSocket clients don't send Origin. Browsers always do, so an
    # absent value remains useful for CLI diagnostics without letting an
    # arbitrary web page read the loopback simulation stream.
    if origin is None:
        return True
    normalized, host = _parse_origin(origin)
    if normalized is None:
        return False
    return host in ("127.0.0.1", "localhost") or normalized in set(extra_origins or ())


def _allowed_origins_from_environ(environ):
    """``BOTLAB_DISPLAY_ALLOWED_ORIGIN``: the one non-loopback origin the CLI
    allows (``botlab run --native --web-url <page>`` sets it to that page's
    origin). Empty or unset allows loopback only; anything but a plain
    http(s) origin is refused — a typo here must not quietly keep the page
    from connecting, nor quietly let another one in."""
    raw = environ.get("BOTLAB_DISPLAY_ALLOWED_ORIGIN")
    if raw is None or raw.strip() == "":
        return frozenset()
    normalized, _host = _parse_origin(raw.strip())
    if normalized is None:
        raise ValueError(
            "[display] BOTLAB_DISPLAY_ALLOWED_ORIGIN must be an http(s) origin without path, "
            f"query, fragment or credentials, got {raw!r}"
        )
    return frozenset({normalized})


class DisplayServer:
    def __init__(self, metadata, host=_LOOPBACK_HOST, port=None, environ=None):
        if host != _LOOPBACK_HOST:
            raise ValueError(
                f"[display] host must be {_LOOPBACK_HOST} (loopback only), got \"{host}\""
            )
        self._metadata = dict(metadata)
        self._host = host
        self._port = port
        self._clients = set()
        self._lock = threading.Lock()
        self._commands = queue.Queue(maxsize=_MAX_COMMAND_QUEUE)
        # Runner facts every page needs (command nodes, claimed keys): one
        # frame per type, replayed right after meta.
        self._intro = []
        self._server = None
        self._thread = None
        self._token = secrets.token_urlsafe(24)
        # The hosted BotLab page this run may be driven from, if any
        # (`BOTLAB_DISPLAY_ALLOWED_ORIGIN`, see _allowed_origins_from_environ).
        self._extra_origins = _allowed_origins_from_environ(
            os.environ if environ is None else environ
        )

    @property
    def port(self):
        return self._port

    @property
    def url(self):
        if self._port is None:
            raise RuntimeError("[display] server has not started")
        return f"ws://{self._host}:{self._port}/display/{self._token}"

    @property
    def client_count(self):
        with self._lock:
            return len(self._clients)

    def start(self):
        if self._server is not None:
            raise RuntimeError("[display] server already started")
        self._server = serve(
            self._handler,
            self._host,
            self._port if self._port is not None else 0,
            max_size=_MAX_COMMAND_FRAME_BYTES,
            max_queue=2,
        )
        self._port = self._server.socket.getsockname()[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="botlab-display", daemon=True
        )
        self._thread.start()

    def _handler(self, websocket):
        request = websocket.request
        origin = request.headers.get("Origin")
        if request.path != f"/display/{self._token}" or not _allowed_browser_origin(
            origin, self._extra_origins
        ):
            websocket.close(1008, "invalid local display client")
            return
        # Initial message and registration must be atomic with broadcasts.
        # A receiver may start stepping as soon as it receives meta.
        with self._lock:
            try:
                websocket.send(self._text_payload({"type": "meta", **self._metadata}))
                for intro in self._intro:
                    websocket.send(intro[1])
            except ConnectionClosed:
                return
            self._clients.add(websocket)
        try:
            try:
                for message in websocket:
                    self._enqueue_command(websocket, message)
            except ConnectionClosed:
                # Browser tabs and CLI-driven browsers may disappear without a
                # closing frame. That is a normal page disconnect, not a server
                # failure worth logging from the handler thread.
                pass
        finally:
            with self._lock:
                self._clients.discard(websocket)

    def _enqueue_command(self, websocket, raw):
        try:
            command = _parse_command(raw)
        except DisplayCommandError as error:
            self._reject(websocket, f"invalid display command: {error}")
            return
        try:
            self._commands.put_nowait(command)
        except queue.Full:
            self._reject(websocket, "display command queue overflow")

    def _reject(self, websocket, reason):
        """Drop the page before the close frame leaves: a rejected socket is no
        longer a page the control clock may wait on."""
        with self._lock:
            self._clients.discard(websocket)
        websocket.close(1008, reason)

    def poll_commands(self):
        """Drain every command received since the last call (control-loop thread)."""
        commands = []
        while True:
            try:
                commands.append(self._commands.get_nowait())
            except queue.Empty:
                return commands

    def reply(self, request_id, ok, error=None):
        """Acknowledge a command that carried an ``id``; ``None`` ids are silent."""
        if request_id is None:
            return
        message = {"type": "ack", "id": request_id, "ok": ok}
        if error is not None:
            message["error"] = str(error)
        self.send_json(message)

    def send_json(self, message):
        """Broadcast one text frame to every interactive client."""
        self._broadcast_text(message)

    def publish_intro(self, message):
        """A runner-owned fact every page needs (the command nodes, the claimed
        keys, the current command readback): replaces the previous frame of the
        same type, reaches the pages attached now and every later one right
        after meta — a reconnected page sees the same facts without asking."""
        payload = self._text_payload(message)
        kind = message["type"]
        with self._lock:
            self._intro = [frame for frame in self._intro if frame[0] != kind]
            self._intro.append((kind, payload))
            clients = list(self._clients)
        for client in clients:
            try:
                client.send(payload)
            except Exception:
                with self._lock:
                    self._clients.discard(client)

    @staticmethod
    def _text_payload(message):
        payload = json.dumps(message, allow_nan=False, separators=(",", ":"))
        if len(payload.encode("utf-8")) > _MAX_TEXT_FRAME_BYTES:
            raise ValueError(
                f"[display] text frame exceeds {_MAX_TEXT_FRAME_BYTES} bytes"
            )
        return payload

    def _broadcast_text(self, message):
        payload = self._text_payload(message)
        with self._lock:
            clients = list(self._clients)
        for client in clients:
            try:
                client.send(payload)
            except (ConnectionClosed, OSError):
                with self._lock:
                    self._clients.discard(client)

    def update_metrics(self, metrics):
        if not isinstance(metrics, dict):
            raise ValueError("[display] metrics must be a mapping")
        if len(metrics) > _MAX_METRICS:
            raise ValueError(f"[display] metrics must contain at most {_MAX_METRICS} values")
        normalized = {}
        for key, value in metrics.items():
            if len(str(key)) > 256:
                raise ValueError("[display] metric names must be at most 256 characters")
            number = float(value)
            if not np.isfinite(number):
                raise ValueError(f'[display] metric "{key}" must be finite')
            normalized[str(key)] = number
        self._broadcast_text({"type": "metrics", "metrics": normalized})

    def update_diagnostics(self, diagnostics):
        if not isinstance(diagnostics, list) or any(
            not isinstance(item, dict) for item in diagnostics
        ):
            raise ValueError("[display] diagnostics must be a list of mappings")
        if len(diagnostics) > _MAX_DIAGNOSTICS:
            raise ValueError(
                f"[display] diagnostics must contain at most {_MAX_DIAGNOSTICS} items"
            )
        if any(len(item) > _MAX_DIAGNOSTIC_KEYS for item in diagnostics):
            raise ValueError(
                "[display] each diagnostic must contain at most "
                f"{_MAX_DIAGNOSTIC_KEYS} fields"
            )
        self._broadcast_text(
            {
                "type": "diagnostics",
                "diagnostics": [dict(item) for item in diagnostics],
            }
        )

    def broadcast(self, time_seconds, qpos, qvel, actuator_force=None):
        frame = (
            np.concatenate((np.asarray([time_seconds], dtype=np.float32), qpos, qvel))
            .astype("<f4")
            .tobytes()
        )
        with self._lock:
            clients = list(self._clients)
        for client in clients:
            try:
                client.send(frame)
            except (ConnectionClosed, OSError):
                with self._lock:
                    self._clients.discard(client)
        if actuator_force is not None:
            # Right behind its frame, so the page pairs them by arrival order.
            # The browser never steps in native mode: its own mj_forward would
            # report the forces of a ctrl it never set.
            self._broadcast_text(
                {"type": "actuatorForces", "values": [float(value) for value in actuator_force]}
            )

    def stop(self):
        server = self._server
        with self._lock:
            clients = list(self._clients)
            self._clients.clear()
        for client in clients:
            try:
                client.close()
            except (ConnectionClosed, OSError):
                pass
        self._server = None
        if server is not None:
            server.shutdown()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=5)
            if thread.is_alive():
                raise RuntimeError("[display] server thread did not stop")
