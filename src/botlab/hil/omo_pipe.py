"""The board's side of BotLab's OMO byte pipe (OMOB v1).

Once a page has opened the ``omo`` pipe — ``agent.serve_stream`` hands the link
over here — the gateway link carries nothing but OMOB frames, and this module
is what answers them. The roles are OMO's. The page's simulated robot is the
physical side: it describes itself (INFO), streams its state (STATE) and its
sensors (SENSOR), and acknowledges every command with a RECEIPT. The board is
the control host: it restarts the robot (RESET), answers each state with a
COMMAND from its controller, and reports itself to the page's management
(MANAGE_REQUEST answered by MANAGE_REPLY, as ``omoManage.ts`` reads them).

A *run* is what makes the board command the robot. The page's ``start`` begins
one, ``stop`` ends it and ``reset`` restores the robot and goes on; only while
one is going does a STATE reach the controller. With no policy installed the
controller is :class:`HoldPolicy` — a weak PD hold on the zero pose, enough to
keep the loop turning and safe against any model. A board with a policy of its
own installs it as ``AgentState.omo_policy`` or names a factory in
``BOTLAB_OMO_POLICY=module:factory``.

States are answered where they lie: every ``qpos`` / ``qvel`` / image a
controller sees is a read-only view into the frame's bytes, valid for that one
call. A sensor's latest sample is kept per ``"<sensor id>#<channel>"`` — one
slot each, replaced by the next sample, never a queue.

What is not an OMOB frame ends the pipe, exactly as the bus ends a link for it;
nothing falls back to another encoding.
"""
from __future__ import annotations

import importlib
import math
import numbers
import os
import platform
import sys
import time
import uuid
from collections.abc import Callable, Mapping
from typing import Any, Protocol

import numpy as np

from . import omob
from .artifacts import PROJECT_ID
from .protocol import MAX_CHUNK_BYTES, SHA256, VERSION, HilError

BOTLAB_PROTOCOL = 3
# omoController.ts: the most a page steps for one command when its INFO names no limit.
OMO_MAX_STEP_SUBSTEPS = 500
PIPE_READ_BYTES = omob.OMOB_MAX_FRAME_BYTES
PIPE_TIMEOUT = 120.0
# How long a command stays valid in the robot's clock: far beyond one control
# period, so a slow first inference does not expire it.
COMMAND_TIMEOUT_S = 0.5
# A page restores its physics before it confirms a reset; past this its restart is not coming.
RESET_TIMEOUT_S = 5.0
# Commands the robot may refuse in a row before the run is declared failed.
MAX_REFUSALS = 3
# TELEMETRY is a display sample, at most four times a second — never a frame of the hot path.
TELEMETRY_INTERVAL_S = 0.25
TELEMETRY_NAME_CHARS = 256
MAX_LOG_LINES = 200
MAX_LOG_CHARS = 2000
MAX_SENSOR_SLOTS = 256
MAX_OUTSTANDING = 64
RESERVED_REPORT_NAMES = ("__proto__", "constructor", "prototype")


class OmoPolicy(Protocol):
    """The controller behind a run: one state in, one action out.

    ``state`` is the decoded STATE (``omob.OmoStateView``); its arrays are
    read-only views into the frame's bytes and live for this call only.
    ``sensors`` holds the latest sample per ``"<sensor id>#<channel>"``.
    ``info`` is the page's INFO document. The result is the COMMAND's output —
    ``{"ctrl": values}``, ``{"substep_pd": {...}}`` or both — with an optional
    ``"report"`` of ``{"metrics": {...}, "readback": {...}}``, or None when the
    state needs no command.
    """

    def __call__(self, state: omob.OmoStateView, sensors: Mapping[str, omob.OmoSensorEntry],
                 info: Mapping[str, Any] | None) -> Mapping[str, Any] | None: ...


def _count(value: Any) -> bool:
    """A non-negative integer as the wire counts: never a bool, never a float."""
    return type(value) is int and value >= 0


def _finite_positive(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def _scalars(value: Any) -> dict[str, float]:
    """The finite numbers of a report, as a TELEMETRY frame may carry them."""
    result: dict[str, float] = {}
    if not isinstance(value, Mapping):
        return result
    for key, item in value.items():
        if (isinstance(key, str) and 0 < len(key) <= TELEMETRY_NAME_CHARS
                and key not in RESERVED_REPORT_NAMES
                and isinstance(item, numbers.Real) and not isinstance(item, bool)
                and math.isfinite(item)):
            result[key] = float(item)
    return result


def dimensions_of(info: Mapping[str, Any] | None) -> tuple[int, int, int] | None:
    """The model's ``(nq, nv, nu)`` as its INFO named them, or None."""
    dimensions = info.get("dimensions") if info is not None else None
    if isinstance(dimensions, Mapping) and all(_count(dimensions.get(key)) for key in ("nq", "nv", "nu")):
        return dimensions["nq"], dimensions["nv"], dimensions["nu"]
    return None


def read_info(document: Mapping[str, Any]) -> dict[str, Any]:
    """The page's description of its model, as far as the board relies on it."""
    if dimensions_of(document) is None:
        raise ValueError("its dimensions {nq, nv, nu} are missing")
    timestep = document.get("timestep")
    if not _finite_positive(timestep):
        raise ValueError("its physics timestep is missing")
    return {**document, "timestep": float(timestep)}


def hold_effort(qpos, qvel, dimensions: tuple[int, int, int], *, kp: float, kd: float,
                effort_limit: float) -> np.ndarray:
    """A joint-space PD effort toward the zero pose on the last ``nu`` coordinates.

    Under a floating base those are the actuated joints, after its 7 / 6
    coordinates. A non-finite reading yields no effort at all: the default
    controller never amplifies a broken state.
    """
    nq, nv, nu = dimensions
    position = np.zeros(nu, dtype=np.float64)
    velocity = np.zeros(nu, dtype=np.float64)
    if qpos is not None and nq > 0:
        width = min(nu, nq)
        position[:width] = qpos[nq - width:]
    if qvel is not None and nv > 0:
        width = min(nu, nv)
        velocity[:width] = qvel[nv - width:]
    effort = np.clip(kp * -position - kd * velocity, -effort_limit, effort_limit)
    if not np.isfinite(effort).all():
        return np.zeros(nu, dtype=np.float32)
    return effort.astype(np.float32)


def _checked_vector(what: str, value: Any, *, length: int | None = None, indices: bool = False):
    """One column of an action as the wire carries it, or a ValueError saying why not."""
    if indices:
        array = np.asarray(value)
        if array.dtype.kind not in "iu" and not (
                array.dtype.kind == "f" and np.isfinite(array).all()
                and (array == np.trunc(array)).all()):
            raise ValueError(f"{what} is not a vector of whole indices")
        return array.astype(np.int32)
    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    if not np.isfinite(vector).all():
        raise ValueError(f"{what} is not finite")
    if length is not None and vector.size != length:
        raise ValueError(f"{what} has {vector.size} values; the model has {length} actuators")
    return vector


def checked_output(action: Mapping[str, Any], dimensions: tuple[int, int, int] | None) -> dict[str, Any]:
    """A controller's action as the robot's gate takes it, or a ValueError naming what is wrong.

    Checked here, where the reason can end the run at once: a ``ctrl`` that is
    not a finite vector as long as the model's ``nu`` would only be refused a
    round trip later — and in lockstep the robot would be left waiting on it.
    """
    output: dict[str, Any] = {}
    for name, value in action.items():
        if name == "report":
            continue
        if name in ("substep_pd", "substepPd"):
            output["substep_pd"] = {
                field: _checked_vector(f"substepPd.{field}", column,
                                       indices=field in omob.PD_INDEX_FIELDS)
                for field, column in value.items()}
        elif name == "ctrl":
            output["ctrl"] = _checked_vector("ctrl", value, length=dimensions[2] if dimensions else None)
        else:
            raise ValueError(f"{name!r} is not a BotLab action")
    if not output:
        raise ValueError("an action carries ctrl, substepPd or both")
    return output


class HoldPolicy:
    """The controller a board runs with no policy deployed.

    BotLab's ``PositionController`` on the zero pose: ``kp * (0 - q) - kd * dq``
    clipped to ``effort_limit``, as the ``ctrl`` of a BotLab control. The gains
    are weak on purpose — a stand-in that holds nothing up, only keeps the loop
    turning — so a board sets them for its robot or installs a real policy.
    """

    def __init__(self, *, kp: float = 20.0, kd: float = 0.5, effort_limit: float = 1.0):
        if not (math.isfinite(kp) and math.isfinite(kd) and math.isfinite(effort_limit)
                and kp >= 0 and kd >= 0 and effort_limit > 0):
            raise HilError("Hold policy gains must be finite and non-negative, "
                           "with a positive effort limit")
        self.kp, self.kd, self.effort_limit = float(kp), float(kd), float(effort_limit)

    def __call__(self, state, sensors, info):
        dimensions = dimensions_of(info)
        if dimensions is None:
            return None
        return {"ctrl": hold_effort(state.qpos, state.qvel, dimensions, kp=self.kp, kd=self.kd,
                                    effort_limit=self.effort_limit)}


class ModelPolicy:
    """A policy model the agent's backend runs.

    ``model`` is what a backend's ``load`` returned — ``(handle, inputs,
    outputs)`` — and ``observe`` builds the model's feeds from a state. The
    first output port, or ``action_port``, becomes the ``ctrl`` of the command.
    """

    def __init__(self, backend, model, observe: Callable[..., Mapping[str, Any]], *, action_port=None):
        self.backend = backend
        self.handle, self.inputs, self.outputs = model
        self.observe = observe
        names = [spec["name"] for spec in self.outputs]
        self.action_port = action_port or (names[0] if names else None)
        if self.action_port not in names:
            raise HilError(f"Model policy has no output port {self.action_port!r}")

    def __call__(self, state, sensors, info):
        result = self.backend.infer(self.handle, dict(self.observe(state, sensors, info)))
        return {"ctrl": np.asarray(result[self.action_port], dtype=np.float32).reshape(-1)}


def build_policy(state) -> OmoPolicy:
    """The controller the ``omo`` pipe runs, for this agent.

    ``AgentState.omo_policy`` — a policy, or ``module:factory`` naming a
    function that takes the agent state and returns one — comes first, then
    ``BOTLAB_OMO_POLICY=module:factory``, then :class:`HoldPolicy`.
    """
    spec = getattr(state, "omo_policy", None) or os.environ.get("BOTLAB_OMO_POLICY")
    if spec is None:
        return HoldPolicy()
    if callable(spec):
        return spec
    module, _, factory = str(spec).partition(":")
    if not module or not factory:
        raise HilError(f"A policy is named module:factory, not {spec!r}")
    try:
        factory = getattr(importlib.import_module(module), factory)
    except (ImportError, AttributeError) as exc:
        raise HilError(f"Cannot load policy {spec!r}: {exc}") from exc
    if not callable(factory):
        raise HilError(f"Policy {spec!r} is not a factory")
    return factory(state)


def pipe_policy(state) -> OmoPolicy:
    """:func:`build_policy`, once per agent: ``pipe.open`` and the pipe itself agree on it."""
    policy = getattr(state, "_omo_policy", None)
    if policy is None:
        state._omo_policy = policy = build_policy(state)
    return policy


def inventory(state) -> list[dict[str, Any]]:
    """The deployed projects as the page's ``deploymentsOf`` reads them.

    Each release carries its execution kind and digest beside its resources. A
    project the store cannot read is left out rather than failing the report.
    """
    store = state.store
    projects = []
    for folder in sorted(store.projects.iterdir()):
        if not folder.is_dir() or not PROJECT_ID.fullmatch(folder.name):
            continue
        try:
            project = store.summary(folder.name)
            for release in project["releases"]:
                manifest = store.manifest(folder.name, release["build_id"])
                release.update(execution_kind=manifest["execution_kind"],
                               name=manifest["project"]["name"],
                               project_digest=manifest["project_digest"])
        except HilError:
            continue
        projects.append(project)
    return projects


class OmoPipe:
    """One open ``omo`` pipe: what the board answers the page with, until the pipe closes."""

    def __init__(self, state, send: Callable[[Any], None], *, owner=None, policy=None,
                 clock_mode: str | None = None, step_substeps: int | None = None,
                 command_timeout_s: float = COMMAND_TIMEOUT_S,
                 subscription: Mapping[str, Any] | None = None, telemetry: bool = True):
        if step_substeps is not None and not (_count(step_substeps) and step_substeps > 0):
            raise HilError("step_substeps is a positive number of physics steps")
        self.state = state
        # Whose deployments and blobs the delegated project operations are, as a
        # HIL connection is its own.
        self.owner = self if owner is None else owner
        self._send_raw = send
        self.policy = pipe_policy(state) if policy is None else policy
        self.clock_mode = clock_mode
        self.step_substeps = step_substeps
        self.command_timeout_s = float(command_timeout_s)
        self.subscription = dict(subscription or {})
        self.telemetry = telemetry
        # The robot as the page last described and showed it.
        self.info: dict[str, Any] | None = None
        self.target_id: str | None = None
        self.generation: int | None = None
        self.status: str | None = None
        self.clock: dict[str, Any] = {"mode": "lockstep"}
        self.sensors: dict[str, omob.OmoSensorEntry] = {}
        # The run's bookkeeping, kept per generation of the robot.
        self.session_id = uuid.uuid4().hex
        self.answered: tuple[int, int] | None = None
        self.last_command_seq = 0
        self.last_command: tuple[int, int, str] | None = None
        self.last_receipt_ms: float | None = None
        self.consecutive_refusals = 0
        self.reset_wanted = False
        self._outstanding: dict[tuple[int, int], float] = {}
        self._reset_sent: dict[int, float] = {}
        self._telemetry_at = float("-inf")
        self._reader = omob.OmoWireReader()
        self.stats = {"states": 0, "sensors": 0, "commands": 0, "accepted": 0, "refused": 0,
                      "receipts": 0, "resets": 0, "manage": 0, "ignored": 0}

    # -- plumbing -------------------------------------------------------------

    def feed(self, data) -> None:
        """Take bytes as the link delivers them — cut anywhere, glued any way."""
        for frame in self._reader.push(data):
            self.handle(frame)

    def handle(self, frame: omob.OmoFrame) -> None:
        """Take one whole OMOB frame off the pipe."""
        kind = frame.header.type
        if kind == omob.OMO_STATE:
            self._on_state(frame)
        elif kind == omob.OMO_SENSOR:
            self._on_sensor(frame)
        elif kind == omob.OMO_INFO:
            self._on_info(frame)
        elif kind == omob.OMO_RECEIPT:
            self._on_receipt(frame)
        elif kind == omob.OMO_MANAGE_REQUEST:
            self._on_manage(frame)
        elif kind == omob.OMO_SIM_DETACH:
            self._on_detach()
        else:
            # The page's own management heard back, or a frame only the host
            # sends: nobody's here to answer.
            self.stats["ignored"] += 1

    def sensor(self, key: str, channel: int | None = None) -> omob.OmoSensorEntry | None:
        """The latest sample of a sensor's slot.

        ``sensor("scan", 1)`` names the slot exactly; ``sensor("cam")`` takes
        whichever of the sensor's slots came first.
        """
        if channel is not None:
            return self.sensors.get(f"{key}#{channel}")
        return next((entry for name, entry in self.sensors.items() if name.partition("#")[0] == key), None)

    def running(self) -> bool:
        run = self.state.omo_run
        return run is not None and run["state"] == "running"

    def _send(self, payload) -> None:
        self._send_raw(payload)

    def _log(self, text: str) -> None:
        state = self.state
        state.omo_lines.append([state.omo_printed, " ".join(str(text).split())[:MAX_LOG_CHARS]])
        state.omo_printed += 1
        del state.omo_lines[:-MAX_LOG_LINES]

    def _event(self, document: Mapping[str, Any]) -> None:
        self._send(omob.encode_omo_control_frame(omob.OMO_MANAGE_EVENT, document=document))

    # -- the robot ------------------------------------------------------------

    def _on_info(self, frame) -> None:
        try:
            info = read_info(frame.document)
        except ValueError as exc:
            self._log(f"the page's description was ignored: {exc}")
            return
        self.info = info
        self.target_id = info.get("target_id") or self.target_id
        if info.get("protocol") != BOTLAB_PROTOCOL:
            self._log(f"the page speaks OMO protocol {info.get('protocol')!r}; "
                      f"this board commands protocol {BOTLAB_PROTOCOL} only")

    def _clock(self) -> dict[str, Any]:
        """The clock the board asks the robot to run on, within what its INFO allows."""
        info = self.info or {}
        modes = info.get("clock_modes")
        modes = [mode for mode in modes if isinstance(mode, str)] if isinstance(modes, list) else []
        default = info.get("default_clock_mode")
        default = default if default in modes else "lockstep"
        mode = self.clock_mode if self.clock_mode in modes else default
        period, timestep = info.get("control_period"), info.get("timestep")
        limit = info.get("max_step_substeps")
        limit = limit if _count(limit) and limit > 0 else OMO_MAX_STEP_SUBSTEPS
        if mode == "realtime" and _finite_positive(period) and _finite_positive(timestep):
            rate = 1 / period
            # The page steps a whole number of physics steps per state period, or none at all.
            exact = 1 / (rate * timestep)
            steps = round(exact)
            if 1 <= steps <= limit and abs(exact - steps) <= 1e-9 * steps:
                return {"mode": "realtime", "state_rate_hz": rate,
                        "command_timeout_s": self.command_timeout_s}
        return {"mode": "lockstep"}

    def _new_generation(self, generation: int) -> None:
        """The robot restarted: a new generation, a new session, no state carried over."""
        self.generation = generation
        self.session_id = uuid.uuid4().hex
        self.answered = None
        self.last_command_seq = 0
        self.last_command = None
        self._outstanding.clear()
        self.sensors.clear()

    def _reset(self, generation: int | None = None) -> bool:
        """Restart the robot into a new generation.

        With no generation to name — nothing described yet — the reset waits
        for the next state. False when it was only deferred.
        """
        if generation is None:
            self.reset_wanted = True
            return False
        project = dict(self.subscription)
        project.setdefault("plans", [])
        project.setdefault("fields", [])
        dimensions = dimensions_of(self.info)
        if dimensions is not None:
            project.setdefault("robot", {"nq": dimensions[0], "nv": dimensions[1]})
        self.clock = project["clock"] = self._clock()
        self._send(omob.encode_omo_control_frame(omob.OMO_RESET,
                                                 document={"generation": generation, "project": project},
                                                 generation=generation))
        self._reset_sent = {generation: time.monotonic()}
        self.reset_wanted = False
        self.answered = None
        self.last_command_seq = 0
        self.session_id = uuid.uuid4().hex
        self.stats["resets"] += 1
        return True

    def _controller(self) -> str:
        run = self.state.omo_run
        if run and run.get("build_id"):
            return f"{run['project']}@{run['build_id'][:12]}"
        return "botlab-agent"

    def _stop_robot(self) -> None:
        """Tell the robot to stop: it stays stopped until the next reset."""
        if self.generation is None or self.target_id is None:
            return
        self._send(omob.encode_omo_command_frame({
            "kind": "stop", "mode": "", "target_id": self.target_id, "session": self.session_id,
            "controller": self._controller(), "task": "omo-hil", "sequence": self.last_command_seq + 1,
            "stamp": time.time(), "generation": self.generation,
        }))

    def _on_state(self, frame) -> None:
        started = time.perf_counter()
        state = omob.decode_omo_state_frame(frame.bytes)
        self.stats["states"] += 1
        generation = state.generation
        self.target_id = state.target_id
        if self.reset_wanted and generation not in self._reset_sent:
            # A run is waiting to (re)start: the robot restarts, and its next state is the new generation's.
            self._reset(generation)
            return
        if generation in self._reset_sent:
            # Superseded by a reset this pipe asked for. The page restores its
            # physics before the robot restarts, so a state of the old
            # generation may still come — for a while.
            if time.monotonic() - self._reset_sent[generation] <= RESET_TIMEOUT_S:
                return
            del self._reset_sent[generation]
            if self.running():
                self._end_run(ended="failed", by="watchdog",
                              reason="the simulated robot did not restart after a reset")
                self._event({"event": "run.ended", "run": self.state.omo_run})
        if generation != self.generation:
            if self.generation is not None and generation < self.generation:
                return  # of a generation the robot has left: it cannot be its present
            self._new_generation(generation)
        self.status = state.status
        if state.status in ("stopped", "fault") and self.running():
            # Nothing this pipe sent stopped it: the robot faulted under the run.
            self._end_run(ended="failed" if state.status == "fault" else "stopped",
                          by="watchdog" if state.status == "fault" else "service",
                          reason=state.reason or f"the simulated robot {state.status}")
            self._event({"event": "run.ended", "run": self.state.omo_run})
        if not self.running() or state.status not in ("idle", "active") or state.paused:
            return
        if self.info is not None and self.info.get("protocol") != BOTLAB_PROTOCOL:
            return
        key = (generation, state.sequence)
        if key == self.answered:
            return  # a heartbeat repeating the state this pipe already answered
        try:
            inference_started = time.perf_counter()
            action = self.policy(state, self.sensors, self.info)
            inference_ms = (time.perf_counter() - inference_started) * 1000
        except Exception as exc:  # a controller's failure is the run's, not the link's
            self._end_run(ended="failed", by="watchdog",
                          reason=f"the controller raised {type(exc).__name__}: {exc}")
            self._event({"event": "run.ended", "run": self.state.omo_run})
            return
        if action is None:
            return
        self.answered = key
        try:
            payload, sequence, telemetry = self._command(state, action, inference_ms, started)
        except Exception as exc:  # an output the wire cannot carry is the controller's doing
            self._end_run(ended="failed", by="watchdog",
                          reason=f"the controller's output is not a command: {exc}")
            self._event({"event": "run.ended", "run": self.state.omo_run})
            return
        self._send(payload)
        self.stats["commands"] += 1
        if telemetry is not None:
            # Straight after the command it belongs to, before anything else this pipe sends.
            self._telemetry_at = time.monotonic()
            self._send(omob.encode_omo_control_frame(omob.OMO_TELEMETRY, seq=sequence,
                                                     generation=state.generation, document=telemetry))

    def _command(self, state, action: Mapping[str, Any], inference_ms: float, started: float
                 ) -> tuple[Any, int, dict[str, Any] | None]:
        """The COMMAND for a state — its bytes and sequence — and the TELEMETRY
        document it announces when one is due."""
        generation = state.generation
        sequence = state.sequence + 1
        if sequence <= self.last_command_seq:
            # Realtime: each command replaces the one in effect, and none comes twice.
            sequence = self.last_command_seq + 1
        telemetry = self.telemetry and time.monotonic() - self._telemetry_at >= TELEMETRY_INTERVAL_S
        command = {
            "kind": "control", "mode": "botlab", "target_id": state.target_id,
            "session": self.session_id, "controller": self._controller(), "task": "omo-hil",
            "sequence": sequence, "stamp": state.stamp, "generation": generation,
            "expires_at": state.stamp + self.command_timeout_s,
            "telemetry_follows": telemetry,
            "output": checked_output(action, dimensions_of(self.info)),
        }
        if self.clock.get("mode") != "realtime" and self.step_substeps:
            command["step_substeps"] = self.step_substeps
        payload = omob.encode_omo_command_frame(command)
        self._remember(generation, sequence)
        self.last_command = (generation, sequence, self.status or "idle")
        if not telemetry:
            return payload, sequence, None
        report = action.get("report") or {}
        return payload, sequence, {
            "metrics": _scalars(report.get("metrics")),
            "readback": _scalars(report.get("readback")),
            "calls": self.stats["commands"] + 1, "inference_ms": inference_ms,
            "compute_ms": (time.perf_counter() - started) * 1000,
            "receipt_ms": self.last_receipt_ms,
        }

    def _remember(self, generation: int, sequence: int) -> None:
        self._outstanding[(generation, sequence)] = time.monotonic()
        while len(self._outstanding) > MAX_OUTSTANDING:
            del self._outstanding[next(iter(self._outstanding))]

    def _on_receipt(self, frame) -> None:
        receipt = omob.decode_omo_receipt_frame(frame.bytes)
        self.stats["receipts"] += 1
        if receipt.sequence is None or receipt.generation is None:
            return
        key = (receipt.generation, receipt.sequence)
        sent = self._outstanding.pop(key, None)
        if sent is not None:
            self.last_receipt_ms = (time.monotonic() - sent) * 1000
        if receipt.kind == "stop":
            self._log(f"the robot stopped: {receipt.reason or 'stop acknowledged'}")
            return
        if receipt.accepted:
            self.stats["accepted"] += 1
            self.consecutive_refusals = 0
            return
        self.stats["refused"] += 1
        latest = self.last_command
        if latest is None or (latest[0], latest[1]) != key or not self.running():
            return  # an older command's, one the page answered after its run: nothing to recover
        self._log(f"command {receipt.sequence} refused: {receipt.reason or 'no reason given'}")
        self.consecutive_refusals += 1
        if self.consecutive_refusals >= MAX_REFUSALS:
            self._end_run(ended="failed", by="watchdog", reason=(
                f"the simulated robot refused {self.consecutive_refusals} commands in a row: "
                f"{receipt.reason or 'no reason given'}"))
            self._event({"event": "run.ended", "run": self.state.omo_run})
            if self.generation is not None:
                self._reset(self.generation)  # leave the robot idle for the next run
        elif latest[2] == "active" and self.clock.get("mode") != "realtime":
            # In lockstep nothing follows a refused command — the robot waits on
            # one. Restart it; in realtime the next state comes by itself.
            self._reset(self.generation)
        else:
            # The robot is where it was and its state comes again: answer that one.
            self.answered = None

    def _on_sensor(self, frame) -> None:
        for entry in omob.decode_omo_sensor_frame(frame.bytes):
            self.sensors[f"{entry.id}#{entry.channel}"] = entry  # replaces the last sample: no queue
            while len(self.sensors) > MAX_SENSOR_SLOTS:
                del self.sensors[next(iter(self.sensors))]
        self.stats["sensors"] += 1

    def _on_detach(self) -> None:
        """The page's robot is gone: its model unloaded, or the OMO switch turned off."""
        self.info = self.target_id = self.status = self.generation = None
        self.sensors.clear()
        self.answered = None
        self.last_command = None
        self.last_command_seq = 0
        self._outstanding.clear()
        self._reset_sent.clear()
        self.reset_wanted = False
        if self.running():
            self._end_run(ended="lost", by="service", reason="the simulated robot was detached")
            self._event({"event": "run.ended", "run": self.state.omo_run})

    def close(self) -> None:
        """The pipe is gone: a run cannot go on without a robot to command."""
        if self.running():
            self._end_run(ended="lost", by="service", reason="the pipe closed")

    # -- runs -----------------------------------------------------------------

    def _start_run(self, project_id: str | None, build_id: str | None) -> dict[str, Any]:
        if self.running():
            raise HilError("A run is already going; stop it before starting another")
        if project_id is not None:
            manifest = self.state.store.manifest(project_id, build_id)
            if self.state.store.current(project_id) != build_id:
                raise HilError("Select the build before starting it (projects.load)")
            name, digest = manifest["project"]["name"], manifest["project_digest"]
        else:
            name, digest = "default controller", None
        self.state.omo_run_seq += 1
        run: dict[str, Any] = {"id": self.state.omo_run_seq, "project": project_id or "default", "name": name,
                               "build_id": build_id or ("0" * 64), "seconds": None, "state": "running",
                               "pid": os.getpid(), "started_at": time.time()}
        if digest:
            run["project_digest"] = digest
        self.state.omo_run = run
        self.state.omo_lines.clear()
        self.state.omo_printed = 0
        self._log(f"run {run['id']} started: {name} ({type(self.policy).__name__})")
        self.consecutive_refusals = 0
        self._reset(self.generation)  # a managed host restores the robot before its first command
        return run

    def _end_run(self, *, ended: str, by: str, reason: str | None) -> dict[str, Any]:
        run = self.state.omo_run
        now = time.time()
        self._log(f"run {run['id']} {ended}" + (f": {reason}" if reason else ""))
        run.update(state="ended", ended=ended, by=by, reason=reason, ended_at=now,
                   wall=now - run["started_at"], lines=list(self.state.omo_lines))
        return run

    # -- management -----------------------------------------------------------

    def _on_manage(self, frame) -> None:
        document = frame.document
        request_id = document.get("id")
        seq = request_id if _count(request_id) and request_id <= 0xFFFFFFFF else 0
        op = document.get("op")
        try:
            if not isinstance(op, str) or not op:
                raise HilError("The management request names no op")
            name = self._MANAGE.get(op)
            if name is not None:
                reply = {"ok": True, **getattr(self, name)(document)}
            elif op.startswith(("projects.", "blob.")):
                reply = {"ok": True, **dict(self.state.dispatch(self.owner, dict(document)))}
            else:
                raise HilError(f"Unsupported management operation: {op}")
        except HilError as exc:
            reply = {"ok": False, "error": str(exc)}
        except Exception as exc:  # a request is always answered, never left to time out
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        self.stats["manage"] += 1
        try:
            payload = omob.encode_omo_control_frame(omob.OMO_MANAGE_REPLY, seq=seq,
                                                    document={**reply, "id": seq})
        except ValueError as exc:
            payload = omob.encode_omo_control_frame(
                omob.OMO_MANAGE_REPLY, seq=seq,
                document={"ok": False, "id": seq, "error": f"The reply could not be encoded: {exc}"})
        self._send(payload)

    def _manage_status(self, document) -> dict[str, Any]:
        import botlab  # the package this agent is part of, already imported

        return {
            "service": "omo",
            "version": f"botlab-agent {botlab.__version__} (HIL v{VERSION}, OMOB v{omob.OMOB_VERSION})",
            "python": platform.python_version(),
            "ros": None,
            "namespace": "/",
            "root": str(self.state.store.root),
            "chunk": MAX_CHUNK_BYTES,
            "capabilities": {},
            "agent": self.state.device(),
            "projects": inventory(self.state),
            "run": self.state.omo_run,
        }

    def _manage_projects(self, document) -> dict[str, Any]:
        return {"projects": inventory(self.state), "loaded": self.state.loaded}

    def _manage_start(self, document) -> dict[str, Any]:
        if document.get("mode") == "real":
            raise HilError("This board commands the page's simulation; it has no real robot to run")
        project_id, build_id = document.get("project_id"), document.get("build_id")
        if (project_id is None) != (build_id is None):
            raise HilError("start names a project and a build together")
        if project_id is not None and not (isinstance(project_id, str) and isinstance(build_id, str)
                                           and SHA256.fullmatch(build_id)):
            raise HilError("start names a project ID and a build SHA-256")
        return {"run": self._start_run(project_id, build_id)}

    def _manage_stop(self, document) -> dict[str, Any]:
        run = self.state.omo_run
        run_id = document.get("run_id")
        if run_id is not None and (run is None or run["id"] != run_id):
            raise HilError("No run of this device matches that run_id")
        if not self.running():
            return {"run": run}  # none going: the last one's record
        self._end_run(ended="stopped", by="page" if document.get("user_stop") else "service",
                      reason=None)
        self._stop_robot()
        return {"run": run}

    def _manage_reset(self, document) -> dict[str, Any]:
        run = self.state.omo_run
        if not self.running() or run["id"] != document.get("run_id"):
            raise HilError("No active run to reset")
        self._reset(self.generation)
        return {"run_id": run["id"], "run": run}

    def _manage_log(self, document) -> dict[str, Any]:
        after, maximum = document.get("after", 0), document.get("max")
        if not _count(after) or (maximum is not None and not _count(maximum)):
            raise HilError("log takes a line number and at most a count")
        lines = [line for line in self.state.omo_lines if line[0] >= after]
        run = self.state.omo_run
        return {"lines": lines if maximum is None else lines[:maximum],
                "printed": self.state.omo_printed, "run": run["id"] if run else None}

    # The page's management (omoManage.ts). Deployments and blobs are the
    # agent's own operations over this wire as over HIL's, asked by name.
    _MANAGE = {
        "status": "_manage_status",
        "projects.list": "_manage_projects",
        "start": "_manage_start",
        "stop": "_manage_stop",
        "reset": "_manage_reset",
        "log": "_manage_log",
    }


def serve_omo_pipe(state, stream) -> dict[str, Any]:
    """Take over ``stream`` for the ``omo`` pipe: answer OMOB frames until it closes.

    Returns when the stream does — on a transport error, which is raised as
    ``serve_stream`` raises it, or because what came was not an OMOB frame,
    which drops the link — with the counters of what went by.
    """
    pipe = OmoPipe(state, stream.sendall, owner=stream)
    stream.settimeout(PIPE_TIMEOUT)
    try:
        while True:
            try:
                chunk = stream.recv(PIPE_READ_BYTES)
            except TimeoutError:
                # Idle keep-alive: transport pings own liveness, as serve_stream reads it.
                continue
            pipe.feed(chunk)
    except (omob.OmoWireError, omob.OmoFrameTooLarge) as exc:
        print(f"BotLab HIL agent: omo pipe dropped: {exc}", file=sys.stderr, flush=True)
        stream.close()
    finally:
        pipe.close()
    return pipe.stats
