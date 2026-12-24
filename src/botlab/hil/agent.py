"""Generic target agent for gateway, project storage, and pipe services.

Legacy standalone ``model-service`` inference execution (``load`` / ``infer`` /
``infer_batch``) has been removed in favour of the ``omo`` pipe and
``botlab.inference`` pluggable backends.
"""
from __future__ import annotations

import argparse
import base64
import getpass
import ipaddress
import os
import platform
import socket
import socketserver
import struct
import sys
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

from .artifacts import UPLOAD_OPS, ProjectStore, dispatch_upload, resources_of
from .protocol import (
    LEASE_RELEASE_CLOSE_CODE,
    MAX_CHUNK_BYTES,
    OMO_PIPE,
    VERSION,
    HilError,
    Message,
    gateway_endpoint,
    receive,
    send,
)

# Interfaces whose private address is a container's, a bridge's or a tunnel's
# own — never one a page could dial this board on.
_VIRTUAL_INTERFACES = (
    "lo", "dummy", "docker", "br-", "veth", "virbr", "vmnet", "vnet", "cni", "flannel",
    "tun", "tap", "zt", "tailscale", "lxc", "lxdbr", "kube", "cali",
)


class StreamEnded(Exception):
    """A registered agent operation ended its connection by design.

    Raised by an ``AgentState(operations=...)`` handler that took the
    connection over (a service on the device speaking its own protocol) when
    that service closed. ``reason`` says which; the gateway link itself is
    still up, so the agent dials again at once instead of backing off.
    """

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class AgentState:
    """One target device's state behind the agent's dispatch loop.

    ``operations`` maps extra request ops to ``handler(state, owner, request)``
    — device-side services beyond the built-in set. A handler runs outside the
    state lock (it may hold the connection for as long as it likes); it
    returns the reply, or takes the connection over and raises
    :class:`StreamEnded` when done. A ``HilError`` it raises preserves the
    lease, like a rejected management op; any other error ends the link.
    """

    def __init__(self, models_dir: Path, backend=None, *, root: Path | None = None,
                 operations=None, gateway: str | None = None):
        """See the class docstring for ``operations``."""
        for name, handler in (operations or {}).items():
            if not isinstance(name, str) or not name or not callable(handler):
                raise TypeError("agent operations map non-empty op names to callable handlers")
        self.operations = dict(operations or {})
        self.models_dir = Path(models_dir).expanduser().resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.backend = backend
        # The gateway this agent dials, as a bare origin: where its hello says a
        # page may dial the board directly (see direct_endpoints).
        self.gateway = gateway
        self.lock = threading.RLock()
        self.owner = None
        self.session = None
        self.store = ProjectStore(root if root is not None else self.models_dir.parent / "botlab")
        self.loaded = None
        self.project_owner = None
        # The board's side of the ``omo`` pipe (omo_pipe.py): the controller a
        # run uses, and the record of the last run — kept for a page that
        # comes back and asks.
        self.omo_policy = None
        self.omo_run = None
        self.omo_run_seq = 0
        self.omo_lines: list[list] = []
        self.omo_printed = 0

    def _backend_info(self) -> dict:
        if self.backend is None or not callable(getattr(self.backend, "describe", None)):
            return {}
        return dict(self.backend.describe())

    def _backend_name(self) -> str | None:
        if self.backend is None or not callable(getattr(self.backend, "describe", None)):
            return None
        return self.backend.describe().get("backend")

    def device(self):
        return {"hostname": platform.node(), "machine": platform.machine(),
                "protocol": VERSION, **self._backend_info(),
                "capabilities": {"projects": 1, "deploymentVersions": 1, "stagedDeploy": 1},
                "pipes": [OMO_PIPE], "direct_endpoints": direct_endpoints(self.gateway),
                "loaded": self.loaded,
                "state": "running" if self.session else "loaded" if self.loaded else "idle"}

    def _release(self):
        session = self.session
        self.owner = self.session = None
        if session and self.loaded:
            try:
                self.store.log(self.loaded["project_id"], session, "stopped")
            except OSError:
                pass  # Disk-full logs must never prevent releasing the runtime.
        if self.backend is not None and callable(getattr(self.backend, "reset", None)):
            self.backend.reset()

    def disconnect(self, owner):
        with self.lock:
            if self.owner is owner:
                self._release()
            if self.project_owner is owner:
                self.loaded = self.project_owner = None
            self.store.cancel_stagings(owner)

    def dispatch(self, owner, request, timing=None):
        op = request.get("op")
        if isinstance(request, Message) and len(request.binary):
            raise HilError("Unexpected binary payload for operation")
        operation = self.operations.get(op) if isinstance(op, str) else None
        if operation is not None:
            # A device-side service owns its own locking: it may take the
            # connection over, which the state lock must not wait on.
            return operation(self, owner, request)
        with self.lock:
            op = request.get("op")
            if op == "hello":
                return {"device": self.device()}
            if op == "pipe.open":
                # From its reply on, the link is the pipe's and is read here no
                # more. A name this agent has no pipe for is refused with the
                # lease intact, as a page expects of a refused open.
                try:
                    from .omo_pipe import pipe_policy
                except ImportError as exc:  # the codec needs numpy
                    raise HilError(f"The omo pipe needs numpy: {exc}") from exc
                if request.get("name") != OMO_PIPE:
                    raise HilError(f"Unknown pipe: {request.get('name')}")
                pipe_policy(self)
                return {"pipe": OMO_PIPE}
            if op == "projects.list":
                projects = self.store.list()
                for project in projects:
                    if self.loaded and project["id"] == self.loaded["project_id"]:
                        project["state"] = "running" if self.session else "loaded"
                return {"projects": projects, "loaded": self.loaded}
            if op == "blob.get":
                return self._blob_get(request)
            if isinstance(op, str) and op.startswith(("projects.", "blob.")):
                return self._project_operation(owner, request)
            if op == "start":
                if self.owner is not None:
                    raise HilError("Target already has an active session; stop it before starting another")
                if self.project_owner is not None and self.project_owner is not owner:
                    raise HilError("Target project is loaded by another connection")
                self.owner, self.session = owner, uuid.uuid4().hex
                if self.loaded:
                    self.store.log(self.loaded["project_id"], self.session, "started",
                                   build_id=self.loaded["build_id"])
                return {"session": self.session, "device": self.device()}
            if self.owner is not owner or not self.session or request.get("session") != self.session:
                raise HilError("Stale or inactive HIL session")
            if op == "stop":
                self._release()
                return {"stopped": True}
            raise HilError("Unknown HIL operation")

    def _project_operation(self, owner, request):
        if self.owner is not None:
            raise HilError("Stop the active session before managing target projects")
        op = request["op"]
        # Independent inventory connections may clean up unused deployments.
        # Only removal gets this exception; selection and execution keep their
        # existing ownership lease. The loaded release is protected below.
        if self.project_owner is not None and self.project_owner is not owner and op != "projects.remove":
            raise HilError("Target project is loaded by another connection")
        backend = self._backend_name()
        if op in ("projects.deploy", "projects.stage"):
            # When the agent binds a backend name, refuse mismatched manifests before storing.
            envelope = request.get("artifact") if op == "projects.deploy" else request
            manifest = envelope.get("manifest") if isinstance(envelope, dict) else None
            if backend is not None and (not isinstance(manifest, dict) or manifest.get("backend") != backend):
                raise HilError(f"Deployment backend does not match target backend {backend}")
            if op == "projects.deploy":
                return self.store.deploy(envelope)
        if op in UPLOAD_OPS:
            # Staged uploads: one dispatcher for the four operations, shared
            # with anything else that deploys into the same root.
            return dispatch_upload(self.store, owner, request)
        if op == "projects.load":
            # Verify, select and remember under one lock: a release removed
            # between the check and the selection cannot be loaded.
            with self.store.transaction():
                manifest = self.store.manifest(request.get("project_id"), request.get("build_id"),
                                               verify_files=True)
                if backend is not None and manifest["backend"] != backend:
                    raise HilError("Deployment backend does not match target backend")
                selection = {"project_id": manifest["project"]["id"], "build_id": manifest["build_id"],
                             "name": manifest["project"]["name"], "resources": resources_of(manifest),
                             "project_digest": manifest["project_digest"]}
                self.store.select(selection["project_id"], selection["build_id"])
                self.loaded, self.project_owner = selection, owner
                return {"loaded": self.loaded}
        if op == "projects.unload":
            self.loaded = self.project_owner = None
            return {"loaded": None}
        if op == "projects.remove":
            project_id, build_id = request.get("project_id"), request.get("build_id")
            with self.store.transaction():
                if self.loaded and self.loaded["project_id"] == project_id and (
                    build_id is None or self.loaded["build_id"] == build_id
                ):
                    raise HilError("Unload the project before deleting its loaded release")
                return self.store.remove(project_id, build_id)
        raise HilError("Unknown project operation")

    def _blob_get(self, request):
        digest, offset, length = request.get("sha256"), request.get("offset", 0), request.get("length")
        if type(length) is int and length > MAX_CHUNK_BYTES:
            raise HilError(f"Blob reads are capped at {MAX_CHUNK_BYTES} bytes per request")
        result = self.store.read_blob(digest, offset, length)
        return {"sha256": digest, "total": result["total"], "offset": offset,
                "data": base64.b64encode(result["data"]).decode("ascii")}


class AgentServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, state: AgentState):
        self.state = state
        super().__init__(address, AgentHandler)


def serve_stream(state: AgentState, stream) -> str | None:
    """Run the dispatch loop over any socket-shaped stream (TCP or gateway).

    Returns the reason a registered operation ended the connection
    (:class:`StreamEnded`), or None for every other end. A stream may define
    ``check_lease()``: it runs before every frame is dispatched, so a
    connection whose lease was revoked elsewhere rejects the frames it
    already had queued instead of serving them.

    A ``pipe.open`` the agent confirms ends the loop in the pipe's favour: the
    stream is handed to the pipe until it closes, and nothing else reads it.
    """
    from .protocol import TIMING

    stream.settimeout(120)
    while True:
        timing = {} if TIMING else None
        try:
            message = receive(stream, timing)
        except (TimeoutError, socket.timeout):
            # Idle keep-alive: a coordinator may compile for minutes before its
            # first frame. Transport pings own connection liveness, so a read
            # timeout is not a lease failure — keep waiting for traffic.
            continue
        except HilError as exc:
            # Protocol/version failures are terminal; answer once so a newer
            # coordinator can surface the actionable upgrade hint.
            try:
                send(stream, {"ok": False, "error": str(exc)})
            except OSError:
                pass
            return
        if check := getattr(stream, "check_lease", None):
            check()
        op = message.get("op")
        try:
            # Board agents override dispatch(owner, request). The decoded message
            # carries local timings through overrides that delegate to AgentState.
            result = state.dispatch(stream, message)
            reply = {"ok": True, **result}
            if timing is not None:
                reply["timing"] = timing
            send(stream, reply, timing, sections=getattr(result, "sections", ()))
        except StreamEnded as ended:
            return ended.reason
        except Exception as exc:
            # Management ops validate their candidates before touching ownership
            # (selection before lease swap, staging before blob writes), so a
            # rejected candidate is recoverable without unloading the current
            # selection or dropping the link. A registered operation's HilError
            # is one of these, as is an unknown pipe.open. All other
            # execution/contract failures terminate the lease.
            preserved = isinstance(op, str) and isinstance(exc, HilError) and (
                op == "pipe.open"
                or op.startswith(("projects.", "blob."))
                or op in state.operations
            )
            send(stream, {"ok": False, "error": str(exc),
                          **({"lease_preserved": True} if preserved else {})})
            if not preserved:
                return
            continue
        if op == "pipe.open":
            from .omo_pipe import serve_omo_pipe

            serve_omo_pipe(state, stream)
            return


class AgentHandler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(120)
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            # serve_stream keys the lease on the stream itself.
            serve_stream(self.server.state, self.request)
        except (OSError, EOFError, ValueError):
            pass
        finally:
            self.server.state.disconnect(self.request)


def _connect(options) -> int:
    """Resident outbound mode: dial the gateway and serve frames over WebSocket."""
    from .wsstream import connect_gateway

    root = options.root.expanduser()
    state = AgentState(options.models_dir or root / "cache" / "models",
                       None, root=root, gateway=options.gateway)
    token = os.environ.get("BOTLAB_HIL_TOKEN") or getpass.getpass("Gateway token: ")
    print(f"BotLab HIL agent: dialing out to {options.gateway} as device {options.device}", flush=True)
    while True:
        released, ended = False, None
        try:
            stream = connect_gateway(options.gateway, "agent", options.device, token)
        except HilError as exc:
            print(f"Gateway connection failed: {exc}", file=sys.stderr, flush=True)
            if options.retry_interval <= 0:
                return 1
        else:
            print(f"BotLab HIL agent: registered as {options.device}", flush=True)
            dropped = False
            try:
                ended = serve_stream(state, stream)
            except (OSError, EOFError, ValueError):
                dropped = True
            finally:
                state.disconnect(stream)
                released = stream.close_code == LEASE_RELEASE_CLOSE_CODE
                stream.close()
            if dropped:
                print("BotLab HIL agent: lease released by the coordinator" if released
                      else "BotLab HIL agent: gateway link dropped",
                      file=sys.stderr, flush=True)
            elif ended is not None:
                # The gateway is still there; only a device-side operation
                # closed its connection — the next coordinator should not
                # wait out a backoff for it.
                print(f"BotLab HIL agent: {ended}; dialing again", file=sys.stderr, flush=True)
        if options.retry_interval <= 0:
            return 0
        if not released and ended is None:
            time.sleep(options.retry_interval)


def _agent_unit(root: Path) -> str:
    from .service import unit_hash
    return f"botlab-agent-{unit_hash(str(root))}.service"


def _install(options) -> int:
    """Install the resident agent as a systemd user service.

    The unit runs `connect` under the installing interpreter with the token in
    a 0600 EnvironmentFile, so a reboot brings the agent back without a login
    (with lingering) or at first login (without).
    """
    import re

    from .service import check_env_token, install_service

    gateway_endpoint(options.gateway)
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", options.device):
        raise HilError("Device ID may only contain letters, digits, _ or - (1-64 chars)")
    token = check_env_token("BOTLAB_HIL_TOKEN",
                            os.environ.get("BOTLAB_HIL_TOKEN") or getpass.getpass("Gateway token: "))
    root = options.root.expanduser().absolute()
    if any(part.is_symlink() for part in (root, *root.parents)):
        raise HilError("BotLab storage root must not contain symlinks")
    root = root.resolve()
    summary = install_service(
        _agent_unit(root), f"BotLab HIL gateway agent ({options.device})",
        [sys.executable, "-m", "botlab.hil.agent", "connect",
         "--gateway", options.gateway, "--device", options.device,
         "--root", str(root)],
        root / "agent" / "gateway-token.env", {"BOTLAB_HIL_TOKEN": token},
        network_online=True, enable_linger=options.enable_linger)
    _report_install(summary)
    return 0 if summary["linger_error"] is None else 1


def _report_install(summary: dict) -> None:
    print(f"Installed {summary['unit']}")
    print(f"  unit:  {summary['unit_file']}")
    print(f"  token: {summary['env_file']} (0600)")
    print(f"  starts at login; logs: journalctl --user -u {summary['unit']} -f")
    if summary["autostart"]:
        print("  autostart at boot: yes (lingering enabled)")
    else:
        print("  autostart at boot: no — a user service only starts at login.")
        print("  to start at boot without a login, run: "
              "sudo loginctl enable-linger $USER")


def _uninstall(options) -> int:
    from .service import uninstall_service

    root = options.root.expanduser().resolve()
    summary = uninstall_service(_agent_unit(root), root / "agent" / "gateway-token.env")
    print(f"Removed {summary['unit']} and {summary['env_file']}; "
          "deployed projects under the root are untouched.")
    return 0


def _local_ipv4_addresses() -> list[tuple[str, str | None]]:
    """This host's private IPv4 addresses with their interfaces: ``(address, interface)``.

    Linux reads each interface by name (``SIOCGIFADDR`` on a datagram socket);
    elsewhere the hostname's addresses come unnamed. Loopback and virtual
    interfaces are left out, and so is any address a page could not dial.
    """
    found: list[tuple[str, str | None]] = []
    try:
        import fcntl

        request = getattr(socket, "SIOCGIFADDR", 0x8915)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            for _, name in socket.if_nameindex():
                try:
                    packed = fcntl.ioctl(probe.fileno(), request, struct.pack("256s", name[:15].encode()))
                except OSError:
                    continue  # the interface carries no IPv4 address
                found.append((socket.inet_ntoa(packed[20:24]), name))
    except (ImportError, OSError, ValueError):
        found = []
    if not found:
        try:
            found = [(info[4][0], None)
                     for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)]
        except OSError:
            pass
    result = []
    for address, name in found:
        try:
            parsed = ipaddress.IPv4Address(address)
        except ValueError:
            continue
        if (parsed.is_loopback or not _is_dialable(parsed)
                or name is not None and name.startswith(_VIRTUAL_INTERFACES)):
            continue
        if all(address != seen for seen, _ in result):
            result.append((address, name))
    return result


def _is_dialable(address: ipaddress.IPv4Address) -> bool:
    """A private or link-local IPv4 as the page's ``validateGatewayEndpoint`` admits one:
    10/8, 172.16/12, 192.168/16 or 169.254/16 — narrower than Python's ``is_private``."""
    first, second = (int(part) for part in address.exploded.split(".")[:2])
    return (first == 10 or (first, second) in ((192, 168), (169, 254))
            or first == 172 and 16 <= second <= 31)


def _interface_kind(name: str | None) -> str:
    """``usb`` for a USB network interface — a board's gadget, a USB adapter — else ``lan``."""
    if name and (name.startswith("usb") or name.startswith("enx") or "usb" in name):
        return "usb"
    return "lan"


def direct_endpoints(gateway: str | None) -> list[dict]:
    """The addresses a page can dial this board's gateway on without the SSH tunnel.

    Only where the gateway itself listens counts: the origin the agent dials,
    when its host is one of this machine's own private IPv4 addresses — the USB
    network a board shows the computer, or its LAN. A loopback gateway (reached
    through a tunnel) and a gateway on another machine offer nothing. Shaped as
    ``directEndpoint.ts`` reads ``direct_endpoints``.
    """
    try:
        url = urlsplit(gateway or "")
        host, port = (url.hostname or "").lower(), url.port
    except ValueError:
        return []
    if not host or not port:
        return []
    offered = []
    for address, name in _local_ipv4_addresses():
        if address != host:
            continue
        endpoint = {"kind": _interface_kind(name), "url": f"ws://{address}:{port}"}
        if name:
            endpoint["label"] = name
        offered.append(endpoint)
    return offered


def _detect_local_ip() -> str:
    """Pick the board's primary private LAN/USB IPv4, falling back to 127.0.0.1."""
    from .protocol import is_allowed_gateway_host

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("10.255.255.255", 1))
            ip = probe.getsockname()[0]
            if is_allowed_gateway_host(ip):
                return ip
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip != "127.0.0.1" and is_allowed_gateway_host(ip):
                return ip
    except OSError:
        pass
    return "127.0.0.1"


def _up(options) -> int:
    """One-command foreground HIL: start gateway + agent together, Ctrl+C stops both."""
    import secrets

    from websockets.sync.server import serve

    from .gateway import Gateway
    from .protocol import MAX_FRAME_BYTES, TIMING, is_allowed_gateway_host

    host = options.host or _detect_local_ip()
    if not is_allowed_gateway_host(host):
        raise HilError(f"Host {host!r} must be loopback or private LAN/USB IPv4")
    token = os.environ.get("BOTLAB_HIL_TOKEN") or secrets.token_urlsafe(12)
    timing_path = os.environ.get("BOTLAB_HIL_GATEWAY_TIMING_FILE") if TIMING else None
    gateway = Gateway(token, timing_path)
    server = serve(
        gateway.handler,
        host,
        options.port,
        max_size=MAX_FRAME_BYTES,
        compression=None,
        ping_interval=20,
        ping_timeout=20,
    )
    port = server.socket.getsockname()[1]
    endpoint = f"ws://{host}:{port}"
    gw_thread = threading.Thread(target=server.serve_forever, daemon=True)
    gw_thread.start()

    print("\nBotLab HIL ready (Ctrl+C to stop):", flush=True)
    print(f"  Endpoint: {endpoint}", flush=True)
    print(f"  Device:   {options.device}", flush=True)
    print(f"  Token:    {token}\n", flush=True)

    os.environ["BOTLAB_HIL_TOKEN"] = token
    options.gateway = endpoint
    options.models_dir = None
    options.retry_interval = 2.0
    try:
        return _connect(options)
    except KeyboardInterrupt:
        return 0
    finally:
        server.shutdown()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["up"]:
        parser = argparse.ArgumentParser(
            description="Start BotLab HIL gateway + agent in one foreground command"
        )
        parser.add_argument("--host", default=None, help="Bind IP (default: auto-detect LAN/USB IPv4)")
        parser.add_argument("--port", type=int, default=50060)
        parser.add_argument("--device", default="board", help="Device ID (default: board)")
        parser.add_argument("--root", type=Path, default=Path("~/botlab"), help="Storage root")
        options = parser.parse_args(argv[1:])
        try:
            return _up(options)
        except HilError as exc:
            print(f"botlab-agent up: {exc}", file=sys.stderr)
            return 1
    if argv[:1] == ["connect"]:
        parser = argparse.ArgumentParser(
            description="Dial out to a BotLab HIL gateway and serve the device")
        parser.add_argument("--gateway", required=True, help="ws:// gateway origin (loopback only)")
        parser.add_argument("--device", required=True, help="device ID to register as")
        parser.add_argument("--root", type=Path, default=Path("~/botlab"), help="Agent and project storage root")
        parser.add_argument("--models-dir", type=Path, help="Legacy model cache (default: ROOT/cache/models)")
        parser.add_argument("--retry-interval", type=float, default=5.0,
                            help="seconds between gateway reconnection attempts; a normal "
                                 "coordinator release redials immediately; 0 exits on loss")
        options = parser.parse_args(argv[1:])
        try:
            options.gateway = gateway_endpoint(options.gateway)
        except HilError as exc:
            print(f"botlab-agent connect: {exc}", file=sys.stderr)
            return 1
        return _connect(options)
    if argv[:1] in (["install"], ["uninstall"]):
        install = argv[0] == "install"
        parser = argparse.ArgumentParser(
            description=("Install" if install else "Remove")
                      + " the resident gateway agent as a systemd user service")
        if install:
            parser.add_argument("--gateway", required=True, help="ws:// gateway origin (loopback only)")
            parser.add_argument("--device", required=True, help="device ID to register as")
            parser.add_argument("--enable-linger", action="store_true",
                                help="also enable user lingering so the service starts at "
                                     "boot without a login (may need sudo)")
        parser.add_argument("--root", type=Path, default=Path("~/botlab"),
                            help="Agent and project storage root (keys the unit name)")
        options = parser.parse_args(argv[1:])
        try:
            return (_install if install else _uninstall)(options)
        except HilError as exc:
            print(f"botlab-agent {argv[0]}: {exc}", file=sys.stderr)
            return 1
    if argv[:1] == ["serve"]:
        argv.pop(0)
    parser = argparse.ArgumentParser(description="Serve a BotLab HIL target on a trusted network")
    parser.add_argument("--host", required=True, help="Explicit development-interface address")
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--root", type=Path, default=Path("~/botlab"), help="Agent and project storage root")
    parser.add_argument("--models-dir", type=Path, help="Legacy model cache (default: ROOT/cache/models)")
    options = parser.parse_args(argv)
    root = options.root.expanduser()
    state = AgentState(options.models_dir or root / "cache" / "models",
                       None, root=root)
    with AgentServer((options.host, options.port), state) as server:
        print(f"BotLab HIL agent: {options.host}:{server.server_address[1]}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            with state.lock:
                state._release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "StreamEnded",
    "AgentState",
    "AgentServer",
    "AgentHandler",
    "serve_stream",
    "main",
]
