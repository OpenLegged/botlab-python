"""Generic target agent for a trusted, isolated development network.

This MVP transport has no network authentication or encryption. Bind to the
explicit development interface; do not expose the agent to untrusted networks.
"""
from __future__ import annotations

import argparse
import base64
import getpass
import hashlib
import ipaddress
import os
import platform
import socket
import socketserver
import struct
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

from .artifacts import MODEL_KINDS, UPLOAD_OPS, ProjectStore, dispatch_upload, resources_of
from .protocol import (
    LEASE_RELEASE_CLOSE_CODE,
    MAX_CHUNK_BYTES,
    MAX_MODEL_BYTES,
    OMO_PIPE,
    SHA256,
    VERSION,
    HilError,
    Message,
    decode_tensors,
    gateway_endpoint,
    pack_tensors,
    ports,
    receive,
    send,
    tensors,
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


class InferReply(dict):
    """Inference reply header with its ordered binary tensor sections attached."""

    def __init__(self, header: dict, sections: list[bytes]):
        super().__init__(header)
        self.sections = sections


class AgentState:
    """One target device's state behind the agent's dispatch loop.

    ``operations`` maps extra request ops to ``handler(state, owner, request)``
    — device-side services beyond the built-in set. A handler runs outside the
    state lock (it may hold the connection for as long as it likes); it
    returns the reply, or takes the connection over and raises
    :class:`StreamEnded` when done. A ``HilError`` it raises preserves the
    lease, like a rejected management op; any other error ends the link.
    """

    def __init__(self, models_dir: Path, backend, *, root: Path | None = None,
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
        self.sequence = -1
        self.models = {}
        self.calls = 0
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

    def device(self):
        return {"hostname": platform.node(), "machine": platform.machine(),
                "protocol": VERSION, "calls": self.calls, **self.backend.describe(),
                "capabilities": {"projects": 1, "deploymentVersions": 1, "stagedDeploy": 1},
                "pipes": [OMO_PIPE], "direct_endpoints": direct_endpoints(self.gateway),
                "loaded": self.loaded,
                "state": "running" if self.session else "loaded" if self.loaded else "idle"}

    def _release(self):
        session = self.session
        models, self.models = self.models, {}
        self.owner = self.session = None
        self.sequence = -1
        if session and self.loaded:
            try:
                self.store.log(self.loaded["project_id"], session, "stopped", calls=self.calls)
            except OSError:
                pass  # Disk-full logs must never prevent releasing the runtime.
        if callable(getattr(self.backend, "reset", None)):
            self.backend.reset()
            return
        for handle, _, _ in models.values():
            try:
                self.backend.close(handle)
            except Exception:
                pass

    def disconnect(self, owner):
        with self.lock:
            if self.owner is owner:
                self._release()
            if self.project_owner is owner:
                self.loaded = self.project_owner = None
            self.store.cancel_stagings(owner)

    def dispatch(self, owner, request, timing=None):
        op = request.get("op")
        if op == "infer":
            if timing is None and isinstance(request, Message):
                timing = request.local_timing
            return self._infer(owner, request, timing)
        if isinstance(request, Message) and len(request.binary):
            raise HilError("Unexpected binary payload for non-infer operation")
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
                self.sequence = -1
                if self.loaded:
                    self.store.log(self.loaded["project_id"], self.session, "started",
                                   build_id=self.loaded["build_id"])
                return {"session": self.session, "device": self.device()}
            if self.owner is not owner or not self.session or request.get("session") != self.session:
                raise HilError("Stale or inactive HIL session")
            if op == "stop":
                self._release()
                return {"stopped": True}
            if op == "load":
                return self._load(request)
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
        if op in ("projects.deploy", "projects.stage"):
            # The manifest names the backend that must run it; anything else
            # is refused before a byte is stored.
            backend = self.backend.describe().get("backend")
            envelope = request.get("artifact") if op == "projects.deploy" else request
            manifest = envelope.get("manifest") if isinstance(envelope, dict) else None
            if not isinstance(manifest, dict) or manifest.get("backend") != backend:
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
                if manifest["backend"] != self.backend.describe().get("backend"):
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

    def _infer(self, owner, request, timing=None):
        with self.lock:
            if self.owner is not owner or not self.session or request.get("session") != self.session:
                raise HilError("Stale or inactive HIL session")
            seq = request.get("seq")
            if type(seq) is not int or seq < 0 or seq <= self.sequence:
                raise HilError("Inference sequence must increase within a session")
            model = request.get("model")
            if model not in self.models:
                raise HilError("Model is not loaded in this session")
            handle, inputs, outputs = self.models[model]
            validate_started = time.perf_counter() if timing is not None else 0.0
            raw = request.binary if isinstance(request, Message) else memoryview(b"")
            feed = decode_tensors(request.get("inputs"), raw, inputs)
            if timing is not None:
                timing["validate_in_ms"] = (time.perf_counter() - validate_started) * 1000
            self.sequence = seq
            session = self.session
        # Native backend execution must never hold the management lock. The CLI
        # backend is a killable process with a bounded inference deadline.
        started = time.perf_counter()
        if timing is not None and callable(getattr(self.backend, "infer_timed", None)):
            timing["worker"] = {}
            result = self.backend.infer_timed(handle, feed, timing["worker"])
        else:
            result = self.backend.infer(handle, feed)
        elapsed = (time.perf_counter() - started) * 1000
        if timing is not None:
            timing["ipc_ms"] = elapsed
        with self.lock:
            if self.session != session or self.owner is not owner:
                raise HilError("Inference finished after its session was stopped")
            validate_started = time.perf_counter() if timing is not None else 0.0
            result = tensors(result, outputs)
            descriptors, sections = pack_tensors(result, outputs)
            if timing is not None:
                timing["validate_out_ms"] = (time.perf_counter() - validate_started) * 1000
            self.calls += 1
            return InferReply({"session": session, "seq": seq, "outputs": descriptors,
                               "inference_ms": elapsed, "calls": self.calls}, sections)

    def _blob_get(self, request):
        digest, offset, length = request.get("sha256"), request.get("offset", 0), request.get("length")
        if type(length) is int and length > MAX_CHUNK_BYTES:
            raise HilError(f"Blob reads are capped at {MAX_CHUNK_BYTES} bytes per request")
        result = self.store.read_blob(digest, offset, length)
        return {"sha256": digest, "total": result["total"], "offset": offset,
                "data": base64.b64encode(result["data"]).decode("ascii")}

    def _load(self, request):
        digest, encoded = request.get("sha256"), request.get("data")
        if not isinstance(digest, str) or not SHA256.fullmatch(digest):
            raise HilError("Model identity must be a SHA-256 digest")
        if digest in self.models:
            _, inputs, outputs = self.models[digest]
            return {"sha256": digest, "inputs": inputs, "outputs": outputs}
        if len(self.models) >= 32:
            raise HilError("A session may load at most 32 models")
        if self.loaded:
            # Only a model resource loads as a model: a data resource of the
            # deployment that happens to share the digest is refused.
            entry = next((item for item in self.loaded["resources"]
                          if item["sha256"] == digest and item["kind"] in MODEL_KINDS), None)
            if entry is None:
                raise HilError("Model is not part of the loaded deployment; build and deploy this project again")
            # The verification and the lookup see one consistent store.
            with self.store.transaction():
                self.store.manifest(self.loaded["project_id"], self.loaded["build_id"], verify_files=True)
                release = self.store.release_path(self.loaded["project_id"], self.loaded["build_id"])
                return self._load_path(digest, self.store.blob_path(entry, release))
        if not isinstance(encoded, str) or len(encoded) > ((MAX_MODEL_BYTES + 2) // 3) * 4:
            raise HilError("Model exceeds the 32 MiB limit")
        try:
            content = base64.b64decode(encoded, validate=True)
        except ValueError as exc:
            raise HilError("Invalid model base64") from exc
        if not content or len(content) > MAX_MODEL_BYTES or hashlib.sha256(content).hexdigest() != digest:
            raise HilError("Model SHA-256 verification failed")
        path = self.models_dir / (digest + ".onnx")
        if path.is_symlink():
            raise HilError("Model cache path must not be a symlink")
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            usage = sum(p.stat().st_size for p in self.models_dir.glob("*.onnx") if not p.is_symlink())
            if usage + len(content) > 256 * 1024 * 1024:
                raise HilError("Model cache exceeds 256 MiB; remove unused models on the target")
            fd, temporary = tempfile.mkstemp(dir=self.models_dir, prefix=".upload-")
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(content)
                os.replace(temporary, path)
            finally:
                Path(temporary).unlink(missing_ok=True)
        return self._load_path(digest, path)

    def _load_path(self, digest, path):
        handle, inputs, outputs = self.backend.load(path)
        try:
            ports(inputs)
            ports(outputs)
        except HilError:
            self.backend.close(handle)
            raise
        self.models[digest] = (handle, inputs, outputs)
        return {"sha256": digest, "inputs": inputs, "outputs": outputs}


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


def _backend_arguments(parser):
    parser.add_argument("--backend", default="onnxruntime", help="onnxruntime or module:factory")
    parser.add_argument("--ort-threads", type=int, default=2, help="ONNX Runtime intra-op threads (1-64, default 2)")
    parser.add_argument("--ort-spinning", action="store_true", help="Allow ORT threads to spin between runs")


def _validate_backend_options(options) -> None:
    if type(options.ort_threads) is not int or not 1 <= options.ort_threads <= 64:
        raise HilError("--ort-threads must be an integer between 1 and 64")


def _backend_options(options) -> dict:
    return {
        "threads": options.ort_threads,
        "allow_spinning": getattr(options, "ort_spinning", False),
    }


def _connect(options) -> int:
    """Resident outbound mode: dial the gateway and serve frames over WebSocket."""
    from .worker import WorkerBackend
    from .wsstream import connect_gateway

    root = options.root.expanduser()
    state = AgentState(options.models_dir or root / "cache" / "models",
                       WorkerBackend(options.backend, inference_timeout=options.inference_timeout,
                                     options=_backend_options(options)),
                       root=root, gateway=options.gateway)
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
            print(f"BotLab HIL agent: registered as {options.device} ({options.backend})", flush=True)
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
         "--root", str(root), "--backend", options.backend,
         "--ort-threads", str(options.ort_threads),
         *(["--ort-spinning"] if options.ort_spinning else [])],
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
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["connect"]:
        parser = argparse.ArgumentParser(
            description="Dial out to a BotLab HIL gateway and serve the device")
        parser.add_argument("--gateway", required=True, help="ws:// gateway origin (loopback only)")
        parser.add_argument("--device", required=True, help="device ID to register as")
        parser.add_argument("--root", type=Path, default=Path("~/botlab"), help="Agent and project storage root")
        parser.add_argument("--models-dir", type=Path, help="Legacy model cache (default: ROOT/cache/models)")
        _backend_arguments(parser)
        parser.add_argument("--inference-timeout", type=float, default=3.0,
                            help="Backend inference deadline in seconds")
        parser.add_argument("--retry-interval", type=float, default=5.0,
                            help="seconds between gateway reconnection attempts; a normal "
                                 "coordinator release redials immediately; 0 exits on loss")
        options = parser.parse_args(argv[1:])
        try:
            options.gateway = gateway_endpoint(options.gateway)
            _validate_backend_options(options)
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
            _backend_arguments(parser)
            parser.add_argument("--enable-linger", action="store_true",
                                help="also enable user lingering so the service starts at "
                                     "boot without a login (may need sudo)")
        parser.add_argument("--root", type=Path, default=Path("~/botlab"),
                            help="Agent and project storage root (keys the unit name)")
        options = parser.parse_args(argv[1:])
        try:
            if install:
                _validate_backend_options(options)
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
    _backend_arguments(parser)
    parser.add_argument("--inference-timeout", type=float, default=3.0,
                        help="Backend inference deadline in seconds")
    options = parser.parse_args(argv)
    try:
        _validate_backend_options(options)
    except HilError as exc:
        parser.error(str(exc))
    from .worker import WorkerBackend
    root = options.root.expanduser()
    state = AgentState(options.models_dir or root / "cache" / "models",
                       WorkerBackend(options.backend, inference_timeout=options.inference_timeout,
                                     options=_backend_options(options)), root=root)
    with AgentServer((options.host, options.port), state) as server:
        print(f"BotLab HIL agent: {options.host}:{server.server_address[1]} ({options.backend})", flush=True)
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
