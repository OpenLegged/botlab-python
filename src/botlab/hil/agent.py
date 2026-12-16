"""Generic target agent for a trusted, isolated development network.

This MVP transport has no network authentication or encryption. Bind to the
explicit development interface; do not expose the agent to untrusted networks.
"""
from __future__ import annotations

import argparse
import base64
import getpass
import hashlib
import os
import platform
import socket
import socketserver
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

from .artifacts import ProjectStore, resources_of
from .backends import parse_backend_options, parse_cpu_affinity
from .protocol import (
    LEASE_RELEASE_CLOSE_CODE,
    MAX_CHUNK_BYTES,
    MAX_MODEL_BYTES,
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


class InferReply(dict):
    """Inference reply header with its ordered binary tensor sections attached."""

    def __init__(self, header: dict, sections: list[bytes]):
        super().__init__(header)
        self.sections = sections


class AgentState:
    def __init__(self, models_dir: Path, backend, *, root: Path | None = None):
        self.models_dir = Path(models_dir).expanduser().resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.backend = backend
        self.lock = threading.RLock()
        self.owner = None
        self.session = None
        self.sequence = -1
        self.models = {}
        self.calls = 0
        self.store = ProjectStore(root if root is not None else self.models_dir.parent / "botlab")
        self.loaded = None
        self.project_owner = None

    def device(self):
        return {"hostname": platform.node(), "machine": platform.machine(),
                "protocol": VERSION, "calls": self.calls, **self.backend.describe(),
                "capabilities": {"projects": 1, "deploymentVersions": 1, "stagedDeploy": 1},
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
            return self._infer(owner, request, timing)
        if op == "infer_batch":
            return self._infer_batch(owner, request, timing)
        if isinstance(request, Message) and len(request.binary) > 0:
            raise HilError("Unexpected binary payload for non-infer operation")
        with self.lock:
            op = request.get("op")
            if op == "hello":
                return {"device": self.device()}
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
        if op == "projects.deploy":
            backend = self.backend.describe().get("backend")
            manifest = request.get("artifact", {}).get("manifest", {})
            if manifest.get("backend") != backend:
                raise HilError(f"Deployment backend does not match target backend {backend}")
            return self.store.deploy(request.get("artifact"))
        if op == "projects.stage":
            backend = self.backend.describe().get("backend")
            manifest = request.get("manifest")
            if not isinstance(manifest, dict) or manifest.get("backend") != backend:
                raise HilError(f"Deployment backend does not match target backend {backend}")
            return self.store.stage(manifest, owner)
        if op == "blob.put":
            staging, digest, encoded = request.get("staging"), request.get("sha256"), request.get("data")
            if not isinstance(encoded, str) or len(encoded) > ((MAX_CHUNK_BYTES + 2) // 3) * 4:
                raise HilError("Blob chunk must be base64 within the chunk limit")
            try:
                content = base64.b64decode(encoded, validate=True)
            except ValueError as exc:
                raise HilError("Invalid blob chunk base64") from exc
            return self.store.put_blob(staging, digest, content, owner)
        if op == "projects.commit":
            return self.store.commit(request.get("staging"), owner)
        if op == "projects.cancel":
            return self.store.cancel(request.get("staging"), owner)
        if op == "projects.load":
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
            if self.loaded and self.loaded["project_id"] == project_id and (
                build_id is None or self.loaded["build_id"] == build_id
            ):
                raise HilError("Unload the project before deleting its loaded release")
            return self.store.remove(project_id, build_id)
        raise HilError("Unknown project operation")

    @staticmethod
    def _select_outputs(requested, all_outputs):
        if requested is None:
            return all_outputs
        if not isinstance(requested, list) or not requested or not all(isinstance(n, str) for n in requested):
            raise HilError("Requested outputs must be a non-empty list of port names")
        by_name = {spec["name"]: spec for spec in all_outputs}
        selected = []
        seen = set()
        for name in requested:
            if name not in by_name or name in seen:
                raise HilError(f"Unknown or duplicate requested output port: {name!r}")
            seen.add(name)
            selected.append(by_name[name])
        return selected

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
            selected_outputs = self._select_outputs(request.get("outputs"), outputs)
            validate_started = time.perf_counter() if timing is not None else 0.0
            raw = request.binary if isinstance(request, Message) else memoryview(b"")
            feed = decode_tensors(request.get("inputs"), raw, inputs)
            if timing is not None:
                timing["validate_in_ms"] = (time.perf_counter() - validate_started) * 1000
            self.sequence = seq
            session = self.session
        # Native backend execution must never hold the management lock.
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
            filtered = {spec["name"]: result[spec["name"]] for spec in selected_outputs}
            result = tensors(filtered, selected_outputs)
            descriptors, sections = pack_tensors(result, selected_outputs)
            if timing is not None:
                timing["validate_out_ms"] = (time.perf_counter() - validate_started) * 1000
            self.calls += 1
            return InferReply({"session": session, "seq": seq, "outputs": descriptors,
                               "inference_ms": elapsed, "calls": self.calls}, sections)

    def _infer_batch(self, owner, request, timing=None):
        """Execute multiple model inferences in one round-trip (multi-robot / multi-model)."""
        with self.lock:
            if self.owner is not owner or not self.session or request.get("session") != self.session:
                raise HilError("Stale or inactive HIL session")
            seq = request.get("seq")
            if type(seq) is not int or seq < 0 or seq <= self.sequence:
                raise HilError("Inference sequence must increase within a session")
            items = request.get("items")
            if not isinstance(items, list) or not 1 <= len(items) <= 64:
                raise HilError("infer_batch requires 1–64 items")
            raw = request.binary if isinstance(request, Message) else memoryview(b"")
            offset = 0
            prepared = []
            for item in items:
                if not isinstance(item, dict):
                    raise HilError("Each infer_batch item must be an object")
                model = item.get("model")
                if model not in self.models:
                    raise HilError("Model is not loaded in this session")
                handle, inputs, outputs = self.models[model]
                descs = item.get("inputs")
                if not isinstance(descs, list):
                    raise HilError("infer_batch item inputs must be a list")
                item_bytes = 0
                for d in descs:
                    if not isinstance(d, dict) or not isinstance(d.get("parameters"), dict):
                        raise HilError("Invalid infer_batch input descriptor")
                    bsize = d["parameters"].get("binary_data_size")
                    if type(bsize) is not int or bsize < 0:
                        raise HilError("Invalid infer_batch binary_data_size")
                    item_bytes += bsize
                if offset + item_bytes > len(raw):
                    raise HilError("infer_batch binary payload is truncated")
                feed = decode_tensors(descs, raw[offset:offset + item_bytes], inputs)
                offset += item_bytes
                prepared.append((handle, feed, outputs))
            if offset != len(raw):
                raise HilError("infer_batch received trailing binary bytes")
            self.sequence = seq
            session = self.session

        total_started = time.perf_counter()
        reply_items = []
        all_sections = []
        for handle, feed, outputs in prepared:
            t0 = time.perf_counter()
            out = self.backend.infer(handle, feed)
            item_ms = (time.perf_counter() - t0) * 1000
            # Pack immediately: IOBinding backends reuse output buffers across calls.
            validated = tensors(out, outputs)
            descs, secs = pack_tensors(validated, outputs)
            reply_items.append({"outputs": descs, "inference_ms": item_ms})
            all_sections.extend(secs)
        total_elapsed = (time.perf_counter() - total_started) * 1000

        with self.lock:
            if self.session != session or self.owner is not owner:
                raise HilError("Inference finished after its session was stopped")
            self.calls += len(reply_items)
            return InferReply(
                {
                    "session": session,
                    "seq": seq,
                    "items": reply_items,
                    "inference_ms": total_elapsed,
                    "calls": self.calls,
                },
                all_sections,
            )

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
            entry = next((item for item in self.loaded["resources"] if item["sha256"] == digest), None)
            if entry is None:
                raise HilError("Model is not part of the loaded deployment; build and deploy this project again")
            self.store.manifest(self.loaded["project_id"], self.loaded["build_id"], verify_files=True)
            release = self.store.release_path(self.loaded["project_id"], self.loaded["build_id"])
            path = self.store.blob_path(entry, release)
            return self._load_path(digest, path)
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


def serve_stream(state: AgentState, stream) -> None:
    """Run the dispatch loop over any socket-shaped stream (TCP or gateway)."""
    from .protocol import TIMING

    stream.settimeout(120)
    while True:
        timing = {} if TIMING else None
        try:
            message = receive(stream, timing)
        except TimeoutError:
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
        try:
            result = state.dispatch(stream, message, timing)
            sections = getattr(result, "sections", ())
            reply = {"ok": True, **result}
            if timing is not None:
                reply["timing"] = timing
            send(stream, reply, timing, sections)
        except Exception as exc:
            # Management ops validate their candidates before touching ownership
            # (selection before lease swap, staging before blob writes), so a
            # rejected candidate is recoverable without unloading the current
            # selection or dropping the link. All other execution/contract
            # failures terminate the lease.
            preserved = isinstance(message.get("op"), str) and any(
                message["op"].startswith(prefix) for prefix in ("projects.", "blob.")
            ) and isinstance(exc, HilError)
            send(stream, {"ok": False, "error": str(exc),
                          **({"lease_preserved": True} if preserved else {})})
            if not preserved:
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


def _add_backend_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", default="onnxruntime",
                        help="Registered backend name (e.g. onnxruntime) or module:factory")
    parser.add_argument("--ort-threads", type=int, default=2,
                        help="ONNX Runtime intra-op threads (default: 2)")
    parser.add_argument("--ort-spinning", action="store_true", default=False,
                        help="Allow ORT intra-op threads to busy-spin between runs (default: off to avoid starving sshd/gateway/agent)")
    parser.add_argument("--cpu-affinity", default=None,
                        help="Pin inference worker to Linux CPU list, e.g. '0-3' (RK3588 A55 cores)")
    parser.add_argument("--worker-mode", choices=("inproc", "process"), default="inproc",
                        help="Inference execution mode: 'inproc' (lowest latency, default) or 'process' (isolated killable worker)")
    parser.add_argument("--backend-option", action="append", default=[], metavar="KEY=VALUE",
                        help="Repeatable backend-specific option (JSON or string value)")


def _create_agent_backend(options):
    from .worker import InProcBackend, WorkerBackend

    backend_opts = _backend_options(options)
    if getattr(options, "worker_mode", "inproc") == "inproc":
        return InProcBackend(options.backend, options=backend_opts)
    return WorkerBackend(
        options.backend,
        inference_timeout=options.inference_timeout,
        options=backend_opts,
    )


def _validate_backend_options(options) -> None:
    if type(options.ort_threads) is not int or not 1 <= options.ort_threads <= 64:
        raise HilError("--ort-threads must be an integer between 1 and 64")
    if getattr(options, "cpu_affinity", None) is not None:
        parse_cpu_affinity(options.cpu_affinity)
    parse_backend_options(getattr(options, "backend_option", None))


def _backend_options(options) -> dict:
    result: dict = {}
    if getattr(options, "backend", "onnxruntime") in ("onnxruntime", "auto"):
        result["threads"] = options.ort_threads
        result["allow_spinning"] = getattr(options, "ort_spinning", False)
    result.update(parse_backend_options(getattr(options, "backend_option", None)))
    cpu_affinity = getattr(options, "cpu_affinity", None)
    if cpu_affinity is not None:
        result["cpu_affinity"] = list(parse_cpu_affinity(cpu_affinity))
    return result


def _connect(options) -> int:
    """Resident outbound mode: dial the gateway and serve frames over WebSocket."""
    from .wsstream import connect_gateway

    root = options.root.expanduser()
    state = AgentState(options.models_dir or root / "cache" / "models",
                       _create_agent_backend(options), root=root)
    token = os.environ.get("BOTLAB_HIL_TOKEN") or getpass.getpass("Gateway token: ")
    print(f"BotLab HIL agent: dialing out to {options.gateway} as device {options.device}", flush=True)
    while True:
        released = False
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
                serve_stream(state, stream)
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
        if options.retry_interval <= 0:
            return 0
        if not released:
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
    extra_args = ["--worker-mode", getattr(options, "worker_mode", "inproc")]
    if getattr(options, "ort_spinning", False):
        extra_args.append("--ort-spinning")
    if getattr(options, "cpu_affinity", None) is not None:
        extra_args.extend(["--cpu-affinity", options.cpu_affinity])
    for item in getattr(options, "backend_option", None) or []:
        extra_args.extend(["--backend-option", item])
    summary = install_service(
        _agent_unit(root), f"BotLab HIL gateway agent ({options.device})",
        [sys.executable, "-m", "botlab.hil.agent", "connect",
         "--gateway", options.gateway, "--device", options.device,
         "--root", str(root), "--backend", options.backend,
         "--ort-threads", str(options.ort_threads),
         *extra_args],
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
    """One-command foreground HIL: start gateway + hybrid agent together, Ctrl+C stops both."""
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
            description="Start BotLab HIL gateway + auto hybrid agent in one foreground command"
        )
        parser.add_argument("--host", default=None, help="Bind IP (default: auto-detect LAN/USB IPv4)")
        parser.add_argument("--port", type=int, default=50060)
        parser.add_argument("--device", default="board", help="Device ID (default: board)")
        parser.add_argument("--root", type=Path, default=Path("~/botlab"), help="Storage root")
        _add_backend_args(parser)
        parser.set_defaults(backend="auto", worker_mode="inproc")
        parser.add_argument("--inference-timeout", type=float, default=3.0)
        options = parser.parse_args(argv[1:])
        try:
            _validate_backend_options(options)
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
        _add_backend_args(parser)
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
            _add_backend_args(parser)
            parser.add_argument("--enable-linger", action="store_true",
                                help="also enable user lingering so the service starts at "
                                     "boot without a login (may need sudo)")
        parser.add_argument("--root", type=Path, default=Path("~/botlab"),
                            help="Agent and project storage root (keys the unit name)")
        options = parser.parse_args(argv[1:])
        try:
            if install:
                _validate_backend_options(options)
            else:
                options.ort_threads = 2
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
    _add_backend_args(parser)
    parser.add_argument("--inference-timeout", type=float, default=3.0,
                        help="Backend inference deadline in seconds")
    options = parser.parse_args(argv)
    try:
        _validate_backend_options(options)
    except HilError as exc:
        parser.error(str(exc))
    root = options.root.expanduser()
    state = AgentState(options.models_dir or root / "cache" / "models",
                       _create_agent_backend(options), root=root)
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
