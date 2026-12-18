"""Killable inference process; target management stays alive after backend faults."""
from __future__ import annotations

import json
import math
import multiprocessing
import struct
import threading
from pathlib import Path

from .backends import apply_cpu_affinity, create_backend, parse_cpu_affinity
from .protocol import HilError


def _np():
    try:
        import numpy as np
    except ImportError as exc:
        raise HilError("Install numpy on the target to use HIL inference") from exc
    return np


def _pack(header: dict, tensors: dict | None = None) -> bytes:
    """Internal Pipe frame: u32 JSON-header length + JSON header + raw sections."""
    header = dict(header)
    sections = []
    if tensors is not None:
        np = _np()
        descriptors, offset = [], 0
        for name, value in tensors.items():
            if not isinstance(value, np.ndarray) or value.dtype != np.float32:
                raise HilError("Inference worker requires float32 ndarray tensors")
            section = np.ascontiguousarray(value, dtype="<f4").tobytes(order="C")
            descriptors.append({"name": name, "shape": list(value.shape),
                                "offset": offset, "length": len(section)})
            sections.append(section)
            offset += len(section)
        header["tensors"] = descriptors
    encoded = json.dumps(header, allow_nan=False, separators=(",", ":")).encode()
    return struct.pack("!I", len(encoded)) + encoded + b"".join(sections)


def _unpack(payload: bytes) -> tuple[dict, memoryview]:
    if len(payload) < 4:
        raise HilError("Inference worker received a truncated frame")
    size = struct.unpack("!I", payload[:4])[0]
    if size <= 0 or 4 + size > len(payload):
        raise HilError("Inference worker received a malformed frame")
    try:
        header = json.loads(payload[4:4 + size])
    except (ValueError, UnicodeError) as exc:
        raise HilError("Inference worker received malformed JSON") from exc
    if not isinstance(header, dict):
        raise HilError("Inference worker received a malformed header")
    return header, memoryview(payload)[4 + size:]


def _unpack_tensors(descriptors: object, raw: memoryview) -> dict:
    if descriptors is None:
        return {}
    if not isinstance(descriptors, list):
        raise HilError("Inference worker received invalid tensor descriptors")
    np = _np()
    result = {}
    offset = 0
    for item in descriptors:
        if not isinstance(item, dict):
            raise HilError("Inference worker received invalid tensor descriptors")
        name, shape = item.get("name"), item.get("shape")
        start, length = item.get("offset"), item.get("length")
        if (not isinstance(name, str) or not isinstance(shape, list)
                or type(start) is not int or type(length) is not int
                or start != offset or length < 0 or length % 4 != 0
                or offset + length > len(raw)):
            raise HilError("Inference worker tensor section is invalid")
        count = length // 4
        if math.prod(shape) != count:
            raise HilError("Inference worker tensor shape does not match its section")
        values = np.frombuffer(raw, dtype="<f4", count=count, offset=offset).reshape(shape)
        result[name] = values.astype(np.float32, copy=False)
        offset += length
    if offset != len(raw):
        raise HilError("Inference worker received trailing binary bytes")
    return result


def _serve(connection, backend_name, options):
    backend = None
    handles = {}
    try:
        opts = dict(options or {})
        cpu_spec = opts.pop("cpu_affinity", None)
        pinned = apply_cpu_affinity(parse_cpu_affinity(cpu_spec))
        backend = create_backend(backend_name, opts)
        meta = dict(backend.describe())
        if pinned is not None:
            meta["cpu_affinity"] = list(pinned)
        connection.send_bytes(_pack({"ok": True, "value": meta}))
        while True:
            payload = connection.recv_bytes()
            header, raw = _unpack(payload)
            op = header.get("op")
            try:
                if op == "load":
                    handle, inputs, outputs = backend.load(Path(header["path"]))
                    identity = max(handles, default=0) + 1
                    handles[identity] = handle
                    response = _pack({"ok": True, "value": [identity, inputs, outputs]})
                elif op == "infer":
                    feed = _unpack_tensors(header.get("tensors"), raw)
                    identity = header.get("handle")
                    if header.get("timing") and callable(getattr(backend, "infer_timed", None)):
                        timing = {}
                        value = backend.infer_timed(handles[identity], feed, timing)
                        response = _pack({"ok": True, "timing": timing}, tensors=value)
                    else:
                        value = backend.infer(handles[identity], feed)
                        response = _pack({"ok": True}, tensors=value)
                elif op == "close":
                    handle = handles.pop(header.get("handle"), None)
                    if handle is not None:
                        backend.close(handle)
                    response = _pack({"ok": True, "value": None})
                else:
                    raise HilError("Unknown inference worker operation")
            except Exception as exc:
                response = _pack({"ok": False, "error": str(exc) or type(exc).__name__})
            connection.send_bytes(response)
    except (EOFError, OSError):
        pass
    except Exception as exc:
        try:
            connection.send_bytes(_pack({"ok": False, "error": str(exc) or type(exc).__name__}))
        except (OSError, EOFError):
            pass
    finally:
        connection.close()


class WorkerBackend:
    """Backend-compatible proxy used by the CLI, with opaque generation handles."""

    def __init__(self, name, *, inference_timeout=3.0, load_timeout=30.0, options=None, metadata=None):
        for value in (inference_timeout, load_timeout):
            if not math.isfinite(value) or value <= 0:
                raise HilError("Worker timeouts must be finite and positive")
        self.name = name
        self.options = dict(options or {})
        self.inference_timeout = inference_timeout
        self.load_timeout = load_timeout
        self.lock = threading.Lock()
        self.process = self.connection = None
        self.generation = 0
        # A board that already knows the backend description can answer
        # hello without launching an idle inference process for every HIL run.
        self.metadata = metadata
        if metadata is None:
            with self.lock:
                self._start()

    def _read(self, connection, timeout):
        if not connection.poll(timeout):
            raise HilError("Inference worker timed out; its process was terminated")
        payload = connection.recv_bytes()
        header, raw = _unpack(payload)
        if not header.get("ok"):
            raise HilError(header.get("error") or "Inference worker failed")
        return header, raw

    def _start(self):
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        process = context.Process(target=_serve, args=(child, self.name, self.options), daemon=True)
        self.process, self.connection = process, parent
        self.generation += 1
        try:
            process.start()
            child.close()
            self.metadata = self._read(parent, self.load_timeout)[0]["value"]
        except Exception:
            child.close()
            self.reset()
            raise

    def _call(self, op, args, timeout, generation=None, timing=None):
        with self.lock:
            if generation is not None and generation != self.generation:
                raise HilError("Inference worker session has been released")
            if self.process is None:
                if generation is not None:
                    raise HilError("Inference worker session has been released")
                self._start()
            connection = self.connection
            current = self.generation
            try:
                if op == "infer":
                    payload = _pack({"op": "infer", "handle": args[0],
                                     "timing": timing is not None}, tensors=args[1])
                elif op == "load":
                    payload = _pack({"op": "load", "path": args[0]})
                else:
                    payload = _pack({"op": op, "handle": args[0]})
                connection.send_bytes(payload)
                header, raw = self._read(connection, timeout)
                if current != self.generation:
                    raise HilError("Inference worker session has been released")
                if timing is not None and isinstance(header.get("timing"), dict):
                    timing.update(header["timing"])
                if op == "infer":
                    return _unpack_tensors(header.get("tensors"), raw)
                return header.get("value")
            except (OSError, EOFError, TypeError, HilError) as exc:
                self.reset()
                raise HilError(str(exc) or "Inference worker disconnected") from exc

    def describe(self):
        return {**self.metadata, "worker_mode": "process"}

    def load(self, path):
        identity, inputs, outputs = self._call("load", [str(path)], self.load_timeout)
        return (self.generation, identity), inputs, outputs

    def infer(self, handle, inputs):
        generation, identity = handle
        return self._call("infer", [identity, inputs], self.inference_timeout, generation)

    def infer_timed(self, handle, inputs, timing):
        generation, identity = handle
        return self._call("infer", [identity, inputs], self.inference_timeout, generation, timing=timing)

    def close(self, handle):
        generation, identity = handle
        if generation == self.generation and self.process is not None:
            self._call("close", [identity], 1.0, generation)

    def reset(self):
        # Deliberately does not acquire the request lock: Stop can interrupt a
        # hung native call and unblock an in-flight request in another thread.
        process, connection = self.process, self.connection
        self.process = self.connection = None
        self.generation += 1
        if process is not None and process.pid is not None:
            if process.is_alive():
                process.terminate()
            process.join(timeout=0.3)
            if process.is_alive():
                process.kill()
                process.join(timeout=0.3)
        if connection is not None:
            connection.close()


class InProcBackend:
    """Low-latency in-process backend wrapper (eliminates per-frame Pipe IPC).

    Suitable for stable CPU/ORT runtimes where ~1 ms Pipe IPC dominates inference
    latency. Use ``WorkerBackend`` (``--worker-mode process``) when isolating
    untrusted or crash-prone vendor NPU drivers.
    """

    def __init__(self, name: str, *, options: dict | None = None):
        opts = dict(options or {})
        cpu_spec = opts.pop("cpu_affinity", None)
        self._pinned = apply_cpu_affinity(parse_cpu_affinity(cpu_spec))
        self._backend = create_backend(name, opts)
        self._handles: set[int] = set()
        self._handle_map: dict[int, object] = {}
        self._next_id = 0

    def describe(self):
        meta = dict(self._backend.describe())
        meta["worker_mode"] = "inproc"
        if self._pinned is not None:
            meta["cpu_affinity"] = list(self._pinned)
        return meta

    def load(self, path):
        handle, inputs, outputs = self._backend.load(Path(path))
        self._next_id += 1
        identity = self._next_id
        self._handle_map[identity] = handle
        return identity, inputs, outputs

    def infer(self, handle, inputs):
        return self._backend.infer(self._handle_map[handle], inputs)

    def infer_timed(self, handle, inputs, timing):
        inner = self._handle_map[handle]
        if callable(getattr(self._backend, "infer_timed", None)):
            return self._backend.infer_timed(inner, inputs, timing)
        return self._backend.infer(inner, inputs)

    def close(self, handle):
        inner = self._handle_map.pop(handle, None)
        if inner is not None:
            self._backend.close(inner)

    def reset(self):
        handles, self._handle_map = self._handle_map, {}
        for inner in handles.values():
            try:
                self._backend.close(inner)
            except Exception:
                pass


__all__ = [
    "InProcBackend",
    "WorkerBackend",
]
