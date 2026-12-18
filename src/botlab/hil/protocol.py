"""BotLab HIL v2: length-framed JSON plus KServe/Triton binary tensors.

Wire messages are a big-endian u32 frame length followed by a JSON object
(`version` injected by `send`) and, for inference, the Open Inference Protocol
v2 binary tensor data extension: each tensor is a descriptor carrying
`datatype: "FP32"`, `shape` and `parameters.binary_data_size`, with the raw
little-endian float32 bytes appended after the JSON header in descriptor order.
The header is padded with spaces to a 4-byte boundary so clients can view the
binary sections without copying. No inline JSON tensor `data` is accepted.
"""
from __future__ import annotations

import copy
import ipaddress
import json
import math
import os
import re
import socket
import struct
import time
from urllib.parse import urlsplit

from .._compat import zip

VERSION = 2
# Opt-in stage timing for the local HIL benchmark (scripts/hil_sim). Off by
# default: the production hot path keeps its single encode/decode pass.
TIMING = os.environ.get("BOTLAB_HIL_TIMING") == "1"
MAX_MODEL_BYTES = 32 * 1024 * 1024
MAX_CHUNK_BYTES = 32 * 1024 * 1024
MAX_FRAME_BYTES = 48 * 1024 * 1024
# The one byte pipe a page may open on a paired link (``pipe.open``): BotLab's
# OMO stream, OMOB v1 frames the gateway carries unread. See omo_pipe.py.
OMO_PIPE = "omo"
MAX_TENSOR_ELEMENTS = 1_000_000
MAX_TENSOR_RANK = 16
MAX_PORTS = 128
SHA256 = re.compile(r"^[0-9a-f]{64}$")
DATATYPE = "FP32"
FLOAT32_MAX = 3.4028234663852886e38
UPGRADE_HINT = "请升级板端 botlab-python / 刷新页面"
# Gateway→agent lease signal: the agent channel closes with this code when the
# coordinator disconnects normally, so the resident agent redials at once —
# the retry interval only guards against hammering a gateway that is down.
LEASE_RELEASE_CLOSE_CODE = 4000
GATEWAY_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


class HilError(ValueError):
    """An actionable HIL error, optionally carrying a recoverable SSH challenge."""

    def __init__(self, message, *, error_code=None, target_id=None, password_attempted=None):
        super().__init__(message)
        self.error_code = error_code
        self.target_id = target_id
        self.password_attempted = password_attempted


class Message(dict):
    """Decoded JSON header plus the trailing binary tensor section (zero-copy)."""

    def __init__(self, header: dict, binary: memoryview | None = None, *,
                 local_timing: dict | None = None):
        super().__init__(header)
        self.binary = binary if binary is not None else memoryview(b"")
        # Receiver-owned measurements stay separate from peer-supplied JSON.
        self.local_timing = local_timing

    def __deepcopy__(self, memo):
        # The binary view is a borrowed buffer; operation snapshots only need
        # the JSON header as a plain dict.
        return copy.deepcopy(dict(self), memo)


def error_details(error) -> dict:
    """Only public recovery metadata; never expose credentials or exception internals."""
    if isinstance(error, HilError) and error.error_code == "ssh_auth_required":
        return {"error_code": error.error_code, "target_id": error.target_id,
                "password_attempted": error.password_attempted is True}
    return {}


def version_error(version) -> HilError:
    return HilError(
        f"Unsupported HIL protocol version {version!r} (expected {VERSION}): {UPGRADE_HINT}")


def endpoint_address(endpoint: str) -> tuple[str, int]:
    if not isinstance(endpoint, str):
        raise HilError("Target endpoint must be tcp://host:port")
    try:
        url = urlsplit(endpoint if "://" in endpoint else "tcp://" + endpoint)
        if (url.scheme != "tcp" or not url.hostname or url.port is None
                or url.username or url.password or url.path or url.query or url.fragment):
            raise ValueError
        if not 1 <= url.port <= 65535:
            raise ValueError
        return url.hostname, url.port
    except ValueError as exc:
        raise HilError("Target endpoint must be tcp://host:port") from exc


def is_allowed_gateway_host(host: str) -> bool:
    """Allow loopback or private LAN / USB link-local IPv4 addresses only.

    Rejects wildcards (0.0.0.0 / ::), public IPs, and public DNS hostnames so
    plaintext ``ws://`` never crosses the public internet while direct USB/LAN
    board links avoid SSH tunnel encryption overhead.
    """
    if not isinstance(host, str) or not host:
        return False
    lowered = host.lower()
    if lowered in GATEWAY_LOOPBACK_HOSTS:
        return True
    try:
        addr = ipaddress.ip_address(lowered)
    except ValueError:
        return False
    if addr.version != 4 or addr.is_unspecified or addr.is_multicast:
        return False
    return addr.is_private or addr.is_link_local


def gateway_endpoint(endpoint: str) -> str:
    """Validate a loopback or private LAN/USB ``ws://host:port`` gateway origin."""
    if not isinstance(endpoint, str):
        raise HilError("Gateway endpoint must be a ws://host:port origin on loopback or private LAN")
    try:
        url = urlsplit(endpoint)
        scheme = url.scheme.lower()
        if url.username or url.password or url.path not in ("", "/") or url.query or url.fragment:
            raise ValueError
        if scheme != "ws" or not is_allowed_gateway_host(url.hostname or ""):
            raise ValueError
        if url.port is None or not 1 <= url.port <= 65535:
            raise ValueError
        return f"{scheme}://{url.netloc.lower()}"
    except ValueError as exc:
        raise HilError(
            "Gateway endpoint must be a bare ws://host:port origin on loopback or private LAN/USB"
        ) from exc


def _read(sock: socket.socket, size: int) -> bytes:
    result = bytearray()
    while len(result) < size:
        part = sock.recv(size - len(result))
        if not part:
            raise EOFError("Target disconnected")
        result.extend(part)
    return bytes(result)


def _json_end(body: bytes) -> int:
    """Return the end offset of the leading JSON object, or raise HilError."""
    if not body or body[0] != 0x7B:
        raise HilError("Malformed HIL JSON")
    depth = 0
    in_string = False
    escaped = False
    for index, byte in enumerate(body):
        if in_string:
            if escaped:
                escaped = False
            elif byte == 0x5C:
                escaped = True
            elif byte == 0x22:
                in_string = False
        elif byte == 0x22:
            in_string = True
        elif byte == 0x7B:
            depth += 1
        elif byte == 0x7D:
            depth -= 1
            if depth == 0:
                return index + 1
    raise HilError("Malformed HIL JSON")


def _decode(body: bytes, timing: dict | None = None) -> Message:
    if timing is not None:
        started = time.perf_counter()
    try:
        end = _json_end(body)
        header = json.loads(
            body[:end].decode("utf-8"),
            parse_constant=lambda _: (_ for _ in ()).throw(ValueError()),
        )
    except HilError:
        raise
    except (ValueError, UnicodeError) as exc:
        raise HilError("Malformed HIL JSON") from exc
    if not isinstance(header, dict):
        raise HilError("Malformed HIL JSON")
    if type(header.get("version")) is not int or header.get("version") != VERSION:
        raise version_error(header.get("version"))
    start = end
    if end < len(body):
        while start % 4 and start < len(body) and body[start] == 0x20:
            start += 1
        if start % 4:
            raise HilError("Binary HIL header is not padded to 4 bytes")
    if timing is not None:
        timing["decode_ms"] = (time.perf_counter() - started) * 1000
    raw = memoryview(body)[start:] if start < len(body) else memoryview(b"")
    return Message(header, raw, local_timing=timing)


def receive(sock: socket.socket, timing: dict | None = None) -> Message:
    _set_quickack(sock)
    size = struct.unpack("!I", _read(sock, 4))[0]
    if not 0 < size <= MAX_FRAME_BYTES:
        raise HilError("HIL message exceeds the frame limit")
    body = _read(sock, size)
    _set_quickack(sock)
    if timing is not None:
        timing["rx"] = time.time()
    return _decode(body, timing)


def _serialize(value: dict, timing: dict | None) -> bytes:
    payload = {**value, "version": VERSION}
    if timing is None:
        return json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
    started = time.perf_counter()
    json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
    timing["encode_ms"] = (time.perf_counter() - started) * 1000
    timing["tx"] = time.time()
    return json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()


def send(sock: socket.socket, value: dict, timing: dict | None = None,
         sections: list[bytes] | tuple[bytes, ...] = ()) -> None:
    header = _serialize(value, timing)
    if sections:
        header += b" " * ((-len(header)) % 4)
    body_size = len(header) + sum(len(section) for section in sections)
    if body_size > MAX_FRAME_BYTES:
        raise HilError("HIL message exceeds the frame limit")
    if sections:
        sock.sendall(struct.pack("!I", body_size) + header + b"".join(sections))
    else:
        sock.sendall(struct.pack("!I", body_size) + header)


def _np():
    try:
        import numpy as np
    except ImportError as exc:
        raise HilError("Install numpy on the target to use HIL inference") from exc
    return np


def shape_elements(shape: object) -> int:
    if (not isinstance(shape, list) or len(shape) > MAX_TENSOR_RANK
            or any(type(n) is not int or n <= 0 for n in shape)):
        raise HilError("HIL requires static, positive tensor dimensions")
    size = math.prod(shape)
    if size > MAX_TENSOR_ELEMENTS:
        raise HilError("Tensor data length does not match shape or exceeds limit")
    return size


def _check_spec(shape: list[int], spec: dict | None) -> None:
    if not spec:
        return
    expected = spec["shape"]
    if spec["dtype"] != "float32" or len(shape) != len(expected) or any(
        isinstance(n, int) and n >= 0 and n != actual
        for n, actual in zip(expected, shape, strict=True)
    ):
        raise HilError(f"Tensor shape does not match port {spec['name']}: expected {expected}, got {shape}")


def tensor(value: object, spec: dict | None = None):
    """Validate one tensor value as finite float32.

    HIL v2 binary frames always decode/encode numpy float32 arrays. The Python
    sequence branch below is retained strictly for the local `botlab run` HTTP
    JSON boundary (`host.py:_http_tensor`), where browser `/hil/infer` sends
    JSON number arrays.
    """
    np = _np()
    if isinstance(value, np.ndarray):
        if value.dtype != np.float32:
            raise HilError("HIL v2 accepts float32 tensors only")
        if not np.isfinite(value).all():
            raise HilError("Tensor values must be finite float32 numbers")
        result = value
    else:
        try:
            raw = np.asarray(value)
        except (ValueError, TypeError) as exc:
            raise HilError("Tensor values must be a numeric float32 array") from exc
        if raw.dtype.kind not in "if":
            raise HilError("Tensor values must be finite float32 numbers")
        wide = raw.astype(np.float64, copy=False)
        if not np.isfinite(wide).all() or bool((np.abs(wide) > FLOAT32_MAX).any()):
            raise HilError("Tensor values must be finite float32 numbers")
        result = wide.astype(np.float32)
    shape_elements(list(result.shape))
    _check_spec(list(result.shape), spec)
    return result


def tensors(values: object, specs: list[dict]) -> dict:
    if not isinstance(values, dict) or set(values) != {s["name"] for s in specs}:
        raise HilError("Tensor names do not match the model ports")
    return {spec["name"]: tensor(values[spec["name"]], spec) for spec in specs}


def _set_quickack(stream) -> None:
    quickack = getattr(socket, "TCP_QUICKACK", None)
    if quickack is not None and isinstance(stream, socket.socket):
        try:
            stream.setsockopt(socket.IPPROTO_TCP, quickack, 1)
        except OSError:
            pass


def set_nodelay(connection) -> bool:
    """Turn Nagle off on the TCP socket behind a WebSocket connection.

    A STATE or a COMMAND is a small frame that must leave at once, not wait
    behind an acknowledgment for the one before it. ``connection`` is a socket,
    or a ``websockets`` connection (sync: ``.socket``; asyncio: its transport's
    ``socket``). Returns whether a socket was tuned: a connection without a
    live TCP socket — a mock, a Unix socket, a closed one — is left alone.
    """
    sock = connection if hasattr(connection, "setsockopt") else getattr(connection, "socket", None)
    if sock is None:
        info = getattr(getattr(connection, "transport", None), "get_extra_info", None)
        sock = info("socket") if callable(info) else None
    if sock is None or not hasattr(sock, "setsockopt"):
        return False
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        return False
    return True


def _descriptor(tensor_obj: object, spec: dict | None) -> tuple[str, list[int], int, int, str]:
    if not isinstance(tensor_obj, dict) or "data" in tensor_obj:
        raise HilError("HIL tensors use the KServe binary_data_size extension only")
    if set(tensor_obj) != {"name", "shape", "datatype", "parameters"}:
        raise HilError("HIL tensor descriptor must carry name, shape, datatype and parameters")
    name, shape, datatype = tensor_obj["name"], tensor_obj["shape"], tensor_obj["datatype"]
    if not isinstance(name, str) or not name:
        raise HilError("Tensor descriptor requires a non-empty name")
    if datatype == "FP32":
        itemsize = 4
    elif datatype == "FP16":
        itemsize = 2
    else:
        raise HilError("HIL accepts FP32 or FP16 tensors only")
    count = shape_elements(shape)
    _check_spec(shape, spec)
    parameters = tensor_obj["parameters"]
    if (not isinstance(parameters, dict) or set(parameters) != {"binary_data_size"}
            or type(parameters["binary_data_size"]) is not int):
        raise HilError("HIL tensor descriptor requires parameters.binary_data_size")
    size = parameters["binary_data_size"]
    if size != itemsize * count:
        raise HilError("Tensor binary_data_size does not match its shape")
    return name, shape, count, size, datatype


def decode_tensors(descriptors: object, raw: memoryview | bytes, specs: list[dict]) -> dict:
    """Decode KServe binary tensor descriptors + trailing raw bytes into ndarrays."""
    np = _np()
    if not isinstance(descriptors, list) or len(descriptors) != len(specs):
        raise HilError("HIL inference tensors must match the model ports")
    expected = {spec["name"]: spec for spec in specs}
    seen = set()
    offset = 0
    raw_view = memoryview(raw)
    result = {}
    for item in descriptors:
        name, shape, count, size, datatype = _descriptor(
            item, expected.get(item.get("name") if isinstance(item, dict) else None)
        )
        spec = expected.get(name)
        if spec is None:
            raise HilError("Tensor names do not match the model ports")
        if name in seen:
            raise HilError("Model port names must be nonempty and unique")
        seen.add(name)
        if offset + size > len(raw_view):
            raise HilError("Tensor binary data length does not match shape or payload")
        np_dtype = "<f4" if datatype == "FP32" else "<f2"
        try:
            values = np.frombuffer(raw_view, dtype=np_dtype, count=count, offset=offset).reshape(shape)
        except (ValueError, TypeError) as exc:
            raise HilError("Tensor binary data does not match its shape") from exc
        if not np.isfinite(values).all():
            raise HilError("Tensor values must be finite float32 numbers")
        result[name] = values.astype(np.float32, copy=False)
        offset += size
    if offset != len(raw_view):
        raise HilError("Tensor binary data length does not match shape or payload")
    return result


def pack_tensors(
    values: dict,
    specs: list[dict],
    *,
    datatype: str = DATATYPE,
) -> tuple[list[dict], list[bytes]]:
    """Build KServe descriptors + ordered raw sections from already validated ndarrays."""
    np = _np()
    if datatype == "FP32":
        np_dtype = "<f4"
    elif datatype == "FP16":
        np_dtype = "<f2"
    else:
        raise HilError("HIL accepts FP32 or FP16 tensors only")
    descriptors, sections = [], []
    for spec in specs:
        array = values[spec["name"]]
        section = np.ascontiguousarray(array, dtype=np_dtype).tobytes(order="C")
        descriptors.append({
            "name": spec["name"], "shape": list(array.shape), "datatype": datatype,
            "parameters": {"binary_data_size": len(section)},
        })
        sections.append(section)
    return descriptors, sections


def encode_tensors(
    values: object,
    specs: list[dict],
    *,
    datatype: str = DATATYPE,
) -> tuple[list[dict], list[bytes]]:
    """Validate named ndarrays and build KServe descriptors + ordered raw sections."""
    return pack_tensors(tensors(values, specs), specs, datatype=datatype)


def ports(value: object) -> list[dict]:
    """Validate backend-provided metadata before exposing it to consumers."""
    if not isinstance(value, list) or not value or len(value) > MAX_PORTS:
        raise HilError("Models require 1–128 named ports")
    names = set()
    for spec in value:
        if not isinstance(spec, dict):
            raise HilError("Invalid model port metadata")
        name, shape = spec.get("name"), spec.get("shape")
        if not isinstance(name, str) or not name or len(name) > 1024 or name in names:
            raise HilError("Model port names must be nonempty and unique")
        names.add(name)
        if spec.get("dtype") != "float32" or not isinstance(shape, list) or len(shape) > MAX_TENSOR_RANK:
            raise HilError("HIL v2 requires float32 ports with valid shapes")
        if any(not (n is None or type(n) is int and n >= 0 or isinstance(n, str)) for n in shape):
            raise HilError("Invalid model port dimension")
    return value


__all__ = [
    "Message", "decode_tensors", "pack_tensors", "encode_tensors",
    "VERSION",
    "MAX_MODEL_BYTES",
    "MAX_CHUNK_BYTES",
    "MAX_FRAME_BYTES",
    "MAX_TENSOR_ELEMENTS",
    "SHA256",
    "LEASE_RELEASE_CLOSE_CODE",
    "GATEWAY_LOOPBACK_HOSTS",
    "HilError",
    "error_details",
    "endpoint_address",
    "gateway_endpoint",
    "is_allowed_gateway_host",
    "receive",
    "send",
    "tensor",
    "tensors",
    "ports",
]
