"""HIL v2 latency benchmark client: a Python stand-in for the browser coordinator.

Drives the production inference path with real template ONNX models —
SSH local forward -> botlab-hil-gateway -> agent -> inference worker — and
records per-request stage timings. The client-side codec mirrors BotLab
`src/domain/hil/hilWire.ts` step by step (same bytes on the wire, same
validation steps): the browser main thread builds KServe/Triton v2 binary
tensor descriptors, appends raw little-endian float32 sections and decodes
replies into zero-copy Float32Array views. See scripts/hil_sim/README.md for
what these numbers do and do not prove.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import struct
import sys
import time
from array import array
from contextlib import closing, suppress
from pathlib import Path

from botlab.hil.protocol import (
    MAX_FRAME_BYTES,
    MAX_TENSOR_ELEMENTS,
    MAX_TENSOR_RANK,
    UPGRADE_HINT,
    VERSION,
    HilError,
    receive,
    send,
)
from botlab.hil.wsstream import connect_gateway

DATATYPE = "FP32"


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def shape_size(shape: list) -> int:
    if (not isinstance(shape, list) or len(shape) > MAX_TENSOR_RANK
            or any(type(n) is not int or n <= 0 for n in shape)):
        raise HilError("HIL requires static, positive tensor dimensions")
    count = math.prod(shape)
    if count > MAX_TENSOR_ELEMENTS:
        raise HilError("HIL tensor is too large")
    return count


def validate_feed(port: dict, shape: list, values: array) -> int:
    """Mirror hilWire.validateTensor for one browser Float32Array feed."""
    count = shape_size(port["shape"])
    if port.get("dtype") != "float32" or shape != port["shape"] or len(values) != count:
        raise HilError(f"HIL tensor {port['name']!r} does not match its float32 shape/data contract")
    if not all(map(math.isfinite, values)):
        raise HilError("HIL tensor values must be finite float32 numbers")
    return count


def encode_frame(message: dict, sections: list[bytes]) -> bytes:
    """Mirror hilWire.encodeHilMessage: u32 + padded JSON header + raw sections."""
    header = json.dumps({**message, "version": VERSION}, allow_nan=False,
                        separators=(",", ":")).encode()
    if sections:
        header += b" " * ((-len(header)) % 4)
    body_size = len(header) + sum(map(len, sections))
    if body_size > MAX_FRAME_BYTES:
        raise HilError("HIL message exceeds the frame limit")
    return struct.pack("!I", body_size) + header + b"".join(sections)


def json_end(body: bytes) -> int:
    """Mirror hilWire/json scanner: byte offset just past the leading JSON object."""
    if not body or body[0] != 0x7B:
        raise HilError("Malformed HIL JSON")
    depth, in_string, escaped = 0, False, False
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


def decode_frame(body: bytes) -> tuple[dict, memoryview]:
    end = json_end(body)
    try:
        header = json.loads(body[:end])
    except (ValueError, UnicodeError) as exc:
        raise HilError("Malformed HIL JSON") from exc
    if not isinstance(header, dict):
        raise HilError("Malformed HIL JSON")
    if type(header.get("version")) is not int or header["version"] != VERSION:
        raise HilError(
            f"Unsupported HIL protocol version {header.get('version')!r} "
            f"(expected {VERSION}): {UPGRADE_HINT}")
    start = end
    if end < len(body):
        while start % 4 and start < len(body) and body[start] == 0x20:
            start += 1
        if start % 4:
            raise HilError("Binary HIL header is not padded to 4 bytes")
    return header, memoryview(body)[start:]


def decode_outputs(descriptors: object, raw: memoryview, ports: list[dict]) -> dict[str, memoryview]:
    """Mirror hilWire.unpackTensors: descriptors + trailing bytes -> Float32Array views."""
    if not isinstance(descriptors, list) or len(descriptors) != len(ports):
        raise HilError("HIL inference tensors must match the model ports")
    expected = {port["name"]: port for port in ports}
    seen, offset, outputs = set(), 0, {}
    for item in descriptors:
        if (not isinstance(item, dict) or set(item) != {"name", "shape", "datatype", "parameters"}
                or not isinstance(item.get("parameters"), dict)
                or set(item["parameters"]) != {"binary_data_size"}):
            raise HilError("HIL inference tensor descriptor is invalid")
        name, shape, datatype = item["name"], item["shape"], item["datatype"]
        if (not isinstance(name, str) or name not in expected or name in seen
                or datatype != DATATYPE or shape != expected[name]["shape"]):
            raise HilError("HIL inference tensor descriptor is invalid")
        size = item["parameters"]["binary_data_size"]
        count = shape_size(shape)
        if type(size) is not int or size != 4 * count:
            raise HilError("Tensor binary_data_size does not match its shape")
        if offset + size > len(raw):
            raise HilError("Tensor binary data length does not match shape or payload")
        if offset % 4:
            raise HilError("Tensor binary section is not 4-byte aligned")
        values = raw[offset:offset + size].cast("f")
        if not all(map(math.isfinite, values)):
            raise HilError("Tensor values must be finite float32 numbers")
        seen.add(name)
        outputs[name] = values
        offset += size
    if offset != len(raw):
        raise HilError("Tensor binary data length does not match shape or payload")
    return outputs


def read_exact(stream, size: int) -> bytes:
    body = bytearray()
    while len(body) < size:
        chunk = stream.recv(size - len(body))
        if not chunk:
            raise EOFError("gateway disconnected")
        body += chunk
    return bytes(body)


def read_frame(stream) -> bytes:
    size = struct.unpack("!I", read_exact(stream, 4))[0]
    if not 0 < size <= MAX_FRAME_BYTES:
        raise HilError("HIL message exceeds the frame limit")
    return read_exact(stream, size)


def load_model(rpc, session: str, path: Path) -> dict:
    content = path.read_bytes()
    reply = rpc({"op": "load", "session": session, "sha256": hashlib.sha256(content).hexdigest(),
                 "data": base64.b64encode(content).decode()})
    if reply["sha256"] != hashlib.sha256(content).hexdigest():
        raise HilError("Gateway model hash does not match the uploaded artifact")
    return reply


def random_feeds(ports: list[dict], variants: int, seed: int) -> list[dict[str, tuple[list, array]]]:
    """Float32 feeds like the browser's ONNX input tensors: a few variants cycled per request."""
    import random

    rng = random.Random(seed)
    result = []
    for _ in range(variants):
        feed = {}
        for spec in ports:
            values = array("f", [rng.uniform(-1, 1) for _ in range(math.prod(spec["shape"]))])
            feed[spec["name"]] = (list(spec["shape"]), values)
        result.append(feed)
    return result


def run(options) -> dict:
    token = os.environ.get("BOTLAB_HIL_TOKEN")
    if not token:
        raise HilError("Set BOTLAB_HIL_TOKEN to the gateway token")
    if options.steps <= 0 or options.warmup < 0:
        raise HilError("Expected positive steps and non-negative warmup")
    with closing(connect_gateway(options.endpoint, "device", options.device, token)) as stream:
        return benchmark(stream, options)


def benchmark(stream, options) -> dict:
    stream.settimeout(60)

    def rpc(message):
        send(stream, message)
        reply = receive(stream)
        if reply.binary:
            raise HilError("Unexpected tensor payload in control reply")
        if reply.get("ok") is not True:
            raise HilError(f"Gateway agent rejected the operation: {reply.get('error')}")
        return reply

    hello = rpc({"op": "hello"})["device"]
    if type(hello.get("protocol")) is not int or hello["protocol"] != VERSION:
        raise HilError(
            f"Unsupported HIL protocol version {hello.get('protocol')!r} "
            f"(expected {VERSION}): {UPGRADE_HINT}")
    session = rpc({"op": "start"})["session"]
    models = []
    for path in options.model:
        reply = load_model(rpc, session, path)
        models.append({"path": path, "sha256": reply["sha256"], "inputs": reply["inputs"],
                       "outputs": reply["outputs"],
                       "feeds": random_feeds(reply["inputs"], 8, len(models))})
    requests, steps = [], []
    sequence = 0
    try:
        for step in range(options.warmup + options.steps):
            step_started = time.perf_counter()
            for index, model in enumerate(models):
                feed = model["feeds"][(step + index) % len(model["feeds"])]
                started = time.perf_counter()
                # hilWire.packTensors: validate Float32Array feeds + build descriptors.
                descriptors, sections, elements = [], [], 0
                for port in model["inputs"]:
                    shape, values = feed[port["name"]]
                    count = validate_feed(port, shape, values)
                    section = values.tobytes()
                    descriptors.append({
                        "name": port["name"], "shape": shape, "datatype": DATATYPE,
                        "parameters": {"binary_data_size": len(section)},
                    })
                    sections.append(section)
                    elements += count
                validated = time.perf_counter()
                message = {"op": "infer", "session": session, "seq": sequence,
                           "model": model["sha256"], "inputs": descriptors}
                frame = encode_frame(message, sections)
                encoded = time.perf_counter()
                sent = time.time()
                sent_perf = time.perf_counter()
                stream.sendall(frame)
                body = read_frame(stream)
                received_perf = time.perf_counter()
                received = time.time()
                reply, raw = decode_frame(body)
                if reply.get("ok") is not True:
                    raise HilError(f"Gateway agent rejected the operation: {reply.get('error')}")
                outputs = decode_outputs(reply.get("outputs"), raw, model["outputs"])
                if reply.get("session") != session or type(reply.get("seq")) is not int or reply["seq"] != sequence:
                    raise HilError("Gateway returned a stale or mismatched response")
                decoded = time.perf_counter()
                if step >= options.warmup:
                    requests.append({
                        "step": step - options.warmup, "model": index, "seq": sequence,
                        "encoding": "kserve-binary",
                        "elements_in": elements,
                        "bytes_out": len(frame), "bytes_in": len(body) + 4,
                        "sent": sent, "received": received,
                        "validate_in_ms": (validated - started) * 1000,
                        "encode_ms": (encoded - validated) * 1000,
                        "send_ms": (sent_perf - encoded) * 1000,
                        "rtt_ms": (received_perf - sent_perf) * 1000,
                        "decode_ms": (decoded - received_perf) * 1000,
                        "e2e_ms": (decoded - started) * 1000,
                        "inference_ms": reply.get("inference_ms"),
                        "timing": reply.get("timing"),
                        "output_elements": {name: len(values) for name, values in outputs.items()},
                    })
                sequence += 1
            if step >= options.warmup:
                steps.append((step - options.warmup, step_started, time.perf_counter()))
    except Exception:
        # Preserve the original inference error if the agent already closed its lease.
        with suppress(HilError, EOFError, OSError):
            rpc({"op": "stop", "session": session})
        raise
    rpc({"op": "stop", "session": session})
    result = {
        "meta": {"endpoint": options.endpoint, "device": options.device,
                 "encoding": "kserve-binary", "agent": hello,
                 "models": [{"path": str(m["path"]), "sha256": m["sha256"], "inputs": m["inputs"],
                             "outputs": m["outputs"]} for m in models],
                 "warmup": options.warmup, "steps": options.steps, "label": options.label},
        "requests": requests,
        "steps": [{"step": index, "started": started, "ended": ended, "ms": (ended - started) * 1000}
                  for index, started, ended in steps],
    }
    for index, model in enumerate(models):
        rows = [r for r in requests if r["model"] == index]
        if rows:
            print(f"model {index} {Path(model['path']).name}: n={len(rows)} "
                  f"rtt p50/p95/p99 {percentile([r['rtt_ms'] for r in rows], .5):.3f}/"
                  f"{percentile([r['rtt_ms'] for r in rows], .95):.3f}/"
                  f"{percentile([r['rtt_ms'] for r in rows], .99):.3f} ms  "
                  f"e2e p50 {percentile([r['e2e_ms'] for r in rows], .5):.3f} ms  "
                  f"bytes out/in {rows[0]['bytes_out']}/{rows[0]['bytes_in']}")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--endpoint", required=True, help="loopback gateway origin (the SSH forward)")
    parser.add_argument("--device", required=True)
    parser.add_argument("--model", type=Path, action="append", required=True,
                        help="ONNX file, in control-step order (repeatable)")
    parser.add_argument("--steps", type=int, default=1000, help="recorded control steps")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--label", default="")
    parser.add_argument("--out", type=Path, help="write the full per-request record here (JSON)")
    options = parser.parse_args(argv)
    result = run(options)
    if options.out:
        options.out.parent.mkdir(parents=True, exist_ok=True)
        options.out.write_text(json.dumps(result))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (HilError, OSError, EOFError, ValueError) as error:
        print(f"bench_client: {error}", file=sys.stderr)
        raise SystemExit(1) from error
