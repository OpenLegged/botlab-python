"""HIL latency benchmark client: a Python stand-in for the browser coordinator.

Drives the production inference path with real template ONNX models —
SSH local forward -> botlab-hil-gateway -> agent -> inference worker — and
records per-request stage timings. The client-side codec mirrors BotLab
`src/domain/hil/hilWire.ts` step by step (same bytes on the wire, same
validation steps), so its encode/decode figures stand in for the browser main
thread; see scripts/hil_sim/README.md for what they do and do not prove.

  --client old   v1 JSON tensors only, never announces an encoding: the
                 browser build before tensor-encoding negotiation.
  --client new   negotiates: binary float32 frames when the agent's hello
                 advertises `capabilities.tensorEncoding`, announced in start;
                 v1 JSON otherwise, exactly like talking to an older agent.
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
from pathlib import Path

from botlab.hil.protocol import MAX_FRAME_BYTES, VERSION, HilError, receive, send
from botlab.hil.wsstream import connect_gateway

# Binary tensor frame layout (mirrors protocol.py / hilWire.ts): big-endian
# u32 total length, u8 tag, u32 header length, JSON header padded with spaces
# so the raw little-endian float32 sections start 4-byte aligned.
BINARY_TAG = 0
BINARY_HEADER_OFFSET = 9


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def check_list_tensor(data: list) -> None:
    """Element rule of hilWire.validateTensor for JSON tensors."""
    try:
        array("f", data)  # rejects non-numbers and float32 overflow (Math.fround)
    except (TypeError, OverflowError) as exc:
        raise HilError("HIL tensor values must be finite float32 numbers") from exc
    if not all(map(math.isfinite, data)):
        raise HilError("HIL tensor values must be finite float32 numbers")


def encode_json(message: dict) -> bytes:
    payload = json.dumps({**message, "version": VERSION}, allow_nan=False, separators=(",", ":")).encode()
    if len(payload) > MAX_FRAME_BYTES:
        raise HilError("HIL message exceeds the frame limit")
    return struct.pack("!I", len(payload)) + payload


def encode_binary(message: dict, sections: list[bytes]) -> bytes:
    header = json.dumps({**message, "version": VERSION}, allow_nan=False, separators=(",", ":")).encode()
    header += b" " * (-(BINARY_HEADER_OFFSET + len(header))) % 4
    total = BINARY_HEADER_OFFSET - 1 + len(header) + sum(map(len, sections))
    if total > MAX_FRAME_BYTES:
        raise HilError("HIL message exceeds the frame limit")
    return struct.pack("!IBI", total, BINARY_TAG, len(header)) + header + b"".join(sections)


def read_frame(stream) -> bytes:
    size = struct.unpack("!I", stream.recv(4))[0]
    if not 0 < size <= MAX_FRAME_BYTES:
        raise HilError("HIL message exceeds the frame limit")
    body = bytearray()
    while len(body) < size:
        chunk = stream.recv(size - len(body))
        if not chunk:
            raise EOFError("gateway disconnected")
        body += chunk
    return bytes(body)


def decode_json(body: bytes) -> dict:
    message = json.loads(body)
    if not isinstance(message, dict) or message.get("version") != VERSION:
        raise HilError("Unsupported HIL protocol version (expected 1)")
    return message


def decode_binary(body: bytes) -> tuple[dict, memoryview]:
    if body[0] != BINARY_TAG:
        raise HilError("Expected a binary tensor frame")
    header_length = struct.unpack("!I", body[1:BINARY_HEADER_OFFSET])[0]
    header = json.loads(body[BINARY_HEADER_OFFSET:BINARY_HEADER_OFFSET + header_length])
    if not isinstance(header, dict) or header.get("version") != VERSION:
        raise HilError("Unsupported HIL protocol version (expected 1)")
    start = BINARY_HEADER_OFFSET + header_length
    if start % 4:
        raise HilError("Binary tensor sections must start 4-byte aligned")
    return header, memoryview(body)[start:]


def read_outputs_json(message: dict) -> dict[str, array]:
    outputs = {}
    for name, tensor in message["outputs"].items():
        check_list_tensor(tensor["data"])
        if len(tensor["data"]) != math.prod(tensor["shape"]):
            raise HilError("HIL tensor data length does not match shape")
        outputs[name] = array("f", tensor["data"])  # Float32Array.from
    return outputs


def read_outputs_binary(message: dict, raw: memoryview) -> dict[str, array]:
    outputs = {}
    for name, tensor in message["outputs"].items():
        if "data" in tensor or tensor.get("dtype") != "float32":
            raise HilError("Binary tensor frames reference data by offset")
        offset, length = tensor["offset"], tensor["length"]
        size = 4 * math.prod(tensor["shape"])
        if (type(offset) is not int or type(length) is not int or offset % 4
                or 4 * length != size or offset + size > len(raw)):
            raise HilError("Binary tensor section does not match its shape")
        values = array("f")
        values.frombytes(raw[offset:offset + size])
        if not all(map(math.isfinite, values)):
            raise HilError("HIL tensor values must be finite float32 numbers")
        outputs[name] = values
    return outputs


def load_model(rpc, session: str, path: Path) -> dict:
    content = path.read_bytes()
    reply = rpc({"op": "load", "session": session, "sha256": hashlib.sha256(content).hexdigest(),
                 "data": base64.b64encode(content).decode()})
    if reply["sha256"] != hashlib.sha256(content).hexdigest():
        raise HilError("Gateway model hash does not match the uploaded artifact")
    return reply


def random_feeds(ports: list[dict], variants: int, seed: int) -> list[dict[str, array]]:
    """Float32 feeds like the browser's ONNX input tensors: a few variants cycled per request."""
    import random

    rng = random.Random(seed)
    result = []
    for _ in range(variants):
        feed = {}
        for spec in ports:
            values = array("f", [rng.uniform(-1, 1) for _ in range(math.prod(spec["shape"]))])
            feed[spec["name"]] = (spec["shape"], values)
        result.append(feed)
    return result


def run(options) -> dict:
    token = os.environ.get("BOTLAB_HIL_TOKEN")
    if not token:
        raise HilError("Set BOTLAB_HIL_TOKEN to the gateway token")
    stream = connect_gateway(options.endpoint, "device", options.device, token)

    def rpc(message):
        send(stream, message)
        reply = receive(stream)
        if reply.get("ok") is not True:
            raise HilError(f"Gateway agent rejected the operation: {reply.get('error')}")
        return reply

    hello = rpc({"op": "hello"})["device"]
    capability = (hello.get("capabilities") or {}).get("tensorEncoding")
    binary = capability == 1
    if options.encoding == "json":
        binary = False
    elif options.encoding == "binary" and not binary:
        raise HilError("--encoding binary needs an agent advertising capabilities.tensorEncoding")
    if options.client == "old":
        start = rpc({"op": "start"})
    else:
        start = rpc({"op": "start", "tensorEncoding": 1 if binary else 0})
    session = start["session"]
    models = []
    for path in options.model:
        reply = load_model(rpc, session, path)
        models.append({"path": path, "sha256": reply["sha256"], "inputs": reply["inputs"],
                       "outputs": reply["outputs"], "feeds": random_feeds(reply["inputs"], 8, len(models))})
    requests, steps = [], []
    sequence = 0
    try:
        for step in range(options.warmup + options.steps):
            step_started = time.perf_counter()
            for index, model in enumerate(models):
                feed = model["feeds"][(step + index) % len(model["feeds"])]
                started = time.perf_counter()
                # hilWire: Array.from(Float32Array) + validateTensor per input port.
                tensors = {name: {"dtype": "float32", "shape": shape, "data": list(values)}
                           for name, (shape, values) in feed.items()}
                for tensor in tensors.values():
                    check_list_tensor(tensor["data"])
                validated = time.perf_counter()
                message = {"op": "infer", "session": session, "seq": sequence,
                           "model": model["sha256"], "inputs": tensors}
                if binary:
                    sections, packed, offset = [], {}, 0
                    for name, tensor in tensors.items():
                        packed[name] = {"dtype": "float32", "shape": tensor["shape"],
                                        "offset": offset, "length": len(tensor["data"])}
                        sections.append(feed[name][1].tobytes())
                        offset += len(sections[-1])
                    message["inputs"] = packed
                    frame = encode_binary(message, sections)
                else:
                    frame = encode_json(message)
                encoded = time.perf_counter()
                sent = time.time()
                sent_perf = time.perf_counter()
                stream.sendall(frame)
                body = read_frame(stream)
                received_perf = time.perf_counter()
                received = time.time()
                if binary:
                    reply, raw = decode_binary(body)
                    outputs = read_outputs_binary(reply, raw)
                else:
                    reply = decode_json(body)
                    outputs = read_outputs_json(reply)
                if reply.get("ok") is not True:
                    raise HilError(f"Gateway agent rejected the operation: {reply.get('error')}")
                if reply.get("session") != session or reply.get("seq") != sequence:
                    raise HilError("Gateway returned a stale or mismatched response")
                decoded = time.perf_counter()
                if step >= options.warmup:
                    requests.append({
                        "step": step - options.warmup, "model": index, "seq": sequence,
                        "encoding": "binary" if binary else "json",
                        "elements_in": sum(len(t["data"]) for t in tensors.values()),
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
    finally:
        try:
            rpc({"op": "stop", "session": session})
        finally:
            stream.close()
    result = {
        "meta": {"endpoint": options.endpoint, "device": options.device, "client": options.client,
                 "encoding": "binary" if binary else "json", "tensor_encoding_capability": capability,
                 "agent": hello,                 "models": [{"path": str(m["path"]), "sha256": m["sha256"], "inputs": m["inputs"],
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
    parser.add_argument("--client", choices=["old", "new"], default="old")
    parser.add_argument("--encoding", choices=["auto", "json", "binary"], default="auto")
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
