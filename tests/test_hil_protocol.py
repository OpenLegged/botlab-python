"""HIL v2 wire-contract tests: hard version gate, KServe binary tensors, bounds."""
import json
import socket
import struct
import threading
from pathlib import Path

import numpy as np
import pytest

from botlab.hil import HilError
from botlab.hil.host import HilHost
from botlab.hil.protocol import (
    DATATYPE,
    MAX_FRAME_BYTES,
    MAX_PORTS,
    MAX_TENSOR_ELEMENTS,
    MAX_TENSOR_RANK,
    UPGRADE_HINT,
    VERSION,
    _json_end,
    decode_tensors,
    encode_tensors,
    pack_tensors,
    ports,
    receive,
    send,
    tensor,
    tensors,
    version_error,
)
from botlab.hil.targets import save_target

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "hil_protocol.json").read_text())


def spec(name="x", shape=(2,), dtype="float32"):
    return {"name": name, "dtype": dtype, "shape": list(shape)}


def descriptor(name="x", shape=(2,), datatype="FP32", size=None):
    if size is None:
        size = 4 * int(np.prod(shape))
    return {"name": name, "shape": list(shape), "datatype": datatype,
            "parameters": {"binary_data_size": size}}


def raw_frame(body: bytes) -> bytes:
    return struct.pack("!I", len(body)) + body


def recv_frame(stream) -> bytes:
    size = struct.unpack("!I", stream.recv(4))[0]
    data = bytearray()
    while len(data) < size:
        part = stream.recv(size - len(data))
        if not part:
            raise EOFError
        data.extend(part)
    return bytes(data)


def test_wire_constants_locked_to_shared_fixture():
    assert VERSION == FIXTURE["version"] == 2
    assert MAX_FRAME_BYTES == FIXTURE["maxFrameBytes"]
    assert MAX_TENSOR_ELEMENTS == FIXTURE["maxTensorElements"]
    assert MAX_TENSOR_RANK == FIXTURE["maxTensorRank"]
    assert MAX_PORTS == FIXTURE["maxPorts"]
    assert DATATYPE == FIXTURE["datatype"] == "FP32"
    assert UPGRADE_HINT == FIXTURE["upgradeHint"] == "请升级板端 botlab-python / 刷新页面"


def test_hello_frame_is_canonical_json_versioned():
    left, right = socket.socketpair()
    try:
        send(left, {"op": "hello"})
        assert recv_frame(right).decode() == FIXTURE["helloBody"]
        left.sendall(raw_frame(FIXTURE["helloBody"].encode()))
        reply = receive(right)
        assert reply == {"op": "hello", "version": 2}
        assert reply.binary == memoryview(b"")
    finally:
        left.close()
        right.close()


@pytest.mark.parametrize("version", [1, 3, 2.0, "2", None])
def test_receive_hard_rejects_foreign_version_with_upgrade_hint(version):
    left, right = socket.socketpair()
    try:
        header = {"op": "hello"} if version is None else {"op": "hello", "version": version}
        left.sendall(raw_frame(json.dumps(header).encode()))
        with pytest.raises(HilError) as error:
            receive(right)
        message = str(error.value)
        assert "version" in message and "expected 2" in message
        assert UPGRADE_HINT in message
    finally:
        left.close()
        right.close()


def test_version_error_helper_matches_receive():
    assert UPGRADE_HINT in str(version_error(1))
    assert str(version_error(1)) == str(version_error(1))


def test_binary_tensor_frame_roundtrip_is_padded_and_unaligned_header_safe():
    left = np.arange(6, dtype=np.float32).reshape(2, 3)
    right = np.array([1.5, -2.25], dtype=np.float32)
    specs = [spec("left", (2, 3)), spec("right", (2,))]
    descriptors, sections = encode_tensors({"left": left, "right": right}, specs)
    assert descriptors == [
        descriptor("left", (2, 3)), descriptor("right", (2,))]

    a, b = socket.socketpair()
    try:
        send(a, {"op": "infer", "seq": 7, "inputs": descriptors}, sections=sections)
        body = recv_frame(b)
        end = _json_end(body)
        binary_len = sum(len(section) for section in sections)
        header_len = len(body) - binary_len
        assert header_len % 4 == 0
        assert body[end:header_len] == b" " * (header_len - end)
        assert body[header_len:] == b"".join(sections)
        b.sendall(raw_frame(body))
        message = receive(a)
    finally:
        a.close()
        b.close()
    assert message["version"] == VERSION
    assert bytes(message.binary) == b"".join(sections)
    assert bytes(message.binary) == left.tobytes() + right.tobytes()
    decoded = decode_tensors(message["inputs"], message.binary, specs)
    np.testing.assert_array_equal(decoded["left"], left)
    np.testing.assert_array_equal(decoded["right"], right)


def test_opt_in_timing_does_not_change_default_frame_semantics():
    a, b = socket.socketpair()
    try:
        send(a, {"op": "hello"})
        default = recv_frame(b)
        assert json.loads(default) == {"op": "hello", "version": VERSION}
        assert b"encode_ms" not in default and b"tx" not in default
        timing = {}
        send(a, {"op": "hello", "timing": timing}, timing)
        timed = json.loads(recv_frame(b))
        assert timed["op"] == "hello" and timed["version"] == VERSION
        assert timed["timing"]["encode_ms"] >= 0 and timed["timing"]["tx"] > 0
        assert timing["encode_ms"] >= 0 and timing["tx"] > 0
        receive_timing = {}
        b.sendall(raw_frame(FIXTURE["helloBody"].encode()))
        message = receive(a, receive_timing)
        assert message.local_timing is receive_timing
        assert dict(message) == json.loads(FIXTURE["helloBody"])
        assert receive_timing["decode_ms"] >= 0 and receive_timing["rx"] > 0
        send(b, {"op": "hello", "timing": {"rx": -1}, "local_timing": {"rx": -2}})
        untimed = receive(a)
        assert untimed.local_timing is None
        assert untimed["timing"] == {"rx": -1}
        assert untimed["local_timing"] == {"rx": -2}
    finally:
        a.close()
        b.close()


def test_send_rejects_unpadded_binary_header():
    specs = [spec()]
    descriptors, sections = encode_tensors({"x": np.array([1.0, 2.0], dtype=np.float32)}, specs)
    # Manually craft a body whose JSON header is not padded to a 4-byte boundary.
    header = b""
    for extra in range(16):
        message = {"version": VERSION, "op": "infer", "inputs": descriptors}
        if extra:
            message["n"] = "x" * extra
        header = json.dumps(message, separators=(",", ":")).encode()
        if len(header) % 4:
            break
    assert len(header) % 4 != 0
    a, b = socket.socketpair()
    try:
        a.sendall(raw_frame(header + sections[0]))
        with pytest.raises(HilError, match="padded"):
            receive(b)
    finally:
        a.close()
        b.close()


def test_send_rejects_frame_over_limit_even_with_sections(monkeypatch):
    monkeypatch.setattr("botlab.hil.protocol.MAX_FRAME_BYTES", 32)
    a, b = socket.socketpair()
    try:
        with pytest.raises(HilError, match="frame limit"):
            send(a, {"op": "infer"}, sections=[b"x" * 64])
    finally:
        a.close()
        b.close()


def test_decode_tensors_rejects_legacy_inline_json_tensors():
    specs = [spec()]
    with pytest.raises(HilError):
        decode_tensors([{"name": "x", "shape": [2], "datatype": "FP32",
                         "data": [1.0, 2.0]}], b"", specs)
    with pytest.raises(HilError):
        decode_tensors({"x": {"dtype": "float32", "shape": [2], "data": [1.0, 2.0]}},
                       b"", specs)
    with pytest.raises(HilError):
        tensors({"x": {"dtype": "float32", "shape": [2], "data": [1.0, 2.0]}}, specs)
    with pytest.raises(HilError):
        tensor({"dtype": "float32", "shape": [2], "data": [1.0, 2.0]})


@pytest.mark.parametrize("bad", [
    {"name": "x", "shape": [2], "datatype": "FP32"},
    {"name": "x", "shape": [2], "datatype": "FP32", "parameters": {}},
    {"name": "x", "shape": [2], "datatype": "FP32", "parameters": {"binary_data_size": 8}, "data": []},
    {"name": "x", "shape": [2], "datatype": "FP16", "parameters": {"binary_data_size": 8}},
    {"name": "x", "shape": [2], "datatype": "FP32", "parameters": {"binary_data_size": 7}},
    {"name": "x", "shape": [2], "datatype": "FP32", "parameters": {"binary_data_size": True}},
    {"name": "x", "shape": [2], "datatype": "FP32", "parameters": {"binary_data_size": -8}},
    {"name": "x", "shape": [0], "datatype": "FP32", "parameters": {"binary_data_size": 0}},
    {"name": "x", "shape": [-2], "datatype": "FP32", "parameters": {"binary_data_size": 8}},
    {"name": "x", "shape": [2, 1.0], "datatype": "FP32", "parameters": {"binary_data_size": 8}},
    {"name": "", "shape": [2], "datatype": "FP32", "parameters": {"binary_data_size": 8}},
])
def test_decode_tensors_rejects_malformed_descriptors(bad):
    raw = np.array([1.0, 2.0], dtype="<f4").tobytes()
    with pytest.raises(HilError):
        decode_tensors([bad], raw, [spec()])


def test_decode_tensors_rejects_wrong_shapes_names_counts_and_payload():
    specs = [spec()]
    raw = np.array([1.0, 2.0], dtype="<f4").tobytes()
    with pytest.raises(HilError, match="shape"):
        decode_tensors([descriptor("x", (3,), size=8)], raw, specs)
    with pytest.raises(HilError, match="ports"):
        decode_tensors([descriptor("y")], raw, specs)
    with pytest.raises(HilError, match="ports"):
        decode_tensors([], raw, specs)
    with pytest.raises(HilError, match="ports"):
        decode_tensors([descriptor("x"), descriptor("x")], raw, specs)
    with pytest.raises(HilError, match="binary_data_size"):
        decode_tensors([descriptor("x", size=4)], raw, specs)
    with pytest.raises(HilError, match="length"):
        decode_tensors([descriptor("x")], raw[:7], specs)
    with pytest.raises(HilError, match="length"):
        decode_tensors([descriptor("x")], raw + b"junk", specs)
    # Rank > MAX_TENSOR_RANK and element count > MAX_TENSOR_ELEMENTS.
    rank = [1] * (MAX_TENSOR_RANK + 1)
    with pytest.raises(HilError):
        decode_tensors([{"name": "x", "shape": rank, "datatype": DATATYPE,
                         "parameters": {"binary_data_size": 4}}], b"\0" * 4, specs)
    with pytest.raises(HilError):
        decode_tensors([{"name": "x", "shape": [MAX_TENSOR_ELEMENTS + 1],
                         "datatype": DATATYPE,
                         "parameters": {"binary_data_size": 4 * (MAX_TENSOR_ELEMENTS + 1)}}],
                       b"", specs)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_decode_tensors_rejects_non_finite_binary_values(value):
    raw = np.array([1.0, value], dtype="<f4").tobytes()
    with pytest.raises(HilError, match="finite"):
        decode_tensors([descriptor("x")], raw, [spec()])


@pytest.mark.parametrize("value", [[float("nan")], [float("inf")], [1e40], [True], ["x"], [[1, 2], [3]]])
def test_tensor_rejects_invalid_values(value):
    with pytest.raises(HilError):
        tensor(value)


def test_tensor_rejects_float64_and_non_positive_shapes():
    with pytest.raises(HilError, match="float32"):
        tensor(np.array([1.0], dtype=np.float64))
    with pytest.raises(HilError, match="positive"):
        tensor(np.zeros((0,), dtype=np.float32))
    with pytest.raises(HilError, match="shape"):
        tensor(np.ones((2,), dtype=np.float32), spec("x", (3,)))


def test_ports_validation_and_limits():
    valid = [spec("a", (1, 2)), spec("b", (3,))]
    assert ports(valid) is valid
    with pytest.raises(HilError):
        ports([])
    with pytest.raises(HilError):
        ports([spec("a"), spec("a")])
    with pytest.raises(HilError):
        ports([spec("a")] * (MAX_PORTS + 1))
    with pytest.raises(HilError):
        ports([spec("a", dtype="float64")])


def test_host_connect_hard_fails_outdated_agent_version_with_hint(tmp_path, monkeypatch):
    monkeypatch.setenv("BOTLAB_TARGETS_FILE", str(tmp_path / "targets.json"))
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)

    def serve_once():
        connection, _ = listener.accept()
        with connection:
            size = struct.unpack("!I", connection.recv(4))[0]
            body = b""
            while len(body) < size:
                body += connection.recv(size - len(body))
            assert json.loads(body)["version"] == VERSION
            reply = json.dumps({"version": 1, "ok": True,
                                "device": {"backend": "onnxruntime"}}).encode()
            connection.sendall(struct.pack("!I", len(reply)) + reply)

    thread = threading.Thread(target=serve_once, daemon=True)
    thread.start()
    target = save_target({"id": "old", "name": "Old agent", "backend": "onnxruntime",
                          "endpoint": f"tcp://127.0.0.1:{listener.getsockname()[1]}"})
    host = HilHost(tmp_path, target["id"])
    try:
        with pytest.raises(HilError) as error:
            host.handle("POST", "/hil/connect", {"target": "old"})
        assert UPGRADE_HINT in str(error.value)
        assert not host.state()["connected"]
    finally:
        host.close()
        listener.close()
        thread.join(timeout=2)


def test_host_connect_closed_by_outdated_agent_includes_hint(tmp_path, monkeypatch):
    monkeypatch.setenv("BOTLAB_TARGETS_FILE", str(tmp_path / "targets.json"))
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)

    def serve_once():
        connection, _ = listener.accept()
        with connection:
            connection.recv(4)

    thread = threading.Thread(target=serve_once, daemon=True)
    thread.start()
    target = save_target({"id": "old", "name": "Old agent", "backend": "onnxruntime",
                          "endpoint": f"tcp://127.0.0.1:{listener.getsockname()[1]}"})
    host = HilHost(tmp_path, target["id"])
    try:
        with pytest.raises(HilError) as error:
            host.handle("POST", "/hil/connect", {"target": "old"})
        assert UPGRADE_HINT in str(error.value)
    finally:
        host.close()
        listener.close()
        thread.join(timeout=2)


def test_pack_tensors_builds_descriptors_for_multiple_inputs():
    specs = [spec("a", (2,)), spec("b", (1, 1))]
    descriptors, sections = pack_tensors(
        {"a": np.array([1, 2], dtype=np.float32),
         "b": np.array([[3]], dtype=np.float32)}, specs)
    assert descriptors == [descriptor("a", (2,)), descriptor("b", (1, 1))]
    assert b"".join(sections) == np.array([1, 2, 3], dtype="<f4").tobytes()


def test_agent_rejects_trailing_binary_payload_on_non_infer(tmp_path):
    from botlab.hil.agent import AgentState
    from botlab.hil.protocol import Message

    class DummyBackend:
        def describe(self):
            return {"backend": "onnxruntime", "dtypes": ["float32"]}

    state = AgentState(tmp_path / "models", DummyBackend(), root=tmp_path / "root")
    with pytest.raises(HilError, match="Unexpected binary payload"):
        state.dispatch("owner", Message({"op": "hello", "version": VERSION}, memoryview(b"\0\0\0\0")))
