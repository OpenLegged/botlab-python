"""A gateway that serves one built-in device itself, plus the agent-side
extension points such a device needs: registered operations, a connection
ended by the device, a lease check before every frame, a worker backend that
is described before it is started, and the stream buffer's big-frame path
(Q3, the generic half).

The device-specific services themselves (byte pipes, per-device browser
authorization) live outside botlab-python; what is pinned here is that they
can be built from public pieces without forking the agent or the gateway.
"""

from __future__ import annotations

import io
import threading
import time

import pytest
from websockets.sync.client import connect as ws_connect

from botlab.hil.agent import AgentState, StreamEnded, serve_stream
from botlab.hil.gateway import Gateway, make_server
from botlab.hil.host import HilHost
from botlab.hil.protocol import HilError, receive, send
from botlab.hil.targets import save_target
from botlab.hil.worker import WorkerBackend
from botlab.hil.wsstream import WebSocketStream
from tests.test_hil_gateway import (
    DEVICE,
    LEGACY,
    TOKEN,
    EchoBackend,
    expect_close,
    load_echo_model,
    run_inference,
)

pytest.importorskip("websockets")

LIMITS = {"open_timeout": 5, "max_size": 64 * 1024 * 1024}


@pytest.fixture
def local_gateway(tmp_path, monkeypatch):
    """A gateway serving a device in-process, through make_server."""
    monkeypatch.setenv("BOTLAB_TARGETS_FILE", str(tmp_path / "targets.json"))
    monkeypatch.setenv("BOTLAB_HIL_TOKEN", TOKEN)
    state = AgentState(tmp_path / "models", EchoBackend())
    gateway = Gateway(TOKEN, local=(DEVICE, lambda stream: serve_stream(state, stream)))
    server = make_server(gateway, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    endpoint = f"ws://127.0.0.1:{server.socket.getsockname()[1]}"
    yield endpoint, gateway, state, server
    server.shutdown()
    thread.join(timeout=5)


def raw_dial(endpoint, path=f"/device/{DEVICE}", token=TOKEN):
    """The bare websocket a coordinator would open."""
    return ws_connect(f"{endpoint}{path}", additional_headers=[("Authorization", f"Bearer {token}")],
                      **LIMITS, **LEGACY)


def dial(endpoint, **kwargs):
    """The coordinator's socket-shaped stream (what the agent loops read)."""
    return WebSocketStream(raw_dial(endpoint, **kwargs))


# -- gateway with a built-in device ------------------------------------------


def test_the_builtin_device_serves_coordinators_without_an_agent(local_gateway, tmp_path):
    endpoint, gateway, _state, _server = local_gateway
    assert DEVICE in gateway.agents and gateway.agents[DEVICE].websocket is None
    save_target({"id": "gw", "name": "Gateway board", "transport": "gateway",
                 "endpoint": endpoint, "device": DEVICE, "backend": "echo"})
    host = HilHost(tmp_path / "project", selected_target="gw")
    try:
        state = host.handle("POST", "/hil/connect", {"target": "gw"})
        assert state["connected"] is True and state["device"]["backend"] == "echo"
        session = host.handle("POST", "/hil/start", {})["session"]
        digest = load_echo_model(host)
        assert run_inference(host, digest, 0)["outputs"]["x"]["data"] == [2.0, 5.0]
        host.handle("POST", "/hil/stop", {"session": session})
    finally:
        host.close()
    # A coordinator that leaves frees the device for the next one.
    for _ in range(2):
        websocket = dial(endpoint)
        send(websocket, {"op": "hello"})
        assert receive(websocket)["device"]["backend"] == "echo"
        websocket.close()


def test_pairing_rules_of_a_builtin_device(local_gateway):
    endpoint, gateway, _state, _server = local_gateway
    first = dial(endpoint)
    try:
        # One coordinator at a time: the second dial is closed by the server.
        assert expect_close(raw_dial(endpoint)) == (1008, "device busy")
        # Nothing else exists: no other device, no agent registration.
        for path, reason in (
            ("/device/other", "unknown device"),
            (f"/agent/{DEVICE}", "agent registration disabled"),
        ):
            assert expect_close(raw_dial(endpoint, path)) == (1008, reason)
        # The bearer credential alone decides this handshake. The server can
        # already have closed the connection by the time raw_dial returns.
        wrong = raw_dial(endpoint, token="Bearer-nothing")
        assert expect_close(wrong) == (1008, "invalid gateway token")
    finally:
        first.close()
    # The device stays registered for the gateway's whole life; the server
    # side notices the coordinator's close asynchronously and frees it.
    deadline = time.monotonic() + 5
    while gateway.agents[DEVICE].host is not None:
        assert time.monotonic() < deadline, "the device was never released"
        time.sleep(0.02)
    assert DEVICE in gateway.agents and not gateway.agents[DEVICE].closed.is_set()
    # ... and is free for the next coordinator.
    again = dial(endpoint)
    send(again, {"op": "hello"})
    assert receive(again)["ok"] is True
    again.close()


def test_shutdown_closes_idle_connections_and_stops_the_server(local_gateway):
    endpoint, _gateway, _state, server = local_gateway
    idle = raw_dial(endpoint)
    try:
        server.shutdown()
        deadline = time.monotonic() + 5
        while True:
            try:
                idle.recv(timeout=0.1)
            except TimeoutError:
                assert time.monotonic() < deadline, "idle connection was never closed"
                continue
            except Exception as error:  # noqa: BLE001 - the close we asked for
                assert getattr(getattr(error, "rcvd", None), "code", None) == 1001
                break
        # Stopped: a later serve_forever returns at once and nothing listens.
        server.serve_forever()
        with pytest.raises(OSError):
            raw_dial(endpoint)
    finally:
        idle.close()


def test_shutdown_before_serving_only_closes_the_socket():
    gateway = Gateway(TOKEN, local=(DEVICE, lambda stream: None))
    server = make_server(gateway, "127.0.0.1", 0)
    server.shutdown()  # must not wait for a serve_forever that never ran
    server.shutdown()  # idempotent
    server.serve_forever()  # returns immediately: the device is stopped


def test_make_server_binds_loopback_only_and_relays_without_a_local_device():
    gateway = Gateway(TOKEN)
    server = make_server(gateway, "127.0.0.1", 0)
    assert not hasattr(server, "gateway")  # the plain relay server, untracked
    server.socket.close()  # never served: websockets' shutdown() would wait for serve_forever
    with pytest.raises(HilError, match="loopback"):
        make_server(gateway, "0.0.0.0", 0)
    with pytest.raises(HilError, match="device id"):
        Gateway(TOKEN, local=("", lambda stream: None))
    with pytest.raises(HilError, match="serve_stream callable"):
        Gateway(TOKEN, local=(DEVICE, "not callable"))


# -- agent operations ---------------------------------------------------------


class Echo:
    """A device-side service registered as an agent operation."""

    def __init__(self):
        self.seen = []

    def dispatch(self, owner, request):
        self.seen.append(request)
        return {"echo": request.get("op")}


class _Buffer:
    """A socket-shaped sink: what ``send`` writes adds up in ``data``."""

    def __init__(self):
        self.data = bytearray()

    def sendall(self, payload):
        self.data += payload


def _frames(messages):
    """``messages`` encoded the way the wire carries them."""
    sink = _Buffer()
    for message in messages:
        send(sink, message)
    return bytes(sink.data)


def _replies(payload):
    """Decode every reply frame in ``payload``."""
    source = io.BytesIO(payload)

    class Reader:
        def recv(self, size):
            return source.read(size)

    replies = []
    while True:
        try:
            replies.append(receive(Reader()))
        except EOFError:
            return replies


class _Stream:
    """A socket-shaped stream fed with encoded frames."""

    def __init__(self, messages, lease=None):
        self.incoming = io.BytesIO(_frames(messages))
        self.out = _Buffer()
        self.closed = False
        if lease is not None:
            self.check_lease = lease

    def settimeout(self, value):
        pass

    def recv(self, size):
        data = self.incoming.read(size)
        if not data:
            raise EOFError
        return data

    def sendall(self, payload):
        self.out.sendall(payload)

    def close(self):
        self.closed = True


def _serve(state, messages, lease=None):
    """Run serve_stream over ``messages``; the replies it wrote."""
    stream = _Stream(messages, lease)
    try:
        serve_stream(state, stream)
    except EOFError:
        pass
    return stream, _replies(bytes(stream.out.data))


def test_registered_operations_dispatch_outside_the_state_lock(tmp_path):
    echo = Echo()
    state = AgentState(tmp_path / "models", EchoBackend(),
                       operations={"svc.echo": lambda state, owner, request: echo.dispatch(owner, request)})
    owner = object()
    assert state.dispatch(owner, {"op": "svc.echo", "n": 1}) == {"echo": "svc.echo"}
    assert echo.seen == [{"op": "svc.echo", "n": 1}]
    # The built-ins still work side by side, and the device reports as before.
    assert state.dispatch(owner, {"op": "hello"})["device"]["protocol"] == 2
    assert sorted(state.operations) == ["svc.echo"]
    for bad in ({"": lambda s, o, r: None}, {"x": "no"}, {7: lambda s, o, r: None}):
        with pytest.raises(TypeError, match="operations map"):
            AgentState(tmp_path / "models", EchoBackend(), operations=bad)


def test_an_operation_may_end_its_connection_with_a_reason(tmp_path):
    def take_over(state, owner, request):
        raise StreamEnded("echo service closed")

    state = AgentState(tmp_path / "models", EchoBackend(), operations={"svc.take": take_over})
    stream = _Stream([{"op": "svc.take"}, {"op": "hello"}])
    assert serve_stream(state, stream) == "echo service closed"
    assert stream.closed is False  # the transport is the caller's to close
    assert _replies(bytes(stream.out.data)) == []  # nothing acknowledged after the take-over


def test_a_registered_operations_hil_error_preserves_the_lease(tmp_path):
    def refuse(state, owner, request):
        raise HilError("no such pipe")

    state = AgentState(tmp_path / "models", EchoBackend(), operations={"svc.refuse": refuse})
    _stream, replies = _serve(state, [{"op": "svc.refuse"}, {"op": "hello"}])
    assert replies[0] == {"ok": False, "error": "no such pipe", "lease_preserved": True, "version": 2}
    assert replies[1]["ok"] is True and "device" in replies[1]

    def crash(state, owner, request):
        raise RuntimeError("service died")

    state = AgentState(tmp_path / "models", EchoBackend(), operations={"svc.crash": crash})
    _stream, replies = _serve(state, [{"op": "svc.crash"}, {"op": "hello"}])
    assert replies == [{"ok": False, "error": "service died", "version": 2}]  # the lease ended


def test_the_stream_lease_is_checked_before_every_frame(tmp_path):
    state = AgentState(tmp_path / "models", EchoBackend())
    checks = []

    def check():
        checks.append(1)
        if len(checks) == 2:
            raise OSError("gateway session ended")

    with pytest.raises(OSError, match="session ended"):
        _serve(state, [{"op": "hello"}, {"op": "hello"}], lease=check)
    assert len(checks) == 2


# -- worker backend and stream buffer ------------------------------------------


def test_worker_backend_described_before_it_is_started():
    metadata = {"backend": "onnxruntime", "provider": "CPUExecutionProvider", "dtypes": ["float32"]}
    lazy = WorkerBackend("onnxruntime", metadata=dict(metadata))
    try:
        assert lazy.process is None  # no idle inference process was spawned
        # The known description is answered as is, marked as the process worker.
        assert lazy.describe() == {**metadata, "worker_mode": "process"}
    finally:
        lazy.reset()
    # Without metadata the worker is asked at construction, as before.
    pytest.importorskip("onnxruntime")
    eager = WorkerBackend("onnxruntime")
    try:
        assert eager.process is not None
        assert eager.describe()["backend"] == "onnxruntime"
    finally:
        eager.reset()


def test_a_described_worker_starts_with_the_first_request(tmp_path):
    pytest.importorskip("onnxruntime")
    import math

    from tests.test_hil_projects import MODEL

    described = WorkerBackend("onnxruntime", metadata=WorkerBackend("onnxruntime").describe())
    model = tmp_path / "identity.onnx"
    model.write_bytes(MODEL)
    try:
        assert described.process is None
        handle, inputs, outputs = described.load(model)  # the first real request
        assert described.process is not None
        shape = inputs[0]["shape"]
        data = [float(index) for index in range(math.prod(shape))]
        import numpy as np
        result = described.infer(handle, {inputs[0]["name"]: np.asarray(data, dtype=np.float32).reshape(shape)})
        assert result[outputs[0]["name"]].ravel().tolist() == data
    finally:
        described.reset()


class FakeWebsocket:
    def __init__(self, messages):
        self.messages = list(messages)
        self.timeouts = []

    def recv(self, timeout=None):
        self.timeouts.append(timeout)
        if not self.messages:
            raise EOFError
        return self.messages.pop(0)

    def close(self):
        pass


@pytest.mark.parametrize("chunk", [1, 7, 64 * 1024, 1024 * 1024])
def test_stream_reads_big_frames_in_pieces_without_losing_a_byte(chunk):
    big = bytes(range(256)) * 4096  # 1 MiB
    small = b"tail"
    stream = WebSocketStream(FakeWebsocket([big, small]))
    stream.settimeout(3)
    pieces, received = [], 0
    views = 0
    while received < len(big) + len(small):
        assert len(pieces) < 2 * 1024 * 1024  # bounded by the bytes asked for
        pieces.append(stream.recv(chunk))
        received += len(pieces[-1])
        if stream._buffer is not None:
            # A big message is kept as a view of one copy while it is read.
            assert isinstance(stream._buffer, memoryview)
            views += 1
    assert b"".join(pieces) == big + small
    # A message larger than the read sits in the buffer between reads; one
    # that fits the read never does.
    assert (views > 0) is (chunk < len(big))
    with pytest.raises(OSError):  # the websocket's EOF reaches the reader as OSError
        while True:
            stream.recv(chunk)
    assert stream._buffer is None
    assert all(timeout == 3 for timeout in stream.websocket.timeouts)


def test_small_messages_take_the_direct_path():
    stream = WebSocketStream(FakeWebsocket([b"abc", b"de"]))
    assert stream.recv(1024) == b"abc"
    assert stream._buffer is None
    assert stream.recv(1024) == b"de"
    with pytest.raises(OSError):
        stream.recv(1024)
