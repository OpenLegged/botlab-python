"""HIL device-gateway flows: outbound agent registration, transparent relay,
exclusive pairing, device-restart takeover and stale-session rejection.

These cover the *functional* acceptance tier only: the model executes
correctly through the gateway. The wall-clock tier (loop rate at the
project's control_hz) is measured on real hardware via `botlab target bench`.
"""

from __future__ import annotations

import base64
import errno
import gc
import hashlib
import inspect
import json
import os
import struct
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from botlab.hil import protocol
from botlab.hil.agent import AgentState, serve_stream
from botlab.hil.agent import main as agent_main
from botlab.hil.gateway import Gateway
from botlab.hil.gateway import main as gateway_main
from botlab.hil.host import HilHost
from botlab.hil.protocol import (
    LEASE_RELEASE_CLOSE_CODE,
    VERSION,
    HilError,
    decode_tensors,
    encode_tensors,
    gateway_endpoint,
    receive,
    send,
)
from botlab.hil.targets import save_target
from botlab.hil.wsstream import WebSocketStream, connect_gateway

pytest.importorskip("websockets")
from websockets.exceptions import ConnectionClosed  # noqa: E402
from websockets.sync.client import connect as ws_connect  # noqa: E402

from botlab._websocket import serve as ws_serve  # noqa: E402

TOKEN = "gateway-test-token"
DEVICE = "bench-board"
# websockets 17.1+ gates the historical connect (a plain connection object)
# behind legacy=True; 16.x, the Python 3.10 line, has only that behavior.
LEGACY = {"legacy": True} if "legacy" in inspect.signature(ws_connect).parameters else {}


def test_server_shutdown_releases_wakeup_pipe():
    direct = {"proxy": None} if "proxy" in inspect.signature(ws_connect).parameters else {}
    with ws_serve(lambda ws: None, "127.0.0.1", 0) as server:
        handles = [getattr(server, name, None) for name in ("shutdown_watcher", "shutdown_notifier")]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        with ws_connect(f"ws://127.0.0.1:{server.socket.getsockname()[1]}", **direct):
            pass
    thread.join(timeout=2)
    assert not thread.is_alive()
    del server
    gc.collect()
    for handle in handles:
        if isinstance(handle, int):  # POSIX pipe in websockets 13.1 and 16.x
            with pytest.raises(OSError) as error:
                os.fstat(handle)
            assert error.value.errno == errno.EBADF


class EchoBackend:
    """Deterministic stand-in backend: doubles every input port."""

    def describe(self):
        return {"backend": "echo", "provider": "test", "dtypes": ["float32"]}

    def load(self, path):
        spec = [{"name": "x", "dtype": "float32", "shape": [2]}]
        return object(), spec, spec

    def infer(self, handle, inputs):
        return {name: value * 2 for name, value in inputs.items()}

    def close(self, handle):
        pass


class BoardAgent(AgentState):
    """Like OMO, intercept requests before delegating with the original signature."""

    def dispatch(self, owner, request):
        reply = super().dispatch(owner, request)
        if request.get("op") == "infer":
            reply["board_handled"] = True
        return reply


class AgentThread:
    """Resident board agent mirroring `botlab-agent connect`: one AgentState,
    redialing the gateway whenever a lease terminates or the link drops."""

    def __init__(self, endpoint: str, device: str, models_dir: Path, token: str = TOKEN,
                 *, state_type=AgentState):
        self.endpoint, self.device, self.token = endpoint, device, token
        self.state = state_type(models_dir, EchoBackend())
        self.stop = threading.Event()
        self.stream = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop.is_set():
            try:
                self.stream = connect_gateway(self.endpoint, "agent", self.device, self.token)
            except HilError:
                self.stop.wait(0.05)
                continue
            try:
                serve_stream(self.state, self.stream)
            except (OSError, EOFError, ValueError):
                pass
            finally:
                self.state.disconnect(self.stream)
                self.stream.close()
                self.stream = None

    def close(self):
        self.stop.set()
        stream = self.stream
        if stream:
            stream.close()
        self.thread.join(timeout=5)


def wait_registered(server_gateway: Gateway, device: str = DEVICE, timeout: float = 5) -> None:
    deadline = time.monotonic() + timeout
    while device not in server_gateway.agents:
        assert time.monotonic() < deadline, f"device {device} never registered"
        time.sleep(0.02)


def wait_unregistered(server_gateway: Gateway, device: str = DEVICE) -> None:
    deadline = time.monotonic() + 5
    while device in server_gateway.agents:
        assert time.monotonic() < deadline, f"device {device} never deregistered"
        time.sleep(0.02)


def wait_replaced(server_gateway: Gateway, previous, device: str = DEVICE) -> None:
    """Wait until `previous`'s registration has been displaced by a new one.

    The resident agent redials within milliseconds of a terminated lease, so
    polling for an empty registry races the re-registration; comparing the
    registered `_Agent` object is deterministic.
    """
    deadline = time.monotonic() + 5
    while server_gateway.agents.get(device) is previous or device not in server_gateway.agents:
        assert time.monotonic() < deadline, f"device {device} registration never replaced"
        time.sleep(0.02)


@pytest.fixture
def gateway(request, tmp_path, monkeypatch):
    timing = getattr(request, "param", False)
    monkeypatch.setattr(protocol, "TIMING", timing)
    server_gateway = Gateway(TOKEN, timing_path=str(tmp_path / "relay.jsonl") if timing else None)
    server = ws_serve(server_gateway.handler, "127.0.0.1", 0,
                      max_size=64 * 1024 * 1024, ping_interval=5, ping_timeout=5)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"ws://127.0.0.1:{server.socket.getsockname()[1]}", server_gateway
    server.shutdown()
    thread.join(timeout=5)
    with server_gateway.timing_lock:
        server_gateway._stop_timing()


@pytest.fixture
def board(request, tmp_path, monkeypatch, gateway):
    """Registered device plus a gateway target the HilHost can connect to."""
    endpoint, server_gateway = gateway
    monkeypatch.setenv("BOTLAB_TARGETS_FILE", str(tmp_path / "targets.json"))
    monkeypatch.setenv("BOTLAB_HIL_TOKEN", TOKEN)
    agent = AgentThread(endpoint, DEVICE, tmp_path / "models",
                        state_type=getattr(request, "param", AgentState))
    wait_registered(server_gateway)
    save_target({"id": "gw", "name": "Gateway board", "transport": "gateway",
                 "endpoint": endpoint, "device": DEVICE, "backend": "echo"})
    yield agent
    agent.close()


def load_echo_model(host: HilHost) -> str:
    content = b"echo-model-bytes"
    digest = hashlib.sha256(content).hexdigest()
    host.handle("POST", "/hil/models", {"session": host.session,
                                        "sha256": digest,
                                        "data": base64.b64encode(content).decode()})
    return digest


def run_inference(host: HilHost, digest: str, seq: int):
    return host.handle("POST", "/hil/infer", {
        "session": host.session, "seq": seq, "model": digest,
        "inputs": {"x": {"dtype": "float32", "shape": [2], "data": [1.0, 2.5]}}})


def dial(endpoint: str, device: str = DEVICE, token: str = TOKEN) -> WebSocketStream:
    return WebSocketStream(ws_connect(
        f"{endpoint}/device/{device}",
        additional_headers=[("Authorization", f"Bearer {token}")],
        open_timeout=5, max_size=64 * 1024 * 1024, **LEGACY))


def test_gateway_end_to_end(board, tmp_path):
    host = HilHost(tmp_path / "project", selected_target="gw")
    try:
        state = host.handle("POST", "/hil/connect", {"target": "gw"})
        assert state["connected"] is True
        assert state["device"]["backend"] == "echo"
        session = host.handle("POST", "/hil/start", {})["session"]
        digest = load_echo_model(host)
        result = run_inference(host, digest, 0)
        assert result["outputs"]["x"]["data"] == [2.0, 5.0]
        assert result["rtt_ms"] >= 0 and result["inference_ms"] >= 0

        # Serial multi-model loop stands in for the functional in-loop tier.
        for seq in range(1, 25):
            run_inference(host, digest, seq)
        host.handle("POST", "/hil/stop", {"session": session})
        assert host.handle("GET", "/hil/state")["session"] is None
    finally:
        host.close()


def test_gateway_unknown_device(gateway, tmp_path, monkeypatch):
    endpoint, _ = gateway
    monkeypatch.setenv("BOTLAB_TARGETS_FILE", str(tmp_path / "targets.json"))
    monkeypatch.setenv("BOTLAB_HIL_TOKEN", TOKEN)
    save_target({"id": "ghost", "name": "Ghost", "transport": "gateway",
                 "endpoint": endpoint, "device": "nobody-registered", "backend": "echo"})
    host = HilHost(tmp_path / "project", selected_target="ghost")
    try:
        with pytest.raises(HilError, match="unknown device"):
            host.handle("POST", "/hil/connect", {"target": "ghost"})
    finally:
        host.close()


def test_gateway_exclusive_pairing(board, tmp_path):
    first = HilHost(tmp_path / "project", selected_target="gw")
    second = HilHost(tmp_path / "project2", selected_target="gw")
    try:
        assert first.handle("POST", "/hil/connect", {"target": "gw"})["connected"] is True
        with pytest.raises(HilError, match="device busy"):
            second.handle("POST", "/hil/connect", {"target": "gw"})
        # The first coordinator keeps its exclusive link.
        first.handle("POST", "/hil/start", {})
        digest = load_echo_model(first)
        assert run_inference(first, digest, 0)["outputs"]["x"]["data"] == [2.0, 5.0]
    finally:
        first.close()
        second.close()


def dial_agent(endpoint: str, device: str = DEVICE):
    """Board-side channel with header auth, mirroring `botlab-agent connect`."""
    return ws_connect(f"{endpoint}/agent/{device}",
                      additional_headers=[("Authorization", f"Bearer {TOKEN}")],
                      open_timeout=5, max_size=64 * 1024 * 1024, **LEGACY)


class AgentReplies:
    """Minimal board side for pairing tests: acknowledge every HIL frame with
    ok, and record how the gateway ended the channel. The thread owns recv for
    the socket's lifetime — websockets forbids concurrent recv — so tests wait
    on ``expect`` instead of reading the socket themselves."""

    def __init__(self, raw):
        self.close = None
        self.done = threading.Event()

        def run():
            while True:
                try:
                    message = raw.recv(timeout=5)
                except TimeoutError:
                    continue
                except Exception as exc:
                    frame = getattr(exc, "rcvd", None)
                    self.close = (getattr(frame, "code", None),
                                  getattr(frame, "reason", None))
                    self.done.set()
                    return
                if not isinstance(message, bytes):
                    self.done.set()
                    return
                payload = json.dumps({"ok": True, "version": VERSION}).encode()
                raw.send(struct.pack("!I", len(payload)) + payload)

        threading.Thread(target=run, daemon=True).start()

    def expect(self, code: int, reason: str) -> None:
        assert self.done.wait(5), "gateway never closed the agent channel"
        assert self.close == (code, reason)


def test_gateway_coordinator_release_signals_instant_redial(gateway):
    """A coordinator that completes its close handshake releases the device
    with LEASE_RELEASE_CLOSE_CODE, so the resident agent redials at once and
    the next coordinator pairs without waiting out a retry interval."""
    endpoint, server_gateway = gateway
    agent = dial_agent(endpoint)
    board = AgentReplies(agent)
    wait_registered(server_gateway)
    coordinator = dial(endpoint)
    try:
        send(coordinator, {"op": "hello"})
        assert receive(coordinator)["ok"] is True
    finally:
        coordinator.close()  # clean 1000: the browser's deliberate disconnect
    board.expect(LEASE_RELEASE_CLOSE_CODE, "coordinator disconnected")

    # The redial is immediate and the next coordinator pairs against it.
    agent = dial_agent(endpoint)
    board = AgentReplies(agent)
    wait_registered(server_gateway)
    coordinator = dial(endpoint)
    try:
        send(coordinator, {"op": "hello"})
        assert receive(coordinator)["ok"] is True
    finally:
        coordinator.close()
        agent.close()


def test_gateway_abnormal_coordinator_drop_keeps_agent_backoff(gateway):
    """An abrupt coordinator death (no close frame) keeps today's semantics:
    the agent channel closes 1011 and the resident agent waits out its full
    retry interval before re-registering."""
    endpoint, server_gateway = gateway
    agent = dial_agent(endpoint)
    board = AgentReplies(agent)
    wait_registered(server_gateway)
    coordinator = dial(endpoint)
    try:
        send(coordinator, {"op": "hello"})
        assert receive(coordinator)["ok"] is True
        coordinator.websocket.socket.close()  # TCP drop: crash, not goodbye
    finally:
        coordinator.close()
    board.expect(1011, "coordinator disconnected")
    agent.close()


def test_wsstream_records_gateway_close_code():
    """The stream keeps the gateway's close code: the resident agent skips its
    retry backoff only for a delivered LEASE_RELEASE_CLOSE_CODE, never for an
    abrupt drop."""
    def closer(websocket):
        websocket.close(LEASE_RELEASE_CLOSE_CODE, "coordinator disconnected")

    def dropper(websocket):
        websocket.socket.close()

    for behavior, expected in ((closer, LEASE_RELEASE_CLOSE_CODE), (dropper, None)):
        server = ws_serve(behavior, "127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        stream = WebSocketStream(ws_connect(
            f"ws://127.0.0.1:{server.socket.getsockname()[1]}",
            open_timeout=5, **LEGACY))
        try:
            with pytest.raises(OSError):
                stream.recv(1)
            assert stream.close_code == expected
        finally:
            stream.close()
            server.shutdown()
            thread.join(timeout=5)


def test_gateway_bad_token(gateway, tmp_path, monkeypatch):
    endpoint, _ = gateway
    monkeypatch.setenv("BOTLAB_TARGETS_FILE", str(tmp_path / "targets.json"))
    monkeypatch.setenv("BOTLAB_HIL_TOKEN", "wrong-token")
    save_target({"id": "gw", "name": "Gateway board", "transport": "gateway",
                 "endpoint": endpoint, "device": DEVICE, "backend": "echo"})
    host = HilHost(tmp_path / "project", selected_target="gw")
    try:
        with pytest.raises(HilError, match="invalid gateway token"):
            host.handle("POST", "/hil/connect", {"target": "gw"})
    finally:
        host.close()


def dial_unauthenticated(endpoint: str, device: str = DEVICE):
    """Browser-shaped dial: no Authorization header can be set on a WebSocket
    handshake, so the credential must travel in a leading text frame."""
    return ws_connect(f"{endpoint}/device/{device}", open_timeout=5,
                      max_size=64 * 1024 * 1024, **LEGACY)


def expect_close(raw) -> tuple[int, str]:
    with pytest.raises(ConnectionClosed) as exc:
        raw.recv(timeout=5)
    close = exc.value.rcvd
    assert close is not None, "peer closed without a close frame"
    return close.code, close.reason


@pytest.mark.parametrize("board", [AgentState, BoardAgent], indirect=True)
@pytest.mark.parametrize("gateway", [False, True], indirect=True, ids=["default", "timing"])
def test_gateway_text_frame_auth(board, gateway, tmp_path):
    """The browser coordinator authenticates with one gateway-auth text frame,
    then runs the full device-chain flow unchanged."""
    endpoint, relay = gateway
    raw = dial_unauthenticated(endpoint)
    raw.send(json.dumps({"type": "gateway-auth", "token": TOKEN}))
    stream = WebSocketStream(raw)
    try:
        send(stream, {"op": "hello"})
        assert receive(stream)["ok"] is True
        send(stream, {"op": "start"})
        session = receive(stream)["session"]
        content = b"echo-model-bytes"
        digest = hashlib.sha256(content).hexdigest()
        send(stream, {"op": "load", "session": session, "sha256": digest,
                      "data": base64.b64encode(content).decode()})
        loaded = receive(stream)
        assert loaded["ok"] is True
        descriptors, sections = encode_tensors(
            {"x": np.array([1.0, 2.5], dtype=np.float32)}, loaded["inputs"])
        send(stream, {"op": "infer", "session": session, "seq": 0, "model": digest,
                      "inputs": descriptors}, sections=sections)
        reply = receive(stream)
        assert reply["ok"], reply.get("error")
        if isinstance(board.state, BoardAgent):
            assert reply["board_handled"] is True
        outputs = decode_tensors(reply["outputs"], reply.binary, loaded["outputs"])
        assert outputs["x"].tolist() == [2.0, 5.0]
        log = tmp_path / "relay.jsonl"
        if protocol.TIMING:
            for key in ("validate_in_ms", "validate_out_ms", "ipc_ms", "encode_ms", "decode_ms"):
                assert reply["timing"][key] >= 0
            with relay.timing_lock:
                records = [json.loads(line) for line in log.read_text().splitlines()]
            assert {record["dir"] for record in records} == {"up", "down"}
            assert all(set(record) == {"dir", "bytes", "rx", "done"} for record in records)
        else:
            assert "timing" not in reply
            assert not log.exists()
    finally:
        stream.close()


def test_gateway_text_frame_auth_bad_token(gateway):
    endpoint, _ = gateway
    raw = dial_unauthenticated(endpoint)
    raw.send(json.dumps({"type": "gateway-auth", "token": "not-the-token"}))
    assert expect_close(raw) == (1008, "invalid gateway token")


def test_gateway_text_frame_auth_malformed(gateway):
    endpoint, _ = gateway
    raw = dial_unauthenticated(endpoint)
    raw.send("not json at all")
    assert expect_close(raw) == (1008, "invalid gateway token")


def test_gateway_text_frame_auth_timeout(gateway, monkeypatch):
    monkeypatch.setattr("botlab.hil.gateway.AUTH_TIMEOUT", 0.2)
    endpoint, _ = gateway
    raw = dial_unauthenticated(endpoint)
    assert expect_close(raw) == (1008, "gateway authentication timeout")


def test_gateway_text_after_auth_still_rejected(board, gateway):
    """The gateway-auth frame is control traffic, not an HIL frame: once
    authenticated, text frames remain a protocol error exactly as before."""
    endpoint, _ = gateway
    stream = dial(endpoint)
    try:
        send(stream, {"op": "hello"})
        assert receive(stream)["ok"] is True
        stream.websocket.send("a second text frame")
        with pytest.raises(OSError):
            receive(stream)
    finally:
        stream.close()


def test_gateway_missing_token_refused_before_dial(board, tmp_path, monkeypatch):
    monkeypatch.delenv("BOTLAB_HIL_TOKEN")
    host = HilHost(tmp_path / "project", selected_target="gw")
    try:
        with pytest.raises(HilError, match="BOTLAB_HIL_TOKEN"):
            host.handle("POST", "/hil/connect", {"target": "gw"})
    finally:
        host.close()


def test_gateway_device_restart_discards_stale_results(board, gateway, tmp_path):
    endpoint, server_gateway = gateway
    host = HilHost(tmp_path / "project", selected_target="gw")
    try:
        host.handle("POST", "/hil/connect", {"target": "gw"})
        stale_session = host.handle("POST", "/hil/start", {})["session"]

        # Device restart: the old agent is replaced by a fresh process whose
        # AgentState knows nothing about the old session. Re-registration
        # displaces the paired coordinator connection as well.
        board.close()
        wait_unregistered(server_gateway)
        fresh = AgentThread(endpoint, DEVICE, tmp_path / "models2")
        wait_registered(server_gateway)
        deadline = time.monotonic() + 5
        while True:
            try:
                host.handle("POST", "/hil/start", {})
            except HilError:
                break  # old link is gone, as intended
            assert time.monotonic() < deadline, "old link stayed usable after device restart"

        # A new coordinator pairing starts clean, rejects stale inference and
        # terminates the lease — exactly like the TCP transport would.
        replaced = server_gateway.agents[DEVICE]
        stream = dial(endpoint)
        try:
            send(stream, {"op": "hello"})
            assert receive(stream)["ok"] is True
            send(stream, {"op": "start"})
            session = receive(stream)["session"]
            assert session != stale_session
            content = b"echo-model-bytes"
            digest = hashlib.sha256(content).hexdigest()
            send(stream, {"op": "load", "session": session, "sha256": digest,
                          "data": base64.b64encode(content).decode()})
            loaded = receive(stream)
            assert loaded["ok"] is True
            descriptors, sections = encode_tensors(
                {"x": np.array([0, 0], dtype=np.float32)}, loaded["inputs"])
            send(stream, {"op": "infer", "session": stale_session, "seq": 99,
                          "model": digest, "inputs": descriptors}, sections=sections)
            result = receive(stream)
            assert result["ok"] is False and "Stale" in result["error"]
        finally:
            stream.close()

        # The rejection killed the device link; the resident agent redials and
        # serves a clean pairing again.
        wait_replaced(server_gateway, replaced)
        stream = dial(endpoint)
        try:
            send(stream, {"op": "hello"})
            assert receive(stream)["ok"] is True
            send(stream, {"op": "start"})
            session = receive(stream)["session"]
            assert session != stale_session
            content = b"echo-model-bytes"
            digest = hashlib.sha256(content).hexdigest()
            send(stream, {"op": "load", "session": session, "sha256": digest,
                          "data": base64.b64encode(content).decode()})
            loaded = receive(stream)
            assert loaded["ok"] is True
            descriptors, sections = encode_tensors(
                {"x": np.array([1, 1], dtype=np.float32)}, loaded["inputs"])
            send(stream, {"op": "infer", "session": session, "seq": 0,
                          "model": digest, "inputs": descriptors}, sections=sections)
            reply = receive(stream)
            outputs = decode_tensors(reply["outputs"], reply.binary, loaded["outputs"])
            assert outputs["x"].tolist() == [2.0, 2.0]
        finally:
            stream.close()
            fresh.close()
    finally:
        host.close()


def test_gateway_endpoint_rules():
    assert gateway_endpoint("ws://127.0.0.1:50060") == "ws://127.0.0.1:50060"
    assert gateway_endpoint("ws://LOCALHOST:50060/") == "ws://localhost:50060"
    assert gateway_endpoint("ws://[::1]:50060") == "ws://[::1]:50060"
    assert gateway_endpoint("ws://10.42.0.102:50060") == "ws://10.42.0.102:50060"
    assert gateway_endpoint("ws://192.168.127.10:50060/") == "ws://192.168.127.10:50060"
    for rejected in ("ws://8.8.8.8:50060", "ws://0.0.0.0:50060", "wss://boards.example.com",
                     "wss://localhost:50060", "wss://gw.example.com/device/x",
                     "http://127.0.0.1:50060", "ws://127.0.0.1",
                     "wss://user:pw@gw.example.com", "ftp://gw.example.com",
                     "wss://gw.example.com:99999", "ws://[::1]:50060/x", ""):
        with pytest.raises(HilError):
            gateway_endpoint(rejected)


def test_gateway_target_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("BOTLAB_TARGETS_FILE", str(tmp_path / "targets.json"))
    target = save_target({"id": "x5", "name": "Desk X5", "transport": "gateway",
                          "endpoint": "ws://LOCALHOST:50060/", "device": "rdk-x5-desk"})
    assert target["endpoint"] == "ws://localhost:50060"
    assert target["device"] == "rdk-x5-desk"
    # Credentials never persist in target settings.
    assert "password" not in target and "token" not in target
    lan = save_target({"id": "rk", "name": "RK3588 USB", "transport": "gateway",
                       "endpoint": "ws://10.42.0.102:50060", "device": "rk3588"})
    assert lan["endpoint"] == "ws://10.42.0.102:50060"
    with pytest.raises(HilError):
        save_target({"id": "bad", "name": "Bad", "transport": "gateway",
                     "endpoint": "ws://8.8.8.8:50060", "device": "x"})
    with pytest.raises(HilError):
        save_target({"id": "bad2", "name": "Bad", "transport": "gateway",
                     "endpoint": "ws://127.0.0.1:50060", "device": "no spaces!"})


@pytest.mark.parametrize("endpoint", ["wss://localhost:50060", "wss://boards.example.com",
                                      "ws://8.8.8.8:50060"])
def test_gateway_connect_rejects_remote_endpoints_before_dial(endpoint, monkeypatch):
    def unexpected_dial(*args, **kwargs):
        pytest.fail("unsupported gateway endpoint reached the network")

    monkeypatch.setattr("websockets.sync.client.connect", unexpected_dial)
    with pytest.raises(HilError, match="loopback"):
        connect_gateway(endpoint, "agent", DEVICE, TOKEN)


@pytest.mark.parametrize("endpoint", ["wss://localhost:50060", "wss://boards.example.com",
                                      "ws://8.8.8.8:50060"])
def test_agent_connect_rejects_remote_configuration_before_starting(endpoint, monkeypatch, capsys):
    monkeypatch.setattr("botlab.hil.agent._connect",
                        lambda *a: pytest.fail("invalid configuration entered agent retry loop"))
    assert agent_main(["connect", "--gateway", endpoint, "--device", DEVICE]) == 1
    assert "loopback" in capsys.readouterr().err


@pytest.mark.parametrize("command", [[], ["install"]], ids=["foreground", "service"])
@pytest.mark.parametrize("host", ["0.0.0.0", "::", "8.8.8.8"])
def test_gateway_cli_rejects_non_loopback_bind(command, host, monkeypatch):
    monkeypatch.setattr("websockets.sync.server.serve",
                        lambda *a, **kw: pytest.fail("unexpected network listener"))
    monkeypatch.setattr("botlab.hil.service.install_service",
                        lambda *a, **kw: pytest.fail("unexpected service install"))
    with pytest.raises(SystemExit) as raised:
        gateway_main([*command, "--host", host])
    assert raised.value.code == 2


@pytest.mark.parametrize("command", [[], ["install"]], ids=["foreground", "service"])
@pytest.mark.parametrize("flag", ["--tls-cert", "--tls-key"])
def test_gateway_cli_rejects_removed_tls_options(command, flag):
    with pytest.raises(SystemExit) as raised:
        gateway_main([*command, flag, "unused.pem"])
    assert raised.value.code == 2
