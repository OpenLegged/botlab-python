"""Regression coverage for board adapters and older target environments."""

import json
from threading import Event
from types import SimpleNamespace

import pytest

from botlab._runtime import _inference
from botlab.hil.gateway import Gateway, make_server, valid_direct_host
from botlab.hil.protocol import HilError
from botlab.inference import OnnxSessionPool, configure_inference, controller_inference_info


def test_model_adapter_selection_reuse_and_shutdown(monkeypatch, tmp_path):
    class Session:
        info = {"backend": "custom"}
        closed = False

        def close(self):
            self.closed = True

    selections = {"digest": SimpleNamespace(spec={"backend": "custom"})}
    opened = []

    def open_selected(model, entries):
        opened.append((model, entries))
        return Session()

    monkeypatch.setattr(_inference, "_policy", _inference.policy())
    configure_inference(prefix="BOARD", selected=lambda: selections,
                        open_selected=open_selected, session_type=Session)
    monkeypatch.setenv("BOARD_ACCELERATORS", "enabled")
    monkeypatch.setenv("BOARD_ORT_THREADS", "4")
    monkeypatch.setenv("BOARD_ORT_CPU_OPT", "1")
    assert controller_inference_info() == {
        "provider": "auto", "cpu_optimized": True, "intra_op_threads": 4,
        "accelerators": [{"onnx_sha256": "digest", "backend": "custom"}],
    }
    model_path = tmp_path / "policy.onnx"
    model_path.write_bytes(b"policy")
    pool = OnnxSessionPool(available_providers=["CPUExecutionProvider"])
    session = pool.get("id", str(model_path))
    assert pool.get("id", str(model_path)) is session
    assert pool.session_info() == {"id": Session.info}
    assert opened == [(b"policy", selections)]
    pool.clear()
    assert session.closed
    assert pool.session_info() == {}
    monkeypatch.setenv("BOARD_ORT_THREADS", "65")
    with pytest.raises(ValueError, match="BOARD_ORT_THREADS"):
        controller_inference_info()


def test_policy_without_selection_keeps_unselected_models_on_cpu(monkeypatch, tmp_path):
    """Installed accelerator EPs alone never opt a model into acceleration when a board policy is set."""
    monkeypatch.setattr(_inference, "_policy", _inference.policy())
    configure_inference(prefix="BOARD", selected=dict, open_selected=lambda model, entries: None,
                        session_type=type(None))
    model_path = tmp_path / "policy.onnx"
    model_path.write_bytes(b"policy")
    seen = []
    pool = OnnxSessionPool(
        session_factory=lambda data, providers: seen.append(providers) or object(),
        available_providers=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    pool.get("id", str(model_path))
    assert seen == [["CPUExecutionProvider"]]


def test_gateway_on_websockets_13(monkeypatch):
    client = pytest.importorskip("websockets.sync.client")
    from botlab import _websocket
    from botlab.hil.wsstream import connect_gateway

    stopped = Event()
    websocket = SimpleNamespace(close=lambda: None)

    def connect(url, *, additional_headers, open_timeout, max_size, compression):
        return websocket

    monkeypatch.setattr(client, "connect", connect)
    monkeypatch.setattr(_websocket, "start_keepalive", lambda ws: stopped if ws is websocket else None)
    stream = connect_gateway("ws://127.0.0.1:50060", "agent", "board", "token")
    assert stream.websocket is websocket
    assert not stopped.is_set()
    stream.close()
    assert stopped.is_set()


def test_direct_gateway_authenticates_before_pairing(monkeypatch):
    headers = pytest.importorskip("websockets.datastructures").Headers
    token = "direct-test-token"
    device = ("board", lambda stream: None)
    with pytest.raises(HilError):
        Gateway("too-short", direct=True, local=device)
    gateway = Gateway(token, direct=True, local=device)
    assert valid_direct_host("192.168.1.18") and valid_direct_host("169.254.2.18")
    with pytest.raises(HilError):
        make_server(gateway, "0.0.0.0", 50060)
    paired, closed = [], []
    monkeypatch.setattr(gateway, "_device", lambda ws, name: paired.append(name))

    def dial(origin, value):
        gateway.handler(SimpleNamespace(
            request=SimpleNamespace(path="/device/board", headers=headers(Origin=origin)),
            recv=lambda timeout: json.dumps({"type": "gateway-auth", "token": value}),
            close=lambda code, reason: closed.append((code, reason)),
        ))

    dial("http://example.com", token)
    dial("https://example.com", "wrong")
    assert closed == [(1008, "invalid browser origin"), (1008, "invalid gateway token")]
    assert paired == []
    dial("https://example.com", token)
    assert paired == ["board"]
