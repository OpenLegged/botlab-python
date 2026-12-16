"""Tests for ORT-CPU inference optimizations: IOBinding, spinning, graph opt, XNNPACK."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from botlab.hil.backends import OnnxRuntimeBackend
from botlab.hil.protocol import HilError

MODEL_PATH = Path(__file__).parent / "assets" / "identity.onnx"


def test_ort_describe_reports_runtime_options():
    default_backend = OnnxRuntimeBackend()
    desc = default_backend.describe()
    assert desc["backend"] == "onnxruntime"
    assert desc["provider"] == "CPUExecutionProvider"
    assert desc["intra_op_threads"] == 2
    assert desc["inter_op_threads"] == 1
    assert desc["allow_spinning"] is False
    assert desc["io_binding"] is True
    assert desc["graph_optimization"] == "all"

    custom = OnnxRuntimeBackend(threads=4, allow_spinning=True, io_binding=False)
    desc2 = custom.describe()
    assert desc2["intra_op_threads"] == 4
    assert desc2["allow_spinning"] is True
    assert desc2["io_binding"] is False


def test_ort_iobinding_matches_plain_session_run_across_calls():
    bound_backend = OnnxRuntimeBackend(threads=2, io_binding=True)
    plain_backend = OnnxRuntimeBackend(threads=2, io_binding=False)

    h_bound, in_ports, out_ports = bound_backend.load(MODEL_PATH)
    h_plain, _, _ = plain_backend.load(MODEL_PATH)
    assert h_bound.io_binding is not None
    assert h_plain.io_binding is None

    in_name = in_ports[0]["name"]
    out_name = out_ports[0]["name"]
    for val in (1.25, -3.5, 0.0, 42.0):
        feed = {in_name: np.array([[val]], dtype=np.float32)}
        out_bound = bound_backend.infer(h_bound, feed)
        out_plain = plain_backend.infer(h_plain, feed)
        np.testing.assert_array_equal(out_bound[out_name], out_plain[out_name])

    timing = {}
    out_timed = bound_backend.infer_timed(
        h_bound, {in_name: np.array([[7.5]], dtype=np.float32)}, timing
    )
    np.testing.assert_array_equal(out_timed[out_name], np.array([[7.5]], dtype=np.float32))
    assert set(timing) == {"unbox_ms", "run_ms", "box_ms"}

    bound_backend.close(h_bound)
    plain_backend.close(h_plain)


def test_xnnpack_provider_hard_fails_when_unavailable_and_configures_single_ort_thread(monkeypatch):
    import onnxruntime as ort

    if "XnnpackExecutionProvider" not in ort.get_available_providers():
        with pytest.raises(HilError, match="XnnpackExecutionProvider is not available"):
            OnnxRuntimeBackend(threads=2, provider="xnnpack")

    # Simulate an onnxruntime build that includes XnnpackExecutionProvider and
    # verify ORT's own intra_op_num_threads is pinned to 1 to avoid dual-pool contention.
    captured = {}

    class FakeSession:
        def __init__(self, content, sess_options, providers):
            captured["intra_op_num_threads"] = sess_options.intra_op_num_threads
            captured["providers"] = providers

        def get_inputs(self):
            return []

        def get_outputs(self):
            return []

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["XnnpackExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(ort, "InferenceSession", FakeSession)
    backend = OnnxRuntimeBackend(threads=4, provider="xnnpack", io_binding=False)
    backend.load(MODEL_PATH)
    assert captured["intra_op_num_threads"] == 1
    assert captured["providers"] == [
        ("XnnpackExecutionProvider", {"intra_op_num_threads": 4}),
        "CPUExecutionProvider",
    ]
