"""Exercise CPU I/O binding against the same models in plain ONNX Runtime."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from botlab._runtime._processors._cpu_binding import bind_cpu_session, configure_cpu_options

ort = pytest.importorskip("onnxruntime")
CPU = "CPUExecutionProvider"
IDENTITY = Path(__file__).parents[1] / "assets" / "identity.onnx"


def _session(content):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    configure_cpu_options(options)
    return ort.InferenceSession(content, sess_options=options, providers=[CPU])


def _two_inputs(shape=(1, 3), dtype=1, *, passthrough=False):
    onnx = pytest.importorskip("onnx")
    helper = onnx.helper

    def port(name):
        return helper.make_tensor_value_info(name, dtype, shape)

    graph = helper.make_graph(
        [helper.make_node("Add", ["left", "right"], ["sum"]),
         helper.make_node("Sub", ["left", "right"], ["diff"])],
        "arithmetic",
        [port("left"), port("right")],
        [port("sum"), port("diff")] + ([port("left")] if passthrough else []),
    )
    return _session(helper.make_model(
        graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)],
    ).SerializeToString())


def test_cpu_scheduling_preserves_intra_op_thread_setting():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    configure_cpu_options(options)
    assert options.intra_op_num_threads == 3
    assert options.inter_op_num_threads == 1
    assert options.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
    for pool in ("intra_op", "inter_op"):
        assert options.get_session_config_entry(f"session.{pool}.allow_spinning") == "0"


def test_binding_reused_without_mutating_previous_outputs(monkeypatch):
    session = _session(IDENTITY)
    run = Mock(wraps=session.run_with_iobinding)
    monkeypatch.setattr(session, "run_with_iobinding", run)
    bound = bind_cpu_session(session)
    assert bound.get_inputs()[0].name == "obs"
    assert bound.get_outputs()[0].name == "action"
    assert bound.get_providers() == [CPU]
    assert bound.get_session_options().intra_op_num_threads == 1
    first, = bound.run(None, {"obs": np.array([[3]], np.float32)})
    second, = bound.run(["action"], {"obs": np.array([[-4]], np.float32)})
    assert run.call_count == 2
    assert run.call_args_list[0].args[0] is run.call_args_list[1].args[0]
    np.testing.assert_array_equal(first, [[3]])
    np.testing.assert_array_equal(second, [[-4]])


def test_multiple_feeds_and_named_outputs_match_plain_run():
    session = _two_inputs()
    bound = bind_cpu_session(session)
    assert bound is not session
    feed = {"right": np.array([[1, 2, 3]], np.float32),
            "left": np.arange(6, dtype=np.float32)[::2].reshape(1, 3)}
    for names in (None, [], ["diff"], ["diff", "sum"]):
        expected = session.run(names, feed)
        actual = bound.run(names, feed)
        np.testing.assert_array_equal(actual, expected)


def test_invalid_feeds_cannot_broadcast_or_reuse_stale_inputs():
    session = _two_inputs()
    bound = bind_cpu_session(session)
    x = np.ones((1, 3), np.float32)
    feed = {"left": x, "right": x}
    bound.run(None, feed)
    for names, invalid in [
        (None, {"left": x}),
        (None, {**feed, "extra": x}),
        (None, {"left": x[:, :1], "right": x}),
        (None, {"left": x.astype(np.float64), "right": x}),
        (["missing"], feed),
    ]:
        with pytest.raises((ValueError, ort.capi.onnxruntime_pybind11_state.InvalidArgument)) as expected:
            session.run(names, invalid)
        with pytest.raises(type(expected.value)):
            bound.run(names, invalid)


def test_only_static_fp32_cpu_sessions_use_bindings(monkeypatch):
    dynamic = _two_inputs(shape=("batch", 3))
    integer = _two_inputs(dtype=7)
    alias = _two_inputs(passthrough=True)
    mixed = _session(IDENTITY)
    monkeypatch.setattr(mixed, "get_providers", lambda: ["CUDAExecutionProvider", CPU])
    for session in (dynamic, integer, alias, mixed):
        assert bind_cpu_session(session) is session


def test_shared_cpu_session_keeps_concurrent_calls_independent():
    bound = bind_cpu_session(_session(IDENTITY))

    def compute(value):
        return bound.run(None, {"obs": np.array([[value]], np.float32)})[0].item()

    with ThreadPoolExecutor(max_workers=4) as threads:
        assert list(threads.map(compute, range(80))) == list(range(80))
