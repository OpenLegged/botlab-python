"""The compiled loop gives the bits, the errors and the state of the node processors.

Each case compiles one graph twice, with the loop and node by node, and compares every output
buffer as raw bytes after every step.
"""

import numpy as np
import pytest

pytest.importorskip("numba")

from botlab._runtime import _batch, _executor, _tape
from botlab._runtime._executor import PlanExecutor
from botlab._runtime._processors import build_registry
from tests.runtime.test_plan_batching import (
    edge,
    motion_data,
    node,
    observation,
    step_both,
)

VALUES = np.array([0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 3.0, 1e-30, -1e30, 1e38, np.nan, np.inf, -np.inf], dtype=np.float32)


def compile_both(nodes, edges, monkeypatch):
    observed = [entry["id"] for entry in nodes]
    loop, reference = PlanExecutor(build_registry()), PlanExecutor(build_registry())
    loop.compile(nodes, edges, observed_node_ids=observed)
    with monkeypatch.context() as patch:
        patch.setattr(_tape, "ENABLED", False)
        patch.setattr(_batch, "ENABLED", False)
        reference.compile(nodes, edges, observed_node_ids=observed)
    assert reference._program is None
    return loop, reference


def outputs(executor, *, signed_zeros=True):
    """Every output as bytes. The sign of a NaN means nothing and is left out."""
    result = {}
    for compiled in executor._compiled_nodes:
        buffers = [np.where(np.isnan(buffer), np.float32(np.nan), buffer)
                   for buffer in compiled["processor"].output_buffers]
        # Which of two equal zeros NumPy's min and max return depends on the CPU.
        result[compiled["id"]] = [(buffer if signed_zeros else buffer + np.float32(0)).tobytes() for buffer in buffers]
    return result


def graph(kind, widths, **data):
    """The node under test, and a copy of its output so that at least two nodes run together."""
    nodes = [observation(f"x{slot}", width) for slot, width in enumerate(widths)]
    nodes += [node("op", kind, **data), node("copy", "proc-math", operation="affine", scale=1.0, offset=0.0)]
    return nodes, [*(edge(f"x{slot}", "op", 0, slot) for slot in range(len(widths))), edge("op", "copy")]


def affine(rng, n):
    return dict(operation="affine", scale=rng.normal(size=n).tolist(), offset=rng.normal(size=n).tolist())


LIMITS = dict(kps=[10.0, 20.0, 5.0], kds=[0.5, 0.1, 2.0], effortLimit=[5.0, 7.0, 100.0])
RULES = [
    {"value": 3, "when": {"all": [{"index": 0, "op": "gt", "value": 0.5}, {"index": 1, "op": "lte", "value": 1}]}},
    {"value": 7, "when": {"any": [
        {"index": 2, "op": "eq", "value": 0},
        {"all": [{"index": 1, "op": "ne", "value": 2}, {"index": 0, "op": "lt", "value": -0.5}]},
        {"index": 1, "op": "gte", "value": 3}]}},
]
MOTION = dict(motionSource={"kind": "url", "path": "m.npz"}, motionData=motion_data(1))
CASES = {
    "affine": ("proc-math", [5], dict(operation="affine", scale=[1.5, -2.0, 0.1, 1e30, 0.0], offset=[0.3, 0, 1, 2, -0.0])),
    "scalar": ("proc-math", [1], dict(operation="affine", scale=0.1, offset=0.3)),
    **{f"vector-{name}": ("proc-vector-math", [4, 4], dict(operation=name)) for name in ("add", "subtract", "multiply", "divide")},
    "vector-broadcast-left": ("proc-vector-math", [1, 4], dict(operation="divide")),
    "vector-broadcast-right": ("proc-vector-math", [4, 1], dict(operation="subtract")),
    **{f"signal-{name}": ("proc-signal-math", [14], dict(operation=name, width=7))
       for name in ("abs", "sqrt", "sum", "min", "max", "norm", "normalize")},
    "signal-dot": ("proc-signal-math", [6, 3], dict(operation="dot", width=3)),
    "signal-cross": ("proc-signal-math", [3, 3], dict(operation="cross", width=3)),
    **{f"compare-{name}": ("proc-compare", [1, 1], dict(operator=name)) for name in ("gt", "gte", "lt", "lte", "eq", "ne")},
    "compare-constant": ("proc-compare", [1], dict(operator="gte", value=0.5)),
    **{f"logic-{name}": ("proc-logic", [1] * (1 if name == "not" else 3), dict(operator=name)) for name in ("all", "any", "not")},
    "where": ("proc-where", [1, 3, 3], {}),
    "mode-select": ("proc-mode-select", [1, 3, 3, 3], dict(slotModes=[2, -1], passiveMode=1)),
    "clamp": ("proc-clamp", [4], dict(min=[-1.0, 0.0, -0.3, 0.1], max=[1.0, 0.0, 0.3, 5.0])),
    "one-hot": ("proc-one-hot", [1], dict(size=4)),
    "reorder": ("proc-reorder", [5], dict(indices=[4, 0, 0, 2])),
    "mux": ("proc-mux", [2, 3, 1], dict(channels=3)),
    "rule-index": ("proc-rule-index", [3], dict(rules=RULES, defaultValue=-2)),
    "pd": ("proc-pd", [3, 3, 3], LIMITS),
    "pd-gains": ("proc-pd", [3, 3, 3, 3, 3], dict(LIMITS, kpsInputSlot=3, kdsInputSlot=4)),
    "history": ("proc-history", [3], dict(stackSize=4)),
    "history-gather": ("proc-history", [3], dict(
        stackSize=3, sourceBufferSize=6, sampleOffsets=[-6, -3, -1], sampleDecimation=2, stackMode="isaaclab",
        inputSegments=[1, 2], initialFillValue=[1.0, 2.0, 3.0])),
    "history-newest": ("proc-history", [2], dict(stackSize=3, order="newest-first")),
    "delay": ("proc-delay", [3], dict(totalSteps=3, fill=0.5)),
    "delay-age": ("proc-delay", [3, 1], dict(totalSteps=3, fill=0.0, primeWithFirstSample=True)),
    "resize": ("proc-resize", [5 * 4 * 2], dict(inputWidth=5, inputHeight=4, outputWidth=3, outputHeight=6, channels=2)),
    "resize-chw": ("proc-resize", [5 * 4 * 2], dict(
        inputWidth=5, inputHeight=4, outputWidth=7, outputHeight=4, channels=2, layout="chw", flipX=True)),
    **{f"motion-{channel}-{method}-{loop}": ("proc-motion-sample", [1], dict(
        MOTION, channel=channel, indices=indices, interpolation=method, loop=loop))
       for channel, indices in (("joint_position", [1, 2]), ("body_position", [3, 0]), ("body_quaternion", [2, 4]))
       for method in ("nearest", "linear") for loop in (True, False)},
}


@pytest.mark.parametrize("name", CASES)
def test_every_operation_matches_its_processor(monkeypatch, name):
    kind, widths, data = CASES[name]
    pair = compile_both(*graph(kind, widths, **data), monkeypatch)
    [unit] = [item for item in pair[0]._program if type(item) is _tape.TapeUnit]
    assert "op" in {member[0] for member in unit.members}
    rng = np.random.default_rng(5)
    failures = 0
    for index in range(400):
        special = index % 3 == 2
        for slot, width in enumerate(widths):
            if special:
                values = rng.choice(VALUES if index % 2 else VALUES[:-3], size=width)
            elif width == 1:
                values = np.float32([rng.choice([-1, 0, 1, 2, 3, 0.4, 0.77, 1.3])])
            else:
                values = rng.normal(size=width).astype(np.float32)
                if name == "pd-gains" and slot > 2 or name == "signal-sqrt":
                    values = abs(values)
            for executor in pair:
                executor.get_processor(f"x{slot}").output_buffers[0] = values.copy()
        with np.errstate(all="ignore"):
            errors = step_both(pair, index)
        assert errors[0] == errors[1]
        failures += errors[0] is not None
        first, second = (outputs(executor, signed_zeros=name not in ("signal-min", "signal-max")) for executor in pair)
        assert first == second, index
        if index % 100 == 99:
            for executor in pair:
                executor.reset()
            assert outputs(pair[0]) == outputs(pair[1])
    assert failures < 300


def test_a_rejected_node_raises_alone_and_later_state_stays(monkeypatch):
    # The history after the failing node must not have moved.
    nodes = [observation("x", 1), node("bad", "proc-compare", operator="gt", value=0.0),
             node("history", "proc-history", stackSize=3), node("copy", "proc-math", operation="add", value=0.0)]
    edges = [edge("x", "bad"), edge("bad", "history"), edge("history", "copy")]
    pair = compile_both(nodes, [*edges], monkeypatch)
    for index, value in enumerate([1.0, np.nan, 0.0, 2.0]):
        for executor in pair:
            executor.get_processor("x").output_buffers[0] = np.float32([value])
        errors = step_both(pair, index)
        assert errors[0] == errors[1] and (errors[0] is None) == np.isfinite(value)
        assert outputs(pair[0]) == outputs(pair[1])
        states = [vars(executor.get_processor("history")) for executor in pair]
        assert states[0]["_step_count"] == states[1]["_step_count"]


def test_plain_nodes_between_the_stretches_and_the_clock(monkeypatch):
    nodes = [observation("x", 2), node("clock", "proc-clock", unit="seconds"),
             node("phase", "proc-phase-clock", periodSteps=10), node("step", "proc-clock", unit="steps"),
             node("a", "proc-math", operation="multiply", value=2.0),
             node("sine", "proc-signal-math", operation="sin"),
             node("b", "proc-vector-math", operation="add"), node("c", "proc-mux", channels=3)]
    edges = [edge("step", "phase"), edge("x", "a"), edge("a", "sine"), edge("sine", "b"), edge("phase", "b", 0, 1),
             edge("b", "c"), edge("clock", "c", 0, 1), edge("a", "c", 0, 2)]
    pair = compile_both(nodes, edges, monkeypatch)
    assert {item[0] for item in pair[0]._program if type(item) is tuple} >= {"phase", "sine"}
    for index in range(20):
        for executor in pair:
            executor.get_processor("x").output_buffers[0] = np.float32([index, -index])
        assert step_both(pair, index) == [None, None]
        assert outputs(pair[0]) == outputs(pair[1])


def test_an_input_of_another_length_is_left_to_the_processors(monkeypatch):
    pair = compile_both(*graph("proc-math", [3], **affine(np.random.default_rng(0), 3)), monkeypatch)
    for executor in pair:
        executor.get_processor("x0").output_buffers[0] = np.zeros(2, dtype=np.float32)
    errors = step_both(pair, 0)
    assert errors[0] == errors[1] and "input length changed" in errors[0][1]


def test_without_numba_the_nodes_are_grouped_with_numpy(monkeypatch):
    monkeypatch.setattr(_tape, "_kernel", False)
    nodes = [observation("x", 1), *(node(f"n{i}", "proc-math", operation="add", value=float(i)) for i in range(6))]
    executor = PlanExecutor(build_registry())
    executor.compile(nodes, [edge("x", f"n{i}") for i in range(6)], observed_node_ids=[n["id"] for n in nodes])
    assert not any(type(item) is _tape.TapeUnit for item in executor._program)


def test_descriptions_hold_after_the_loop_took_the_arrays(monkeypatch):
    """A plan kernel may still take the reduced plan of ``available_metrics``."""
    class Declines:
        name = "declines"

        def compile(self, description):
            return None

    monkeypatch.setattr(_executor, "_KERNEL", Declines())
    nodes, edges = graph("proc-history", [3], stackSize=4)
    executor = PlanExecutor(build_registry())
    executor.compile(nodes, edges, observed_node_ids=["copy"])
    assert any(type(item) is _tape.TapeUnit for item in executor._program)
    for description in (executor.description, executor.kernel.description):
        assert len(description.steps) == len(nodes)
        assert all(step.unsupported is None and step.still_described() for step in description.steps)


def test_a_host_can_keep_the_loop_from_loading(monkeypatch):
    """OMO does so while the board has not compiled it yet: a robot's start must not wait."""
    monkeypatch.setattr(_tape, "_kernel", None)
    monkeypatch.setenv("BOTLAB_COMPILED_LOOP", "0")
    assert _tape.kernel() is None
