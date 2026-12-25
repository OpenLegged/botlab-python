"""The compiled loop gives the bits, the errors and the state of the node processors.

Each case compiles one graph twice, with the loop and node by node, and compares every output
buffer as raw bytes after every step.
"""

from operator import is_

import numpy as np
import pytest

pytest.importorskip("numba")

from botlab._runtime import _batch, _tape
from botlab._runtime._executor import PlanExecutor
from botlab._runtime._observations import fill_observation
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
    "pd-static-ff": ("proc-pd", [3] * 3, dict(
        LIMITS, pdType="position-feedforward", tauFf=[3.5, -7.1, 0.0])),
    "pd-dynamic-ff": ("proc-pd", [3] * 6, dict(
        LIMITS, pdType="position-feedforward", kpsInputSlot=3, kdsInputSlot=4, tauFfInputSlot=5)),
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
                if name in ("pd-gains", "pd-dynamic-ff") and slot in (3, 4) or name == "signal-sqrt":
                    values = abs(values)
            for executor in pair:
                executor.get_processor(f"x{slot}").output_buffers[0] = values.copy()
        with np.errstate(all="ignore"):
            errors = step_both(pair, index)
        assert errors[0] == errors[1]
        failures += errors[0] is not None
        first, second = (outputs(executor, signed_zeros=name not in ("signal-min", "signal-max")) for executor in pair)
        assert first == second, index
        if name in ("pd-static-ff", "pd-dynamic-ff"):
            left, right = (executor.get_processor("op").get_substep_pd() for executor in pair)
            np.testing.assert_array_equal(left["tau_ff"], right["tau_ff"])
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
        steps = [executor.get_processor("history")._step_count for executor in pair]
        assert steps[0] == steps[1]  # the loop counts in the processor's own counter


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


def test_descriptions_hold_after_the_loop_took_the_arrays():
    """A plan kernel may still take the reduced plan of ``available_metrics``."""
    nodes, edges = graph("proc-history", [3], stackSize=4)
    executor = PlanExecutor(build_registry())
    executor.compile(nodes, edges, observed_node_ids=["copy"])
    assert any(type(item) is _tape.TapeUnit for item in executor._program)
    steps = executor.description.steps
    assert len(steps) == len(nodes)
    assert all(step.unsupported is None and step.still_described() for step in steps)


@pytest.mark.parametrize("name", ["history", "delay", "pd", "pd-gains", "pd-dynamic-ff"])
def test_nested_reductions_restore_the_enclosing_buffers_and_keep_state(monkeypatch, name):
    kind, widths, data = CASES[name]
    nodes, edges = graph(kind, widths, **data)
    # Removing a also drops a computation (rebuild). Removing only b
    # inside it must reuse the enclosing tables, even on exceptional exit.
    nodes.extend([observation("a", 1), observation("b", 1),
                  node("ma", "proc-math", operation="affine", scale=1.0, offset=0.0)])
    edges.append(edge("a", "ma"))
    pair = compile_both(nodes, edges, monkeypatch)
    loop, reference = pair
    op = loop.get_processor("op")
    metrics = [loop.get_processor(key) for key in ("copy", "ma", "b")]
    rng = np.random.default_rng(9)

    def bindings():
        state = (op._ring,) if name in ("history", "delay") else (op._target_dof_pos,)
        if name in ("pd-gains", "pd-dynamic-ff"):
            state += (op._controller._kps, op._controller._kds)
        if name == "pd-dynamic-ff":
            state += (op._tau_ff,)
        return (loop._program, op.output_buffers[0], *state)

    def advance(index):
        assert any(isinstance(item, _tape.TapeUnit) for item in loop._program)
        assert all(step.still_described() for step in loop.description.steps if step.unsupported is None)
        for slot, width in enumerate(widths):
            sample = rng.random(width).astype(np.float32)
            for executor in pair:
                executor.get_processor(f"x{slot}").output_buffers[0][:] = sample
        assert step_both(pair, index) == [None, None]
        assert outputs(loop) == outputs(reference)

    whole = bindings()
    advance(0)
    with loop.available_metrics({"a"}, metrics) as outer:
        assert id(metrics[1]) not in outer and id(metrics[2]) in outer
        enclosing = bindings()
        assert enclosing[1] is not whole[1]
        advance(1)
        with pytest.raises(RuntimeError, match="sample rejected"):
            # Request the original set again. The outer context has already dropped a.
            with loop.available_metrics({"b"}, metrics) as inner:
                assert inner == outer - {id(metrics[2])}
                assert all(map(is_, enclosing[1:], bindings()[1:]))
                assert {step.node_id for step in loop.description.steps}.isdisjoint({"a", "b"})
                advance(2)
                raise RuntimeError("sample rejected")
        assert all(map(is_, enclosing, bindings()))
        assert outputs(loop) == outputs(reference)
        advance(3)
    assert all(map(is_, whole, bindings()))
    assert outputs(loop) == outputs(reference)
    advance(4)


def test_a_failed_rebuild_restores_the_compiled_buffers(monkeypatch):
    kind, widths, data = CASES["history"]
    nodes, edges = graph(kind, widths, **data)
    # Dropping this computation requires a new schedule and new buffer views.
    nodes.extend([observation("spare", 1), node("discard", "proc-math", operation="add", value=1.0)])
    edges.append(edge("spare", "discard"))
    pair = compile_both(nodes, edges, monkeypatch)
    loop, reference = pair
    op = loop.get_processor("op")
    program, output, ring = loop._program, op.output_buffers[0], op._ring
    assert step_both(pair, 0) == [None, None]

    def fail_bind(*_args, **_kwargs):
        # At this point the reduced tables already own the processor's arrays.
        assert op.output_buffers[0] is not output and op._ring is not ring
        raise RuntimeError("bind failed")

    monkeypatch.setattr(_tape.TapeUnit, "bind", fail_bind)
    with pytest.raises(RuntimeError, match="bind failed"):
        with loop.available_metrics({"spare"}, [loop.get_processor("copy")]):
            pytest.fail("incomplete schedule was made active")
    assert loop._program is program and op.output_buffers[0] is output and op._ring is ring
    assert all(step.still_described() for step in loop.description.steps if step.unsupported is None)
    for executor in pair:
        executor.get_processor("x0").output_buffers[0].fill(0.5)
    assert step_both(pair, 1) == [None, None]
    assert outputs(loop) == outputs(reference)


def test_pruning_a_passive_observation_shares_the_motion_table(monkeypatch):
    kind, widths, data = CASES["motion-joint_position-linear-True"]
    nodes, edges = graph(kind, widths, **data)
    nodes.insert(0, observation("spare", 1))
    pair = compile_both(nodes, edges, monkeypatch)
    loop = pair[0]
    original = next(u for u in loop._program if type(u) is _tape.TapeUnit)
    assert original._tables[2].size > 0
    monkeypatch.setattr(_tape, "build_program", lambda *args: pytest.fail("recompiled motion table"))
    with loop.available_metrics({"spare"}, [loop.get_processor("copy")]):
        reduced = next(u for u in loop._program if type(u) is _tape.TapeUnit)
        assert reduced._tables is original._tables
        assert all(step[0] != "spare" for step in reduced.members)
        assert step_both(pair, 0) == [None, None]
        assert outputs(loop) == outputs(pair[1])
    assert step_both(pair, 1) == [None, None]
    assert outputs(loop) == outputs(pair[1])


def test_a_host_can_keep_the_loop_from_loading(monkeypatch):
    """OMO does so while the board has not compiled it yet: a robot's start must not wait."""
    monkeypatch.setattr(_tape, "_kernel", None)
    monkeypatch.setenv("BOTLAB_COMPILED_LOOP", "0")
    assert _tape.kernel() is None


HELD_GRAPH = (
    [node("k", "obs-constant", values=[1.0, 2.0], dim=2), observation("x", 2),
     node("add", "proc-vector-math", operation="add"),
     node("copy", "proc-math", operation="affine", scale=1.0, offset=0.0),
     node("drop", "out-scope")],
    [edge("k", "add"), edge("x", "add", 0, 1), edge("add", "copy"), edge("k", "drop")],
)


def replace_writing(processor, value):
    """A ``compute`` set on the instance that writes into its input, then computes."""
    original = processor.compute

    def compute(inputs):
        inputs[0].fill(value)
        original(inputs)

    processor.compute = compute


def reading_unit(executor):
    """The loop unit that reads the constant: where the executor's topological order
    puts the plain ``drop`` step decides how the stretch is cut, never which
    unit reads ``k`` and ``x`` from outside."""
    return next(
        item for item in executor._program
        if type(item) is _tape.TapeUnit and any(processor is executor.get_processor("k")
                                                for processor, _slot in item._held)
    )


def fill_constant(executor):
    binding = next(b for b in executor.observation_bindings if b["type"] == "obs-constant")
    fill_observation(binding, {})


@pytest.fixture
def concatenations(monkeypatch):
    """How many times anything concatenated in the test: the loop's input copies."""
    copies = []
    concatenate = np.concatenate

    def counting(*args, **kwargs):
        copies.append(1)
        return concatenate(*args, **kwargs)

    monkeypatch.setattr(np, "concatenate", counting)
    return copies


def test_a_held_constant_is_copied_into_the_loop_once_per_buffer(monkeypatch, concatenations):
    """The executor holds a constant nothing downstream writes into (``test_constant_hold``):
    the loop copies it into its block when its buffer object changes, and only then."""
    pair = compile_both(*HELD_GRAPH, monkeypatch)
    loop, reference = pair
    unit = reading_unit(loop)
    constant = loop.get_processor("k")
    assert constant._constant_hold
    assert unit._held == [(constant, 0)]
    assert [read[:2] for read in unit._live] == [(loop.get_processor("x"), 0)]  # fed by nothing: copied
    for executor in pair:
        fill_constant(executor)
    for index in range(4):
        for executor in pair:
            executor.get_processor("x").output_buffers[0] = np.float32([index, -index])
        del concatenations[:]
        assert step_both(pair, index) == [None, None]
        # The first step copies the constant in with the live input; after that the
        # live input alone: the constant still is the buffer copied in before.
        assert len(concatenations) == (2 if index == 0 else 1)
        assert outputs(pair[0]) == outputs(pair[1])
    seen = unit._held_buffers
    # A driver replaces the buffer with its own sample: copied in again that step.
    for executor in pair:
        executor.get_processor("k").output_buffers[0] = np.float32([9.0, -4.0])
    del concatenations[:]
    assert step_both(pair, 4) == [None, None]
    assert len(concatenations) == 2 and unit._held_buffers is not seen
    np.testing.assert_array_equal(loop.get_processor("add").output_buffers[0], [12.0, -7.0])  # [9, -4] + x [3, -3]
    assert outputs(pair[0]) == outputs(pair[1])
    del concatenations[:]
    step_both(pair, 5)
    assert len(concatenations) == 1
    # The next fill restores the declaration into another buffer, then a reset
    # does the same: one more copy each, the same bits as the processors.
    for index in (6, 7):
        for executor in pair:
            if index == 7:
                executor.reset()
            fill_constant(executor)
        del concatenations[:]
        assert step_both(pair, index) == [None, None]
        assert len(concatenations) == 2
        assert outputs(pair[0]) == outputs(pair[1])


def test_a_replaced_compute_on_a_plain_reader_drops_the_hold_at_once(monkeypatch):
    """A step runs a plain reader's replacement as soon as it is set: the executor
    stops holding the constant at that step, and the loop reads every buffer again."""
    pair = compile_both(*HELD_GRAPH, monkeypatch)
    loop, reference = pair
    unit = reading_unit(loop)
    constant = loop.get_processor("k")
    assert loop._held_watched == (loop.get_processor("drop"),)  # the members of the loop are not watched
    for executor in pair:
        fill_constant(executor)
    assert step_both(pair, 0) == [None, None]
    first = constant.output_buffers[0]
    for executor in pair:
        replace_writing(executor.get_processor("drop"), -1.0)
    fill_constant(loop)
    assert constant.output_buffers[0] is first  # nothing has looked yet
    assert step_both(pair, 1) == [None, None]
    assert loop._held is None and not constant._constant_hold
    assert unit._held_buffers == [first]  # copied in again that step, before the sink wrote
    assert outputs(pair[0]) == outputs(pair[1])
    np.testing.assert_array_equal(constant.output_buffers[0], [-1.0, -1.0])  # as ever after such a step
    for index in range(2, 5):
        for executor in pair:
            executor.get_processor("x").output_buffers[0] = np.float32([index, 1.0])
            fill_constant(executor)
        before = unit._held_buffers
        assert step_both(pair, index) == [None, None]
        assert unit._held_buffers is not before  # a fresh copy at every fill, each read
        assert outputs(pair[0]) == outputs(pair[1])


def test_a_replaced_compute_on_a_loop_member_drops_the_hold_at_reset(monkeypatch):
    """The loop keeps to its rows until the next reset (``test_a_replaced_compute_is_honoured``
    is the batch counterpart): until then the replaced ``compute`` touches nothing, and
    the reset, from which the plain steps run it, drops the hold first."""
    pair = compile_both(*HELD_GRAPH, monkeypatch)
    loop, reference = pair
    constant = loop.get_processor("k")
    for executor in pair:
        fill_constant(executor)
    assert step_both(pair, 0) == [None, None]
    for executor in pair:
        replace_writing(executor.get_processor("add"), 8.0)
    for index in (1, 2):
        for executor in pair:
            fill_constant(executor)
        assert step_both(pair, index) == [None, None]
    # The loop kept to its rows; the reference ran the replacement, which wrote
    # into the copy that step's fill had handed out before adding it.
    np.testing.assert_array_equal(loop.get_processor("add").output_buffers[0], [1.0, 2.0])
    np.testing.assert_array_equal(reference.get_processor("add").output_buffers[0], [8.0, 8.0])
    assert loop._held == [constant] and constant._constant_hold
    np.testing.assert_array_equal(constant.output_buffers[0], [1.0, 2.0])  # nothing wrote into it
    for executor in pair:
        executor.reset()
    assert loop._held is None and not constant._constant_hold
    for index in (3, 4, 5):
        for executor in pair:
            fill_constant(executor)
        buffers = [constant.output_buffers[0]]
        assert step_both(pair, index) == [None, None]
        # From the reset on the loop hands over to the steps (``recheck``), so the
        # replacement runs and writes into that step's copy...
        np.testing.assert_array_equal(constant.output_buffers[0], [8.0, 8.0])
        assert reading_unit(loop)._held_buffers is None  # ... and the loop is not used again
        # ... and every fill is a fresh copy again.
        fill_constant(loop)
        buffers.append(constant.output_buffers[0])
        assert len(set(map(id, buffers))) == 2
        np.testing.assert_array_equal(constant.output_buffers[0], [1.0, 2.0])
        fill_constant(reference)
        assert outputs(pair[0]) == outputs(pair[1])


def test_the_loop_counts_in_the_processors_own_counters(monkeypatch):
    """A history's counters are bound to the loop's state table: what the kernel counts is what
    the processor's properties read, a reset zeroes both, and a plan built again without a reset
    (the loop keeping what was counted) starts from where the processor was."""
    nodes = [observation("x", 1), node("history", "proc-history", stackSize=2)]
    compile_both(nodes, [edge("x", "history")], monkeypatch)
    loop, reference = compile_both(nodes, [edge("x", "history")], monkeypatch)
    history = loop.get_processor("history")
    unit, = [item for item in loop._program if type(item) is _tape.TapeUnit]
    assert unit._borrowed and history._counters.array.base is unit._state.base
    for index in range(5):
        for executor in (loop, reference):
            executor.get_processor("x").output_buffers[0] = np.float32([index])
            executor.step(None, None)
        other = reference.get_processor("history")
        assert history._step_count == other._step_count == index + 1
        assert history._cursor == other._cursor and history._has_sample
    # The plan is built again around the same processors: the counts carry over.
    saved = loop._program
    loop._build_program()
    unit, = [item for item in loop._program if type(item) is _tape.TapeUnit]
    assert loop._program is not saved and history._counters.array.base is unit._state.base
    counted = (history._cursor, history._has_sample)
    assert (history._step_count, history._has_sample) == (5, True)
    loop.get_processor("x").output_buffers[0] = np.float32([9])
    loop.step(None, None)
    assert history._step_count == 6 and (history._cursor, history._has_sample) != counted
    loop.reset()
    assert (history._step_count, history._cursor, history._has_sample) == (0, 0, False)
