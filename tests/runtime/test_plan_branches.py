"""A plan with on-demand branches runs through the compiled loop (or the NumPy groups).

When the selector and every branch can be lowered (the native processors, unmodified), their
decision, guards and branch rows go into the compiled loop; a node whose class or ``compute``
is not lowered (like ``CountingSampler``) keeps the whole selector-and-branches item with Python
between the units. Each case compiles the same graph twice, with the program and as the schedule
Python runs node by node, feeds both the same inputs and compares every output buffer as raw
bytes, the errors, and which branches ran.
"""

import numpy as np
import pytest

from botlab._runtime import _batch, _tape
from botlab._runtime._executor import PlanExecutor, _Branching
from botlab._runtime._observations import fill_observation
from botlab._runtime._processors import build_registry
from botlab._runtime._processors._motion_reference import MotionSampleProcessor
from botlab.sdk._runtime_types import Frame
from tests.runtime.test_plan_batching import edge, node, observation, outputs, sampler, step_both

SPECIAL = [np.nan, np.inf, -np.inf, -0.0, 1e-30, -1e30]


def branch_graph(copies=4, motions=3):
    """Per copy: a time signal, ``motions`` samplers of it and a hold sampler, a mode select that
    picks one, then arithmetic, a history, a delay and a where on the result; a mux joins them."""
    nodes, edges = [observation("mode", 1), observation("time", 1)], []
    for copy in range(copies):
        nodes.append(node(f"t{copy}", "proc-math", operation="affine", scale=0.5 + copy, offset=0.1 * copy))
        edges.append(edge("time", f"t{copy}"))
        sources = [f"h{copy}", *(f"s{copy}_{m}" for m in range(motions))]
        for number, name in enumerate(sources):
            nodes.append(sampler(name, "joint_position", 0, seed=number % 2))
            edges.append(edge(f"t{copy}", name))
        nodes.append(node(f"select{copy}", "proc-mode-select", slotModes=[10 + m for m in range(motions)], passiveMode=0))
        edges += [edge("mode", f"select{copy}", 0, 0),
                  *(edge(name, f"select{copy}", 0, slot) for slot, name in enumerate(sources, 1))]
        nodes.append(node(f"affine{copy}", "proc-math", operation="affine", scale=1.5, offset=-0.25))
        edges.append(edge(f"select{copy}", f"affine{copy}"))
        nodes.append(node(f"history{copy}", "proc-history", stackSize=3))
        edges.append(edge(f"affine{copy}", f"history{copy}"))
        nodes.append(node(f"delay{copy}", "proc-delay", totalSteps=2, fill=0.5))
        edges.append(edge(f"history{copy}", f"delay{copy}"))
        nodes.append(node(f"cmp{copy}", "proc-compare", operator="gt", value=0.5))
        edges.append(edge(f"affine{copy}", f"cmp{copy}"))
        nodes.append(node(f"where{copy}", "proc-where"))
        edges += [edge(f"cmp{copy}", f"where{copy}", 0, 0), edge(f"history{copy}", f"where{copy}", 0, 1),
                  edge(f"delay{copy}", f"where{copy}", 0, 2)]
    nodes.append(node("joined", "proc-mux", channels=copies))
    edges += [edge(f"where{copy}", "joined", 0, copy) for copy in range(copies)]
    return nodes, edges


def observable(nodes):
    """Every node but the samplers: an observed branch would run at every step."""
    return [entry["id"] for entry in nodes if entry["type"] != "proc-motion-sample"]


def compile_pair(nodes, edges, monkeypatch, registry=None):
    """``(program, schedule)`` executors of one graph: the second runs every node in Python."""
    registry = registry or build_registry()
    observed = observable(nodes)
    program = PlanExecutor(registry)
    program.compile(nodes, edges, observed_node_ids=observed)
    assert program._has_branches and program._program is not None
    with monkeypatch.context() as patch:
        patch.setattr(_tape, "ENABLED", False)
        patch.setattr(_batch, "ENABLED", False)
        schedule = PlanExecutor(registry)
        schedule.compile(nodes, edges, observed_node_ids=observed)
    assert schedule._program is None and schedule._has_branches
    return program, schedule


class CountingSampler(MotionSampleProcessor):
    """A sampler that counts its computes (so it is never lowered: a test looks at the calls)."""

    def init(self, config, input_dims):
        super().init(config, input_dims)
        self.calls = 0

    def compute(self, inputs):
        self.calls += 1
        super().compute(inputs)


def counting_registry():
    return {**build_registry(), "proc-motion-sample": CountingSampler}


def feed(pair, rng, special=False, mode=None):
    """Random observations; every third step a mode outside the slots, sometimes special values."""
    for node_id in ("mode", "time"):
        if node_id == "mode":
            value = float(rng.integers(-1, 14)) if mode is None else mode
        else:
            value = float(rng.uniform(-0.1, 1.3))
        values = np.float32([value])
        if special and node_id == "time" and rng.random() < 0.3:
            values = np.float32([rng.choice(SPECIAL)])
        for executor in pair:
            executor.get_processor(node_id).output_buffers[0][:] = values


def calls(executor, prefix):
    return [executor.get_processor(f"{prefix}{copy}_{m}").calls
            for copy in range(4) for m in range(3)]


def sampler_outputs(executor, copies=4, motions=3):
    """Every branch's current output, copied (samplers only)."""
    return {
        name: executor.get_processor(name).output_buffers[0].copy()
        for copy in range(copies)
        for name in [f"h{copy}", *(f"s{copy}_{m}" for m in range(motions))]
    }


def set_inputs(pair, mode, time):
    for executor in pair:
        executor.get_processor("mode").output_buffers[0][:] = np.float32([mode])
        executor.get_processor("time").output_buffers[0][:] = np.float32([time])


@pytest.fixture(params=["loop", "numpy"])
def path(request, monkeypatch):
    if request.param == "numpy":
        monkeypatch.setattr(_tape, "ENABLED", False)
    return request.param


def test_most_nodes_are_in_the_units_and_the_selectors_between(monkeypatch, path):
    nodes, edges = branch_graph()
    pair = compile_pair(nodes, edges, monkeypatch, counting_registry())
    program, schedule = pair
    total, count = program.program_size
    items = program._program
    in_units = sum(len(item.members) for item in items if type(item) is not tuple and type(item) is not _Branching)
    selectors = [item for item in items if type(item) is _Branching]
    # 4 copies x (1 time signal, 4 samplers, 1 select, 5 nodes) + 2 observations + 1 mux
    assert total == 47 and len(selectors) == 4
    # The loop takes every other node of a copy; the groups need several of a kind that are ready together.
    assert in_units >= 4 * (6 if path == "loop" else 4) and count < total / 2
    assert (any(type(item) is _tape.TapeUnit for item in items)) == (path == "loop")
    assert any(isinstance(item, _batch._Unit) for item in items) == (path == "numpy")
    # Every item that a selector reads (its branch's inputs too) comes before it.
    for position, item in enumerate(items):
        if type(item) is not _Branching:
            continue
        before = set()
        for earlier in items[:position]:
            before.update(id(member[2]) for member in (earlier if type(earlier) is tuple else earlier.members))
        assert {id(source) for source in item.sources} <= before, item.step[0]
    assert schedule.program_size == (total, total)


def test_random_inputs_mode_switches_and_reset_match_the_schedule(monkeypatch, path):
    pair = compile_pair(*branch_graph(), monkeypatch, counting_registry())
    rng = np.random.default_rng(11)
    failures = 0
    for index in range(240):
        feed(pair, rng, special=index % 4 == 3)
        with np.errstate(all="ignore"):
            errors = step_both(pair, index)
        assert errors[0] == errors[1], index
        failures += errors[0] is not None
        assert outputs(pair[0]) == outputs(pair[1]), index
        assert calls(pair[0], "s") == calls(pair[1], "s"), index
        if index % 80 == 79:
            for executor in pair:
                executor.reset()
            assert outputs(pair[0]) == outputs(pair[1])
    assert 0 < failures < 80
    # Only the selected branch ran: never more than one sampler per copy and step.
    assert all(count <= 240 for count in calls(pair[0], "s"))
    assert sum(calls(pair[0], "s")) < 240 * 4


def test_every_mode_in_turn(monkeypatch, path):
    pair = compile_pair(*branch_graph(), monkeypatch, counting_registry())
    rng = np.random.default_rng(5)
    for index, mode in enumerate([0, 10, 11, 12, 7, -1, 10, 0, 12]):
        for _ in range(3):
            feed(pair, rng, mode=mode)
            assert step_both(pair, index) == [None, None]
            assert outputs(pair[0]) == outputs(pair[1]), (index, mode)
            assert calls(pair[0], "s") == calls(pair[1], "s")
    # Passive (0) and unmatched (7, -1) modes compute no branch: hold is copied.
    # Modes 10 and 12 came twice, 11 once, three steps each.
    assert calls(pair[0], "s") == [6, 3, 6] * 4


@pytest.mark.parametrize("node_id,values,message", [
    ("time", [np.nan], "motion-sample"), ("time", [np.inf], "motion-sample"),
    # No slot matches such a mode: the hold branch runs and nothing raises.
    ("mode", [np.nan], None), ("mode", [np.inf], None),
])
def test_a_non_finite_input_raises_what_the_schedule_raises(monkeypatch, path, node_id, values, message):
    pair = compile_pair(*branch_graph(), monkeypatch, counting_registry())
    rng = np.random.default_rng(2)
    feed(pair, rng)
    for executor in pair:
        executor.get_processor(node_id).output_buffers[0][:] = np.float32(values)
    errors = step_both(pair, 0)
    assert errors[0] == errors[1]
    assert errors[0] is None if message is None else message in errors[0][1]
    assert outputs(pair[0]) == outputs(pair[1])


def test_a_failing_branch_raises_alike_and_the_state_stays(monkeypatch, path):
    pair = compile_pair(*branch_graph(), monkeypatch, counting_registry())
    rng = np.random.default_rng(3)
    for executor in pair:
        victim = executor.get_processor("s0_1")

        def failing(inputs, victim=victim):
            victim.calls += 1
            raise RuntimeError("branch failed")

        victim.compute = failing
    for index, mode in enumerate([10, 10, 11]):
        feed(pair, rng, mode=mode)
        errors = step_both(pair, index)
        if mode == 11:
            assert errors[0] == errors[1]
            assert "Node s0_1 (proc-motion-sample) compute failed: branch failed" in errors[0][1]
        else:
            assert errors == [None, None]
        assert outputs(pair[0]) == outputs(pair[1])
        assert calls(pair[0], "s") == calls(pair[1], "s")
    assert [executor.get_processor("s0_1").calls for executor in pair] == [1, 1]


def test_a_replaced_compute_on_a_branch_or_a_selector_runs_at_once(monkeypatch, path):
    pair = compile_pair(*branch_graph(), monkeypatch, counting_registry())
    rng = np.random.default_rng(4)
    for executor in pair:
        branch = executor.get_processor("s1_2")

        def seven(inputs, branch=branch, compute=branch.compute):
            compute(inputs)
            branch.output_buffers[0].fill(7.0)

        branch.compute = seven
        select = executor.get_processor("select1")

        def shifted(inputs, slot, select=select, compute=select.compute_selected):
            compute(inputs, slot)
            select.output_buffers[0][:] += 0.25

        select.compute_selected = shifted
    for index, mode in enumerate([12, 12, 11, 12]):
        feed(pair, rng, mode=mode)
        assert step_both(pair, index) == [None, None]
        assert outputs(pair[0]) == outputs(pair[1]), index
        assert calls(pair[0], "s") == calls(pair[1], "s")
    assert pair[0].get_processor("s1_2").calls == 3


def test_a_unit_that_hands_over_runs_the_rest_as_the_schedule(monkeypatch):
    """A history whose ``compute`` is replaced makes its unit refuse after a reset: the rest
    of the plan then runs in Python, the branches included, exactly as the schedule does."""
    nodes, edges = branch_graph()
    pair = compile_pair(nodes, edges, monkeypatch)
    program, schedule = pair
    rng = np.random.default_rng(6)
    for executor in pair:
        history = executor.get_processor("history0")
        history.compute = lambda inputs, history=history: history.output_buffers[0].fill(3.0)
    for index, mode in enumerate([10, 11, 12, 0, 10]):
        feed(pair, rng, mode=mode)
        if index == 2:
            for executor in pair:
                executor.reset()
        assert step_both(pair, index) == [None, None]
        assert outputs(pair[0]) == outputs(pair[1]), index


def test_a_trace_a_reduced_schedule_and_reset_keep_their_paths(monkeypatch, path):
    nodes, edges = branch_graph()
    nodes.append(observation("spare", 1))
    pair = compile_pair(nodes, edges, monkeypatch, counting_registry())
    program, schedule = pair
    rng = np.random.default_rng(8)
    feed(pair, rng, mode=11)
    trace = {}
    program.step(trace, Frame(0.02, 0.0, 0))
    schedule.step({}, Frame(0.02, 0.0, 0))
    assert outputs(pair[0]) == outputs(pair[1])  # a trace computes every branch
    assert {"s0_0", "s0_1", "s0_2", "select0"} <= trace.keys()
    saved, items = program._program, program._items
    with program.available_metrics({"spare"}, [program.get_processor("joined")]):
        assert program._has_branches
        kind = _tape.TapeUnit if path == "loop" else _batch._Unit
        unit = next(item for item in program._program if isinstance(item, kind))
        assert sum(isinstance(item, _Branching) for item in program._items) == 4
        feed(pair, rng, mode=12)
        assert step_both(pair, 1) == [None, None]
        assert outputs(program) == outputs(schedule)
        # A unit handing over must run the reduced items, including just the
        # chosen branches, without visiting the missing observation.
        with monkeypatch.context() as patch:
            patch.setattr(unit, "run", lambda frame: False)
            patch.setattr(program.get_processor("spare"), "compute", lambda inputs: pytest.fail("spare ran"))
            feed(pair, rng, mode=10)
            assert step_both(pair, 2) == [None, None]
            assert calls(program, "s") == calls(schedule, "s")
            assert outputs(program) == outputs(schedule)
    assert program._program is saved and program._items is items
    for executor in pair:
        executor.reset()
    feed(pair, rng, mode=10)
    assert step_both(pair, 3) == [None, None]
    assert outputs(pair[0]) == outputs(pair[1])
    program.dispose()
    assert program.program_size == (0, 0) and program._items == ()


def test_without_numba_and_groups_the_schedule_runs_the_plan(monkeypatch):
    monkeypatch.setattr(_tape, "ENABLED", False)
    monkeypatch.setattr(_batch, "ENABLED", False)
    nodes, edges = branch_graph()
    executor = PlanExecutor(build_registry())
    executor.compile(nodes, edges, observed_node_ids=observable(nodes))
    assert executor._has_branches and executor._program is None
    assert executor.program_size == (len(nodes), len(nodes))


def test_a_plan_without_branches_is_built_as_before(monkeypatch):
    """No selector with branches: the program is built from ``_steps`` themselves."""
    nodes = [observation("x", 1), node("a", "proc-math", operation="add", value=1.0),
             node("b", "proc-math", operation="add", value=2.0), node("c", "proc-math", operation="add", value=3.0)]
    executor = PlanExecutor(build_registry())
    executor.compile(nodes, [edge("x", "a"), edge("a", "b"), edge("b", "c")], observed_node_ids=["c"])
    assert not executor._has_branches and executor._items is executor._steps
    assert executor._program is not None


def test_native_selectors_and_branches_lower_into_the_tape_unit(monkeypatch):
    """With the native processors nothing stays as a ``_Branching`` item: the selector
    and every branch are members of the compiled unit."""
    from botlab._runtime._processors._modes import ModeSelectProcessor

    nodes, edges = branch_graph()
    program, schedule = compile_pair(nodes, edges, monkeypatch)
    assert len(program._program) == 1 and type(program._program[0]) is _tape.TapeUnit
    unit = program._program[0]
    assert not any(type(item) is _Branching for item in program._program)
    names = {member[0] for member in unit.members}
    selectors = {member[0] for member in unit.members
                 if type(member[2]) is ModeSelectProcessor}
    for copy in range(4):
        assert f"select{copy}" in names and f"select{copy}" in selectors
        assert {f"s{copy}_{m}" for m in range(3)} <= names
    assert program.program_size == (47, 1)
    assert schedule.program_size == (47, 47)


def test_native_branches_shared_by_two_selectors_keep_one_output_view(monkeypatch, path):
    """A branch read by two selectors still owns one output buffer view; whichever
    selector picks it computes it, and both see the same bits as the schedule."""
    nodes = [
        observation("mode", 1), observation("time", 1),
        sampler("s0", "joint_position", 0, seed=0),
        sampler("hold", "joint_position", 0, seed=1),
        node("a", "proc-mode-select", slotModes=[10], passiveMode=0),
        node("b", "proc-mode-select", slotModes=[11], passiveMode=0),
        node("out", "proc-mux", channels=2),
    ]
    edges = [
        edge("time", "s0"), edge("time", "hold"),
        edge("mode", "a", 0, 0), edge("hold", "a", 0, 1), edge("s0", "a", 0, 2),
        edge("mode", "b", 0, 0), edge("hold", "b", 0, 1), edge("s0", "b", 0, 2),
        edge("a", "out", 0, 0), edge("b", "out", 0, 1),
    ]
    pair = compile_pair(nodes, edges, monkeypatch)
    program, schedule = pair
    if path == "loop":
        assert len(program._program) == 1 and type(program._program[0]) is _tape.TapeUnit
    for index, (mode, time) in enumerate([(10, 0.1), (11, 0.3), (10, 0.5), (0, 0.7), (11, 0.9)]):
        set_inputs(pair, mode, time)
        assert step_both(pair, index) == [None, None]
        assert outputs(program) == outputs(schedule), (index, mode)


def test_native_a_changed_hold_dimension_raises_inside_the_selector(monkeypatch):
    """A hold input that changes length after compile is rejected by the selector
    itself, exactly as the schedule rejects it."""
    nodes = [
        observation("mode", 1), observation("hold", 1), observation("time", 1),
        sampler("s0", "joint_position", 0, seed=0),
        node("select", "proc-mode-select", slotModes=[10], passiveMode=0),
        node("out", "proc-math", operation="add", value=0.0),
    ]
    edges = [
        edge("time", "s0"),
        edge("mode", "select", 0, 0), edge("hold", "select", 0, 1), edge("s0", "select", 0, 2),
        edge("select", "out"),
    ]
    pair = compile_pair(nodes, edges, monkeypatch)
    program, schedule = pair
    assert type(program._program[0]) is _tape.TapeUnit
    set_inputs(pair, 10, 0.2)
    for executor in pair:
        executor.get_processor("hold").output_buffers[0] = np.zeros(2, dtype=np.float32)
    errors = step_both(pair, 0)
    assert errors[0] == errors[1]
    assert "input dimensions changed after init" in errors[0][1]
    assert outputs(program) == outputs(schedule)


def test_native_only_the_selected_branch_runs_and_the_hold_branch_waits(monkeypatch, path):
    pair = compile_pair(*branch_graph(), monkeypatch)
    program, _schedule = pair
    set_inputs(pair, 10, 0.25)
    assert step_both(pair, 0) == [None, None]
    before = sampler_outputs(program)
    # Mode 12 picks s{copy}_2 at another time: every other sampler (hold included) keeps its bits.
    set_inputs(pair, 12, 0.75)
    assert step_both(pair, 1) == [None, None]
    after = sampler_outputs(program)
    for copy in range(4):
        assert np.array_equal(after[f"s{copy}_2"], before[f"s{copy}_2"]) is False
        for name in (f"h{copy}", f"s{copy}_0", f"s{copy}_1"):
            assert np.array_equal(after[name], before[name]), name
    # Passive mode (0) picks no branch: nothing moves and the selector emits zeros.
    set_inputs(pair, 0, 0.5)
    assert step_both(pair, 2) == [None, None]
    passive = sampler_outputs(program)
    for name, value in after.items():
        assert np.array_equal(passive[name], value), name
    for copy in range(4):
        np.testing.assert_array_equal(
            program.get_processor(f"select{copy}").output_buffers[0],
            np.zeros(1, dtype=np.float32),
        )
    # An unmatched non-passive mode (7) picks the hold branch and nothing else.
    set_inputs(pair, 7, 1.1)
    assert step_both(pair, 3) == [None, None]
    held = sampler_outputs(program)
    for copy in range(4):
        assert np.array_equal(held[f"h{copy}"], passive[f"h{copy}"]) is False
        for name in (f"s{copy}_0", f"s{copy}_1", f"s{copy}_2"):
            assert np.array_equal(held[name], passive[name]), name
        np.testing.assert_array_equal(
            program.get_processor(f"select{copy}").output_buffers[0],
            held[f"h{copy}"],
        )
    assert outputs(program) == outputs(_schedule)


def test_native_random_inputs_mode_switches_and_reset_match_the_schedule(monkeypatch, path):
    pair = compile_pair(*branch_graph(), monkeypatch)
    program, _schedule = pair
    rng = np.random.default_rng(11)
    failures = 0
    for index in range(240):
        feed(pair, rng, special=index % 4 == 3)
        with np.errstate(all="ignore"):
            errors = step_both(pair, index)
        assert errors[0] == errors[1], index
        failures += errors[0] is not None
        assert outputs(program) == outputs(_schedule), index
        if index % 80 == 79:
            for executor in pair:
                executor.reset()
            assert outputs(program) == outputs(_schedule)
    assert 0 < failures < 80


def test_native_every_mode_in_turn(monkeypatch, path):
    pair = compile_pair(*branch_graph(), monkeypatch)
    program, schedule = pair
    for index, mode in enumerate([0, 10, 11, 12, 7, -1, 10, 0, 12, 10.9, float("nan"), float("inf")]):
        for _ in range(3):
            set_inputs(pair, mode, 0.2 + 0.1 * index)
            assert step_both(pair, index) == [None, None]
            assert outputs(program) == outputs(schedule), (index, mode)


@pytest.mark.parametrize("node_id,values,message", [
    ("time", [np.nan], "motion-sample"), ("time", [np.inf], "motion-sample"),
    ("mode", [np.nan], None), ("mode", [np.inf], None),
])
def test_native_a_non_finite_input_raises_what_the_schedule_raises(
    monkeypatch, path, node_id, values, message,
):
    pair = compile_pair(*branch_graph(), monkeypatch)
    set_inputs(pair, 11, 0.4)
    for executor in pair:
        executor.get_processor(node_id).output_buffers[0][:] = np.float32(values)
    errors = step_both(pair, 0)
    assert errors[0] == errors[1]
    assert errors[0] is None if message is None else message in errors[0][1]
    assert outputs(pair[0]) == outputs(pair[1])


def test_native_a_failing_branch_raises_alike_and_later_state_stays(monkeypatch, path):
    pair = compile_pair(*branch_graph(), monkeypatch)
    program, schedule = pair
    set_inputs(pair, 10, 0.4)
    assert step_both(pair, 0) == [None, None]
    set_inputs(pair, 11, np.nan)
    errors = step_both(pair, 1)
    assert errors[0] == errors[1]
    assert "Node s0_1 (proc-motion-sample) compute failed" in errors[0][1]
    assert outputs(program) == outputs(schedule)
    # The failure happened before any later node: the histories did not move.
    steps = [executor.get_processor("history0")._step_count for executor in pair]
    assert steps[0] == steps[1]  # the loop counts in the processor's own counter
    set_inputs(pair, 12, 0.6)
    assert step_both(pair, 2) == [None, None]
    assert outputs(program) == outputs(schedule)


def test_native_a_replaced_compute_on_a_branch_or_selector_runs_after_reset(monkeypatch):
    pair = compile_pair(*branch_graph(), monkeypatch)
    program, schedule = pair
    unit = program._program[0]
    set_inputs(pair, 12, 0.3)
    assert step_both(pair, 0) == [None, None]
    for executor in pair:
        branch = executor.get_processor("s1_2")

        def seven(inputs, branch=branch, compute=branch.compute):
            compute(inputs)
            branch.output_buffers[0].fill(7.0)

        branch.compute = seven
        select = executor.get_processor("select1")

        def shifted(inputs, slot, select=select, compute=select.compute_selected):
            compute(inputs, slot)
            select.output_buffers[0][:] += 0.25

        select.compute_selected = shifted
    # The loop keeps to its rows until reset (the existing loop-member convention).
    set_inputs(pair, 12, 0.7)
    assert step_both(pair, 1) == [None, None]
    assert np.array_equal(program.get_processor("s1_2").output_buffers[0],
                          schedule.get_processor("s1_2").output_buffers[0]) is False
    for executor in pair:
        executor.reset()
    set_inputs(pair, 12, 0.9)
    assert step_both(pair, 2) == [None, None]
    assert outputs(program) == outputs(schedule)
    np.testing.assert_array_equal(program.get_processor("s1_2").output_buffers[0],
                                  np.full(1, 7.0, dtype=np.float32))
    np.testing.assert_array_equal(program.get_processor("select1").output_buffers[0],
                                  np.float32([7.25]))
    assert unit._checked and unit._replaced


def test_a_replacement_before_the_first_step_runs_at_once(monkeypatch):
    """A unit looks for a replaced method at its first step, so an early replacement falls back."""
    pair = compile_pair(*branch_graph(), monkeypatch)
    program, schedule = pair
    for executor in pair:
        branch = executor.get_processor("s1_2")

        def seven(inputs, branch=branch, compute=branch.compute):
            compute(inputs)
            branch.output_buffers[0].fill(7.0)

        branch.compute = seven
    set_inputs(pair, 12, 0.5)
    assert step_both(pair, 0) == [None, None]
    assert outputs(program) == outputs(schedule)
    np.testing.assert_array_equal(schedule.get_processor("s1_2").output_buffers[0],
                                  np.full(1, 7.0, dtype=np.float32))


def test_native_a_held_constant_branch_input_stays_held(monkeypatch):
    """A constant read by lowered branches stays on one buffer and fills once."""
    nodes = [
        observation("mode", 1),
        node("time", "obs-constant", values=[0.4], dim=1),
        sampler("s0", "joint_position", 0, seed=0),
        sampler("s1", "joint_position", 0, seed=1),
        sampler("hold", "joint_position", 0, seed=2),
        node("select", "proc-mode-select", slotModes=[10, 11], passiveMode=0),
        node("out", "proc-math", operation="add", value=0.0),
    ]
    edges = [
        edge("time", "s0"), edge("time", "s1"), edge("time", "hold"),
        edge("mode", "select", 0, 0), edge("hold", "select", 0, 1),
        edge("s0", "select", 0, 2), edge("s1", "select", 0, 3),
        edge("select", "out"),
    ]
    pair = compile_pair(nodes, edges, monkeypatch)
    program, schedule = pair
    assert type(program._program[0]) is _tape.TapeUnit
    context = {"model": None, "data": None, "parameters": None, "now_seconds": 0.0}
    for executor in pair:
        constant = executor.get_processor("time")
        assert constant._constant_hold and executor._held == [constant]
        for binding in executor.observation_bindings:
            if binding["nodeId"] == "time":
                fill_observation(binding, context)
    buffer = program.get_processor("time").output_buffers[0]
    for index, mode in enumerate([10, 11, 0, 10]):
        set_inputs(pair, mode, 0.0)
        assert step_both(pair, index) == [None, None]
        assert outputs(program) == outputs(schedule), (index, mode)
        assert program.get_processor("time").output_buffers[0] is buffer


def test_native_a_trace_a_reduced_schedule_and_reset_keep_their_paths(monkeypatch):
    nodes, edges = branch_graph()
    nodes.append(observation("spare", 1))
    pair = compile_pair(nodes, edges, monkeypatch)
    program, schedule = pair
    saved = program._program
    set_inputs(pair, 11, 0.4)
    trace = {}
    program.step(trace, Frame(0.02, 0.0, 0))
    schedule.step({}, Frame(0.02, 0.0, 0))
    assert outputs(program) == outputs(schedule)  # a trace computes every branch
    assert {"s0_0", "s0_1", "s0_2", "select0"} <= trace.keys()
    with program.available_metrics({"spare"}, [program.get_processor("joined")]):
        assert program._has_branches
        units = [item for item in program._program if type(item) is _tape.TapeUnit]
        assert units and all(step[0] != "spare" for unit in units for step in unit.members)
        # A reduced unit must still dispatch failures to the selected branch.
        set_inputs(pair, 11, np.nan)
        errors = step_both(pair, 1)
        assert errors[0] == errors[1] and "Node s0_1 (proc-motion-sample)" in errors[0][1]
        assert outputs(program) == outputs(schedule)
        set_inputs(pair, 12, 0.6)
        assert step_both(pair, 2) == [None, None]
        assert outputs(program) == outputs(schedule)
    assert program._program is saved
    for executor in pair:
        executor.reset()
    set_inputs(pair, 10, 0.8)
    assert step_both(pair, 3) == [None, None]
    assert outputs(program) == outputs(schedule)
