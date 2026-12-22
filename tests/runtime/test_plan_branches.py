"""A plan with on-demand branches runs through the compiled loop (or the NumPy groups).

The selectors and the branch each picks stay with Python between the units; everything else is
compiled as in a plan without branches. Each case compiles the same graph twice, with the program
and as the schedule Python runs node by node (the path every branch plan took before), feeds both
the same inputs and compares every output buffer as raw bytes, the errors, and which branches ran.
"""

import numpy as np
import pytest

from botlab._runtime import _batch, _tape
from botlab._runtime._executor import PlanExecutor, _Branching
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


def test_a_trace_a_reduced_schedule_and_reset_keep_their_paths(monkeypatch):
    nodes, edges = branch_graph()
    nodes.append(observation("spare", 1))
    pair = compile_pair(nodes, edges, monkeypatch)
    program, schedule = pair
    rng = np.random.default_rng(8)
    feed(pair, rng, mode=11)
    trace = {}
    program.step(trace, Frame(0.02, 0.0, 0))
    schedule.step({}, Frame(0.02, 0.0, 0))
    assert outputs(pair[0]) == outputs(pair[1])  # a trace computes every branch
    assert {"s0_0", "s0_1", "s0_2", "select0"} <= trace.keys()
    saved = program._program
    with program.available_metrics({"spare"}, [program.get_processor("joined")]):
        assert program._program is None and program._has_branches
        feed(pair, rng, mode=12)
        assert step_both(pair, 1) == [None, None]
        assert outputs(pair[0]) == outputs(pair[1])
    assert program._program is saved
    for executor in pair:
        executor.reset()
    feed(pair, rng, mode=10)
    assert step_both(pair, 2) == [None, None]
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
