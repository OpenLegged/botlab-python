"""An obs-constant node is filled once while nothing downstream writes into its buffer.

``PlanExecutor._hold_constants`` looks, at compile, at what reads a constant: when every
reader is a built-in processor running the ``compute`` of its class, directly or through
the pass-through nodes, ``fill_observation`` leaves the declared buffer in place. Any
other reader, a reset, a replay's ``set_data`` or a replaced ``compute`` has it hand out
a fresh copy again, exactly as before the hold existed.
"""

import numpy as np
import pytest

from botlab._runtime import _tape
from botlab._runtime._executor import (
    _PASS_THROUGH_READERS as PASS_THROUGH,
)
from botlab._runtime._executor import (
    _PROJECT_READERS as PROJECT,
)
from botlab._runtime._executor import (
    _READONLY_READERS as READONLY,
)
from botlab._runtime._executor import PlanExecutor
from botlab._runtime._observations import ObservationProcessor, fill_observation
from botlab._runtime._processors import _python as py
from botlab._runtime._processors import build_registry
from botlab.sdk._runtime_types import Frame
from tests.runtime.test_plan_batching import edge, node

CONTEXT = {"model": None, "data": None, "parameters": None, "now_seconds": 0.0}

# The constant feeds a pass-through node, a math node and a sink: all built-ins.
HELD_PLAN = (
    [
        node("k", "obs-constant", values=[1.0, 2.0, 3.0], dim=3),
        node("reroute", "proc-reroute"),
        node("math", "proc-math", operation="add", value=1.0),
        node("scope", "out-scope"),
    ],
    [edge("k", "reroute"), edge("reroute", "math"), edge("math", "scope")],
)


def compile_plan(nodes, edges, registry=None):
    executor = PlanExecutor(registry or build_registry())
    executor.compile(nodes, edges, observed_node_ids=[entry["id"] for entry in nodes])
    return executor


def fill(executor):
    for binding in executor.observation_bindings:
        fill_observation(binding, CONTEXT)


def frame(index):
    return Frame(0.02, index * 0.02, index)


def outputs(executor):
    return {
        compiled["id"]: [np.asarray(buffer).tobytes() for buffer in compiled["processor"].output_buffers]
        for compiled in executor._compiled_nodes
    }


def test_a_constant_read_by_builtin_nodes_keeps_one_buffer():
    executor = compile_plan(*HELD_PLAN)
    constant, reroute, math = (executor.get_processor(name) for name in ("k", "reroute", "math"))
    # The readers, through the pass-through node, are what made it safe.
    assert executor._held == [constant] and executor._held_readers == {reroute, math}
    assert constant._constant_hold
    fill(executor)
    first = constant.output_buffers[0]
    for index in range(4):
        assert constant.output_buffers[0] is first
        executor.step(frame=frame(index))
        np.testing.assert_array_equal(math.output_buffers[0], [2.0, 3.0, 4.0])
    # A reader that aliases its input hands out that very buffer.
    assert reroute.output_buffers[0] is first


@pytest.fixture(autouse=True)
def no_computations():
    py.clear_graph_computations()
    yield
    py.clear_graph_computations()


def compute_plan(via_reroute):
    """The constant reaches a ``compute()`` node, directly or through a pass-through node."""
    def scribble(inputs, step):
        inputs[0][:] = 99.0  # the project's code writes into what it was handed
        return [np.asarray(inputs[0])]

    py.register_graph_computation("scribble", scribble)
    nodes = [
        node("k", "obs-constant", values=[1.0, 2.0], dim=2),
        node("py", "proc-python", computation="scribble", inputNames=["x"], outputNames=["y"],
             outputDims=[2]),
        node("scope", "out-scope"),
    ]
    edges = [edge("py", "scope")]
    if via_reroute:
        nodes.insert(1, node("reroute", "proc-reroute"))
        edges += [edge("k", "reroute"), edge("reroute", "py")]
    else:
        edges.append(edge("k", "py"))
    return nodes, edges


@pytest.mark.parametrize("via_reroute", [False, True])
def test_a_constant_a_compute_node_reads_is_copied_at_every_fill(via_reroute):
    executor = compile_plan(*compute_plan(via_reroute))
    constant = executor.get_processor("k")
    assert executor._held is None and not constant._constant_hold
    buffers = []
    for index in range(4):
        fill(executor)
        buffers.append(constant.output_buffers[0])
        executor.step(frame=frame(index))
        # The project's code wrote into what it was handed; the next fill undoes it.
        np.testing.assert_array_equal(constant.output_buffers[0], [99.0, 99.0])
    assert len(set(map(id, buffers))) == 4
    fill(executor)
    np.testing.assert_array_equal(constant.output_buffers[0], [1.0, 2.0])


def test_a_constant_a_class_of_the_project_reads_is_copied_at_every_fill():
    class Scribbler:
        def __init__(self):
            self.output_buffers = [np.zeros(0, dtype=np.float32)]

        def init(self, config, input_dims):
            self.output_buffers = [np.zeros(input_dims[0], dtype=np.float32)]

        def compute(self, inputs):
            inputs[0][:] = -1.0
            self.output_buffers[0][:] = inputs[0]

    nodes = [node("k", "obs-constant", values=[1.0, 2.0], dim=2), node("own", "proc-own"),
             node("scope", "out-scope")]
    executor = compile_plan(nodes, [edge("k", "own"), edge("own", "scope")],
                            registry={**build_registry(), "proc-own": Scribbler})
    constant = executor.get_processor("k")
    assert executor._held is None
    buffers = []
    for index in range(3):
        fill(executor)
        buffers.append(constant.output_buffers[0])
        executor.step(frame=frame(index))
        np.testing.assert_array_equal(constant.output_buffers[0], [-1.0, -1.0])
    assert len(set(map(id, buffers))) == 3


def test_a_replay_sample_lasts_until_the_next_fill():
    executor = compile_plan(*HELD_PLAN)
    constant = executor.get_processor("k")
    fill(executor)
    declared = constant.output_buffers[0]
    # A replay replaces the buffer with its own sample (float32: another buffer).
    constant.set_data(np.float32([7.0, 7.0, 7.0]))
    executor.step(frame=frame(0))
    np.testing.assert_array_equal(executor.get_processor("math").output_buffers[0], [8.0] * 3)
    fill(executor)
    assert constant.output_buffers[0] is not declared
    np.testing.assert_array_equal(constant.output_buffers[0], [1.0, 2.0, 3.0])
    # ... or writes its sample into the buffer the node holds (float64: in place).
    held = constant.output_buffers[0]
    constant.set_data([5.0, 5.0, 5.0])
    assert constant.output_buffers[0] is held
    executor.step(frame=frame(1))
    np.testing.assert_array_equal(executor.get_processor("math").output_buffers[0], [6.0] * 3)
    fill(executor)
    assert constant.output_buffers[0] is not held
    np.testing.assert_array_equal(constant.output_buffers[0], [1.0, 2.0, 3.0])
    assert constant.output_buffers[0] is constant._constant_buffer
    # Held again from there.
    again = constant.output_buffers[0]
    fill(executor)
    assert constant.output_buffers[0] is again


def test_reset_fills_a_held_constant_again():
    executor = compile_plan(*HELD_PLAN)
    constant = executor.get_processor("k")
    fill(executor)
    first = constant.output_buffers[0]
    executor.step(frame=frame(0))
    executor.reset()
    fill(executor)
    assert constant.output_buffers[0] is not first
    assert constant._constant_hold and constant.output_buffers[0] is constant._constant_buffer


def test_a_reader_whose_compute_is_replaced_drops_the_hold():
    executor = compile_plan(*HELD_PLAN)
    constant, math = executor.get_processor("k"), executor.get_processor("math")
    fill(executor)
    first = constant.output_buffers[0]
    executor.step(frame=frame(0))
    original = math.compute
    # A replacement that writes into its input, set while the plan runs.
    math.compute = lambda inputs: (inputs[0].fill(-1.0), original(inputs))[1]
    fill(executor)
    assert constant.output_buffers[0] is first  # nothing has looked yet
    executor.step(frame=frame(1))
    assert executor._held is None and not constant._constant_hold
    np.testing.assert_array_equal(constant.output_buffers[0], [-1.0] * 3)  # written this step, as ever
    fill(executor)
    np.testing.assert_array_equal(constant.output_buffers[0], [1.0, 2.0, 3.0])
    second = constant.output_buffers[0]
    executor.step(frame=frame(2))
    fill(executor)
    assert constant.output_buffers[0] is not second  # a fresh copy at every fill again
    np.testing.assert_array_equal(constant.output_buffers[0], [1.0, 2.0, 3.0])


@pytest.mark.parametrize("patch", ["reader", "accessor"])
def test_a_wrapped_class_method_drops_the_hold(monkeypatch, patch):
    from botlab._runtime._processors._math import MathProcessor

    executor = compile_plan(*HELD_PLAN)
    constant = executor.get_processor("k")
    fill(executor)
    executor.step(frame=frame(0))
    first = constant.output_buffers[0]
    if patch == "reader":
        monkeypatch.setattr(MathProcessor, "compute", lambda self, inputs: self.output_buffers[0].fill(0.0))
    else:
        original = ObservationProcessor.set_data
        monkeypatch.setattr(ObservationProcessor, "set_data", lambda self, data: original(self, data))
    executor.step(frame=frame(1))
    assert executor._held is None and not constant._constant_hold
    fill(executor)
    assert constant.output_buffers[0] is not first


def test_an_accessor_replaced_on_the_instance_is_seen_at_reset():
    executor = compile_plan(*HELD_PLAN)
    constant = executor.get_processor("k")
    fill(executor)
    original = constant.set_output_data
    constant.set_output_data = lambda slot, data: original(slot, data)
    executor.step(frame=frame(0))
    assert executor._held == [constant]  # a step does not look at the held node itself
    executor.reset()
    assert executor._held is None
    buffers = []
    for index in (1, 2):
        fill(executor)
        buffers.append(constant.output_buffers[0])
        executor.step(frame=frame(index))
    assert len(set(map(id, buffers))) == 2


def test_every_builtin_processor_is_audited():
    """A new processor class has to be put on one side or the other before it compiles a plan."""
    builtins = set(build_registry().values())
    assert builtins == READONLY | PROJECT | set(PASS_THROUGH) | {ObservationProcessor}
    assert not READONLY & PROJECT
    assert set(_tape._LOWERINGS) <= READONLY


def test_held_and_copied_constants_give_the_same_bits(monkeypatch):
    """Steady steps, pushed samples, a reset: holding the constants changes no output."""
    nodes = [
        node("k", "obs-constant", values=[0.5, -1.25, 3.0], dim=3),
        node("k2", "obs-constant", values=[0.0, 4.0, -0.5], dim=3),
        node("clock", "proc-clock", unit="seconds"),
        node("pick", "proc-where"),
        node("scale", "proc-math", operation="multiply", value=2.0),
        node("add", "proc-vector-math", operation="add"),
        node("history", "proc-history", stackSize=3),
        node("sink", "out-scope"),
        node("drop", "out-scope"),
    ]
    edges = [
        edge("clock", "pick"), edge("k", "pick", 0, 1), edge("k2", "pick", 0, 2),
        edge("k", "scale"), edge("scale", "add", 0, 0), edge("k2", "add", 0, 1),
        edge("add", "history"), edge("history", "sink", 0, 0), edge("pick", "sink", 0, 1),
        edge("k", "drop"),
    ]
    held = compile_plan(nodes, edges)
    assert set(held._held) == {held.get_processor("k"), held.get_processor("k2")}
    monkeypatch.setattr(PlanExecutor, "_hold_constants", lambda self: None)
    copied = compile_plan(nodes, edges)
    assert copied._held is None
    rng = np.random.default_rng(11)
    for index in range(300):
        # A sample pushed straight into a slot, the way a driver feeds one, read as is.
        now = float(rng.uniform(0.0, 100.0))
        sample = rng.normal(size=3).astype(np.float32) if index % 7 == 3 else None
        for executor in (held, copied):
            if sample is None:
                fill(executor)
            else:
                executor.get_processor("k").output_buffers[0] = sample.copy()
                executor.get_processor("k2").output_buffers[0] = np.float32([-0.0, 250.5, 1e30])
            executor.step(frame=Frame(0.02, now, index))
            if index % 97 == 96:
                executor.reset()
        assert outputs(held) == outputs(copied), index
    fill(held)
    fill(copied)
    assert outputs(held) == outputs(copied)
    assert held.get_processor("k")._constant_hold and held.get_processor("k2")._constant_hold


def test_a_replaced_reader_cannot_revive_the_parent_hold():
    nodes = [
        node("k", "obs-constant", values=[1.0, 2.0, 3.0], dim=3),
        node("math", "proc-math", operation="add", value=1.0),
        node("scope", "out-scope"),
        node("spare", "obs-constant", values=[0.0], dim=1),
    ]
    executor = compile_plan(nodes, [edge("k", "math"), edge("math", "scope")])
    constant, math = executor.get_processor("k"), executor.get_processor("math")
    fill(executor)
    executor.step(frame=frame(0))
    assert constant._constant_hold
    with executor.available_metrics({"spare"}, []):
        fill(executor)
        executor.step(frame=frame(1))
        original = math.compute
        math.compute = lambda inputs: (inputs[0].fill(-1.0), original(inputs))[1]
    fill(executor)
    executor.step(frame=frame(2))
    assert not constant._constant_hold
    np.testing.assert_array_equal(constant.output_buffers[0], [-1.0] * 3)
    fill(executor)
    np.testing.assert_array_equal(constant.output_buffers[0], [1.0, 2.0, 3.0])
