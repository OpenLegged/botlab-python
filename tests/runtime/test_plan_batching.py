"""Batched execution of same-kind plan nodes matches the per-node executor bit for bit.

Every test compiles the same graph twice, once as the executor does by default
(grouped nodes) and once with grouping switched off, feeds both the same inputs
and compares every output buffer of every node as raw bytes.
"""

import numpy as np
import pytest

from botlab._runtime import _batch, _tape
from botlab._runtime._batch import _Unit
from botlab._runtime._executor import PlanExecutor
from botlab._runtime._processors import build_registry
from botlab.sdk._runtime_types import Frame

FRAMES, BODIES, DOFS = 40, 5, 6


@pytest.fixture(autouse=True)
def grouped_with_numpy(monkeypatch):
    """These tests cover the path without Numba. ``test_plan_tape`` covers the compiled loop."""
    monkeypatch.setattr(_tape, "ENABLED", False)


def node(node_id, node_type, **data):
    return {"id": node_id, "type": node_type, "data": data}


def edge(source, target, source_port=0, target_port=0):
    return {
        "id": f"{source}:{source_port}>{target}:{target_port}", "source": source, "target": target,
        "sourcePort": f"out-{source_port}", "targetPort": f"in-{target_port}",
    }


def motion_data(seed):
    rng = np.random.default_rng(seed)
    quaternions = rng.normal(size=(FRAMES, BODIES, 4))
    quaternions *= rng.uniform(0.5, 2.0, size=(FRAMES, BODIES, 1))  # not unit length
    return {
        "frame_count": FRAMES, "body_count": BODIES, "dof_count": DOFS, "fps": 50.0,
        "joint_position": rng.normal(size=FRAMES * DOFS).astype(np.float32),
        "joint_velocity": rng.normal(size=FRAMES * DOFS).astype(np.float32),
        "body_position": rng.normal(size=FRAMES * BODIES * 3).astype(np.float32),
        "body_quaternion": quaternions.astype(np.float32).reshape(-1),
        "body_linear_velocity": rng.normal(size=FRAMES * BODIES * 3).astype(np.float32),
        "body_angular_velocity": rng.normal(size=FRAMES * BODIES * 3).astype(np.float32),
    }


def observation(node_id, width):
    return node(node_id, "obs-dof-pos", outputDims=[width])


def sampler(node_id, channel, body, *, loop=False, seed=0, interpolation="nearest"):
    return node(
        node_id, "proc-motion-sample", motionSource={"kind": "url", "path": "m.npz"},
        motionData=motion_data(seed), channel=channel, indices=[body],
        interpolation=interpolation, loop=loop,
    )


def build_graph(copies=6, loops=True):
    """Time signals feed motion samplers; modes and conditions pick between them; spatial nodes follow."""
    nodes, edges = [observation("mode", 1)], []
    for index in range(copies):
        nodes.append(observation(f"time{index}", 1))
        nodes.append(node(f"affine{index}", "proc-math", operation="affine", scale=0.5 + index, offset=0.1 * index))
        edges.append(edge(f"time{index}", f"affine{index}"))
        nodes.append(node(f"later{index}", "proc-compare", operator="lt", value=0.7))
        edges.append(edge(f"affine{index}", f"later{index}"))
        nodes.append(node(f"cmp{index}", "proc-compare", operator="gte"))
        edges.append(edge(f"time{index}", f"cmp{index}", 0, 0))
        edges.append(edge("mode", f"cmp{index}", 0, 1))
        for name, channel, body in (
            ("pos", "body_position", 1), ("quat", "body_quaternion", 2), ("quat_b", "body_quaternion", 3),
            ("jp", "joint_position", 0), ("jv", "joint_velocity", 0),
        ):
            nodes.append(sampler(f"{name}{index}", channel, body, loop=loops and index % 3 == 2, seed=index % 2))
            edges.append(edge(f"affine{index}", f"{name}{index}"))
    for group in range(4):
        # A mode select per group of joint references; slot 2 / 3 hold two of the samplers.
        nodes.append(node(f"select{group}", "proc-mode-select", slotModes=[1, 2, 3], passiveMode=0))
        edges.append(edge("mode", f"select{group}", 0, 0))
        for slot, index in enumerate((0, 1, 2, 3)):
            edges.append(edge(f"jp{(index + group) % copies}", f"select{group}", 0, slot + 1))
    for index in range(copies):
        nodes.append(node(f"where{index}", "proc-where"))
        edges.append(edge(f"later{index}", f"where{index}", 0, 0))
        edges.append(edge(f"jp{index}", f"where{index}", 0, 1))
        edges.append(edge(f"jv{index}", f"where{index}", 0, 2))
        nodes.append(node(f"rel_q{index}", "proc-spatial-math", operation="relative_quaternion"))
        edges.append(edge(f"quat{index}", f"rel_q{index}", 0, 0))
        edges.append(edge(f"quat_b{index}", f"rel_q{index}", 0, 1))
        nodes.append(node(f"tn{index}", "proc-spatial-math", operation="quat_to_tangent_normal"))
        edges.append(edge(f"rel_q{index}", f"tn{index}"))
        nodes.append(observation(f"origin{index}", 3))
        nodes.append(node(f"rel_p{index}", "proc-spatial-math", operation="relative_position"))
        edges.append(edge(f"pos{index}", f"rel_p{index}", 0, 0))
        edges.append(edge(f"origin{index}", f"rel_p{index}", 0, 1))
        edges.append(edge(f"quat{index}", f"rel_p{index}", 0, 2))
        nodes.append(node(f"rot{index}", "proc-spatial-math", operation="quat_rotate_inverse"))
        edges.append(edge(f"quat_b{index}", f"rot{index}", 0, 0))
        edges.append(edge(f"pos{index}", f"rot{index}", 0, 1))
        nodes.append(node(f"vec{index}", "proc-vector-math", operation="add" if index < 4 else "divide"))
        edges.append(edge(f"rel_p{index}", f"vec{index}", 0, 0))
        edges.append(edge(f"rot{index}", f"vec{index}", 0, 1))
    return nodes, edges


def compile_pair(nodes, edges, monkeypatch):
    batched = PlanExecutor(build_registry())
    observed = [entry["id"] for entry in nodes]
    batched.compile(nodes, edges, observed_node_ids=observed)
    with monkeypatch.context() as patch:
        patch.setattr(_batch, "ENABLED", False)
        reference = PlanExecutor(build_registry())
        reference.compile(nodes, edges, observed_node_ids=observed)
    assert batched._program is not None and reference._program is None
    return batched, reference


def observation_ids(executor):
    return [binding["nodeId"] for binding in executor.observation_bindings]


def feed(executors, rng, scale=1.0, overrides=None):
    for node_id in observation_ids(executors[0]):
        width = len(executors[0].get_processor(node_id).output_buffers[0])
        values = (rng.normal(size=width) * scale).astype(np.float32)
        if node_id.startswith("time"):
            values = rng.uniform(-0.2, 1.4, size=width).astype(np.float32)
        if node_id == "mode":
            values = np.array([float(rng.integers(-1, 5))], dtype=np.float32)
        if overrides and node_id in overrides:
            values = np.asarray(overrides[node_id], dtype=np.float32)
        for executor in executors:
            executor.get_processor(node_id).output_buffers[0][:] = values


def outputs(executor):
    return {
        compiled["id"]: [np.array(buffer, copy=True).tobytes() for buffer in compiled["processor"].output_buffers]
        for compiled in executor._compiled_nodes
    }


def step_both(executors, index):
    frame = Frame(0.02, 0.02 * index, index)
    errors = []
    for executor in executors:
        try:
            executor.step(None, frame)
            errors.append(None)
        except Exception as error:  # compared below, not swallowed
            errors.append((type(error), str(error)))
    return errors


def test_grouping_shrinks_the_number_of_calls(monkeypatch):
    nodes, edges = build_graph()
    batched, reference = compile_pair(nodes, edges, monkeypatch)
    total, calls = batched.program_size
    assert total == len(batched._steps) and calls < total * 0.6
    assert reference.program_size == (total, total)
    kinds = {type(item).__name__ for item in batched._program if not isinstance(item, tuple)}
    assert {"_MotionUnit", "_SpatialUnit", "_WhereUnit", "_ModeSelectUnit", "_AffineUnit",
            "_VectorMathUnit", "_CompareUnit"} <= kinds


@pytest.mark.parametrize("scale,loops", [(1.0, True), (1e-3, True), (1e3, True), (1.0, False), (1e3, False)])
def test_random_inputs_match_node_by_node(monkeypatch, scale, loops):
    nodes, edges = build_graph(loops=loops)
    pair = compile_pair(nodes, edges, monkeypatch)
    rng = np.random.default_rng(7)
    for index in range(150):
        feed(pair, rng, scale)
        errors = step_both(pair, index)
        assert errors[0] == errors[1]
        if errors[0] is None:
            assert outputs(pair[0]) == outputs(pair[1]), index


@pytest.mark.parametrize("loops", [True, False])
def test_motion_past_both_ends_and_looping(monkeypatch, loops):
    nodes, edges = build_graph(loops=loops)
    pair = compile_pair(nodes, edges, monkeypatch)
    rng = np.random.default_rng(3)
    for index, time_value in enumerate([-100.0, -0.01, 0.0, 0.0099, 0.01, 0.78, 0.79, 0.8, 5.0, 1e6, -1e6]):
        overrides = {f"time{copy}": [time_value] for copy in range(6)}
        feed(pair, rng, overrides=overrides)
        assert step_both(pair, index) == [None, None]
        assert outputs(pair[0]) == outputs(pair[1]), time_value


@pytest.mark.parametrize("node_id,values,message", [
    ("time0", [np.nan], "left input must be finite"),
    ("time1", [np.inf], "left input must be finite"),
    ("origin1", [0.0, np.nan, 0.0], "origin must contain finite numbers"),
])
def test_invalid_inputs_raise_what_the_nodes_raise(monkeypatch, node_id, values, message):
    nodes, edges = build_graph()
    pair = compile_pair(nodes, edges, monkeypatch)
    rng = np.random.default_rng(11)
    feed(pair, rng)
    assert step_both(pair, 0) == [None, None]
    feed(pair, rng, overrides={node_id: values})
    errors = step_both(pair, 1)
    assert errors[0] is not None and errors[0] == errors[1]
    assert message in errors[0][1]
    # The graph keeps working after the rejected step.
    feed(pair, rng)
    assert step_both(pair, 2) == [None, None]
    assert outputs(pair[0]) == outputs(pair[1])


def test_a_zero_quaternion_and_a_nan_signal_raise_alike(monkeypatch):
    nodes, edges = build_graph()
    nodes = [dict(entry) for entry in nodes] + [
        observation("raw_q", 4), node("raw_q_to_matrix", "proc-spatial-math", operation="quat_to_matrix"),
    ]
    edges = edges + [edge("raw_q", "raw_q_to_matrix")]
    for copy in range(1, 6):
        nodes.append(node(f"raw_q_to_matrix{copy}", "proc-spatial-math", operation="quat_to_matrix"))
        edges.append(edge("raw_q", f"raw_q_to_matrix{copy}"))
    pair = compile_pair(nodes, edges, monkeypatch)
    rng = np.random.default_rng(5)
    feed(pair, rng)
    assert step_both(pair, 0) == [None, None]
    feed(pair, rng, overrides={"raw_q": [0.0, 0.0, 0.0, 0.0]})
    errors = step_both(pair, 1)
    assert errors[0] is not None and errors[0] == errors[1]
    assert "must not contain a zero quaternion" in errors[0][1]
    feed(pair, rng, overrides={"mode": [np.nan]})
    errors = step_both(pair, 2)
    assert errors[0] is not None and errors[0] == errors[1]
    assert "must be a finite scalar" in errors[0][1]


def test_a_condition_that_is_not_finite_raises_like_where(monkeypatch):
    nodes, edges = build_graph()
    nodes = nodes + [observation("flag", 1)]
    for copy in range(5):
        nodes.append(node(f"flagged{copy}", "proc-where"))
        edges += [edge("flag", f"flagged{copy}", 0, 0), edge("jp0", f"flagged{copy}", 0, 1), edge("jv0", f"flagged{copy}", 0, 2)]
    pair = compile_pair(nodes, edges, monkeypatch)
    rng = np.random.default_rng(2)
    feed(pair, rng, overrides={"flag": [np.nan]})
    errors = step_both(pair, 0)
    assert errors[0] is not None and errors[0] == errors[1]
    assert "condition input must be a finite scalar" in errors[0][1]


def test_dependent_nodes_are_never_in_one_unit(monkeypatch):
    nodes = [observation("x", 1)]
    edges = []
    previous = "x"
    for index in range(8):
        nodes.append(node(f"chain{index}", "proc-math", operation="affine", scale=1.5, offset=0.25))
        edges.append(edge(previous, f"chain{index}"))
        previous = f"chain{index}"
    for index in range(5):  # same kind and level: these do group
        nodes.append(node(f"side{index}", "proc-math", operation="affine", scale=2.0 + index, offset=-1.0))
        edges.append(edge("x", f"side{index}"))
    batched, reference = compile_pair(nodes, edges, monkeypatch)
    units = [item for item in batched._program if isinstance(item, _Unit)]
    member_sets = [{member[0] for member in unit.members} for unit in units]
    assert any({f"side{index}" for index in range(5)} <= members for members in member_sets)
    assert all(len(members & {f"chain{index}" for index in range(8)}) <= 1 for members in member_sets)
    rng = np.random.default_rng(0)
    for index in range(20):
        feed((batched, reference), rng)
        step_both((batched, reference), index)
        assert outputs(batched) == outputs(reference)


def test_reset_gives_the_same_results_again(monkeypatch):
    nodes, edges = build_graph()
    pair = compile_pair(nodes, edges, monkeypatch)
    seen = []
    for _ in range(2):
        rng = np.random.default_rng(4)
        for executor in pair:
            executor.reset()
        for index in range(20):
            feed(pair, rng)
            step_both(pair, index)
        seen.append(outputs(pair[0]))
        assert seen[-1] == outputs(pair[1])
    assert seen[0] == seen[1]


def test_a_trace_runs_the_nodes_and_an_empty_schedule_has_no_program(monkeypatch):
    nodes, edges = build_graph()
    pair = compile_pair(nodes, edges, monkeypatch)
    rng = np.random.default_rng(9)
    feed(pair, rng)
    trace = {}
    pair[0].step(trace, Frame(0.02, 0.0, 0))
    pair[1].step(None, Frame(0.02, 0.0, 0))
    assert outputs(pair[0]) == outputs(pair[1])
    assert "rel_q0" in trace and "rel_q0_in-0" in trace
    with pair[0].available_metrics({"origin0"}, []):
        assert pair[0]._program is None
        assert pair[0].program_size == (0, 0)
    assert pair[0]._program is not None


def test_reduced_groups_keep_motion_and_arithmetic_outputs(monkeypatch):
    pair = compile_pair(*build_graph(), monkeypatch)
    batched, reference = pair
    rng = np.random.default_rng(19)
    saved = batched._program
    buffers = {name: batched.get_processor(name).output_buffers[0] for name in ("affine1", "pos1", "rel_p1")}

    def advance(index):
        feed(pair, rng)
        assert step_both(pair, index) == [None, None]
        assert outputs(batched) == outputs(reference)

    def reduced(executor):
        return executor.available_metrics({"origin0"}, [executor.get_processor(f"vec{i}") for i in range(6)])

    advance(0)
    with reduced(batched):
        assert "origin0" not in observation_ids(batched)
        assert "vec0" not in {step.node_id for step in batched.description.steps}
        assert any(isinstance(item, _batch._MotionUnit) for item in batched._program)
        assert any(isinstance(item, _batch._AffineUnit) for item in batched._program)
        assert outputs(batched) == outputs(reference)  # entering must preserve the previous sample
        with monkeypatch.context() as patch:
            patch.setattr(_batch, "ENABLED", False)
            with reduced(reference):
                assert reference._program is None
                advance(1)
                advance(2)
    assert batched._program is saved
    assert all(batched.get_processor(name).output_buffers[0] is buffer for name, buffer in buffers.items())
    assert outputs(batched) == outputs(reference)
    advance(3)


def test_a_replaced_compute_is_honoured(monkeypatch):
    nodes, edges = build_graph()
    pair = compile_pair(nodes, edges, monkeypatch)
    calls = []
    victim = pair[0].get_processor("quat2")
    original = victim.compute
    victim.compute = lambda inputs: (calls.append(1), original(inputs))[1]
    rng = np.random.default_rng(1)
    feed(pair, rng)
    assert step_both(pair, 0) == [None, None]
    assert calls and outputs(pair[0]) == outputs(pair[1])


def test_dispose_drops_the_program(monkeypatch):
    nodes, edges = build_graph()
    batched, _ = compile_pair(nodes, edges, monkeypatch)
    batched.dispose()
    assert batched._program is None and batched.program_size == (0, 0)


def test_python_scalar_and_batch_spatial_paths_agree_per_operation(monkeypatch):
    operations = (
        "quat_multiply", "quat_inverse", "quat_rotate", "quat_rotate_inverse", "quat_to_matrix",
        "quat_to_rotation6d", "quat_to_tangent_normal", "relative_position", "relative_quaternion",
    )
    widths = {"quat_rotate": (4, 3), "quat_rotate_inverse": (4, 3), "relative_position": (3, 3, 4),
              "quat_multiply": (4, 4), "relative_quaternion": (4, 4)}
    for operation in operations:
        slots = widths.get(operation, (4,))
        nodes, edges = [], []
        for slot, width in enumerate(slots):
            nodes.append(observation(f"in{slot}", width))
        for copy in range(6):
            nodes.append(node(f"op{copy}", "proc-spatial-math", operation=operation))
            for slot in range(len(slots)):
                edges.append(edge(f"in{slot}", f"op{copy}", 0, slot))
        pair = compile_pair(nodes, edges, monkeypatch)
        rng = np.random.default_rng(13)
        for index in range(60):
            feed(pair, rng, scale=float(rng.choice([1e-4, 1.0, 50.0])))
            assert step_both(pair, index) == [None, None]
            assert outputs(pair[0]) == outputs(pair[1]), operation
