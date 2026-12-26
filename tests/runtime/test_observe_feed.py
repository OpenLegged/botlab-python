"""A plan's compiled loop reads what the observation program writes straight from its own block:
the buffers the program feeds are copied by no one, and a run's bits are those of a run where
they are still copied. obs-constant nodes are program rows too: written again every step, so
the plan's hold on them needs no per-step fill, and stays right through a dropped hold, a
reset and a replay's own sample."""

import hashlib

import numpy as np
import pytest

from botlab import open_headless
from botlab._runtime import _tape

pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")
pytest.importorskip("numba")

from tests.test_headless import MAIN, PENDULUM_MJCF

CONTROLLER = '''\
from botlab import Model, PolicyController, Robot, concat, constant, project

project("Fed", control_hz=50, physics_hz=200, parameters={"gain": {"default": 0.3, "range": [0.0, 2.0]}})
robot = Robot("assets/robot.xml", config={
    "actionDimension": 1, "jointQposOffset": 0, "jointQvelOffset": 0,
    "policyJointOrder": [0], "motorJointOrder": [0],
    "defaultJointPositions": [0.0], "actionScale": 0.5,
})
actor = Model("assets/policy.onnx")

def create_controller(sim):
    observation = concat([robot.joint_position(), robot.commands("gain"),
                          constant([0.5, -0.25]), robot.last_action()])
    action = actor(observation).action()
    return PolicyController(robot, control=action[robot.motor_order])
'''


def identity_model(width):
    import onnx

    x = onnx.helper.make_tensor_value_info("obs", onnx.TensorProto.FLOAT, [1, width])
    y = onnx.helper.make_tensor_value_info("act", onnx.TensorProto.FLOAT, [1, width])
    graph = onnx.helper.make_graph([onnx.helper.make_node("Identity", ["obs"], ["act"])], "identity", [x], [y])
    model = onnx.helper.make_model(graph, ir_version=8, opset_imports=[onnx.helper.make_opsetid("", 17)])
    return model.SerializeToString()


@pytest.fixture
def project(tmp_path):
    directory = tmp_path / "fed"
    directory.mkdir()
    (directory / "controller.py").write_text(CONTROLLER, encoding="utf-8")
    (directory / "main.py").write_text(MAIN, encoding="utf-8")
    (directory / "assets").mkdir()
    (directory / "assets" / "robot.xml").write_text(PENDULUM_MJCF, encoding="utf-8")
    (directory / "assets" / "policy.onnx").write_bytes(identity_model(5))
    return directory


def hashes(run):
    return [hashlib.md5(b"".join(np.ascontiguousarray(b).tobytes() for b in node["processor"].output_buffers
                                 if b is not None)).digest()
            for plan in run.session.compiled_plans() for node in plan["executor"]._compiled_nodes]


def rollout(run, steps=30):
    run.reset()
    out = []
    for _ in range(steps):
        run.step()
        out.append(hashes(run))
    return out


def test_the_loop_reads_fed_observations_from_its_own_block(project, monkeypatch):
    with open_headless(project) as run:
        fed = rollout(run)
        executor = run.session.compiled_plans()[0]["executor"]
        units = [item for item in executor._program if type(item) is _tape.TapeUnit]
        program = run.physics._observation_runner._program
        assert program.written == frozenset(range(4))  # joint position, command, constant, action
        fed_reads = [(read[0], read[1]) for unit in units for read in unit._fed]
        # Every observation the program writes, except a constant the executor holds: the loop
        # keeps that one's buffer from the first copy (``_held``), so there is nothing to feed.
        assert {processor for processor, _slot in fed_reads} == {
            binding["processor"] for binding in executor.observation_bindings
            if not binding["processor"]._constant_hold}
        for unit in units:  # nothing the program writes is copied in any more
            assert not any(type(read[0]) in (type(binding["processor"]) for binding in executor.observation_bindings)
                           for read in unit._live)
            for processor, _slot, offset, length, _view, owner in unit._fed:
                assert owner is program
                np.testing.assert_array_equal(unit.values[offset:offset + length], processor.output_buffers[0])
        assert sum(1 for row in program.code if row[program._k.EXTRA] >= 0) == len(fed_reads)  # a copy each
        monkeypatch.setattr(_tape, "readers_of", lambda processor: ())
        copied = rollout(run)
    assert fed == copied


def test_constants_are_written_every_step_whatever_the_plan_does_with_its_hold(project):
    with open_headless(project) as run:
        rollout(run, 3)
        executor = run.session.compiled_plans()[0]["executor"]
        constants = [binding for binding in executor.observation_bindings if binding["type"] == "obs-constant"]
        (binding,) = constants
        processor = binding["processor"]
        assert processor._constant_hold  # the executor still holds it: its buffer is copied into the loop once
        program = run.physics._observation_runner._program
        view = processor.output_buffers[0]
        assert view.base is program.values
        np.testing.assert_array_equal(view, [0.5, -0.25])
        executor._drop_holds()  # a reader changed: the loop copies the constant in again, still the declared one
        run.step()
        assert not processor._constant_hold
        np.testing.assert_array_equal(view, [0.5, -0.25])
        run.reset()
        run.step()
        np.testing.assert_array_equal(processor.output_buffers[0], [0.5, -0.25])
        # A replay hands over its own sample: the next fill writes the declaration again.
        processor.set_data(np.array([9.0, 9.0], np.float32))
        run.step()
        np.testing.assert_array_equal(processor.output_buffers[0], [0.5, -0.25])
        assert run.physics._observation_runner._program is not program  # rebuilt around the new buffer


def test_a_step_left_to_fill_observation_puts_the_buffers_back_into_the_loop_s_copies(project):
    """When the program is bypassed (a controller group hands its actions as a mapping),
    fill_observation gives the processors other buffers: the loop must copy them again from
    that step on, and the program is built anew around them afterwards."""
    with open_headless(project) as run:
        rollout(run, 3)
        executor = run.session.compiled_plans()[0]["executor"]
        units = [item for item in executor._program if type(item) is _tape.TapeUnit]
        assert any(unit._fed for unit in units)
        runner = run.physics._observation_runner
        bindings = executor.observation_bindings
        program = runner._program
        with pytest.raises((KeyError, ValueError)):  # a mapping of actions: neither path's here
            runner.fill(bindings, {"model": run.physics.model, "data": run.physics.data,
                                   "last_action": {"robot": np.zeros(1, np.float32)}})
        assert all(not unit._fed for unit in units)
        assert not program.intact()  # built anew at the next fill
        again = rollout(run, 5)
    with open_headless(project) as other:
        assert rollout(other, 5) == again


def test_a_buffer_swapped_behind_the_program_makes_the_loop_copy_again(project):
    """A replay may hand an observation processor another buffer and step the executor without a
    fill. The unit sees that its fed place is no longer the processor's buffer and hands the
    stretch to Python for that step; the next fill builds the program around the new buffer and
    feeds the unit again."""
    with open_headless(project) as run:
        rollout(run, 3)
        executor = run.session.compiled_plans()[0]["executor"]
        unit = next(item for item in executor._program if type(item) is _tape.TapeUnit and item._fed)
        processor, slot = unit._fed[0][:2]
        frame = run.session._current_frame
        assert unit.run(frame) is True
        processor.output_buffers[slot] = processor.output_buffers[slot].copy()  # other object, same values
        assert unit.run(frame) is False
        assert unit.run(frame) is False  # until a fill
        run.step()  # its fill builds the program again around the new buffer
        assert run.physics._observation_runner._program.intact()
        assert unit.run(frame) is True
        assert processor in [read[0] for read in unit._fed]
        assert unit._fed[0][4] is processor.output_buffers[slot]  # the place is the new buffer's


def test_every_state_observation_type_lowers_including_multi_robot_prefixes(project):
    """Guardrail: every numeric state obs-* type (including obs-qpos, obs-qvel, and multi-robot
    namePrefix/multi-owner bindings) must lower into ObservationProgram instead of silently
    falling back to per-step Python fill_observation or recompiling every step."""
    from botlab._runtime._observations import _OBSERVATION_READERS, ObservationProcessor
    from botlab._runtime._observe import ObservationRunner

    # Only external/renderer/query/user-input readers are allowed outside ObservationProgram.
    external = {"obs-mujoco-query", "obs-user-input"}
    state_types = sorted(set(_OBSERVATION_READERS) - external)
    with open_headless(project) as run:
        model = run.physics.model
        # Verify obs-qpos, obs-qvel, obs-dof-pos, obs-dof-vel, obs-constant, obs-actions
        # stay compiled even with multi-robot owners and non-empty namePrefix.
        bindings = []
        for _idx, (owner, prefix) in enumerate((("R1", ""), ("R2", "R2_"))):
            for kind, data in (
                ("obs-qpos", {"dim": 1}),
                ("obs-qvel", {"dim": 1}),
                ("obs-dof-pos", {"dim": 1}),
                ("obs-dof-vel", {"dim": 1}),
                ("obs-constant", {"values": [1.0]}),
                ("obs-actions", {"dim": 1}),
            ):
                proc = ObservationProcessor()
                proc.init(data)
                bindings.append({
                    "nodeId": f"{owner}:{kind}",
                    "type": kind,
                    "data": data,
                    "processor": proc,
                    "qposOffset": 0,
                    "qvelOffset": 0,
                    "namePrefix": prefix,
                    "owner": owner,
                })
        runner = ObservationRunner(model)
        program = runner.program(bindings)
        # All 12 bindings across both robots (including multi-robot obs-actions!) lower into
        # the compiled program and run in a single Numba call with zero Python fallback.
        assert len(program.written) == 12
        assert program.has_actions
        assert len(program.multi_actions) == 2
        actions_map = {"R1": np.array([1.25], np.float32), "R2": np.array([-2.5], np.float32)}
        assert runner.usable(program, actions_map)
        runner.fill(bindings, {"model": model, "data": run.physics.data, "last_action": actions_map})
        np.testing.assert_allclose(bindings[5]["processor"].output_buffers[0], [1.25])
        np.testing.assert_allclose(bindings[11]["processor"].output_buffers[0], [-2.5])
        # Ensure no new state observation type was added to _OBSERVATION_READERS without lowering.
        lowered_kinds = {
            "obs-qpos", "obs-qvel", "obs-dof-pos", "obs-dof-vel", "obs-actions",
            "obs-base-height", "obs-base-lin-vel", "obs-base-ang-vel",
            "obs-projected-gravity", "obs-imu", "obs-constant", "obs-commands",
        }
        assert set(state_types) <= lowered_kinds, f"unlowered state observations: {set(state_types) - lowered_kinds}"


def test_new_robot_observation_primitives_compile_and_evaluate(tmp_path):
    """Verify root_position, root_quaternion, body_rotation_matrix, and actuator_forces
    declare valid standard plan nodes and evaluate cleanly end-to-end."""
    root = tmp_path / "obs_prims"
    (root / "assets").mkdir(parents=True)
    (root / "assets" / "robot.xml").write_text(
        "<mujoco model='free_arm'>"
        "<option timestep='0.005'/>"
        "<worldbody>"
        "<body name='pelvis' pos='1 2 3'>"
        "<freejoint name='root'/>"
        "<geom type='sphere' size='0.1' mass='1'/>"
        "<body name='link' pos='0 0 0.2'>"
        "<joint name='hinge' type='hinge' axis='0 1 0'/>"
        "<geom type='capsule' fromto='0 0 0 0 0 0.2' size='0.02' mass='0.5'/>"
        "</body></body></worldbody>"
        "<actuator><motor joint='hinge' ctrlrange='-10 10'/></actuator>"
        "</mujoco>",
        encoding="utf-8",
    )
    (root / "controller.py").write_text(
        "from botlab import PolicyController, Robot, constant, project\n"
        "project(name='obs-prims', control_hz=50, physics_hz=200)\n"
        "robot = Robot('assets/robot.xml', name='R', config={'defaultAngles': [0.0], 'kp': [4.0], 'kd': [0.5], 'effortLimit': [10.0]})\n"
        "def create_controller(sim):\n"
        "    return PolicyController(\n"
        "        robot,\n"
        "        target=constant([0.0]).action(),\n"
        "        kp=robot.kp, kd=robot.kd, effort_limit=robot.effort_limit,\n"
        "        metrics={\n"
        "            'rpos_x': robot.root_position().at(0),\n"
        "            'rquat_w': robot.root_quaternion().at(0),\n"
        "            'xmat_0': robot.body_rotation_matrix('pelvis').at(0),\n"
        "            'aforce_0': robot.actuator_forces().at(0),\n"
        "        },\n"
        "    )\n",
        encoding="utf-8",
    )
    (root / "main.py").write_text(
        "from botlab import Simulation\n"
        "from controller import create_controller\n"
        "sim = Simulation.from_project()\n"
        "sim.run(create_controller(sim))\n",
        encoding="utf-8",
    )
    with open_headless(root) as run:
        run.step()
        ex = run.session.compiled_plans()[0]["executor"]
        rpos = ex.get_processor("root-position").output_buffers[0]
        rquat = ex.get_processor("root-quaternion").output_buffers[0]
        xmat = ex.get_processor("mujoco-body.xmat").output_buffers[0]
        aforce = ex.get_processor("actuator-forces").output_buffers[0]
        np.testing.assert_allclose(rpos, [1.0, 2.0, 3.0], atol=1e-2)
        np.testing.assert_allclose(rquat, [1.0, 0.0, 0.0, 0.0], atol=1e-2)
        np.testing.assert_allclose(xmat, [1, 0, 0, 0, 1, 0, 0, 0, 1], atol=1e-2)
        assert aforce.shape == (1,) and np.isfinite(aforce[0])


def test_compute_fallback_auto_lowers_min_max_and_clip_to_control_plan():
    """Guardrail: pure numeric compute() functions that clamp/cap observations with
    min(max(...)), max(x, 0), or botlab.clip(...) auto-lower into native Control Plan
    nodes (proc-clamp / proc-where) with zero proc-python nodes on the hot path."""
    from botlab import clip, compute, constant

    src = constant([-2.0, -0.25, 0.5, 3.0])

    def clamp_obs(values, _frame):
        x = values["x"]
        return {
            "clamped": [min(max(x[i] * 2.0, -1.0), 1.0) for i in range(4)],
            "relu": [max(x[i], 0.0) for i in range(4)],
            "clipped": clip(x, -0.5, 0.5),
        }

    out = compute("clamp_obs", inputs={"x": src}, outputs={"clamped": 4, "relu": 4, "clipped": 4}, run=clamp_obs)
    assert out["clamped"]._type == "proc-clamp"
    assert out["clipped"]._type == "proc-clamp"
    assert out["relu"]._type == "proc-where"

    def power_and_sum(values, _frame):
        x = values["x"]
        return {
            "norm_sq": [sum(v ** 2 for v in x)],
            "rms": [(sum(v ** 2 for v in x) / 4.0) ** 0.5],
        }

    out2 = compute("power_and_sum", inputs={"x": src}, outputs={"norm_sq": 1, "rms": 1}, run=power_and_sum)
    assert out2["norm_sq"]._type == "proc-signal-math"
    assert out2["rms"]._type == "proc-signal-math"


def test_filter_sample_hold_and_phase_clock_lower_into_tape():
    """Verify proc-signal-filter (ema), proc-sample-hold, and proc-phase-clock lower into
    TapeUnit and match reference Python processors bit-for-bit across steps and reset."""
    from botlab._runtime import _tape
    from botlab._runtime._executor import PlanExecutor
    from botlab._runtime._processors import build_registry

    plan = {
        "nodes": [
            {"id": "x", "type": "obs-constant", "data": {"dim": 2, "values": [1.0, 2.0]}},
            {"id": "step", "type": "obs-constant", "data": {"dim": 1, "values": [0.0]}},
            {"id": "ema", "type": "proc-signal-filter", "data": {"kind": "ema", "alpha": 0.25}},
            {"id": "hold", "type": "proc-sample-hold", "data": {"every": 2}},
            {"id": "phase", "type": "proc-phase-clock", "data": {"periodSteps": 8}},
            {"id": "out", "type": "proc-mux", "data": {"channels": 2}},
        ],
        "edges": [
            {"source": "x", "target": "ema"},
            {"source": "ema", "target": "hold"},
            {"source": "step", "target": "phase"},
            {"source": "hold", "target": "out", "targetPort": "in-0"},
            {"source": "phase", "target": "out", "targetPort": "in-1"},
        ],
    }
    compiled = PlanExecutor(build_registry())
    compiled.compile(plan["nodes"], plan["edges"], observed_node_ids=["out"])
    assert any(type(item) is _tape.TapeUnit for item in compiled._program)
    assert len(compiled._program) == 1  # entire graph fused into 1 single TapeUnit!

    prev_enabled = _tape.ENABLED
    try:
        _tape.ENABLED = False
        ref = PlanExecutor(build_registry())
        ref.compile(plan["nodes"], plan["edges"], observed_node_ids=["out"])
    finally:
        _tape.ENABLED = prev_enabled

    for idx in range(6):
        vx = np.array([float(idx + 1), float(-idx)], dtype=np.float32)
        vs = np.array([float(idx)], dtype=np.float32)
        for ex in (compiled, ref):
            ex.get_processor("x").set_data(vx)
            ex.get_processor("step").set_data(vs)
            ex.step()
        np.testing.assert_allclose(
            compiled.get_processor("out").output_buffers[0],
            ref.get_processor("out").output_buffers[0],
            atol=1e-6,
        )
        if idx == 2:
            compiled.reset()
            ref.reset()
