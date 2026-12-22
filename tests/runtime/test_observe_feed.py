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
