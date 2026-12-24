"""Apply the same resolved ranges to raw controls and position PD in MuJoCo."""

import mujoco
import numpy as np
import pytest

from botlab import open_headless
from botlab._runtime._physics import MujocoPhysics
from tests.conftest import MAIN
from tests.runtime.test_physics import DUAL_HINGE_XML, HINGE_XML, make_pd, robot_resource
from tests.runtime.test_physics_multirobot import _two_duck_physics


def physics(**limits):
    resource = robot_resource(jointNames=["hinge"], limits=limits)
    return MujocoPhysics.from_xml_string(HINGE_XML, mujoco, resources=[resource])


def test_project_resolves_default_budget_and_scalar_gains_in_both_sdk_and_plan(tmp_path):
    (tmp_path / "main.py").write_text(MAIN)
    (tmp_path / "robot.xml").write_text(HINGE_XML)
    (tmp_path / "config").mkdir()
    (tmp_path / "config/robot.preset.yaml").write_text("""
kind: robot
actionDimension: 1
jointNames: [hinge]
jointQposOffset: 0
jointQvelOffset: 0
kp: 10
kd: 0.7
limits:
  position: [-1, 1]
  velocity: [-2, 2]
  effort: [-0.1, 0.2]
  gains: {kp: [0, 10], kd: [0, 0.7]}
""")
    (tmp_path / "controller.py").write_text("""
from botlab import PolicyController, Robot, project, constant
project("Limits", control_hz=50, physics_hz=200)
robot = Robot("robot.xml", preset="config/robot.preset.yaml")
def create_controller(sim):
    assert list(robot.effort_limit) == [0.1]
    return PolicyController(robot, target=constant([-0.8]).action())
""")
    with open_headless(tmp_path) as run:
        assert "effortLimit" not in run.manifest["resources"][0]["config"]
        run.step()
        assert run.physics.data.ctrl[0] == -0.1


@pytest.mark.parametrize(("limits", "error"), [
    ({"position": [-0.3, 0.3]}, "position"),
    ({"velocity": [0.2, 1.0]}, "velocity"),
    ({"effort": [-2, 4]}, "effort"),
    ({"gains": {"kp": [0, 5]}}, "gains.kp"),
    ({"gains": {"kd": [0, 0.8]}}, "gains.kd"),
])
def test_invalid_pd_frame_is_rejected_before_advancing(limits, error):
    sim = physics(**limits)
    with pytest.raises(ValueError, match=f"limits.{error}"):
        sim.step_substeps(2, substep_pd=make_pd([0.5], [6], [1], [-3], [3]))
    assert sim.data.time == 0 and sim.data.ctrl[0] == 0


def test_disabling_reference_check_does_not_disable_effort_guard():
    sim = physics(position=[-1, 1], effort=[-3, 3])
    sim.set_pd_target_range_check(False)
    sim.step_substeps(1, substep_pd=make_pd([2], [10], [0], [-3], [3]))
    assert sim.data.ctrl[0] == 3
    with pytest.raises(ValueError, match="effort"):
        sim.step_substeps(1, ctrl=[3.01])
    assert sim.data.ctrl[0] == 3
    sim.set_pd_target_range_check(True)
    with pytest.raises(ValueError, match="position"):
        sim.step_substeps(1, substep_pd=make_pd([2], [10], [0], [-3], [3]))


def test_each_physics_step_limits_motor_torque_and_retains_braking():
    sim = physics(torqueSpeed={"hinge": {"max_effort": 3, "rated_speed": 2, "no_load_speed": 5}})
    seen = []

    def sample(_frame):
        seen.append(sim.data.ctrl[0])
        sim.data.qvel[0] = [2, -6, 6, 0][len(seen) - 1]

    sim.data.qvel[0] = 4
    sim.step_substeps(4, ctrl=[4], observer=sample)
    assert seen == [1, 3, 3, 0]
    sim.data.qvel[0] = -4
    sim.step_substeps(1, substep_pd=make_pd([-1], [10], [0], [-5], [5]))
    assert sim.data.ctrl[0] == -1
    sim.set_substep_limiter(lambda step: step.data.ctrl.fill(0.25))
    sim.step_substeps(1, ctrl=[4])
    assert sim.data.ctrl[0] == 0.25


@pytest.mark.parametrize("pd", [True, False])
def test_slew_uses_simulation_time_between_targets_and_reset_clears_history(pd):
    sim = physics(slew=2)

    def send(target):
        if pd:
            sim.step_substeps(10, substep_pd=make_pd([target], [2], [0], [-3], [3]))
        else:
            sim.step_substeps(10, ctrl=[target])

    send(0)
    send(0.04)
    with pytest.raises(ValueError, match="slew"):
        send(0.09)
    send(0.08)
    sim.reset()
    send(-1)


def test_swapped_actuators_keep_their_own_limits_and_require_correct_pd_indices():
    xml = DUAL_HINGE_XML.replace('joint="first_joint"', 'joint="swap"').replace(
        'joint="second_joint"', 'joint="first_joint"'
    ).replace('joint="swap"', 'joint="second_joint"')
    config = robot_resource(
        actionDimension=2, jointNames=["first_joint", "second_joint"],
        limits={"effort": {"first_joint": [-1, 1], "second_joint": [-5, 3]}},
    )
    sim = MujocoPhysics.from_xml_string(xml, mujoco, resources=[config])
    sim.step_substeps(1, ctrl=[2, 0])
    with pytest.raises(ValueError, match="first_joint"):
        sim.step_substeps(1, ctrl=[0, 2])
    pd = make_pd([0.1, 0.2], [10, 10], [0, 0], [-1, -3], [1, 3])
    with pytest.raises(ValueError, match="indices"):
        sim.step_substeps(1, substep_pd=pd)
    sim.reset()
    sim.step_substeps(1, substep_pd=dict(pd, ctrl_indices=[1, 0], qpos_indices=[0, 1], qvel_indices=[0, 1]))
    np.testing.assert_allclose(sim.data.ctrl, [2, 1])


def test_bad_joint_layout_and_indirect_actuator_rejected():
    config = robot_resource(jointNames=["other"], limits={"effort": [-3, 3]})
    with pytest.raises(ValueError, match="jointNames"):
        MujocoPhysics.from_xml_string(HINGE_XML, mujoco, resources=[config])
    config = robot_resource(jointNames=["hinge"], limits={"effort": [-3, 3]})
    with pytest.raises(ValueError, match="direct torque"):
        MujocoPhysics.from_xml_string(HINGE_XML.replace('gear="1"', 'gear="0"'), mujoco, resources=[config])


@pytest.mark.parametrize(("control", "error"), [
    ("robot.velocity_pd(constant([2]).action())", "velocity"),
    ("robot.velocity_pd(constant([0]).action(), kp=[3])", "gains.kp"),
    ("robot.velocity_pd(constant([0]).action(), effort_limit=[5])", "effort"),
    ("robot.effort_control(constant([5]).action())", "effort"),
    ("robot.effort_control(constant([0]).action(), effort_limit=[5])", "effort"),
])
def test_processor_rejects_invalid_inputs_before_clipping_to_torque(tmp_path, control, error):
    (tmp_path / "main.py").write_text(MAIN)
    (tmp_path / "robot.xml").write_text(HINGE_XML)
    (tmp_path / "controller.py").write_text("""
from botlab import PolicyController, Robot, project, constant
project("Speed", control_hz=50, physics_hz=200)
robot = Robot("robot.xml", config={
    "actionDimension": 1, "jointNames": ["hinge"], "jointQposOffset": 0, "jointQvelOffset": 0,
    "kp": 1, "limits": {"velocity": [-1, 1], "effort": [-4, 4], "gains": {"kp": [0, 2]}},
})
def create_controller(sim):
    return PolicyController(robot, control=CONTROL)
""".replace("CONTROL", control))
    with pytest.raises(ValueError, match=f"limits.{error}"):
        with open_headless(tmp_path) as run:
            try:
                run.step()
            finally:
                assert run.physics.data.time == 0


def test_each_robot_uses_its_own_limits_when_joint_names_match():
    scene = _two_duck_physics()
    resources = [
        dict(id=rid, kind="robot", config={
            "actionDimension": 1, "jointQposOffset": 7, "jointQvelOffset": 6,
            "jointNames": ["knee"], "limits": {"effort": bounds},
        })
        for rid, bounds in (("first", [-1, 1]), ("second", [-5, 5]))
    ]
    sim = MujocoPhysics(scene.model, scene.data, mujoco, resources=resources)
    sim.step_substeps(1, ctrl=[0, 3])
    with pytest.raises(ValueError, match="first.knee"):
        sim.step_substeps(1, ctrl=[3, 0])


def test_idle_and_external_disable_do_not_inject_a_nonzero_torque():
    sim = physics(effort=[1, 3])
    sim.step_substeps(1)
    assert sim.data.ctrl[0] == 0
    sim.set_substep_limiter(lambda step: step.data.ctrl.fill(0))
    sim.step_substeps(1, ctrl=[2])
    assert sim.data.ctrl[0] == 0
