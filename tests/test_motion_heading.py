"""Exercise Motion.align_heading through a serialized controller and native replay."""

import numpy as np
import pytest

from botlab import Motion, open_headless
from botlab._project import load_project
from botlab._release import _compiled_plan
from botlab.control_plan import PLAN_FILE
from tests.conftest import MAIN

mujoco = pytest.importorskip("mujoco")

ROBOT = """<mujoco>
  <option gravity="0 0 0"/>
  <worldbody>
    <body name="base">
      <freejoint/>
      <geom type="sphere" size=".1"/>
      <body name="arm" pos="0 0 .2">
        <joint name="hinge"/>
        <geom type="sphere" size=".05"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor joint="hinge"/></actuator>
</mujoco>"""

DECLARATIONS = """\
from botlab import Motion, PolicyController, Robot, clock, concat, project

project("Heading", control_hz=50, physics_hz=200, parameters={
    "clip": {"default": 0, "options": [{"label": "A", "value": 0}, {"label": "B", "value": 1}]},
})
robot = Robot("assets/robot.xml", config={
    "actionDimension": 1, "jointQposOffset": 7, "jointQvelOffset": 6,
    "policyJointOrder": [0], "motorJointOrder": [0],
    "defaultJointPositions": [0.0], "actionScale": 1.0,
})
motion = Motion("assets/clip.npz")
"""

CONTROLLER = DECLARATIONS + """
def create_controller(sim):
    q = robot.imu(order=[0, 1, 2, 3])
    ref = motion.align_heading(to=q, root_body="pelvis", start_time=clock() + 0.5)
    # Cross a whole clip boundary every step, sampling the same lookahead.
    t = 1.0 + clock(unit="steps") * 1.5
    action = concat([
        ref.sample(t, channel="body_position", indices=[0, 1, 0], loop=True, preview=True),
        ref.sample(1.0, channel="body_quaternion", indices=["pelvis", "hand"]),
        ref.sample(0.5, channel="body_quaternion", indices=[1]),
        ref.sample(0.5, channel="body_linear_velocity", indices=[0]),
        ref.sample(0.5, channel="body_angular_velocity", indices=[1]),
        ref.sample(0.5, channel="joint_position", indices=[0]),
        ref.sample(0.5, channel="joint_velocity", indices=[0]),
        motion.sample(1.0, channel="body_position", indices=[0]),
    ]).action()
    return PolicyController(robot, control=action.at(0) * 0)
"""


def _quat(yaw, roll=0):
    a, b = np.deg2rad([yaw, roll]) / 2
    return [np.cos(a) * np.cos(b), np.cos(a) * np.sin(b),
            np.sin(a) * np.sin(b), np.sin(a) * np.cos(b)]


@pytest.fixture
def clip(tmp_path):
    (tmp_path / "controller.py").write_text(CONTROLLER)
    (tmp_path / "main.py").write_text(MAIN)
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "robot.xml").write_text(ROBOT)
    np.savez(
        assets / "clip.npz", fps=2, body_names=["hand", "pelvis"], dof_names=["hinge"],
        joint_pos=[[0.], [1.], [2.]], joint_vel=[[0.], [3.], [4.]],
        body_pos_w=[[[0., 0, 0], [0, 0, 0]], [[6, 4, 3], [5, 4, 2]], [[7, 6, 3], [6, 4, 2]]],
        body_quat_w=[[_quat(0), _quat(0)], [_quat(0), _quat(-60, 15)],
                     [_quat(10), _quat(-30, 20)]],
        body_lin_vel_w=[[[1., 2, 3], [0, 0, 0]]] * 3,
        body_ang_vel_w=[[[0., 0, 0], [3, 2, 1]]] * 3,
    )
    return tmp_path


def _step(run, yaw):
    physics = run.physics
    physics.data.qpos[3:7] = _quat(yaw, -10)
    mujoco.mj_forward(physics.model, physics.data)
    return run.step().action.copy()


def test_heading_shared_by_lookaheads_until_reset(clip):
    project = load_project(clip)
    (clip / PLAN_FILE).write_bytes(_compiled_plan(project)[1])
    nodes = project.compiled_plan["nodes"]
    assert sum(n["type"] == "proc-sample-hold" for n in nodes) == 1
    assert sum(n["data"]["preview"] for n in nodes if n["type"] == "proc-motion-sample") == 1

    with open_headless(clip) as run:
        run.reset()
        # The clip starts at 0.5 s, yaw -60°. A live yaw of 30° adds a
        # quarter-turn about (5, 4, 2), preserving the clip's subsequent turn.
        first = _step(run, 30)
        assert first == pytest.approx([
            3, 6, 3, 5, 5, 2, 3, 6, 3,
            *_quat(60, 20), *_quat(100), *_quat(30, 15),
            -2, 1, 3, -2, 3, 1, 1, 3, 7, 6, 3,
        ], abs=1e-5)
        assert _step(run, -150) == pytest.approx(first)
        run.reset()
        assert _step(run, -150)[:9] == pytest.approx([7, 2, 3, 5, 3, 2, 7, 2, 3], abs=1e-5)


def test_motion_switch_captures_the_new_clip_start(clip):
    # Both clips share a reset pose but start at different times in the bank.
    (clip / "controller.py").write_text(DECLARATIONS + """
def create_controller(sim):
    ref = motion.align_heading(to=robot.imu(order=[0, 1, 2, 3]), root_body=1,
                               start_time=robot.commands("clip") * 0.5)
    action = ref.sample(0.5, channel="body_quaternion", indices=[1]).action()
    return PolicyController(robot, control=action.at(0) * 0,
                            reset_on_change={"parameter": "clip", "motions": {0: motion, 1: motion}})
""")
    with open_headless(clip) as run:
        assert run.step().action == pytest.approx(_quat(-60, 15), abs=1e-5)
        run.set_parameter("clip", 1)
        assert run.step().action == pytest.approx(_quat(0, 15), abs=1e-5)
        run.set_parameter("clip", 0)
        assert run.step().action == pytest.approx(_quat(-60, 15), abs=1e-5)


def test_constant_heading_defaults_to_body_zero_at_time_zero(clip):
    (clip / "controller.py").write_text(DECLARATIONS + """
def create_controller(sim):
    ref = motion.align_heading(to=[0, 0, 0, 1])
    action = ref.sample(0.4, channel="body_position", indices=[0], interpolation="nearest").action()
    return PolicyController(robot, control=action.at(0) * 0)
""")
    with open_headless(clip) as run:
        assert run.step().action == pytest.approx([-6, -4, 3], abs=1e-5)


@pytest.mark.parametrize(("kwargs", "error"), [
    ({"to": [1, 0, 0]}, "4 values"),
    ({"to": [0, 0, 0, 0]}, "nonzero"),
    ({"to": [1, 0, 0, float("nan")]}, "non-finite"),
    ({"to": [1, 0, 0, 0], "root_body": -1}, "non-negative"),
    ({"to": [1, 0, 0, 0], "start_time": float("inf")}, "finite"),
])
def test_invalid_heading_inputs(kwargs, error):
    with pytest.raises(ValueError, match=error):
        Motion._from_id("clip").align_heading(**kwargs)
