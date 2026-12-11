"""Cameras through the real runtime: custom controllers, plans, a robot group
and ``botlab build``.

The frames a controller sees are checked against the independent analytic ray
cast of ``camera_reference`` on the same scene. Rendering needs MuJoCo
offscreen GL (``MUJOCO_GL=egl``); those tests are skipped, with the reason,
where none can be opened. The packaging tests need no GL.
"""

import math
import sys

import numpy as np
import pytest

from botlab import open_headless
from botlab._errors import BotLabError
from tests.runtime import camera_reference as ref

ROBOT_PRESET = """\
kind: robot
label: Camera probe robot
sourceType: url
autoActuators: false
actionDimension: 3
jointQposOffset: 7
jointQvelOffset: 6
policyJointOrder: [0, 1, 2]
motorJointOrder: [0, 1, 2]
actionScale: 1
defaultJointPositions: [0, 0, 0]
initialQpos: [0, 0, 0.4, 1, 0, 0, 0, 0, 0, 0]
initialQvel: [0, 0, 0, 0, 0, 0, 0, 0, 0]
"""
MOUNT_YAML = """\
kind: sensor
targetKind: body
target: probe
cameraOffsetFrame: body
rayAlignment: body
near: 0.03
far: 12
cameraOffset: [0.18, 0, 0.12]
cameraRotationMode: xyaxes
cameraXyaxes: [0, -1, 0, 0, 0, 1]
"""
SEMANTIC_PRESET = MOUNT_YAML + """\
outputMode: semantic
width: 64
height: 48
fov: 65
semanticClasses:
  - {id: 1, name: green, geoms: [green_marker]}
  - {id: 2, name: red, geoms: [red_marker]}
  - {id: 3, name: blue, geoms: [blue_marker]}
  - {id: 4, name: floor, geoms: [floor]}
  - {id: 200, name: robot, bodyTrees: [base]}
"""
THERMAL_PRESET = MOUNT_YAML + """\
outputMode: thermal
width: 96
height: 48
projection: equirectangular
projectionFaceSize: 128
thermalBackground: -20
thermalAmbient: 22
thermalSources:
  - {temperature: 36.5, bodyTrees: [base]}
  - {temperature: 75, geoms: [red_marker]}
"""
GIMBAL_PRESET = SEMANTIC_PRESET + """\
gimbal:
  pan:  {parameter: camera_pan, range: [-170, 170], maxRate: 120}
  tilt: {parameter: camera_tilt, range: [-30, 60], maxRate: 90}
  stabilize: true
"""
# A depth camera with a seeded noise stream: the stream is re-anchored by a reset.
NOISY_PRESET = MOUNT_YAML + """\
outputMode: depth
width: 64
height: 48
fov: 65
depthScale: 12
depthNoiseStd: 0.05
depthNoiseSeed: 1
"""
MAIN = (
    "from botlab import Simulation\n"
    "from controller import create_controller\n"
    "\n"
    "sim = Simulation.from_project()\n"
    "sim.run(create_controller(sim))\n"
)
PAN_DECLARATION = '"camera_pan": {"default": 23.73, "range": [-170.0, 170.0], "step": 0.01},'
PROJECT = (
    "from botlab import project\n"
    "\n"
    'project("Cam probe", control_hz=50, physics_hz=200, parameters={\n'
    f"    {PAN_DECLARATION}\n"
    '    "camera_tilt": {"default": 10.0, "range": [-30.0, 60.0], "step": 0.01},\n'
    "})\n"
    "\n"
    "from botlab import Robot, Sensor\n"
    "\n"
    'robot = Robot("assets/robot/scene.xml", preset="robot.preset.yaml", name="probe")\n'
    'semantic = Sensor(robot, preset="semantic.preset.yaml", name="semantic")\n'
    'thermal = Sensor(robot, preset="thermal.preset.yaml", name="thermal")\n'
    'gimbal = Sensor(robot, preset="gimbal.preset.yaml", name="gimbal")\n'
)

# A custom controller that records what observe() hands it on every step.
OBSERVE_CONTROLLER = PROJECT + """from botlab import Controller

RECORDED = []


class Observe(Controller):
    def __init__(self, robot, sim):
        super().__init__(robot)
        self._sim = sim

    def step(self, observation, frame):
        RECORDED.append((semantic.observe(), thermal.observe(), gimbal.observe()))
        return [0.0, 0.0, 0.0]


def create_controller(sim):
    return Observe(robot, sim)
"""

# The cameras feed the plan, scaled to a zero control so the probe stands
# still and the frames can be compared with the ray cast of the scene at rest.
PLAN_CONTROLLER = PROJECT + """\
from botlab import PolicyController, concat, take

classes = semantic.semantic(max_age=2)
angles = gimbal.gimbal_angles()

control = 0.0 * concat([classes.at(0), take(angles, [0, 1])])


def create_controller(sim):
    return PolicyController(robot, control=control.action())
"""

GROUP_CONTROLLER = PROJECT + """\
from botlab import PolicyController, PositionController, Robot, Sensor, concat, take

# Spawned behind the first probe's camera, which looks forward: the ray cast
# of the reference scene then still describes what that camera sees.
second = Robot("assets/robot/probe.xml", preset="robot.preset.yaml", name="second",
               config={"spawnPosition": [-3.0, 0.0, 0.4]})
camera = Sensor(robot, preset="semantic.preset.yaml", name="head camera")
control = 0.0 * concat([take(camera.semantic(), [0, 1, 2])])


def create_controller(sim):
    return [
        PolicyController(robot, control=control.action()),
        PositionController(second, kp=5.0, kd=1.0, effort_limit=10.0),
    ]
"""


def write_project(directory, controller, scene=ref.SCENE_XML):
    robot_dir = directory / "assets" / "robot"
    robot_dir.mkdir(parents=True)
    robot_dir.joinpath("scene.xml").write_text(scene, encoding="utf-8")
    robot_dir.joinpath("probe.xml").write_text(PROBE_XML, encoding="utf-8")
    directory.joinpath("robot.preset.yaml").write_text(ROBOT_PRESET, encoding="utf-8")
    directory.joinpath("semantic.preset.yaml").write_text(SEMANTIC_PRESET, encoding="utf-8")
    directory.joinpath("thermal.preset.yaml").write_text(THERMAL_PRESET, encoding="utf-8")
    directory.joinpath("gimbal.preset.yaml").write_text(GIMBAL_PRESET, encoding="utf-8")
    directory.joinpath("noisy.preset.yaml").write_text(NOISY_PRESET, encoding="utf-8")
    directory.joinpath("controller.py").write_text(controller, encoding="utf-8")
    directory.joinpath("main.py").write_text(MAIN, encoding="utf-8")
    return directory


@pytest.fixture()
def camera_project(tmp_path):
    return write_project(tmp_path, OBSERVE_CONTROLLER)


@pytest.fixture()
def require_gl():
    if not ref.gl_available():
        pytest.skip("MuJoCo offscreen rendering is unavailable here; set MUJOCO_GL=egl")


def assert_frame_is_ray_cast(frame, rays, pan=0.0, tilt=0.0):
    """Class ids exact away from object edges."""
    frame = np.asarray(frame, dtype=np.float32)
    expected, _depth = ref.cast(ref.gimbal_rays(rays, pan, tilt))
    away = ~ref.edge_band(expected)
    wrong = int((frame.reshape(expected.shape)[away] != expected[away]).sum())
    assert wrong == 0, f"{wrong} pixels away from object edges carry another label"


def bindings_of(executor, resource_id):
    return [
        binding for binding in executor.observation_bindings
        if binding["type"] == "obs-camera" and binding["data"].get("resourceId") == resource_id
    ]


def camera_binding(run, resource_id):
    bindings = bindings_of(run.session._executor, resource_id)
    assert len(bindings) == 1, resource_id
    return bindings[0]


# ---------------------------------------------------------------------------
# a custom controller: observe() on every kind of camera
# ---------------------------------------------------------------------------


def test_a_custom_controller_observes_semantic_thermal_and_gimbal_cameras(camera_project, require_gl):
    with open_headless(camera_project) as run:
        run.steps(60)
        run.set_parameter("camera_pan", -40.0)
        run.set_parameter("camera_tilt", 20.0)
        run.steps(60)
        recorded = sys.modules["controller"].RECORDED

    assert len(recorded) == 120
    first, last = recorded[0], recorded[-1]
    # A single-channel camera needs no channel argument. The frame age is
    # always 0 (rendering is synchronous) and the sequence counts the steps.
    assert (first[0]["shape"], first[0]["age_steps"], first[0]["sequence"]) == ([48, 64], 0, 1)
    assert last[0]["sequence"] == 120
    assert_frame_is_ray_cast(last[0]["data"], ref.fov_rays(64, 48, 65))   # this camera does not move

    # Thermal: degrees Celsius on a panorama, with the robot at its own temperature.
    assert last[1]["shape"] == [48, 96]
    heat = np.asarray(last[1]["data"], dtype=np.float32).reshape(48, 96)
    assert set(np.unique(heat)) == {-20.0, 22.0, 36.5, 75.0}

    # The gimbal camera turned to the parameter values of the current control
    # step: both targets are reached within a second at 120 and 90 degrees per second.
    assert_frame_is_ray_cast(last[2]["data"], ref.fov_rays(64, 48, 65), pan=-40.0, tilt=20.0)


def test_observe_accepts_the_channel_name_of_a_single_channel_camera(tmp_path, require_gl):
    controller = OBSERVE_CONTROLLER.replace(
        "RECORDED.append((semantic.observe(), thermal.observe(), gimbal.observe()))",
        'RECORDED.append((semantic.observe(channel="semantic"), thermal.observe(channel="thermal"), gimbal.observe()))',
    )
    with open_headless(write_project(tmp_path, controller)) as run:
        run.steps(2)
        recorded = sys.modules["controller"].RECORDED
    assert [item[0]["shape"] for item in recorded] == [[48, 64], [48, 64]]
    assert [item[1]["shape"] for item in recorded] == [[48, 96], [48, 96]]


def test_observe_refuses_a_channel_the_camera_does_not_publish(tmp_path, require_gl):
    controller = OBSERVE_CONTROLLER.replace("semantic.observe()", 'semantic.observe(channel="depth")')
    with open_headless(write_project(tmp_path, controller)) as run:
        with pytest.raises(ValueError, match='has no "depth" channel; published channels are'):
            run.steps(1)


def test_a_gimbal_whose_parameter_is_undeclared_fails_at_registration(tmp_path):
    project = write_project(tmp_path / "undeclared", OBSERVE_CONTROLLER.replace(PAN_DECLARATION, ""))
    with pytest.raises(BotLabError, match=(
        r'\[botlab\] Camera "gimbal" gimbal\.pan reads parameter "camera_pan", which the project does not declare'
    )):
        with open_headless(project) as run:
            run.steps(1)


# A custom controller reading a noisy depth camera and the gimbal camera; on
# its 10th step it asks the simulation to reset itself.
RESET_CONTROLLER = PROJECT + """\
from botlab import Controller, Sensor

noisy = Sensor(robot, preset="noisy.preset.yaml", name="noisy")
RECORDED = []


class Resetting(Controller):
    def __init__(self, robot, sim):
        super().__init__(robot)
        self._sim = sim

    def step(self, observation, frame):
        RECORDED.append((noisy.observe(), gimbal.observe()))
        if frame.index == 10:
            self._sim.request_reset("probe reset")
        return [0.0, 0.0, 0.0]


def create_controller(sim):
    return Resetting(robot, sim)
"""


def test_every_simulation_reset_puts_the_cameras_back_where_they_started(tmp_path, require_gl):
    with open_headless(write_project(tmp_path, RESET_CONTROLLER)) as run:
        run.steps(10)
        first = sys.modules["controller"].RECORDED[0]
        turned = sys.modules["controller"].RECORDED[-1]
        assert turned[1]["data"] != first[1]["data"]     # the gimbal has turned
        assert turned[0]["data"] != first[0]["data"]     # the depth noise stream advanced
        run.steps(1)                                     # step 10 resets the simulation
        run.steps(1)
        after_controller_reset = sys.modules["controller"].RECORDED[-1]
        run.reset()
        run.steps(1)
        after_run_reset = sys.modules["controller"].RECORDED[-1]

    # The browser resets every camera renderer on a simulation reset: the gimbal
    # is back at its zero position and the noise stream starts over, both for a
    # reset the controller asks for and for a reset of the run.
    for after in (after_controller_reset, after_run_reset):
        assert after[1]["data"] == first[1]["data"]
        assert after[0]["data"] == first[0]["data"]


# ---------------------------------------------------------------------------
# a plan: sensor.semantic() and camera.gimbal_angles() are plan signals
# ---------------------------------------------------------------------------


def test_a_plan_receives_semantic_frames_and_gimbal_angles(tmp_path, require_gl):
    with open_headless(write_project(tmp_path, PLAN_CONTROLLER)) as run:
        run.steps(60)
        semantic = camera_binding(run, "semantic")["processor"].output_buffers
        gimbal = camera_binding(run, "gimbal")["processor"].output_buffers

    # One image slot for the plain camera; the gimbal camera adds its angle slot.
    assert [len(buffer) for buffer in semantic] == [48 * 64]
    assert [len(buffer) for buffer in gimbal] == [48 * 64, 2]
    assert_frame_is_ray_cast(semantic[0], ref.fov_rays(64, 48, 65))
    # The angles of the frame the image was captured at, in radians.
    np.testing.assert_allclose(gimbal[1], [math.radians(23.73), math.radians(10.0)], atol=1e-6)
    assert_frame_is_ray_cast(gimbal[0], ref.fov_rays(64, 48, 65), pan=23.73, tilt=10.0)


def test_a_plan_gimbal_follows_a_parameter_changed_between_steps(tmp_path, require_gl):
    with open_headless(write_project(tmp_path, PLAN_CONTROLLER)) as run:
        run.steps(60)
        run.set_parameter("camera_pan", 60.0)
        run.steps(1)
        slewing = np.array(camera_binding(run, "gimbal")["processor"].output_buffers[1])
        run.steps(59)
        settled = np.array(camera_binding(run, "gimbal")["processor"].output_buffers[1])
    # One step of 20 ms at 120 degrees per second: 2.4 degrees of the way.
    np.testing.assert_allclose(slewing, [math.radians(23.73 + 2.4), math.radians(10.0)], atol=1e-5)
    np.testing.assert_allclose(settled, [math.radians(60.0), math.radians(10.0)], atol=1e-6)


def test_a_plan_camera_on_a_reset_gimbal_restarts_from_zero(tmp_path, require_gl):
    with open_headless(write_project(tmp_path, PLAN_CONTROLLER)) as run:
        run.steps(60)
        run.reset()
        run.steps(1)
        angles = np.array(camera_binding(run, "gimbal")["processor"].output_buffers[1])
    np.testing.assert_allclose(angles, [0.0, 0.0], atol=1e-12)


# ---------------------------------------------------------------------------
# a robot group
# ---------------------------------------------------------------------------


# The second robot is the probe's bodies alone: its world (floor, markers,
# the weld) must not be composed a second time over the first one's.
PROBE_XML = """<mujoco model="probe bodies">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 0"/>
  <worldbody>
    <body name="base" pos="0 0 0.4">
      <freejoint name="root"/>
      <geom name="base_body" type="box" pos="0 0 -0.1" size="0.2 0.15 0.03"
            mass="10" contype="0" conaffinity="0" rgba="0.3 0.35 0.4 1"/>
      <body name="probe">
        <joint name="forward" type="slide" axis="1 0 0" damping="1"/>
        <joint name="lateral" type="slide" axis="0 1 0" damping="1"/>
        <joint name="yaw" type="hinge" axis="0 0 1" damping="1"/>
        <geom name="probe_body" type="box" size="0.15 0.1 0.06" mass="1" rgba="0.95 0.7 0.1 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="forward_motor" joint="forward" gear="1" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="lateral_motor" joint="lateral" gear="1" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="yaw_motor" joint="yaw" gear="1" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


def test_a_robot_group_plan_drives_a_semantic_camera(tmp_path, require_gl):
    with open_headless(write_project(tmp_path, GROUP_CONTROLLER, ref.SCENE_XML)) as run:
        # ``HeadlessRun.step`` drives one plan or one custom controller; a native
        # controller group runs through the session, as ``botlab run`` does.
        assert run.session.run(5) == 5
        groups = run.session._groups
        assert [entry["robot_id"] for entry in groups] == ["probe", "second"]
        buffers = bindings_of(groups[0]["executor"], "head camera")[0]["processor"].output_buffers
    assert [len(buffer) for buffer in buffers] == [48 * 64]
    assert_frame_is_ray_cast(buffers[0], ref.fov_rays(64, 48, 65))


def _run_native(project, steps):
    import os
    import subprocess
    import sys as system

    return subprocess.run(
        [system.executable, "-m", "botlab._runtime.run", str(project)],
        capture_output=True, text=True, env={**os.environ, "BOTLAB_STEPS": str(steps)}, timeout=180,
    )


@pytest.mark.parametrize("controller", [PLAN_CONTROLLER, OBSERVE_CONTROLLER, GROUP_CONTROLLER],
                         ids=["plan", "custom", "group"])
def test_botlab_run_drives_cameras_through_the_cli(tmp_path_factory, controller, require_gl):
    project = write_project(tmp_path_factory.mktemp("run"), controller)
    result = _run_native(project, 20)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "completed 20 control steps" in result.stderr


# ---------------------------------------------------------------------------
# botlab build: the camera presets travel as written
# ---------------------------------------------------------------------------


def test_build_packages_the_camera_presets_as_written(camera_project, tmp_path_factory):
    from botlab._cli import main
    from botlab._project import load_project

    out = tmp_path_factory.mktemp("build") / "project.botlab.zip"
    assert main(["build", str(camera_project), "--out", str(out)]) == 0
    assert out.is_file()

    manifest = load_project(camera_project).manifest
    sensors = {item["id"]: item["config"] for item in manifest["resources"] if item["kind"] == "sensor"}
    assert set(sensors) == {"semantic", "thermal", "gimbal"}
    assert sensors["semantic"]["outputMode"] == "semantic"
    assert sensors["semantic"]["semanticClasses"][4] == {"id": 200, "name": "robot", "bodyTrees": ["base"]}
    assert sensors["thermal"]["projection"] == "equirectangular"
    assert sensors["thermal"]["thermalSources"][0] == {"temperature": 36.5, "bodyTrees": ["base"]}
    assert sensors["gimbal"]["gimbal"] == {
        "pan": {"parameter": "camera_pan", "range": [-170, 170], "maxRate": 120},
        "tilt": {"parameter": "camera_tilt", "range": [-30, 60], "maxRate": 90},
        "stabilize": True,
    }


def test_build_refuses_a_gimbal_that_reads_an_undeclared_parameter(tmp_path_factory):
    from botlab._cli import main

    project = write_project(
        tmp_path_factory.mktemp("undeclared"), OBSERVE_CONTROLLER.replace(PAN_DECLARATION, "")
    )
    out = tmp_path_factory.mktemp("build") / "project.botlab.zip"
    assert main(["build", str(project), "--out", str(out)]) == 2
    assert not out.exists()
