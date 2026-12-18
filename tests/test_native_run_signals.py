"""`botlab run` with the signal family: ray scans, sensor samples, hold and dropout.

End to end through the SDK a project actually writes — ``robot.ray_scan``,
``robot.sensor_samples``, ``sample_hold``, ``dropout`` — and the native
runner's own assembly: the CLI runner as a subprocess, the public
``open_headless`` API, and a two-robot controller group on a composed scene.
Expected values are worked out from the scene coordinates and the closed-form
free fall, never copied from a run.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")

GRAVITY = 9.81
DT = 0.005
SUBSTEPS = 4

# A free probe carrying one actuator that cannot disturb it: a vertical hinge turning a
# rotor whose centre sits on the hinge axis. The probe therefore falls straight, and the
# velocimeter at its centre reads the closed-form vertical velocity. A wall face is 2 m
# ahead of the probe's spawn, the floor 1 m below it.
ROBOT_XML = f"""<mujoco>
  <option timestep="{DT}" gravity="0 0 -{GRAVITY}"/>
  <worldbody>
    <geom name="floor" type="plane" size="10 10 0.1"/>
    <geom name="wall" type="box" pos="2.5 0 2" size="0.5 3 2"/>
    <body name="probe" pos="0 0 1">
      <freejoint name="root"/>
      <geom name="shell" type="sphere" size="0.05" mass="1"/>
      <site name="imu"/>
      <body name="arm">
        <joint name="hinge" type="hinge" axis="0 0 1"/>
        <geom name="rotor" type="sphere" size="0.02" mass="0.01"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="hinge_motor" joint="hinge"/>
  </actuator>
  <sensor>
    <velocimeter name="vel" site="imu"/>
  </sensor>
</mujoco>"""

ROBOT_CONFIG = {
    "actionDimension": 1, "jointQposOffset": 7, "jointQvelOffset": 6,
    "defaultJointPositions": [0.0], "actionScale": 1.0,
}

# The controller of docs/api/controller.md's ranging recipe, on the probe: ranges held and
# dropped, the last physics-step row of the gyro-like sensor as the (tiny) motor torque.
SIGNAL_CONTROLLER = f'''\
from botlab import PolicyController, Robot, dropout, project, sample_hold, take

project("Signal Probe", control_hz=50, physics_hz=200)
robot = Robot("assets/robot.xml", config={ROBOT_CONFIG!r})


def create_controller(sim):
    rows = robot.sensor_samples("vel", size=3)
    ranges = robot.ray_scan(
        [(1.0, 0.0, 0.0), (0.0, 0.0, -1.0)],
        body="probe", offset=(0.1, 0.0, 0.0), max_distance=5.0,
        exclude_tree="probe", sweep_steps=2,
    )
    held = sample_hold(ranges, every=3)
    lossy = dropout(held, probability=0.5, fill=-1.0, seed=11)
    control = take(rows, [11]) * 0.01 + take(lossy, [0]) * 0.0
    return PolicyController(robot, control=control.action())
'''

GROUP_CONTROLLER = f'''\
from botlab import PolicyController, Robot, project, take

project("Two Probes", control_hz=50, physics_hz=200)
first = Robot("assets/robot.xml", name="first", config={ROBOT_CONFIG!r})
second = Robot(
    "assets/robot.xml", name="second",
    config={{**{ROBOT_CONFIG!r}, "spawnPosition": [1.0, 1.5, 1.0]}},
)


def scan(robot):
    # Each controller names its mount the way the robot itself does; the composed scene
    # only knows the second one as ``r1_probe``.
    ranges = robot.ray_scan(
        [(1.0, 0.0, 0.0)], body="probe", offset=(0.1, 0.0, 0.0), max_distance=5.0,
        exclude_tree="probe",
    )
    return PolicyController(robot, control=(take(ranges, [0]) * 0.0).action())


def create_controller(sim):
    return [scan(first), scan(second)]
'''

STANDARD_MAIN = (
    "from botlab import Simulation\n"
    "from controller import create_controller\n"
    "\n"
    "sim = Simulation.from_project()\n"
    "sim.run(create_controller(sim))\n"
)


def _project(tmp_path: Path, controller: str, main: str = STANDARD_MAIN) -> Path:
    (tmp_path / "controller.py").write_text(controller, encoding="utf-8")
    (tmp_path / "main.py").write_text(main, encoding="utf-8")
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "robot.xml").write_text(ROBOT_XML, encoding="utf-8")
    return tmp_path


def _run_native(project: Path, **env_overrides) -> subprocess.CompletedProcess:
    env = {**os.environ, "BOTLAB_STEPS": "40", **env_overrides}
    return subprocess.run(
        [sys.executable, "-m", "botlab._runtime.run", str(project)],
        capture_output=True, text=True, env=env, timeout=180,
    )


def mount_height_after_tick(tick: int) -> float:
    """Probe height a ray cast after physics tick ``tick`` (0-based) reads.

    MuJoCo derives ``xpos``/``xmat`` on the way into an integration step, not on the way
    out — like ``sensordata`` — so after the tick's last ``mj_step`` they still describe
    the state that step started from: one physics step behind ``qpos`` and the clock.
    Semi-implicit Euler from rest: z_n = z_0 - g dt^2 n (n + 1) / 2, n = substeps - 1.
    """
    steps = (tick + 1) * SUBSTEPS - 1
    return 1.0 - GRAVITY * DT * DT * steps * (steps + 1) / 2


def velocity_at_step(step: int) -> float:
    """Probe vertical velocity at the start of physics step ``step``: v_k = -g k dt."""
    return -GRAVITY * step * DT


def binding_of(executor, node_type):
    return next(
        binding for binding in executor.observation_bindings if binding["type"] == node_type
    )


def test_cli_headless_runner_runs_a_project_that_ranges_and_samples(tmp_path: Path):
    result = _run_native(_project(tmp_path, SIGNAL_CONTROLLER))
    assert result.returncode == 0, result.stderr
    assert "completed 40 control steps" in result.stderr


def test_cli_headless_runner_reports_a_mount_the_model_does_not_have(tmp_path: Path):
    controller = SIGNAL_CONTROLLER.replace('body="probe", offset=(0.1, 0.0, 0.0), max_distance=5.0,\n        exclude_tree="probe"', 'body="torso", offset=(0.1, 0.0, 0.0), max_distance=5.0,\n        exclude_tree="probe"')
    assert 'body="torso"' in controller  # the replacement must land, or the test proves nothing
    result = _run_native(_project(tmp_path, controller), BOTLAB_STEPS="3")
    assert result.returncode != 0
    assert '[botlab] MuJoCo body "torso" was not found' in result.stderr


def test_headless_api_reads_the_reset_state_then_one_tick_old_rows_and_a_swept_scan(tmp_path: Path):
    import numpy as np

    from botlab import open_headless

    with open_headless(_project(tmp_path, SIGNAL_CONTROLLER)) as run:
        executor = run.session._executor
        compiled = {compiled["type"] for compiled in executor._compiled_nodes}
        assert {
            "obs-ray-scan", "obs-sensor-samples", "proc-sample-hold", "proc-signal-dropout",
        } <= compiled
        # The holder swaps in a fresh vector at every step, like the TS setData does.
        scan = lambda: binding_of(executor, "obs-ray-scan")["processor"].output_buffers[0]  # noqa: E731

        # First control step: every row is the reading of the reset state, at rest.
        assert float(run.step().action[0]) == 0.0
        # ...and the scan is the complete cast the reset made: wall 1.9 m ahead of the
        # mount offset, floor 1 m below.
        np.testing.assert_allclose(scan(), [1.9, 1.0], rtol=0, atol=1e-6)

        # Two rays over two steps: step 1 reads the downward ray re-cast after the first
        # tick's physics (from the pose one physics step behind that tick's end, the same
        # state the snapshot reports); the forward ray — nothing moved sideways — reads
        # the same.
        assert float(run.step().action[0]) == pytest.approx(0.01 * velocity_at_step(3), abs=1e-7)
        np.testing.assert_allclose(scan(), [1.9, mount_height_after_tick(0)], rtol=0, atol=1e-6)

        # Step 2 reads the forward ray re-cast after tick 1 (nothing moved sideways) and
        # still holds the downward reading; step 3 reads the downward ray cast after tick
        # 2's physics.
        run.step()
        np.testing.assert_allclose(scan(), [1.9, mount_height_after_tick(0)], rtol=0, atol=1e-6)
        record = run.step()
        np.testing.assert_allclose(scan(), [1.9, mount_height_after_tick(2)], rtol=0, atol=1e-6)
        # The control is the last row of the tick before, one timestep behind the clock.
        assert float(record.action[0]) == pytest.approx(0.01 * velocity_at_step(11), abs=1e-7)
        assert float(record.action[0]) != pytest.approx(0.01 * velocity_at_step(12), abs=1e-7)

        # A reset starts over: rows primed from the reset state, the sweep complete again.
        run.reset()
        assert float(run.step().action[0]) == 0.0
        np.testing.assert_allclose(scan(), [1.9, 1.0], rtol=0, atol=1e-6)


def test_two_robot_group_scans_each_probe_in_its_own_namespace(tmp_path: Path):
    import numpy as np

    from botlab import open_headless

    with open_headless(_project(tmp_path, GROUP_CONTROLLER)) as run:
        # The headless API steps single plans; a controller group is driven by the session.
        assert run.session.run(3) == 3
        physics = run.physics
        first, second = run.session._groups
        first_binding = binding_of(first["executor"], "obs-ray-scan")
        second_binding = binding_of(second["executor"], "obs-ray-scan")
        first_scan = first_binding["processor"].output_buffers[0]
        second_scan = second_binding["processor"].output_buffers[0]

        # The wall face is at x = 2: 1.9 m from the first probe's mount offset, 0.9 m from
        # the second one's, a metre ahead of and 1.5 m beside the first.
        np.testing.assert_allclose(first_scan, [1.9], rtol=0, atol=1e-6)
        np.testing.assert_allclose(second_scan, [0.9], rtol=0, atol=1e-6)
        assert first_binding["nodeId"] == "first:ray-scan"
        assert second_binding["nodeId"] == "second:ray-scan"
        assert first_binding["scanKey"] == "controller-1:ray-scan"
        assert second_binding["scanKey"] == "controller-2:ray-scan"
        np.testing.assert_allclose(physics.ray_scan(first_binding["scanKey"]), [1.9], rtol=0, atol=1e-6)
        np.testing.assert_allclose(physics.ray_scan(second_binding["scanKey"]), [0.9], rtol=0, atol=1e-6)


def test_two_robot_group_runs_through_the_cli_runner(tmp_path: Path):
    result = _run_native(_project(tmp_path, GROUP_CONTROLLER), BOTLAB_STEPS="20")
    assert result.returncode == 0, result.stderr
    assert "completed 20 control steps" in result.stderr


def test_cli_headless_flag_runs_the_signal_project(tmp_path: Path):
    project = _project(tmp_path, SIGNAL_CONTROLLER)
    result = subprocess.run(
        [sys.executable, "-m", "botlab._cli", "run", str(project), "--headless"],
        capture_output=True, text=True, timeout=180,
        env={
            **os.environ, "BOTLAB_STEPS": "5", "BOTLAB_DISPLAY": "0",
            "BOTLAB_RUNTIME_CACHE_DIR": str(tmp_path / "browser-cache"),
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "completed 5 control steps" in result.stderr
