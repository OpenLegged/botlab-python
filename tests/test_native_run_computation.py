"""`botlab run` with compute() and user_input(): the per-frame Python node and
the cross-robot observation reference through the SDK a project actually
writes, on the native runner's own assembly (the headless API and the CLI
runner as a subprocess)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")

from tests.test_native_run_signals import ROBOT_CONFIG, ROBOT_XML, STANDARD_MAIN  # noqa: E402

# One compute node with two consumers: the control adds the same per-step
# sample twice, so a node that ran twice or drifted per consumer shows at once.
COMPUTE_CONTROLLER = f'''\
from botlab import PolicyController, Robot, compute, project, user_input

project("Compute Probe", control_hz=50, physics_hz=200)
robot = Robot("assets/robot.xml", config={ROBOT_CONFIG!r})


def create_controller(sim):
    async def spin(values, frame):
        # The user-input vector: one declared key and the four gamepad slots.
        assert len(values["keys"]) == 1 + 84
        return {{"torque": [0.5 * float(frame.index)]}}

    torque = compute("spin", inputs={{"keys": user_input(["KeyT"])}},
                     outputs={{"torque": 1}}, run=spin)
    control = (torque["torque"] + torque["torque"] * 1.0).action()
    return PolicyController(robot, control=control)
'''

# second's controller reads first's probe: the node names the robot it reads.
GROUP_CONTROLLER = f'''\
from botlab import PolicyController, Robot, compute, project, take

project("Two Probes", control_hz=50, physics_hz=200)
first = Robot("assets/robot.xml", name="first", config={ROBOT_CONFIG!r})
second = Robot(
    "assets/robot.xml", name="second",
    config={{**{ROBOT_CONFIG!r}, "spawnPosition": [1.0, 1.5, 2.0]}},
)


def create_controller(sim):
    watched = first.body_position("probe")

    def relay(values, frame):
        return {{"ctrl": [values["watched"][2]]}}

    sense = compute("watch", inputs={{"watched": watched}}, outputs={{"ctrl": 1}}, run=relay)
    idle = (take(first.body_position("probe"), [2]) * 0.0).action()
    return [
        PolicyController(first, control=idle),
        PolicyController(second, control=sense["ctrl"].action()),
    ]
'''


def _project(tmp_path: Path, controller: str, main: str = STANDARD_MAIN) -> Path:
    (tmp_path / "controller.py").write_text(controller, encoding="utf-8")
    (tmp_path / "main.py").write_text(main, encoding="utf-8")
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "robot.xml").write_text(ROBOT_XML, encoding="utf-8")
    return tmp_path


def _run_native(project: Path, **env_overrides) -> subprocess.CompletedProcess:
    env = {**os.environ, "BOTLAB_STEPS": "5", **env_overrides}
    return subprocess.run(
        [sys.executable, "-m", "botlab._runtime.run", str(project)],
        capture_output=True, text=True, env=env, timeout=180,
    )


def test_headless_api_runs_the_compute_node_once_per_step_for_all_consumers(tmp_path: Path):
    from botlab import open_headless

    with open_headless(_project(tmp_path, COMPUTE_CONTROLLER)) as run:
        executor = run.session._executor
        assert "proc-python" in {compiled["type"] for compiled in executor._compiled_nodes}
        # The control is the one sample of the step, added twice: 2 * 0.5 * index.
        assert [float(run.step().action[0]) for _ in range(3)] == [0.0, 1.0, 2.0]
        # A reset starts the episode over: the per-step run resumes from frame 0.
        run.reset()
        assert float(run.step().action[0]) == 0.0


def test_cli_headless_runner_runs_the_compute_project(tmp_path: Path):
    result = _run_native(_project(tmp_path, COMPUTE_CONTROLLER), BOTLAB_STEPS="5")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "completed 5 control steps" in result.stderr


def test_a_node_reading_another_robot_samples_that_robot(tmp_path: Path):
    import numpy as np

    from botlab import open_headless

    with open_headless(_project(tmp_path, GROUP_CONTROLLER)) as run:
        # The headless API steps single plans; a controller group is driven by the session.
        assert run.session.run(1) == 1
        first, second = run.session._groups
        watched = next(
            binding for binding in second["executor"].observation_bindings
            if binding["type"] == "obs-mujoco-query"
        )
        own = next(
            binding for binding in first["executor"].observation_bindings
            if binding["type"] == "obs-mujoco-query"
        )
        # The reference rides on the node data and lands as the first probe's
        # scope; the node without one observes its plan's own robot (parseNode).
        assert watched["data"]["robot"] == "first"
        assert (watched["qposOffset"], watched["namePrefix"]) == (0, "")
        assert own["data"]["robot"] == "first"
        assert (own["qposOffset"], own["namePrefix"]) == (0, "")
        assert own["nodeId"].startswith("first:")
        # The first control step reads the reset state: first's probe at z = 1, second's
        # own at z = 2 — the relayed value is the watched robot's.
        np.testing.assert_allclose(watched["processor"].output_buffers[0], [0.0, 0.0, 1.0], atol=1e-7)
        np.testing.assert_allclose(run.physics.data.ctrl, [0.0, 1.0], atol=1e-7)


def test_cli_headless_runner_runs_the_two_robot_compute_group(tmp_path: Path):
    result = _run_native(_project(tmp_path, GROUP_CONTROLLER), BOTLAB_STEPS="5")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "completed 5 control steps" in result.stderr
