"""Sensor.preview_rgb through the local runtime: the browser host's validation,
the latest frame kept in memory, and a contrast-processed frame a headless run
can assert on. Validation needs no GL; the contrast run renders a camera."""

import sys

import numpy as np
import pytest

from botlab import open_headless
from tests.runtime.test_camera_runtime import MAIN, MOUNT_YAML, require_gl, write_project  # noqa: F401

RGBD_PRESET = MOUNT_YAML + """\
outputMode: rgbd
width: 64
height: 48
fov: 65
depthScale: 12
"""
PROJECT = """\
from botlab import Controller, Robot, Sensor, project

project("Preview probe", control_hz=50, physics_hz=200, parameters={
    "contrast": {"default": 1.0, "range": [0.0, 2.0], "step": 0.05},
})

robot = Robot("assets/robot/scene.xml", preset="robot.preset.yaml", name="probe")
camera = Sensor(robot, preset="rgbd.preset.yaml", name="rgbd")
DEPTH = []
"""
CONTRAST_CONTROLLER = PROJECT + """
import numpy as np


class Contrast(Controller):
    def __init__(self, robot, sim):
        super().__init__(robot)
        self._sim = sim

    def step(self, observation, frame):
        contrast = self._sim.parameters.get("contrast")
        rgb = np.asarray(camera.observe(channel="rgb")["data"], dtype=np.float32)
        DEPTH.append(np.asarray(camera.observe(channel="depth")["data"], dtype=np.float32))
        processed = np.clip((rgb - 0.5) * contrast + 0.5, 0.0, 1.0)
        camera.preview_rgb(processed.reshape(48, 64, 3))
        return [0.0, 0.0, 0.0]


def create_controller(sim):
    return Contrast(robot, sim)
"""
# The step body is the test: each case submits one value and the run reports it.
PROBE_CONTROLLER = PROJECT + """
import numpy as np

PIXELS = 48 * 64 * 3
CASES = {}
ERRORS = []


class Probe(Controller):
    def step(self, observation, frame):
        for name, call in CASES.items():
            try:
                call()
            except Exception as error:
                ERRORS.append((name, type(error).__name__, str(error)))
        CASES.clear()
        return [0.0, 0.0, 0.0]


def create_controller(sim):
    return Probe(robot)
"""


def project_dir(tmp_path, controller):
    directory = write_project(tmp_path, controller)
    directory.joinpath("rgbd.preset.yaml").write_text(RGBD_PRESET, encoding="utf-8")
    return directory


def submit(run, **cases):
    """Run one step in which the controller module calls each case."""
    module = sys.modules["controller"]
    module.CASES.update(cases)
    module.ERRORS.clear()
    run.step()
    return {name: (kind, message) for name, kind, message in module.ERRORS}


def test_rejected_frames_leave_the_previous_preview_and_the_good_ones_are_kept(tmp_path):
    with open_headless(project_dir(tmp_path, PROBE_CONTROLLER)) as run:
        module = sys.modules["controller"]
        camera = module.camera
        assert run.latest_rgb_preview("rgbd") is None
        assert submit(run, ok=lambda: camera.preview_rgb([0.25] * module.PIXELS)) == {}
        kept = run.latest_rgb_preview("rgbd")
        assert kept.dtype == np.float32 and kept.shape == (48, 64, 3)
        assert np.all(kept == 0.25)

        errors = submit(
            run,
            short=lambda: camera.preview_rgb([0.5] * 3),
            nan=lambda: camera.preview_rgb([float("nan")] * module.PIXELS),
            high=lambda: camera.preview_rgb([255.0] * module.PIXELS),
            low=lambda: camera.preview_rgb([-0.1] * module.PIXELS),
            swapped=lambda: camera.preview_rgb(np.zeros((64, 48, 3), dtype=np.float32)),
            planar=lambda: camera.preview_rgb(np.zeros((3, 48, 64), dtype=np.float32)),
            text=lambda: camera.preview_rgb("abc"),
        )
        assert set(errors) == {"short", "nan", "high", "low", "swapped", "planar", "text"}
        assert "9216" in errors["short"][1]
        assert "[0, 1]" in errors["high"][1] and "[0, 1]" in errors["low"][1]
        assert "finite" in errors["nan"][1]
        assert np.all(run.latest_rgb_preview("rgbd") == 0.25)

        # An array is accepted at the camera's own (H, W, 3); None clears.
        assert submit(run, ok=lambda: camera.preview_rgb(np.full((48, 64, 3), 0.75))) == {}
        assert np.all(run.latest_rgb_preview("rgbd") == 0.75)
        assert submit(run, clear=lambda: camera.preview_rgb(None)) == {}
        assert run.latest_rgb_preview("rgbd") is None
        assert submit(run, ok=lambda: camera.preview_rgb([0.5] * module.PIXELS)) == {}
        run.reset()
        assert run.latest_rgb_preview("rgbd") is None


def test_preview_outside_a_step_is_refused_and_nothing_is_written(tmp_path):
    project = project_dir(tmp_path, PROBE_CONTROLLER)
    before = sorted(path.relative_to(project) for path in project.rglob("*"))
    with open_headless(project) as run:
        module = sys.modules["controller"]
        with pytest.raises(RuntimeError, match="Controller.step"):
            module.camera.preview_rgb([0.5] * module.PIXELS)
        submit(run, ok=lambda: module.camera.preview_rgb([0.5] * module.PIXELS))
    after = sorted(path.relative_to(project) for path in project.rglob("*"))
    assert [p for p in after if p not in before and "__pycache__" not in p.parts] == []


@pytest.mark.usefixtures("require_gl")
def test_contrast_zero_flattens_rgb_to_half_while_depth_keeps_its_structure(tmp_path):
    with open_headless(project_dir(tmp_path, CONTRAST_CONTROLLER)) as run:
        run.steps(3)
        assert np.var(run.latest_rgb_preview("rgbd")) > 0
        run.set_parameter("contrast", 0.0)
        run.steps(3)
        flat = run.latest_rgb_preview("rgbd")
        depth = sys.modules["controller"].DEPTH[-1]
        run.set_parameter("contrast", 1.0)
        run.steps(3)
        restored = run.latest_rgb_preview("rgbd")

    assert np.abs(flat - 0.5).max() < 1e-6
    assert np.var(depth) > 0
    assert np.var(restored) > 0
