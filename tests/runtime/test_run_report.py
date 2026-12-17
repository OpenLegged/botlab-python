"""Run report (BOTLAB_REPORT / BOTLAB_REPORT_IO) tests.

Ported from BotLab's ``runtime_tests/test_run_report.py``. The contract is the
``botlab-run-report`` version 1 document of BotLab's
``docs/local-python-runtime.md``: unit tests drive the session with fakes, the
runner tests start real ``botlab._runtime.run`` subprocesses and read back the
report they wrote. Where this runner differs from BotLab's copy, the test
says so: a plan step whose hook requests a reset has its action rebuilt from
the reset state (the plan runs twice in that step), and the runner takes its
project directory as an argument.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

import botlab_host
import numpy as np
import pytest

from botlab._runtime import _host_runtime, _report
from botlab._runtime._processors._output import ActionHookProcessor

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None
    or importlib.util.find_spec("onnxruntime") is None,
    reason="runtime extras not installed",
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BOTLAB_CHECKOUT = Path(os.environ.get("BOTLAB_CHECKOUT", REPO_ROOT.parent / "BotLab"))
MICRODUCK = BOTLAB_CHECKOUT / "public" / "templates" / "microduck"


class Constant:
    def __init__(self):
        self.output_buffers = []

    def init(self, config, input_dims):
        self.output_buffers = [np.asarray(config["values"], dtype=np.float32)]

    def compute(self, inputs):
        pass


class Doubler:
    """Stands in for model-onnx: reports each "inference" like ModelProcessor."""

    def __init__(self):
        self.output_buffers = []
        self.inference_observer = None

    def init(self, config, input_dims):
        self.node_id = config["nodeId"]
        self.output_buffers = [np.zeros(input_dims[0], dtype=np.float32)]

    def compute(self, inputs):
        feed = np.asarray(inputs[0], dtype=np.float32).reshape(1, -1)
        result = feed * 2
        if self.inference_observer is not None:
            self.inference_observer(
                self.node_id, "policy.onnx", {"obs": feed}, {"act": result}
            )
        self.output_buffers[0] = result.ravel()


class Sink:
    def __init__(self):
        self.output_buffers = []

    def init(self, config, input_dims):
        pass

    def compute(self, inputs):
        pass


REGISTRY = {
    "obs-constant": Constant,
    "model-onnx": Doubler,
    "proc-action-hook": ActionHookProcessor,
    "out-scope": Sink,
}

PLAN = {
    "nodes": [
        {"id": "obs", "type": "obs-constant", "data": {"values": [1.0, 2.0]}},
        {"id": "actor", "type": "model-onnx", "data": {}},
        {"id": "action", "type": "proc-action-hook", "data": {}},
        {"id": "sink", "type": "out-scope", "data": {}},
    ],
    "edges": [
        {"id": "e1", "source": "obs", "target": "actor"},
        {"id": "e2", "source": "actor", "target": "action"},
        {"id": "e3", "source": "action", "target": "sink"},
    ],
    "output": {
        "policyActionNodeId": "action",
        "kind": "raw",
        "controlNodeId": "action",
        "controlOutputSlot": 0,
    },
}


class SinkingFreeBody:
    """A free joint whose base drops 1 cm per control step."""

    def __init__(self):
        self.position = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        self.velocity = np.zeros(6)

    def floating_base(self, robot_id=None):
        return {"joint": "root", "body": "trunk", "qpos_address": 0, "qvel_address": 0}

    def fill_observations(self, executor, last_action=None, parameters=None):
        pass

    def step_substeps(self, steps, ctrl=None, substep_pd=None, observer=None):
        self.position[2] -= 0.01
        self.velocity[2] = -0.5

    def after_control_step(self):
        pass

    def should_stop(self):
        return False

    def reset(self, placement="initial"):
        self.position[2] = 1.0
        self.velocity[2] = 0.0

    def request_reset(self, reason, spec=None):
        self.reset()
        return 0.0

    def qpos(self):
        return self.position

    def qvel(self):
        return self.velocity


class SessionRecordingTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.mkdtemp(prefix="botlab-report-")
        self.addCleanup(shutil.rmtree, self.directory)

    def run_session(self, record_io, reset_at=None):
        path = os.path.join(self.directory, "run.json")
        report = _report.RunReport(path, self.directory, record_io=record_io)
        report.set_project({
            "name": "Sinking",
            "control_hz": 50,
            "physics_hz": 200,
            "parameters": {"speed": {"default": 0.3, "range": [0, 1]}},
            "resources": [],
        })
        physics = SinkingFreeBody()
        report.set_base(physics.floating_base())
        session = _host_runtime.LocalRuntimeSession(
            physics, registry=REGISTRY, report=report
        )
        self.addCleanup(session.close)

        def modify(action, frame):
            session.updateMetrics({"first": action[0], "index": frame.index})
            if frame.index == reset_at:
                session.requestReset("too low")
            return action

        session.registerPolicyController(PLAN, modifier=modify)
        with mock.patch("sys.stderr"):
            completed = session.run(4)
        report.write(outcome="completed", steps_requested=4, steps_completed=completed)
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        return path, text, json.loads(text)

    def test_session_records_base_samples_metrics_and_resets(self):
        # The hook requests a reset on step 2. This runner rebuilds that step's
        # action from the reset state, so the plan (and its metric updates) runs
        # twice in step 2; the base series keeps one sample per control step.
        _path, text, report = self.run_session(record_io=False, reset_at=2)
        self.assertEqual((report["format"], report["version"]), ("botlab-run-report", 1))
        self.assertEqual(report["project"]["name"], "Sinking")
        self.assertEqual(report["project"]["parameters"], {"speed": 0.3})
        self.assertEqual(report["project"]["controller"], "policy")
        self.assertEqual(report["run"]["outcome"], "completed")
        self.assertEqual(report["run"]["steps_completed"], 4)
        self.assertIsNone(report["run"]["error"])
        self.assertIsNone(report["io"])
        self.assertNotIn("robots", report)  # single robot: the documented layout only
        self.assertEqual(
            report["resets"], [{"step": 2, "reason": "too low", "motion_reset": None}]
        )

        # Sample k is the state step k observes, plus one terminal sample. The
        # reset lands inside step 2, so sample 3 is the first post-reset state.
        series = report["base"]["series"]
        self.assertEqual(series["step"], [0, 1, 2, 3, 4])
        self.assertEqual(series["time_s"], [0.0, 0.02, 0.04, 0.06, 0.08])
        np.testing.assert_allclose(
            [position[2] for position in series["position"]],
            [1.0, 0.99, 0.98, 0.99, 0.98],
        )
        self.assertEqual(series["quaternion_wxyz"][0], [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(series["linear_velocity_world"][1], [0.0, 0.0, -0.5])
        self.assertEqual(series["angular_velocity_body"][1], [0.0, 0.0, 0.0])
        summary = report["base"]["summary"]["position"]
        self.assertEqual(summary["initial"], [0.0, 0.0, 1.0])
        self.assertAlmostEqual(summary["min"][2], 0.98)
        self.assertAlmostEqual(summary["final"][2], 0.98)

        # The rebuilt step 2 publishes its metrics twice (the plan ran twice).
        # Its frame clock restarts at the reset, so a metric that publishes
        # ``frame.index`` reads 0 and then 1 again; the report's own ``step``
        # column stays the runner's control step.
        self.assertEqual(report["metrics"]["index"]["step"], [0, 1, 2, 2, 3])
        self.assertEqual(report["metrics"]["index"]["value"], [0.0, 1.0, 2.0, 0.0, 1.0])
        self.assertEqual(report["metrics"]["first"]["last"], 2.0)
        # Flat series stay on one line; the summary is near the top.
        self.assertIn('"step": [0, 1, 2, 3, 4],', text)
        self.assertLess(text.index('"outcome"'), text.index('"series"'))

    def test_session_without_a_reset_records_one_sample_per_step(self):
        _path, _text, report = self.run_session(record_io=False)
        series = report["base"]["series"]
        self.assertEqual(series["step"], [0, 1, 2, 3, 4])
        np.testing.assert_allclose(
            [position[2] for position in series["position"]],
            [1.0, 0.99, 0.98, 0.97, 0.96],
        )
        self.assertEqual(report["metrics"]["index"]["step"], [0, 1, 2, 3])
        self.assertEqual(report["resets"], [])

    def test_io_records_exact_model_feeds_outputs_and_policy_action(self):
        path, _text, report = self.run_session(record_io=True)
        io = report["io"]
        self.assertEqual(io["file"], "run.io.npz")
        arrays = np.load(os.path.join(os.path.dirname(path), io["file"]))
        (model,) = io["models"]
        self.assertEqual(
            (model["node"], model["resource"], model["calls"]), ("actor", "policy.onnx", 4)
        )
        self.assertEqual(model["inputs"][0]["name"], "obs")
        self.assertEqual(model["inputs"][0]["shape"], [4, 1, 2])
        np.testing.assert_array_equal(arrays[model["step"]], [0, 1, 2, 3])
        np.testing.assert_array_equal(arrays[model["inputs"][0]["array"]][3], [[1.0, 2.0]])
        np.testing.assert_array_equal(arrays[model["outputs"][0]["array"]][3], [[2.0, 4.0]])
        self.assertEqual(io["action"]["order"], "policy")
        np.testing.assert_array_equal(arrays[io["action"]["step"]], [0, 1, 2, 3])
        np.testing.assert_array_equal(arrays[io["action"]["value"]], [[2.0, 4.0]] * 4)

    def test_model_predict_calls_record_feeds_and_every_output(self):
        class Tensor:
            def __init__(self, name):
                self.name = name
                self.shape = [1, 2]

        class Session:
            def get_inputs(self):
                return [Tensor("obs")]

            def get_outputs(self):
                return [Tensor("act"), Tensor("hidden")]

            def run(self, _names, feeds):
                return [feeds["obs"] * 3, np.ones((1, 2), dtype=np.float32)]

        class Pool:
            def get(self, resource_id, path, requested="auto"):
                return Session()

        botlab_host.project_state().reset(self.directory)
        self.addCleanup(botlab_host.project_state().reset)
        botlab_host.declareResource("model", "actor", "actor.onnx", None, None, {})
        path = os.path.join(self.directory, "predict.json")
        report = _report.RunReport(path, self.directory, record_io=True)
        models = _host_runtime.PooledModelRuntime(pool=Pool())
        session = _host_runtime.LocalRuntimeSession(
            SinkingFreeBody(), models=models, registry=REGISTRY, report=report
        )
        self.addCleanup(session.close)
        result = session._loop.run_until_complete(session.predictModel("actor", [1.0, 2.0]))
        self.assertEqual(result, [3.0, 6.0])
        report.write(outcome="completed", steps_requested=None, steps_completed=0)
        with open(path, encoding="utf-8") as handle:
            (model,) = json.load(handle)["io"]["models"]
        arrays = np.load(os.path.join(self.directory, "predict.io.npz"))
        self.assertIsNone(model["node"])
        self.assertEqual([item["name"] for item in model["outputs"]], ["act", "hidden"])
        np.testing.assert_array_equal(arrays[model["step"]], [-1])  # outside the loop
        np.testing.assert_array_equal(arrays[model["outputs"][0]["array"]], [[[3.0, 6.0]]])

    def test_metrics_follow_the_browser_contract(self):
        session = _host_runtime.LocalRuntimeSession(SinkingFreeBody(), registry=REGISTRY)
        self.addCleanup(session.close)
        session.updateMetrics({"speed": 0.5, "count": np.float32(2)})
        for metrics, message in (
            ({"speed": float("nan")}, 'Metric "speed" must be finite'),
            ({"speed": "fast"}, 'Metric "speed" must be a number'),
            ([1.0], "expects a mapping"),
        ):
            with self.subTest(metrics=metrics), self.assertRaises(ValueError) as ctx:
                session.updateMetrics(metrics)
            self.assertIn(message, str(ctx.exception))

    def test_unreported_session_hooks_no_recording_observer(self):
        physics = SinkingFreeBody()
        models = _host_runtime.PooledModelRuntime(pool=object())
        session = _host_runtime.LocalRuntimeSession(physics, models=models, registry=REGISTRY)
        self.addCleanup(session.close)
        session.registerPolicyController(PLAN)
        with mock.patch("sys.stderr"):
            session.run(2)
        # Without a report nothing records I/O: the only observer of the pool
        # is the per-step inference timer, and a duck-typed node gets none.
        self.assertEqual(models.inference_observers, [session._record_inference_time])
        self.assertIsNone(session._executor.get_processor("actor").inference_observer)
        self.assertEqual((session._step_inference_calls, session._step_inference_ns), (0, 0))
        self.assertEqual(session.steps_completed, 2)
        self.assertIsNone(session.current_step)


class ReportConfigurationTest(unittest.TestCase):
    def test_environment_resolves_paths_against_the_callers_directory(self):
        with tempfile.TemporaryDirectory() as cwd:
            self.assertIsNone(_report.report_from_environ({}, cwd, "/project"))
            report = _report.report_from_environ(
                {"BOTLAB_REPORT": " out.json ", "BOTLAB_REPORT_IO": "1"}, cwd, "/project"
            )
            self.assertEqual(report.path, os.path.join(cwd, "out.json"))
            self.assertEqual(report.io_path, os.path.join(cwd, "out.io.npz"))
            plain = _report.report_from_environ(
                {"BOTLAB_REPORT": "report", "BOTLAB_REPORT_IO": "0"}, cwd, "/project"
            )
            self.assertFalse(plain.records_io)
            for environ, message in (
                ({"BOTLAB_REPORT_IO": "1"}, "BOTLAB_REPORT_IO needs BOTLAB_REPORT"),
                ({"BOTLAB_REPORT": "missing/out.json"}, "BOTLAB_REPORT directory does not exist"),
                ({"BOTLAB_REPORT": "."}, "BOTLAB_REPORT is a directory"),
            ):
                with self.subTest(environ=environ), self.assertRaises(
                    _report.ReportConfigError
                ) as ctx:
                    _report.report_from_environ(environ, cwd, "/project")
                self.assertIn(message, str(ctx.exception))

    def test_the_report_argument_wins_over_the_environment_and_resolves_the_same_way(self):
        with tempfile.TemporaryDirectory() as cwd:
            report = _report.report_from_environ(
                {"BOTLAB_REPORT": "from-env.json"}, cwd, "/project", "from-flag.json"
            )
            self.assertEqual(report.path, os.path.join(cwd, "from-flag.json"))
            for requested, message in (
                ("nowhere/out.json", "--report directory does not exist"),
                (".", "--report is a directory"),
            ):
                with self.subTest(requested=requested), self.assertRaises(
                    _report.ReportConfigError
                ) as ctx:
                    _report.report_from_environ({}, cwd, "/project", requested)
                self.assertIn(message, str(ctx.exception))

    def test_multi_robot_section_slices_every_robot_out_of_the_same_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "x.json")
            report = _report.RunReport(path, directory, record_io=False)
            # Two free bases in one composed qpos: the primary opens the state,
            # the extra robot follows at offset 7 / 6.
            primary = {"joint": "root", "body": "trunk", "qpos_address": 0, "qvel_address": 0}
            report.set_base(primary)
            report.set_robots({
                "first": primary,
                "second": {
                    "joint": "r1_root", "body": "r1_trunk",
                    "qpos_address": 7, "qvel_address": 6,
                },
                "arm": None,  # a fixed-base robot has no base section
            })
            qpos = np.zeros(14)
            qpos[7:10] = [2.0, 0.0, 0.5]
            qvel = np.zeros(12)
            qvel[8] = -0.25
            report.sample(0, 0.0, qpos, qvel)
            report.write(outcome="completed", steps_requested=1, steps_completed=1)
            with open(path, encoding="utf-8") as handle:
                document = json.load(handle)
        self.assertEqual(document["base"]["series"]["position"], [[0.0, 0.0, 0.0]])
        self.assertEqual(
            document["robots"]["first"]["series"]["position"], [[0.0, 0.0, 0.0]]
        )
        self.assertEqual(
            document["robots"]["second"]["series"]["position"], [[2.0, 0.0, 0.5]]
        )
        self.assertEqual(
            document["robots"]["second"]["series"]["linear_velocity_world"][0][2], -0.25
        )
        self.assertIsNone(document["robots"]["arm"])
        self.assertEqual(document["robots"]["second"]["joint"], "r1_root")
        # The robots field follows base in the document: small fields stay on top.
        self.assertEqual(list(document)[-2:], ["base", "robots"])

    def test_project_frame_follows_explicit_causes_and_skips_virtualenvs(self):
        with tempfile.TemporaryDirectory() as directory:
            project_file = os.path.join(directory, "controller.py")
            vendored = os.path.join(directory, ".venv", "lib", "site-packages", "dep.py")
            os.makedirs(os.path.dirname(vendored))
            namespace = {}
            exec(compile("def boom():\n    raise KeyError('obs')\n", vendored, "exec"), namespace)
            exec(
                compile("def step(boom):\n    boom()\n", project_file, "exec"), namespace
            )
            try:
                try:
                    namespace["step"](namespace["boom"])
                except KeyError as error:
                    raise ValueError("Node actor compute failed") from error
            except ValueError as wrapped:
                frame = _report._project_frame(wrapped, directory)
            self.assertEqual(
                (frame["file"], frame["line"], frame["function"]), (project_file, 2, "step")
            )
            self.assertIsNone(_report._project_frame(ValueError("no traceback"), directory))


class RunnerTimestepTest(unittest.TestCase):
    """The runner mirrors the browser worker: physics_hz owns the substep."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="botlab-runner-timestep-")
        self.addCleanup(shutil.rmtree, self.root)
        self.project = os.path.join(self.root, "pendulum")
        os.makedirs(self.project)
        for name, text in (
            ("controller.py", PENDULUM_CONTROLLER),
            ("main.py", STANDARD_MAIN),
        ):
            with open(os.path.join(self.project, name), "w", encoding="utf-8") as handle:
                handle.write(text)

    def run_with_timestep(self, timestep):
        with open(os.path.join(self.project, "robot.xml"), "w", encoding="utf-8") as handle:
            handle.write(PENDULUM_XML.replace("<mujoco>", f'<mujoco><option timestep="{timestep}"/>', 1))
        return subprocess.run(
            [sys.executable, "-m", "botlab._runtime.run", self.project],
            env=_runner_env(BOTLAB_STEPS="2"),
            capture_output=True,
            text=True,
            timeout=180,
        )

    def test_matching_asset_timestep_is_kept_silently(self):
        result = self.run_with_timestep(0.005)  # physics_hz=200 in the project
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("completed 2 control steps", result.stderr)
        self.assertNotIn("was overridden", result.stderr)

    def test_a_declared_timestep_that_disagrees_with_physics_hz_is_an_explicit_error(self):
        # Unlike BotLab's own runner copy, which only warns and overrides, a
        # declared non-default timestep is a configuration conflict here.
        result = self.run_with_timestep(0.003)
        self.assertEqual(result.returncode, 1)
        self.assertIn("the model declares timestep=0.003 but project physics_hz=200", result.stderr)


def _runner_env(**extra):
    env = {key: value for key, value in os.environ.items() if not key.startswith("BOTLAB_")}
    env.update(extra)
    return env


PENDULUM_XML = """<mujoco>
  <worldbody>
    <body name="base" pos="0 0 2">
      <freejoint name="root"/>
      <geom type="sphere" size="0.05" mass="0.1"/>
      <body name="pole">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 -1" size="0.05" mass="1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="hinge" ctrlrange="-10 10"/>
  </actuator>
</mujoco>
"""

PENDULUM_CONTROLLER = textwrap.dedent('''\
    import os

    from botlab import Controller, Robot, project

    project("Falling Pendulum", control_hz=50, physics_hz=200)
    robot = Robot(
        "robot.xml",
        config={
            "actionDimension": 1,
            "jointQposOffset": 7,
            "jointQvelOffset": 6,
            "defaultJointPositions": [0.0],
            "actionScale": 1.0,
        },
    )
    EVENTS = {
        name: int(os.environ.get(f"PENDULUM_{name.upper()}", "-1"))
        for name in ("reset", "fail", "interrupt")
    }


    class Hold(Controller):
        def __init__(self, robot, sim):
            super().__init__(robot)
            self.sim = sim

        def step(self, observation, frame):
            self.sim.metrics.update({"height": observation["base_position"][2]})
            if frame.index == EVENTS["reset"]:
                self.sim.request_reset("height check")
            if frame.index == EVENTS["fail"]:
                raise ValueError(f"policy diverged at step {frame.index}")
            if frame.index == EVENTS["interrupt"]:
                raise KeyboardInterrupt
            return [0.0]


    def create_controller(sim):
        return Hold(robot, sim)
''')

STANDARD_MAIN = (
    "from botlab import Simulation\n"
    "from controller import create_controller\n"
    "\n"
    "sim = Simulation.from_project()\n"
    "sim.run(create_controller(sim))\n"
)


class RunnerReportTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="botlab-runner-report-")
        self.addCleanup(shutil.rmtree, self.root)
        self.project = os.path.join(self.root, "pendulum")
        os.makedirs(self.project)
        for name, text in (
            ("robot.xml", PENDULUM_XML),
            ("controller.py", PENDULUM_CONTROLLER),
            ("main.py", STANDARD_MAIN),
        ):
            with open(os.path.join(self.project, name), "w", encoding="utf-8") as handle:
                handle.write(text)
        self.report_path = os.path.join(self.root, "report.json")

    def run_runner(self, args=None, cwd=None, entry=None, **env):
        command = [sys.executable] + (
            entry if entry is not None else ["-m", "botlab._runtime.run"]
        )
        return subprocess.run(
            # This runner takes the project directory as its argument.
            command + (args if args is not None else [self.project]),
            cwd=cwd or self.root,
            env=_runner_env(**env),
            capture_output=True,
            text=True,
            timeout=180,
        )

    def read_report(self):
        with open(self.report_path, encoding="utf-8") as handle:
            return json.load(handle)

    def test_completed_run_reports_free_fall_at_the_physics_hz_timestep(self):
        # robot.xml keeps MuJoCo's default 0.002 s timestep; physics_hz=200 must
        # win (browser runtimeTimestep contract), so each control step is 4
        # semi-implicit Euler substeps of 0.005 s.
        result = self.run_runner(BOTLAB_STEPS="10", BOTLAB_REPORT="report.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("asset timestep 0.002 was overridden by physics_hz=200", result.stderr)
        # runner 规范化报告路径（realpath）：macOS 上 /var 是 /private/var 的软链。
        self.assertIn(f"report written: {os.path.realpath(self.report_path)}", result.stderr)
        report = self.read_report()
        self.assertEqual((report["format"], report["version"]), ("botlab-run-report", 1))
        self.assertNotIn("robots", report)
        self.assertEqual(report["run"]["outcome"], "completed")
        self.assertEqual(
            (report["run"]["steps_requested"], report["run"]["steps_completed"]), (10, 10)
        )
        self.assertEqual(report["project"]["controller"], "custom")
        self.assertEqual(report["project"]["directory"], self.project)
        self.assertEqual(report["resets"], [])
        base = report["base"]
        self.assertEqual((base["joint"], base["body"]), ("root", "base"))
        series = base["series"]
        self.assertEqual(series["step"], list(range(11)))
        substeps = 4 * np.arange(11)
        np.testing.assert_allclose(
            [position[2] for position in series["position"]],
            2.0 - 9.81 * 0.005**2 * substeps * (substeps + 1) / 2,
            atol=1e-9,
        )
        np.testing.assert_allclose(
            [velocity[2] for velocity in series["linear_velocity_world"]],
            -9.81 * 0.005 * substeps,
            atol=1e-9,
        )
        np.testing.assert_allclose(series["quaternion_wxyz"][-1], [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(report["metrics"]["height"]["step"], list(range(10)))
        np.testing.assert_allclose(
            report["metrics"]["height"]["value"],
            [position[2] for position in series["position"][:10]],
        )

    def test_error_report_names_the_project_line_resets_and_partial_series(self):
        result = self.run_runner(
            BOTLAB_STEPS="20",
            BOTLAB_REPORT=self.report_path,
            PENDULUM_RESET="3",
            PENDULUM_FAIL="7",
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("policy diverged at step 7", result.stderr)
        self.assertIn("reset requested at control step 3: height check", result.stderr)
        report = self.read_report()
        run = report["run"]
        self.assertEqual((run["outcome"], run["steps_completed"]), ("error", 7))
        error = run["error"]
        self.assertEqual(error["type"], "ValueError")
        self.assertEqual(error["message"], "policy diverged at step 7")
        self.assertEqual(error["step"], 7)
        frame = error["project_frame"]
        self.assertEqual(frame["file"], os.path.join(self.project, "controller.py"))
        self.assertEqual(frame["function"], "step")
        self.assertIn("raise ValueError", frame["code"])
        self.assertIn("Traceback", error["traceback"])
        self.assertEqual(
            report["resets"], [{"step": 3, "reason": "height check", "motion_reset": None}]
        )
        heights = [position[2] for position in report["base"]["series"]["position"]]
        self.assertEqual(report["base"]["series"]["step"], list(range(8)))
        self.assertEqual(heights[0], 2.0)
        self.assertAlmostEqual(heights[4], heights[1])  # one step after the reset

    def test_declaration_failure_still_writes_a_report(self):
        result = self.run_runner(
            BOTLAB_REPORT=self.report_path, PENDULUM_FAIL="not-a-number"
        )
        self.assertEqual(result.returncode, 1)
        report = self.read_report()
        self.assertEqual(report["project"]["directory"], self.project)
        self.assertIsNone(report["project"]["name"])
        self.assertEqual(report["run"]["outcome"], "error")
        self.assertEqual(report["run"]["steps_completed"], 0)
        self.assertIsNone(report["run"]["error"]["step"])
        self.assertEqual(
            report["run"]["error"]["project_frame"]["file"],
            os.path.join(self.project, "controller.py"),
        )
        self.assertIsNone(report["base"])

    def test_console_script_entry_exits_130_and_reports_the_interrupt(self):
        # A caller of main() sees the same exit code as the shell: the
        # interrupt is handled inside main(), after cleanup and the report.
        entry = [
            "-c",
            "import sys; from botlab._runtime.run import main; sys.exit(main())",
        ]
        result = self.run_runner(
            cwd=self.project,
            entry=entry,
            BOTLAB_REPORT=self.report_path,
            PENDULUM_INTERRUPT="5",
        )
        self.assertEqual(result.returncode, 130, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertIn("[botlab.run] interrupted", result.stderr)
        report = self.read_report()
        self.assertEqual(report["run"]["outcome"], "interrupted")
        self.assertEqual(report["run"]["steps_completed"], 5)
        self.assertIsNone(report["run"]["steps_requested"])
        self.assertIsNone(report["run"]["error"])
        self.assertEqual(report["base"]["series"]["step"], list(range(6)))

    def run_in_project(self, args, **env):
        return subprocess.run(
            [sys.executable, "-m", "botlab._runtime.run", *args],
            cwd=self.project,
            env=_runner_env(**env),
            capture_output=True,
            text=True,
            timeout=180,
        )

    def test_usage_help_and_configuration_errors(self):
        result = self.run_in_project([self.project], BOTLAB_STEPS="2")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("completed 2 control steps", result.stderr)

        result = self.run_in_project(["--help"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("usage: botlab run <project directory>", result.stdout)
        for variable in ("BOTLAB_STEPS", "BOTLAB_REPORT", "BOTLAB_REPORT_IO"):
            self.assertIn(variable, result.stdout)

        for args, env, message in (
            ([self.project, "extra"], {}, "usage: botlab run"),
            ([self.root], {}, "is not a BotLab project (no controller.py)"),
            ([self.project, "--report"], {}, "--report needs a path"),
            ([self.project, "--report", "."], {}, "--report is a directory"),
            ([self.project], {"BOTLAB_REPORT_IO": "1"}, "BOTLAB_REPORT_IO needs BOTLAB_REPORT"),
            ([self.project], {"BOTLAB_REPORT": "nowhere/r.json"}, "directory does not exist"),
        ):
            with self.subTest(args=args, env=env):
                result = self.run_in_project(args, **env)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(message, result.stderr)


@pytest.mark.skipif(not MICRODUCK.is_dir(), reason="public/templates/microduck is not checked out")
class MicroduckIoReportTest(unittest.TestCase):
    def test_policy_bank_io_matches_the_policy_action(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "duck.json")
            result = subprocess.run(
                [sys.executable, "-m", "botlab._runtime.run", str(MICRODUCK)],
                env=_runner_env(
                    BOTLAB_STEPS="20", BOTLAB_REPORT=path, BOTLAB_REPORT_IO="1"
                ),
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            with open(path, encoding="utf-8") as handle:
                report = json.load(handle)
            arrays = np.load(os.path.join(directory, report["io"]["file"]))
            self.assertEqual(report["project"]["controller"], "policy")
            # Zero command keeps the state machine in WALK: only the walking
            # policy of the bank runs, once per control step.
            (walk,) = report["io"]["models"]
            self.assertEqual(walk["resource"], "Walking Policy")
            np.testing.assert_array_equal(arrays[walk["step"]], np.arange(20))
            observation = arrays[walk["inputs"][0]["array"]]
            self.assertEqual(observation.shape, (20, 1, 61))
            # Layout from microduck.py: angular velocity (3), projected gravity
            # (3), ... The robot spawns upright and at rest.
            np.testing.assert_allclose(observation[0, 0, :6], [0, 0, 0, 0, 0, -1], atol=1e-6)
            output = arrays[walk["outputs"][0]["array"]].reshape(20, -1)
            # policy_bank(...).action() is the policy-order action itself.
            np.testing.assert_array_equal(arrays[report["io"]["action"]["value"]], output)
            # Then joint position (14), joint velocity (14) and last_action
            # (14): the previous step's policy action.
            np.testing.assert_array_equal(observation[1:, 0, 34:48], output[:-1])
