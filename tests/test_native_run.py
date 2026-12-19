"""The native runner and `botlab run`: wiring, errors, and real runs."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parent.parent

# A runner the CLI terminates — on Windows, which has no SIGINT to send a child,
# and wherever that is emulated: TerminateProcess's exit code 1, SIGTERM's -15.
TERMINATED_RUNNER_EXIT = 1 if os.name == "nt" else -15
# What stopping the runner answers: its own SIGINT exit code where it can be
# sent SIGINT, TERMINATED_RUNNER_EXIT on Windows.
STOPPED_RUNNER_EXIT = 130 if os.name != "nt" else TERMINATED_RUNNER_EXIT

PENDULUM_MJCF = """<mujoco>
  <worldbody>
    <body name="base" pos="0 0 2">
      <freejoint/>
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

PENDULUM_CONTROLLER = '''\
from botlab import Controller, Robot, project

project("Pendulum Smoke", control_hz=50, physics_hz=200)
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


class Hold(Controller):
    def reset(self):
        pass

    def step(self, observation, frame):
        return [0.0]


def create_controller(sim):
    return Hold(robot)
'''

STANDARD_MAIN = (
    "from botlab import Simulation\n"
    "from controller import create_controller\n"
    "\n"
    "sim = Simulation.from_project()\n"
    "sim.run(create_controller(sim))\n"
)


def _pendulum_project(tmp_path: Path) -> Path:
    (tmp_path / "robot.xml").write_text(PENDULUM_MJCF, encoding="utf-8")
    (tmp_path / "controller.py").write_text(PENDULUM_CONTROLLER, encoding="utf-8")
    (tmp_path / "main.py").write_text(STANDARD_MAIN, encoding="utf-8")
    return tmp_path


def _run_native(project: Path, *extra_env: str) -> subprocess.CompletedProcess:
    env = {**os.environ}
    for item in extra_env:
        key, _, value = item.partition("=")
        env[key] = value
    return subprocess.run(
        [sys.executable, "-m", "botlab._runtime.run", str(project)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


def test_pyproject_exposes_botlab_and_target_agent_entry_points():
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["scripts"] == {"botlab": "botlab._cli:main",
                                          "botlab-agent": "botlab.hil.agent:main",
                                          "botlab-hil-gateway": "botlab.hil.gateway:main"}
    extras = data["project"]["optional-dependencies"]["runtime"]
    assert {"numpy", "mujoco", "onnxruntime", "websockets"} <= {
        requirement.split(">=")[0].split("[")[0] for requirement in extras
    }


def test_usage_error_without_arguments():
    result = subprocess.run(
        [sys.executable, "-m", "botlab._runtime.run"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 2
    assert "usage" in result.stderr


def test_missing_directory_is_reported(tmp_path: Path):
    result = _run_native(tmp_path / "nope")
    assert result.returncode == 2
    assert "project directory not found" in result.stderr


@pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is not None,
    reason="runtime extras installed; the missing-dependency error path needs them absent",
)
def test_missing_runtime_extras_lists_packages(tmp_path: Path):
    result = _run_native(_pendulum_project(tmp_path))
    assert result.returncode != 0
    assert "mujoco" in (result.stderr + result.stdout)


@pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None,
    reason="runtime extras not installed",
)
def test_native_run_completes_control_steps(tmp_path: Path):
    result = _run_native(_pendulum_project(tmp_path), "BOTLAB_STEPS=3")
    assert result.returncode == 0, result.stderr
    assert "completed 3 control steps" in result.stderr


@pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None,
    reason="runtime extras not installed",
)
def test_cli_headless_runs_custom_controller_without_viewer(tmp_path: Path):
    result = subprocess.run(
        [sys.executable, "-m", "botlab._cli", "run", str(_pendulum_project(tmp_path)),
         "--headless"],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "BOTLAB_STEPS": "3", "BOTLAB_DISPLAY": "0",
             "BOTLAB_RUNTIME_CACHE_DIR": str(tmp_path / "browser-cache")},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "completed 3 control steps" in result.stderr
    assert "display ready" not in result.stderr
    assert "Viewer:" not in result.stdout
    assert not (tmp_path / "browser-cache").exists()


def _cli_headless(project: Path, *arguments: str, cwd: Path, **env_overrides: str):
    """`botlab run --headless` as a subprocess, from ``cwd``, without a report
    request inherited from the caller's environment unless overridden."""
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("BOTLAB_REPORT", "BOTLAB_REPORT_IO")
    }
    env.update({
        "BOTLAB_STEPS": "3",
        "BOTLAB_DISPLAY": "0",
        "BOTLAB_RUNTIME_CACHE_DIR": str(cwd / "browser-cache"),
        **env_overrides,
    })
    return subprocess.run(
        [sys.executable, "-m", "botlab._cli", "run", str(project), "--headless", *arguments],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )


@pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None,
    reason="runtime extras not installed",
)
def test_cli_headless_report_flag_wins_over_the_environment_and_resolves_from_the_caller(tmp_path: Path):
    """`botlab run --headless --report PATH` reaches the runner, beats
    BOTLAB_REPORT, and a relative path is the caller's directory — not the
    project's, which the runner enters."""
    import json

    caller = tmp_path / "caller"
    caller.mkdir()
    project = tmp_path / "project"
    project.mkdir()
    _pendulum_project(project)
    result = _cli_headless(project, "--report", "flag.json", cwd=caller, BOTLAB_REPORT="env.json")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "completed 3 control steps" in result.stderr
    assert "report written" in result.stderr
    assert (caller / "flag.json").is_file()
    assert not (caller / "env.json").exists()
    assert not (project / "flag.json").exists()
    report = json.loads((caller / "flag.json").read_text(encoding="utf-8"))
    assert (report["format"], report["version"]) == ("botlab-run-report", 1)
    assert (report["run"]["outcome"], report["run"]["steps_completed"]) == ("completed", 3)
    assert report["io"] is None  # I/O stays opt-in


@pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None,
    reason="runtime extras not installed",
)
def test_cli_headless_report_configuration_error_exits_2_before_running(tmp_path: Path):
    caller = tmp_path / "caller"
    caller.mkdir()
    project = tmp_path / "project"
    project.mkdir()
    _pendulum_project(project)
    result = _cli_headless(project, "--report", "missing/r.json", cwd=caller)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "[botlab.run] --report directory does not exist" in result.stderr
    assert "completed" not in result.stderr  # refused before anything ran
    assert not (caller / "missing").exists()


@pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None,
    reason="runtime extras not installed",
)
def test_runner_writes_results_to_the_directory_it_is_given(tmp_path):
    """On a scratch copy of the project (the editor's Run under --native) the
    CLI points BOTLAB_RESULTS_DIR at the real one: a result the controller
    writes lands there, not in the copy that goes away with the child."""
    project = _assets_pendulum_project(tmp_path)
    (project / "controller.py").write_text(
        PENDULUM_CONTROLLER.replace('"robot.xml"', '"assets/robot.xml"')
        .replace(
            "def create_controller(sim):\n    return Hold(robot)\n",
            "def create_controller(sim):\n    hold = Hold(robot)\n    hold.sim = sim\n    return hold\n",
        )
        .replace(
            "    def step(self, observation, frame):\n        return [0.0]\n",
            "    def step(self, observation, frame):\n"
            '        self.sim.write_result("results/run.json", '
            '\'{"format": "botlab.runtime-result", "version": 1, "data": {"step": 1}}\')\n'
            "        return [0.0]\n",
        ),
        encoding="utf-8",
    )
    real = tmp_path / "elsewhere"
    real.mkdir()
    result = _run_native(project, "BOTLAB_STEPS=1", f"BOTLAB_RESULTS_DIR={real}")
    assert result.returncode == 0, result.stderr
    assert (real / "results" / "run.json").is_file()
    assert not (project / "results").exists()


@pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None,
    reason="runtime extras not installed",
)
def test_cli_native_runs_custom_controller_through_the_editor_path(tmp_path, monkeypatch, capsys):
    """`--native --local-ui` loads the project through the offline packager before spawning
    the runner. A custom Controller must pass that load (no plan, still loadable) and the
    runner must then execute it live, exactly like `--headless`."""
    from botlab import _cli
    from botlab._cli import main

    scratch = tmp_path / "scratch"
    ui_dir = scratch / "ui"
    ui_dir.mkdir(parents=True)
    (ui_dir / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(_cli, "ensure_browser_runtime", lambda: ui_dir)
    monkeypatch.setenv("BOTLAB_STEPS", "3")
    monkeypatch.setenv("BOTLAB_RUNTIME_CACHE_DIR", str(scratch / "browser-cache"))
    project = tmp_path / "project"
    (project / "assets").mkdir(parents=True)
    (project / "assets" / "robot.xml").write_text(PENDULUM_MJCF, encoding="utf-8")
    (project / "controller.py").write_text(
        PENDULUM_CONTROLLER.replace('"robot.xml"', '"assets/robot.xml"'), encoding="utf-8"
    )
    (project / "main.py").write_text(STANDARD_MAIN, encoding="utf-8")

    assert main(["run", str(project), "--native", "--local-ui", "--no-browser",
                 "--host", "127.0.0.1", "--port", "0"]) == 0
    captured = capsys.readouterr()
    assert "running natively" in captured.out
    assert "Editor:" in captured.out
    assert "embed.html" not in captured.out
    assert "completed 3 control steps" in captured.err
    assert not (scratch / "browser-cache").exists()


@pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None,
    reason="runtime extras not installed",
)
def test_cli_native_report_flag_reaches_the_runner_and_wins_over_the_environment(tmp_path, monkeypatch, capsys):
    """Under --native the runner is a child process: --report travels to it as
    BOTLAB_REPORT, overrides the variable the caller already had, and resolves
    against the caller's directory (the child inherits it, not the project)."""
    import json

    from botlab import _cli
    from botlab._cli import main

    scratch = tmp_path / "scratch"
    ui_dir = scratch / "ui"
    ui_dir.mkdir(parents=True)
    (ui_dir / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(_cli, "ensure_browser_runtime", lambda: ui_dir)
    monkeypatch.setenv("BOTLAB_STEPS", "3")
    monkeypatch.setenv("BOTLAB_RUNTIME_CACHE_DIR", str(scratch / "browser-cache"))
    monkeypatch.setenv("BOTLAB_REPORT", str(tmp_path / "from-env.json"))
    monkeypatch.delenv("BOTLAB_REPORT_IO", raising=False)
    project = tmp_path / "project"
    (project / "assets").mkdir(parents=True)
    (project / "assets" / "robot.xml").write_text(PENDULUM_MJCF, encoding="utf-8")
    (project / "controller.py").write_text(
        PENDULUM_CONTROLLER.replace('"robot.xml"', '"assets/robot.xml"'), encoding="utf-8"
    )
    (project / "main.py").write_text(STANDARD_MAIN, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    arguments = ["run", str(project), "--native", "--local-ui", "--no-browser",
                 "--host", "127.0.0.1", "--port", "0"]

    assert main([*arguments, "--report", "from-flag.json"]) == 0
    assert "completed 3 control steps" in capsys.readouterr().err
    assert (tmp_path / "from-flag.json").is_file()
    assert not (tmp_path / "from-env.json").exists()
    assert not (project / "from-flag.json").exists()
    report = json.loads((tmp_path / "from-flag.json").read_text(encoding="utf-8"))
    assert (report["run"]["outcome"], report["run"]["steps_completed"]) == ("completed", 3)

    # An empty --report is no request (the runner's own rule): it leaves the
    # environment's report in place instead of blanking it.
    assert main([*arguments, "--report", ""]) == 0
    assert "completed 3 control steps" in capsys.readouterr().err
    assert (tmp_path / "from-env.json").is_file()
    assert json.loads((tmp_path / "from-env.json").read_text(encoding="utf-8"))["version"] == 1


def test_native_refuses_a_non_loopback_host(project_dir, capsys):
    """The editor drives the runner over a loopback-only socket; a LAN bind
    would serve a page that can never reach it."""
    from botlab._cli import main

    assert main(["run", str(project_dir), "--native", "--host", "0.0.0.0"]) != 0
    captured = capsys.readouterr()
    assert "--native requires --host 127.0.0.1 or localhost" in captured.err


@pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None,
    reason="runtime extras not installed",
)
def test_native_run_rejects_nonexistent_robot_source(tmp_path: Path):
    project = _pendulum_project(tmp_path)
    (project / "robot.xml").unlink()
    result = _run_native(project, "BOTLAB_STEPS=3")
    assert result.returncode != 0
    assert "was not found" in (result.stderr + result.stdout)


@pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None,
    reason="runtime extras not installed",
)
def _assets_pendulum_project(tmp_path: Path) -> Path:
    """The pendulum with its MJCF under assets/ — the shape the editor loads."""
    project = tmp_path / "project"
    (project / "assets").mkdir(parents=True)
    (project / "assets" / "robot.xml").write_text(PENDULUM_MJCF, encoding="utf-8")
    (project / "controller.py").write_text(
        PENDULUM_CONTROLLER.replace('"robot.xml"', '"assets/robot.xml"'), encoding="utf-8"
    )
    (project / "main.py").write_text(STANDARD_MAIN, encoding="utf-8")
    return project


def _display_meta(url: str) -> dict:
    """The runner's first frame to a page: its metadata."""
    import json

    from websockets.sync.client import connect

    with connect(url) as client:
        return json.loads(client.recv(timeout=10))


@pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None,
    reason="runtime extras not installed",
)
def test_native_runner_restart_spawns_a_fresh_child(tmp_path):
    """The editor's Run: a new child on a new display socket, while `wait`
    keeps waiting instead of reporting the exit the restart caused."""
    import threading

    from botlab._native import NativeRunner

    project = _pendulum_project(tmp_path)
    sources = {name: (project / name).read_text(encoding="utf-8") for name in ("main.py", "controller.py")}
    announced = []
    runner = NativeRunner(project)
    runner.on_display = announced.append
    try:
        first = runner.start()
        assert runner.display_url == first
        exited = []
        waiter = threading.Thread(target=lambda: exited.append(runner.wait()))
        waiter.start()
        second = runner.restart(sources)
        assert second != first
        assert runner.display_url == second
        assert announced == [first, second]
        waiter.join(timeout=0.5)
        assert exited == []
    finally:
        assert runner.stop() == STOPPED_RUNNER_EXIT
    waiter.join(timeout=5.0)
    assert exited == [STOPPED_RUNNER_EXIT]
    assert runner.display_url is None
    with pytest.raises(RuntimeError, match="not running"):
        runner.wait()


def test_native_runner_wait_outlives_a_run_that_failed_to_start(tmp_path):
    """A Run on sources that do not start stops the old child and starts
    none: the run is not over (the CLI stays up for the next Run, the page
    shows the failure), and `wait` still ends with stop()."""
    import threading

    from botlab._native import NativeRunner, NativeRunnerStartError

    project = _pendulum_project(tmp_path)
    sources = {name: (project / name).read_text(encoding="utf-8") for name in ("main.py", "controller.py")}
    announced = []
    runner = NativeRunner(project)
    runner.on_display = announced.append
    try:
        first = runner.start()
        exited = []
        waiter = threading.Thread(target=lambda: exited.append(runner.wait()))
        waiter.start()
        with pytest.raises(NativeRunnerStartError) as failed:
            runner.restart({**sources, "controller.py": "def broken(:\n"})
        assert failed.value.exit_code == 1
        assert runner.display_url is None
        waiter.join(timeout=0.5)
        assert waiter.is_alive() and exited == []
        second = runner.restart(sources)
        assert second != first
        waiter.join(timeout=0.5)
        assert waiter.is_alive() and exited == []
        assert announced == [first, second]
    finally:
        assert runner.stop() == STOPPED_RUNNER_EXIT
    waiter.join(timeout=5.0)
    assert exited == [STOPPED_RUNNER_EXIT]


@pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None,
    reason="runtime extras not installed",
)
def test_native_runner_restart_runs_the_editor_sources(tmp_path):
    """Run hands the editor's text files to the new child: written over the
    project's assets in a scratch directory; the files on disk stay as they
    are. The scratch goes with the child."""
    from botlab._native import NativeRunner

    project = _assets_pendulum_project(tmp_path)
    runner = NativeRunner(project)
    try:
        runner.start()
        sources = {name: (project / name).read_text(encoding="utf-8") for name in ("main.py", "controller.py")}
        sources["controller.py"] = sources["controller.py"].replace("Pendulum Smoke", "Editor Draft")
        url = runner.restart(sources)
        assert _display_meta(url)["project"] == "Editor Draft"
        assert "Pendulum Smoke" in (project / "controller.py").read_text(encoding="utf-8")
        (overlay,) = (project / ".botlab").iterdir()
        assert (overlay / "controller.py").read_text(encoding="utf-8") == sources["controller.py"]
        assert (overlay / "assets" / "robot.xml").read_text(encoding="utf-8") == PENDULUM_MJCF
        # Linked, not copied: the asset's own inode.
        assert (
            (overlay / "assets" / "robot.xml").stat().st_ino
            == (project / "assets" / "robot.xml").stat().st_ino
        )
    finally:
        assert runner.stop() == STOPPED_RUNNER_EXIT
    assert list((project / ".botlab").iterdir()) == []


def _emulate_windows_stop(monkeypatch) -> None:
    """What stopping a runner comes to on Windows, where Popen.send_signal()
    refuses SIGINT and nothing is sent: the child is terminated. Any SIGINT the
    code still tries to send raises, as it would there."""
    import signal

    from botlab import _native

    original_send_signal = subprocess.Popen.send_signal

    def send_signal(self, sig):
        # CPython's Windows Popen.send_signal(), minus the console events.
        if self.returncode is not None:
            return
        if sig == signal.SIGTERM:
            original_send_signal(self, sig)  # terminate() comes through here on POSIX
            return
        raise ValueError(f"Unsupported signal: {sig!r}")

    monkeypatch.setattr(_native, "_TERMINATE_CHILD", True)
    monkeypatch.setattr(subprocess.Popen, "send_signal", send_signal)


@pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None,
    reason="runtime extras not installed",
)
def test_native_runner_terminates_a_child_that_takes_no_sigint(tmp_path, monkeypatch):
    """Windows: a Run still replaces the child — the old one is ended, neither
    left running nor failing the request — and stop() still ends the new one."""
    import threading

    from botlab._native import NativeRunner

    _emulate_windows_stop(monkeypatch)
    project = _pendulum_project(tmp_path)
    sources = {name: (project / name).read_text(encoding="utf-8") for name in ("main.py", "controller.py")}
    runner = NativeRunner(project)
    try:
        first = runner.start()
        old = runner._process  # the child the Run has to end
        exited = []
        waiter = threading.Thread(target=lambda: exited.append(runner.wait()), daemon=True)
        waiter.start()
        assert runner.restart(sources) != first
        # The Run ended the old child itself; `wait` follows the new one.
        assert old.poll() == TERMINATED_RUNNER_EXIT
        waiter.join(timeout=0.5)
        assert exited == []
    finally:
        assert runner.stop() == TERMINATED_RUNNER_EXIT
    waiter.join(timeout=5.0)
    assert exited == [TERMINATED_RUNNER_EXIT]


def test_overlay_project_refuses_files_that_are_not_project_text(tmp_path):
    """The page's file set is taken as the project only where it says what a
    project's text files are; nothing is written for a request that isn't."""
    from botlab._native import _overlay_project

    project = _assets_pendulum_project(tmp_path)
    for files in (
        {"../controller.py": ""},
        {"/controller.py": ""},
        {"assets/helper.py": ""},
        {"botlab.yaml": "name: legacy"},
        {"notes.bin": ""},
    ):
        with pytest.raises(ValueError, match="not a project text file path"):
            _overlay_project(project, files)
    assert not (project / ".botlab").exists()


@pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None,
    reason="runtime extras not installed",
)
def test_native_runner_reports_a_child_that_fails_to_start(tmp_path):
    from botlab._native import NativeRunner
    from botlab._server import NativeRunnerStartError

    project = _pendulum_project(tmp_path)
    (project / "controller.py").write_text("def broken(:\n", encoding="utf-8")
    runner = NativeRunner(project)
    with pytest.raises(NativeRunnerStartError) as error:
        runner.start()
    assert error.value.exit_code not in (0, None)
    assert "SyntaxError" in error.value.log
    # The page shows the message alone: it names the child's own error line.
    assert str(error.value).endswith(": SyntaxError: invalid syntax")
    assert runner.display_url is None


def _declare_observation(project: Path, body: str) -> Path:
    controller = project / "controller.py"
    controller.write_text(
        controller.read_text(encoding="utf-8")
        .replace(
            "from botlab import Controller, Robot, project\n",
            "from botlab import Controller, Robot, declare_observation, observation_profile, project\n",
        )
        .replace(
            'project("Pendulum Smoke", control_hz=50, physics_hz=200)\n',
            'project("Pendulum Smoke", control_hz=50, physics_hz=200)\n'
            f'declare_observation(observation_profile(bodies=["{body}"]))\n',
        ),
        encoding="utf-8",
    )
    return project


@pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None,
    reason="runtime extras not installed",
)
def test_native_run_accepts_an_observation_body_that_is_in_the_model(tmp_path: Path):
    result = _run_native(_declare_observation(_pendulum_project(tmp_path), "pole"), "BOTLAB_STEPS=3")
    assert result.returncode == 0, result.stderr
    assert "completed 3 control steps" in result.stderr


@pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None,
    reason="runtime extras not installed",
)
def test_native_run_rejects_an_observation_body_missing_from_the_model(tmp_path: Path):
    # The browser bridge fails registration with the same message; the native
    # runner composes robots only, so a scene body (the soccer ball) cannot
    # exist here and the startup error says so instead of running without it.
    result = _run_native(_declare_observation(_pendulum_project(tmp_path), "soccer_ball"), "BOTLAB_STEPS=3")
    assert result.returncode != 0
    assert 'observation body "soccer_ball" was not found in the composed scene' in result.stderr
    assert "composes robots only" in result.stderr
    assert "completed" not in result.stderr


def test_run_execution_flags_parse(project_dir):
    from botlab._cli import build_parser

    args = build_parser().parse_args(["run", str(project_dir), "--browser"])
    assert args.browser is True
    args = build_parser().parse_args(["run", str(project_dir), "--native"])
    assert args.native is True


def test_require_native_runtime_suggests_editor_fallback(monkeypatch):
    from botlab import _native
    from botlab._runtime import _deps

    class FakeProbe:
        available = ("numpy",)
        missing = ("mujoco", "onnxruntime")

    monkeypatch.setattr(_deps, "probe_runtime_deps", lambda: FakeProbe())
    with pytest.raises(Exception, match=r"drop --native"):
        _native.require_native_runtime()


BOTLAB_CHECKOUT = Path(os.environ.get("BOTLAB_CHECKOUT", REPO_ROOT.parent / "BotLab"))
MICRODUCK_TEMPLATE = BOTLAB_CHECKOUT / "public/templates/microduck"


def _microduck_copy(tmp_path: Path) -> Path:
    """`botlab run` mints botlab.identity.json in the project folder: copy the
    shared checkout's template rather than run it in place."""
    project = tmp_path / "microduck"
    shutil.copytree(MICRODUCK_TEMPLATE, project)
    return project


@pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None or not MICRODUCK_TEMPLATE.is_dir(),
    reason="runtime extras or the botlab checkout missing",
)
def test_cli_run_native_flag_serves_the_editor(tmp_path, monkeypatch, capsys):
    """A PolicyController project through the CLI with `--native --local-ui`:
    the native run serves the cached editor runtime, reports the editor and
    stream links (never an embed URL) and the step-capped runner completes
    without a browser."""
    from botlab import _cli
    from botlab._cli import main

    ui_dir = tmp_path / "runtime"
    ui_dir.mkdir()
    (ui_dir / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(_cli, "ensure_browser_runtime", lambda: ui_dir)
    monkeypatch.setenv("BOTLAB_STEPS", "30")

    project = _microduck_copy(tmp_path)
    assert main(["run", str(project), "--native", "--local-ui", "--no-browser", "--port", "0"]) == 0
    captured = capsys.readouterr()
    assert "is running natively" in captured.out
    assert "  ➜  Editor: http://127.0.0.1:" in captured.out
    assert "  ➜  Stream: ws://127.0.0.1:" in captured.out
    assert "embed.html" not in captured.out + captured.err
    assert "completed 30 control steps" in captured.err


@pytest.mark.skipif(
    os.name == "nt", reason="os.getppid() keeps the creator's pid on Windows"
)
def test_runner_follows_a_cli_that_dies():
    """A SIGKILLed CLI cannot stop its runner: the runner sees the parent go
    and exits as on Ctrl+C instead of keeping its display socket."""
    import signal
    import time

    child = (
        "import os, time\n"
        "from botlab._runtime.run import _follow_parent\n"
        "_follow_parent(poll_seconds=0.1)\n"
        "print(os.getpid(), flush=True)\n"
        "time.sleep(60)\n"
    )
    # The throwaway parent exits once the child has armed its watch.
    parent = subprocess.run(
        [
            sys.executable,
            "-c",
            "import subprocess, sys\n"
            "child = subprocess.Popen([sys.executable, '-c', "
            f"{child!r}], stdout=subprocess.PIPE, text=True)\n"
            "print(child.stdout.readline(), end='', flush=True)\n",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert parent.returncode == 0, parent.stderr
    pid = int(parent.stdout)
    try:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.1)
        pytest.fail("the runner outlived its parent")
    finally:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None
    or not MICRODUCK_TEMPLATE.is_dir()
    or os.name == "nt",
    reason="runtime extras or the botlab checkout missing; SIGTERM does not reach a process on Windows",
)
def test_cli_native_stops_the_runner_on_sigterm(tmp_path, monkeypatch, capsys):
    """`kill <cli>` is Ctrl+C without a terminal: the CLI stops its runner on
    the way down instead of leaving it holding the display socket."""
    import re
    import signal
    import socket
    import threading

    from botlab import _cli, _native
    from botlab._cli import main

    ui_dir = tmp_path / "runtime"
    ui_dir.mkdir()
    (ui_dir / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(_cli, "ensure_browser_runtime", lambda: ui_dir)
    announced = threading.Event()
    announce = _native.NativeRunner._announce

    def announce_then_signal(self, url):
        announce(self, url)
        announced.set()

    monkeypatch.setattr(_native.NativeRunner, "_announce", announce_then_signal)

    def terminate():
        assert announced.wait(timeout=120)
        os.kill(os.getpid(), signal.SIGTERM)

    previous = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    threading.Thread(target=terminate, daemon=True).start()
    try:
        project = _microduck_copy(tmp_path)
        assert main(["run", str(project), "--native", "--local-ui", "--no-browser", "--port", "0"]) == 130
    finally:
        signal.signal(signal.SIGTERM, previous)
    captured = capsys.readouterr()
    assert "stopping the native run" in captured.err
    port = int(re.search(r"Stream: ws://127\.0\.0\.1:(\d+)/", captured.out).group(1))
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=1)


@pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None or os.name == "nt",
    reason="runtime extras not installed; SIGTERM does not reach a process on Windows",
)
def test_cli_native_reports_130_where_the_runner_is_terminated(tmp_path, monkeypatch, capsys):
    """The user ended the run: 130 whatever the child exited with. Where the
    runner is terminated (Windows) it exits 1, and the CLI still reports the
    interrupt, not the child's code."""
    import re
    import signal
    import socket
    import threading

    from botlab import _cli, _native
    from botlab._cli import main

    _emulate_windows_stop(monkeypatch)
    ui_dir = tmp_path / "runtime"
    ui_dir.mkdir()
    (ui_dir / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(_cli, "ensure_browser_runtime", lambda: ui_dir)
    monkeypatch.setenv("BOTLAB_RUNTIME_CACHE_DIR", str(tmp_path / "browser-cache"))
    announced = threading.Event()
    announce = _native.NativeRunner._announce

    def announce_then_signal(self, url):
        announce(self, url)
        announced.set()

    monkeypatch.setattr(_native.NativeRunner, "_announce", announce_then_signal)

    def terminate():
        assert announced.wait(timeout=120)
        os.kill(os.getpid(), signal.SIGTERM)

    previous = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    threading.Thread(target=terminate, daemon=True).start()
    try:
        project = _assets_pendulum_project(tmp_path)
        assert main(["run", str(project), "--native", "--local-ui", "--no-browser", "--port", "0"]) == 130
    finally:
        signal.signal(signal.SIGTERM, previous)
    captured = capsys.readouterr()
    assert "stopping the native run" in captured.err
    port = int(re.search(r"Stream: ws://127\.0\.0\.1:(\d+)/", captured.out).group(1))
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=1)


# ---- `botlab run --native` bridged to a hosted BotLab web page ----

WEB_ORIGIN = "https://botlab.enkeebot.com"


def _link_fields(link: str) -> dict[str, str]:
    """The `#botlab-local=` fields of a bridge link, as the editor reads them."""
    from urllib.parse import parse_qs

    return {key: values[0] for key, values in parse_qs(link.partition("#botlab-local=")[2]).items()}


@pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None or os.name == "nt",
    reason="runtime extras not installed; SIGTERM does not reach a process on Windows",
)
@pytest.mark.parametrize("flags", [["--web-url", WEB_ORIGIN], []], ids=["--web-url", "default"])
def test_cli_native_bridge_opens_the_web_page_and_admits_only_it(tmp_path, monkeypatch, capsys, flags):
    """`botlab run --native`, by default or with `--web-url <page>`: no UI is
    served and the cached runtime is left alone — a runtime is installed here,
    and the run must never ask for it. The link the CLI opens carries the
    runner's socket and session token; the project loads through the bridge;
    and the runner's display socket lets exactly that page's origin in
    (loopback pages, as before, and bare CLI clients too)."""
    import json
    import re
    import signal
    import threading
    import time
    from http.client import HTTPConnection

    from websockets.exceptions import ConnectionClosed
    from websockets.sync.client import connect

    from botlab import _cli, _native
    from botlab._cli import main

    ui_dir = tmp_path / "runtime"
    ui_dir.mkdir()
    # What `--local-ui` would serve.
    asked = []

    def cached():
        asked.append(1)
        return ui_dir

    monkeypatch.setattr(_cli, "ensure_browser_runtime", cached)
    monkeypatch.setenv("BOTLAB_RUNTIME_CACHE_DIR", str(tmp_path / "browser-cache"))
    monkeypatch.delenv("BOTLAB_STEPS", raising=False)
    monkeypatch.delenv("BOTLAB_WEB_URL", raising=False)
    opened = []
    monkeypatch.setattr(_native.webbrowser, "open", opened.append)
    checked = []
    project = _assets_pendulum_project(tmp_path)

    def check_the_page_side():
        deadline = time.monotonic() + 120
        while not opened and time.monotonic() < deadline:
            time.sleep(0.05)
        try:
            (link,) = opened
            fields = _link_fields(link)
            assert link.startswith("https://botlab.enkeebot.com#botlab-local=")
            assert re.fullmatch(r"http://127\.0\.0\.1:[0-9]+", fields["api"])
            assert fields["mode"] == "native"
            # The page's project request, as the editor sends it (preflighted in a browser).
            api = re.fullmatch(r"http://127\.0\.0\.1:([0-9]+)", fields["api"])
            conn = HTTPConnection("127.0.0.1", int(api.group(1)), timeout=10)
            conn.request("GET", "/local-project.json", headers={
                "X-Botlab-Local-Token": fields["localToken"], "Origin": WEB_ORIGIN})
            response = conn.getresponse()
            body = response.read()
            assert (response.status, response.getheader("Access-Control-Allow-Origin")) == (200, WEB_ORIGIN)
            assert json.loads(body)["files"]["main.py"] == STANDARD_MAIN
            conn.request("GET", "/", headers={"Origin": WEB_ORIGIN})
            assert conn.getresponse().status == 404  # no UI on the bridge
            conn.close()
            with connect(fields["ws"], origin=WEB_ORIGIN) as page:
                assert json.loads(page.recv(timeout=10))["project"] == "Pendulum Smoke"
            with connect(fields["ws"], origin="http://127.0.0.1:5173") as loopback_page:
                json.loads(loopback_page.recv(timeout=10))
            with connect(fields["ws"]) as cli_client:  # no Origin at all: diagnostics
                json.loads(cli_client.recv(timeout=10))
            with connect(fields["ws"], origin="https://evil.example") as stranger:
                with pytest.raises(ConnectionClosed) as refused:
                    stranger.recv(timeout=10)
            assert refused.value.rcvd.code == 1008
            checked.append(True)
        finally:
            os.kill(os.getpid(), signal.SIGTERM)  # the user ends the run

    previous = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    threading.Thread(target=check_the_page_side, daemon=True).start()
    try:
        # --no-browser is off on purpose: webbrowser.open is what captures the link.
        assert main(["run", str(project), "--native", "--port", "0", *flags]) == 130
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert checked == [True]
    assert asked == []  # the cached runtime was there, and never asked for
    captured = capsys.readouterr()
    assert "  ➜  Web:    https://botlab.enkeebot.com#botlab-local=" in captured.out
    assert "  ➜  Bridge: http://127.0.0.1:" in captured.out
    assert "  ➜  Stream: ws://127.0.0.1:" in captured.out
    assert "Editor:" not in captured.out and "stopping the native run" in captured.err
    assert not (tmp_path / "browser-cache").exists()


@pytest.mark.skipif(importlib.util.find_spec("mujoco") is None, reason="runtime extras not installed")
def test_cli_native_opens_the_web_page_by_default_on_a_fresh_install(tmp_path, monkeypatch, capsys):
    """A plain `botlab run --native` on an install without the browser runtime
    opens the default BotLab web page through the bridge — the default on any
    install — and has nothing to announce about the cache: it never looked."""
    from botlab import _cli
    from botlab._cli import main
    from botlab._errors import BotLabError

    def missing():
        raise BotLabError("Browser runtime vX is not installed and no download source is configured.")

    monkeypatch.setattr(_cli, "ensure_browser_runtime", missing)
    monkeypatch.setenv("BOTLAB_STEPS", "3")
    monkeypatch.delenv("BOTLAB_WEB_URL", raising=False)
    project = _assets_pendulum_project(tmp_path)
    assert main(["run", str(project), "--native", "--no-browser", "--port", "0"]) == 0
    captured = capsys.readouterr()
    assert "  ➜  Web:    https://botlab.enkeebot.com#botlab-local=" in captured.out
    assert "  ➜  Bridge: http://127.0.0.1:" in captured.out
    assert "Editor:" not in captured.out and "cached browser runtime" not in captured.out
    assert "completed 3 control steps" in captured.err
