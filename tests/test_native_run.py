"""The native runner and `botlab run`: wiring, errors, and real runs."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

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


@pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None,
    reason="runtime extras not installed",
)
def test_cli_native_runs_custom_controller_through_the_editor_path(tmp_path, monkeypatch, capsys):
    """`--native` loads the project through the offline packager before spawning the
    runner. A custom Controller must pass that load (no plan, still loadable) and the
    runner must then execute it live, exactly like `--headless`."""
    from botlab import _native
    from botlab._cli import main

    scratch = tmp_path / "scratch"
    ui_dir = scratch / "ui"
    ui_dir.mkdir(parents=True)
    (ui_dir / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(_native, "ensure_browser_runtime", lambda: ui_dir)
    monkeypatch.setenv("BOTLAB_STEPS", "3")
    monkeypatch.setenv("BOTLAB_RUNTIME_CACHE_DIR", str(scratch / "browser-cache"))
    project = tmp_path / "project"
    (project / "assets").mkdir(parents=True)
    (project / "assets" / "robot.xml").write_text(PENDULUM_MJCF, encoding="utf-8")
    (project / "controller.py").write_text(
        PENDULUM_CONTROLLER.replace('"robot.xml"', '"assets/robot.xml"'), encoding="utf-8"
    )
    (project / "main.py").write_text(STANDARD_MAIN, encoding="utf-8")

    assert main(["run", str(project), "--native", "--no-browser",
                 "--host", "127.0.0.1", "--port", "0"]) == 0
    captured = capsys.readouterr()
    assert "running natively" in captured.out
    assert "Editor:" in captured.out
    assert "embed.html" not in captured.out
    assert "completed 3 control steps" in captured.err
    assert not (scratch / "browser-cache").exists()


def test_native_refuses_a_non_loopback_host(project_dir, capsys):
    """The editor drives the runner over a loopback-only socket; a LAN bind
    would serve a page that can never reach it."""
    from botlab._cli import main

    assert main(["run", str(project_dir), "--native", "--no-server", "--host", "0.0.0.0"]) != 0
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
def test_native_runner_restart_spawns_a_fresh_child(tmp_path):
    """The editor's Run: a new child on a new display socket, while `wait`
    keeps waiting instead of reporting the exit the restart caused."""
    import threading

    from botlab._native import NativeRunner

    project = _pendulum_project(tmp_path)
    announced = []
    runner = NativeRunner(project)
    runner.on_display = announced.append
    try:
        first = runner.start()
        assert runner.display_url == first
        exited = []
        waiter = threading.Thread(target=lambda: exited.append(runner.wait()))
        waiter.start()
        second = runner.restart()
        assert second != first
        assert runner.display_url == second
        assert announced == [first, second]
        waiter.join(timeout=0.5)
        assert exited == []
    finally:
        assert runner.stop() == 130  # the runner's own SIGINT exit code
    waiter.join(timeout=5.0)
    assert exited == [130]
    assert runner.display_url is None
    with pytest.raises(RuntimeError, match="not running"):
        runner.wait()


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

    args = build_parser().parse_args(["run", str(project_dir), "--browser", "--no-server"])
    assert args.browser is True
    args = build_parser().parse_args(["run", str(project_dir), "--native", "--no-server"])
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
    """A PolicyController project through the CLI: the native run serves the
    cached editor runtime, reports the editor and stream links (never an
    embed URL) and the step-capped runner completes without a browser."""
    from botlab import _native
    from botlab._cli import main

    ui_dir = tmp_path / "runtime"
    ui_dir.mkdir()
    (ui_dir / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(_native, "ensure_browser_runtime", lambda: ui_dir)
    monkeypatch.setenv("BOTLAB_STEPS", "30")

    project = _microduck_copy(tmp_path)
    assert main(["run", str(project), "--native", "--no-browser", "--port", "0"]) == 0
    captured = capsys.readouterr()
    assert "is running natively" in captured.out
    assert "  ➜  Editor: http://127.0.0.1:" in captured.out
    assert "  ➜  Stream: ws://127.0.0.1:" in captured.out
    assert "embed.html" not in captured.out + captured.err
    assert "completed 30 control steps" in captured.err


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
    importlib.util.find_spec("mujoco") is None or not MICRODUCK_TEMPLATE.is_dir(),
    reason="runtime extras or the botlab checkout missing",
)
def test_cli_native_stops_the_runner_on_sigterm(tmp_path, monkeypatch, capsys):
    """`kill <cli>` is Ctrl+C without a terminal: the CLI stops its runner on
    the way down instead of leaving it holding the display socket."""
    import re
    import signal
    import socket
    import threading

    from botlab import _native
    from botlab._cli import main

    ui_dir = tmp_path / "runtime"
    ui_dir.mkdir()
    (ui_dir / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(_native, "ensure_browser_runtime", lambda: ui_dir)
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
        assert main(["run", str(project), "--native", "--no-browser", "--port", "0"]) == 130
    finally:
        signal.signal(signal.SIGTERM, previous)
    captured = capsys.readouterr()
    assert "stopping the native run" in captured.err
    port = int(re.search(r"Stream: ws://127\.0\.0\.1:(\d+)/", captured.out).group(1))
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=1)
