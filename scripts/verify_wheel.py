"""Install and exercise an immutable candidate wheel in a new isolated environment.

Requires uv on PATH. The wheel ships no UI: `botlab run --native` serves the
editor from the separately distributed browser runtime, which candidate
acceptance installs from --browser-runtime before driving the native flow and
assembling a real site for separate browser acceptance. --source-wheel is the
CI contract check for a source checkout. It covers docs, the CLI, control
plan export and headless MuJoCo. The gate never builds or uploads the wheel.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DOCS = ("component-reference.md", "decision-table.md", "error-guide.md")
MAIN = """from botlab import Simulation
from controller import create_controller

sim = Simulation.from_project()
sim.run(create_controller(sim))
"""
CONTROLLER = '''from botlab import PolicyController, Robot, constant, project

project("Wheel Acceptance", control_hz=50, physics_hz=200)
robot = Robot("assets/robot.xml", config={
    "actionDimension": 1,
    "jointQposOffset": 7,
    "jointQvelOffset": 6,
    "defaultJointPositions": [0.0],
    "policyJointOrder": [0],
    "motorJointOrder": [0],
    "actionScale": 1.0,
})

def create_controller(sim):
    return PolicyController(robot, control=constant([0.0]).action())
'''
MJCF = '''<mujoco>
  <option timestep="0.005"/>
  <worldbody>
    <geom type="plane" size="3 3 0.1"/>
    <light pos="0 0 4"/>
    <body name="base" pos="0 0 1.5">
      <freejoint/>
      <geom type="sphere" size="0.15" mass="1"/>
      <body name="pole">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.7" size="0.06" mass="0.5"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor joint="hinge" ctrlrange="-10 10"/></actuator>
</mujoco>
'''
CHECK_INSTALL = '''
import importlib.metadata
import importlib.util
import json
import sys
from pathlib import Path
import botlab
import mujoco
import numpy
import onnxruntime
import websockets

root = Path(botlab.__file__).resolve().parent
assert root.is_relative_to(Path(sys.prefix).resolve()), root
dist = importlib.metadata.distribution("botlab-python")
direct = json.loads(dist.read_text("direct_url.json"))
assert not direct.get("dir_info", {}).get("editable"), direct
assert direct["url"] == Path(sys.argv[1]).as_uri(), direct
assert "archive_info" in direct, direct
scripts = {item.name: item.value for item in dist.entry_points if item.group == "console_scripts"}
assert scripts == {"botlab": "botlab._cli:main"}, scripts
extras = set(dist.metadata.get_all("Provides-Extra", []))
assert {"runtime", "serve"} <= extras and extras.isdisjoint({"target", "gateway"}), extras
assert importlib.util.find_spec("botlab.hil") is None, "unexpected standalone HIL package"
for name in ("component-reference.md", "decision-table.md", "error-guide.md"):
    assert (root / "docs" / name).is_file(), name
assert not any(root.rglob("*.wasm*")), "core wheel contains a WASM runtime"
assert not (root / "ui").exists(), "the package ships no UI; the browser runtime is a separate cache"
print(json.dumps({"package": str(root), "version": dist.version,
                  "mujoco": mujoco.__version__, "direct_url": direct}, indent=2))
'''


def verify_archive(wheel: Path) -> None:
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        required = {f"botlab/docs/{name}" for name in DOCS}
        required.update({"botlab/_cli.py", "botlab/sdk/__init__.py", "botlab/_control_plan.py",
                         "botlab/_runtime/run.py", "botlab/control/serve_service.py"})
        if "botlab/hil.py" in names or any(name.startswith("botlab/hil/") for name in names):
            raise ValueError("wheel contains the retired botlab.hil package")
        if any(".wasm" in name for name in names):
            raise ValueError("core wheel must not contain WASM runtimes (including compressed copies)")
        if any(name.startswith("botlab/ui/") for name in names):
            raise ValueError("the wheel ships no UI snapshot; the browser runtime is a separate archive")
        missing = required - names
        if missing:
            raise ValueError(f"wheel is missing required files: {', '.join(sorted(missing))}")


def native_editor_smoke(out: Path, cli: Path, project: Path, env: dict[str, str]) -> dict:
    """``botlab run --native`` from the installed wheel: the page it serves is
    the editor carrying the runner's socket, ``embed.html`` is not part of a
    local run, and Ctrl+C stops the runner (exit 130). Windows has no SIGINT
    to send a child: the CLI's process tree is ended there instead and the
    exit code is not checked."""
    command = [str(cli), "run", str(project), "--native", "--no-browser",
               "--host", "127.0.0.1", "--port", "0"]
    print(f"[native-editor] {' '.join(command)}", flush=True)
    process = subprocess.Popen(command, cwd=out, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
    output: list[str] = []
    reader = threading.Thread(target=lambda: output.extend(process.stdout), daemon=True)
    reader.start()
    editor_url = None
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if process.poll() is not None:
            break
        editor_url = next((match.group(1) for line in output
                           if (match := re.search(r"Editor: (http://127\.0\.0\.1:\d+)/", line))), None)
        if editor_url and any("Stream: ws://" in line for line in output):
            break
        time.sleep(0.2)
    try:
        if editor_url is None or not any("Stream: ws://" in line for line in output):
            raise RuntimeError("`botlab run --native` did not report its editor and stream; see native-editor.log")
        with urllib.request.urlopen(f"{editor_url}/", timeout=10) as response:
            page = response.read().decode("utf-8")
        if "window.BOTLAB_HIL=" in page:
            raise RuntimeError("the local editor exposes a retired inference session")
        if "window.BOTLAB_NATIVE_DISPLAY=" not in page or "ws://127.0.0.1:" not in page:
            raise RuntimeError("the served editor page does not carry the runner's display socket")
        try:
            urllib.request.urlopen(f"{editor_url}/embed.html", timeout=10)
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
        else:
            raise RuntimeError("embed.html must not be part of a local run")
    finally:
        if process.poll() is None:
            if os.name == "nt":
                # A CLI ended outright cannot stop its runner there: take the
                # whole tree, runner included.
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], check=False)
            else:
                process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        reader.join(timeout=1)
        (out / "native-editor.log").write_text("".join(output), encoding="utf-8")
        print("".join(output), end="", flush=True)
    # The runner's display socket went with the CLI: Ctrl+C makes the CLI stop
    # the runner on its way out, the Windows tree kill takes it along.
    stream_port = int(re.search(r"Stream: ws://127\.0\.0\.1:(\d+)/", "".join(output)).group(1))
    deadline = time.monotonic() + 5
    while True:
        try:
            with socket.create_connection(("127.0.0.1", stream_port), timeout=1):
                pass
        except OSError:
            break
        if time.monotonic() > deadline:
            raise RuntimeError(f"the native runner still holds its display socket (port {stream_port}) after the CLI stopped")
        time.sleep(0.1)
    if os.name != "nt" and (
        process.returncode != 130 or not any("stopping the native run" in line for line in output)
    ):
        raise RuntimeError(f"`botlab run --native` did not stop on Ctrl+C (exit {process.returncode}); see native-editor.log")
    return {"label": "native-editor", "argv": command, "exit_code": process.returncode}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new directory for evidence and venv")
    parser.add_argument("--source-wheel", action="store_true", help="skip editor and site checks that require a separate browser runtime")
    parser.add_argument("--browser-runtime", type=Path,
                        help="separate version-matched runtime archive; required without --source-wheel")
    args = parser.parse_args(argv)
    if not args.source_wheel and args.browser_runtime is None:
        parser.error("--browser-runtime is required for candidate acceptance: `botlab run --native` serves the cached runtime")
    wheel, out = args.wheel.resolve(), args.out.resolve()
    if not wheel.is_file() or wheel.suffix != ".whl":
        parser.error("wheel must be an existing .whl file")
    if out.exists():
        parser.error("--out must be a new directory; existing environments are never modified")
    uv = shutil.which("uv")
    if uv is None:
        parser.error("uv must be installed and available on PATH")
    verify_archive(wheel)
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    runtime = args.browser_runtime.resolve() if args.browser_runtime else None
    if runtime is not None and not runtime.is_file():
        parser.error("--browser-runtime must be an existing archive")
    runtime_digest = hashlib.sha256(runtime.read_bytes()).hexdigest() if runtime else None
    out.mkdir(parents=True)
    (out / "tmp").mkdir()
    env = {
        key: value for key, value in os.environ.items()
        if key not in {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"} and not key.startswith("BOTLAB_")
    }
    env.update({"PYTHONNOUSERSITE": "1", "TMPDIR": str(out / "tmp"),
                "BOTLAB_RUNTIME_CACHE_DIR": str(out / "browser-cache")})
    commands = []
    report = {"wheel": str(wheel), "sha256": digest, "mode": "source" if args.source_wheel
              else "release", "commands": commands, "browser_verified": False}
    if runtime is not None:
        report["browser_runtime"] = {"archive": str(runtime), "sha256": runtime_digest}

    def run(label: str, command: list[str], *, extra_env: dict[str, str] | None = None) -> str:
        print(f"[{label}] {' '.join(command)}", flush=True)
        result = subprocess.run(command, cwd=out, env={**env, **(extra_env or {})},
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=600)
        (out / f"{label}.log").write_text(result.stdout, encoding="utf-8")
        commands.append({"label": label, "argv": command, "exit_code": result.returncode})
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(result.stdout, end="", flush=True)
        if result.returncode:
            raise RuntimeError(f"{label} failed with exit code {result.returncode}; see {out}")
        return result.stdout

    try:
        venv = out / "venv"
        run("venv", [uv, "venv", "--python", sys.executable, str(venv)])
        bin_dir = venv / ("Scripts" if os.name == "nt" else "bin")
        python = bin_dir / ("python.exe" if os.name == "nt" else "python")
        cli = bin_dir / ("botlab.exe" if os.name == "nt" else "botlab")
        run("install", [uv, "pip", "install", "--python", str(python), f"{wheel}[runtime]"])
        run("installed", [str(python), "-I", "-c", CHECK_INSTALL, str(wheel)])
        run("version", [str(cli), "--version"])
        docs_output = run("docs", [str(cli), "docs"])
        if not all(name in docs_output for name in DOCS):
            raise RuntimeError("botlab docs did not list every bundled reference")
        if "installed: False" not in run("ui-status", [str(cli), "ui", "status"]):
            raise RuntimeError("botlab ui status reported a runtime before any was imported")
        project = out / "project"
        project.mkdir()
        # The release archive classifies by prefix: binary resources (the robot
        # MJCF included) must live under assets/, project text files outside it.
        (project / "assets").mkdir()
        for name, content in (("main.py", MAIN), ("controller.py", CONTROLLER),
                              ("assets/robot.xml", MJCF)):
            (project / name).write_text(content, encoding="utf-8")
        run("validate", [str(cli), "validate", str(project)])
        steps_env = {"BOTLAB_STEPS": "30"}
        native_output = run("native", [str(cli), "run", str(project), "--headless"],
                            extra_env=steps_env)
        if "completed 30 control steps" not in native_output:
            raise RuntimeError("native MuJoCo run did not report all requested steps")
        plan = out / "control-plan.json"
        run("build", [str(cli), "build", str(project), "--out", str(out / "project.botlab.zip"),
                      "--control-plan", str(plan)])
        controller = json.loads(plan.read_bytes()).get("compiledController", {})
        if controller.get("kind") != "policy-controller-plan" or controller.get("version") != 1:
            raise RuntimeError("installed CLI failed to export Control Plan v1")
        if (out / "browser-cache").exists():
            raise RuntimeError("compilation or native execution acquired a browser runtime")
        if not args.source_wheel:
            assert runtime is not None
            run("runtime-import", [str(cli), "ui", "fetch", "--archive", str(runtime)])
            if "installed: True" not in run("ui-status-imported", [str(cli), "ui", "status"]):
                raise RuntimeError("botlab ui status did not report the imported runtime")
            commands.append(native_editor_smoke(out, cli, project, env))
            site = out / "site"
            run("site", [str(cli), "build", str(project), "--site", str(site)])
            if not (site / "index.html").is_file() or not any(site.rglob("*.wasm")):
                raise RuntimeError("standalone site is missing runtime files")
            report["site"] = str(site)
        if hashlib.sha256(wheel.read_bytes()).hexdigest() != digest:
            raise RuntimeError("input wheel changed during acceptance")
        if runtime is not None and hashlib.sha256(runtime.read_bytes()).hexdigest() != runtime_digest:
            raise RuntimeError("input browser runtime changed during acceptance")
        report["exit_code"] = 0
        print("PASS: " + ("source wheel contract (Control Plan and headless MuJoCo, no browser acceptance)"
                          if args.source_wheel else "candidate wheel; browser acceptance still required"))
        return 0
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
        report["exit_code"] = 1
        report["error"] = str(error)
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    finally:
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
