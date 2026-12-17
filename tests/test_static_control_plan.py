"""Deploy an existing Control Plan with its project, without re-importing Python."""

import json
import runpy

import pytest

from botlab import open_headless
from botlab._errors import BotLabError
from botlab._project import load_project, python_release_project_digest
from botlab._release import _compiled_plan
from botlab.control_plan import PLAN_FILE, validate_control_plan

pytest.importorskip("onnxruntime")
pytest.importorskip("mujoco")
from tests.test_headless import IDENTITY_ONNX, _pendulum_project  # noqa: E402


@pytest.fixture
def deployed(tmp_path):
    directory = _pendulum_project(tmp_path / "sample", IDENTITY_ONNX)
    (directory / "botlab.identity.json").write_text('{"id":"sample"}')
    project = load_project(directory)
    (directory / PLAN_FILE).write_bytes(_compiled_plan(project)[1])
    return project


def test_plan_registers_a_real_onnx_controller_without_python(deployed, monkeypatch):
    from botlab._runtime import run as runtime

    def unexpected(*args, **kwargs):
        pytest.fail("the control plan must not execute project code")

    monkeypatch.setattr(runtime, "_declare_project", unexpected)
    monkeypatch.setattr(runpy, "run_path", unexpected)
    folder = deployed.project_dir
    with open_headless(folder) as run:
        assert (run.control_hz, run.physics_hz) == (50, 200)
        assert run.manifest["resources"] == deployed.manifest["resources"]
        assert run.physics.model.opt.timestep == pytest.approx(0.005)
        assert run.step().action.tolist() == [1.0]
        run.set_parameter("gain", 0.5)
        run.reset()
        assert run.step().action.tolist() == [0.5]


def test_deployment_digest_includes_identity_and_all_source_files(deployed):
    raw = (deployed.project_dir / PLAN_FILE).read_bytes()
    document = validate_control_plan(raw, deployed.files, expected_digest=deployed.project_digest)
    assert document["compiledController"]["plan"] == deployed.compiled_plan
    with pytest.raises(BotLabError, match="projectDigest"):
        validate_control_plan(raw, deployed.files, expected_digest="0" * 64)
    (deployed.project_dir / "botlab.identity.json").write_text('{"id":"another"}')
    with pytest.raises(BotLabError, match="projectDigest"):
        open_headless(deployed.project_dir)


def test_cli_crlf_project_can_be_opened_locally_but_a_deployment_must_match_exactly(deployed):
    folder = deployed.project_dir
    text = deployed.files["main.py"].replace("\n", "\r\n")
    (folder / "main.py").write_bytes(text.encode())
    with open_headless(folder) as run:
        assert run.step().action.tolist() == [1.0]
    with pytest.raises(BotLabError, match="projectDigest"):
        validate_control_plan(
            (folder / PLAN_FILE).read_bytes(), {**deployed.files, "main.py": text},
            expected_digest=deployed.project_digest,
        )


@pytest.mark.parametrize("bad", [
    "abi", "requirements", "version", "unknown", "callback", "effects", "clock", "asset", "duplicate", "main",
])
def test_invalid_plan_never_falls_back_to_python(deployed, bad):
    folder = deployed.project_dir
    path = folder / PLAN_FILE
    document = json.loads(path.read_bytes())
    controller = document["compiledController"]
    manifest = document["manifest"]
    graph = controller["plan"]
    if bad == "version":
        graph["version"] = True
    elif bad == "abi":
        controller["runtime"]["abi"] = 2
    elif bad == "requirements":
        controller["runtime"]["requiredNodeTypes"] = []
    elif bad == "unknown":
        graph["nodes"][0]["type"] = "future-node"
    elif bad == "callback":
        graph["nodes"][0]["type"] = "proc-python"
    elif bad == "effects":
        manifest["resources"].append({
            "kind": "scene", "id": "world", "source": "procedural://plane", "config": {"effects": "scene.py"},
        })
    elif bad == "clock":
        manifest["runtime"]["physicsHz"] = 201
    elif bad == "asset":
        manifest["resources"][0]["source"] = "../robot.xml"
    elif bad == "main":
        source = deployed.files["main.py"] + "\nraise AssertionError('must not run')"
        (folder / "main.py").write_text(source)
        deployed.files["main.py"] = source
    controller["projectDigest"] = python_release_project_digest(manifest, deployed.files)
    raw = json.dumps(document)
    if bad == "duplicate":
        raw = '{"manifest":null,' + raw[1:]
    path.write_text(raw)
    with pytest.raises(BotLabError):
        open_headless(folder)


def test_missing_asset_stops_before_the_first_step(deployed):
    (deployed.project_dir / "assets/policy.onnx").unlink()
    with pytest.raises(BotLabError, match="policy.onnx"):
        open_headless(deployed.project_dir)
