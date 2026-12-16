"""A portable control plan uses the same graph and digest as the site."""

import json

import pytest

from botlab._cli import main
from botlab._control_plan import export_control_plan
from botlab._errors import BotLabError
from botlab._project import PLAN_FILE, load_project
from botlab._release import create_project_archive, create_release_zip
from tests.conftest import unpack_project_archive


def test_export_static_plan_is_repeatable_and_not_a_project_input(project_dir):
    path = project_dir / PLAN_FILE
    args = ["build", str(project_dir), "--control-plan", str(path)]
    assert main(args) == 0
    first = path.read_bytes()
    project = load_project(project_dir)
    assert PLAN_FILE not in project.files
    assert "botlab.identity.json" in project.files
    assert first == export_control_plan(project)
    assert first == unpack_project_archive(create_release_zip(project))["entries"]["compiled.json"]
    assert json.loads(first)["compiledController"]["projectDigest"] == project.project_digest
    assert main([*args, "--out", str(project_dir / "project.botlab.zip")]) == 0
    assert path.read_bytes() == first
    package = unpack_project_archive((project_dir / "project.botlab.zip").read_bytes())
    assert PLAN_FILE not in package["entries"]
    assert "assets/models/policy.onnx" in package["entries"]


def test_plan_export_does_not_overwrite_project_inputs(project_dir):
    source = project_dir / "controller.py"
    original = source.read_bytes()
    assert main(["build", str(project_dir), "--control-plan", str(source)]) == 2
    assert source.read_bytes() == original


def test_scene_effects_require_source_even_with_a_valid_graph(project_dir, capsys):
    with (project_dir / "controller.py").open("a", encoding="utf-8") as stream:
        stream.write('\nfrom botlab import Scene\nScene("procedural://plane", config={"effects": "scene.py"})\n')
    (project_dir / "scene.py").write_text("def step(obs, frame): return {}\n")
    project = load_project(project_dir)
    assert project.compiled_plan is None
    assert "scene.py" in unpack_project_archive(create_project_archive(project))["entries"]
    with pytest.raises(BotLabError, match="scene effects"):
        create_release_zip(project)
    target = project_dir / PLAN_FILE
    assert main(["build", str(project_dir), "--control-plan", str(target)]) == 2
    assert "scene effects" in capsys.readouterr().err
    assert not target.exists()


def test_modifier_needs_source(modify_project_dir):
    with pytest.raises(BotLabError, match="source project"):
        export_control_plan(load_project(modify_project_dir))
