"""Unit tests for project loading, digest parity, and release packaging."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import pytest

from botlab._host import BotLabError
from botlab._project import (
    canonical_json,
    evict_project_modules,
    is_standard_python_main,
    load_project,
    python_release_project_digest,
    validate_compiled_plan,
)
from botlab._release import (
    COMPILED_ATTACHMENT_ENTRY,
    EXPORT_MANIFEST_ENTRY,
    PROJECT_ARCHIVE_ENTRY,
    WORKSPACE_ARCHIVE_MANIFEST,
    create_release_package,
)
from botlab._site import read_project_export
from tests.conftest import read_release_package

# Packaging validates model bytes when the optional `onnx` dependency is
# installed, so fixtures must be a real (minimal) model, not placeholder bytes.
IDENTITY_ONNX = (Path(__file__).resolve().parent / "assets" / "identity.onnx").read_bytes()

CONTROLLER = '''
from botlab import Model, PolicyController, Robot, concat, project, constant

project("Test Duck", control_hz=50, physics_hz=200)
robot = Robot("assets/robot/scene.xml", preset="robot.preset.yaml")
actor = Model("assets/models/policy.onnx")

def create_controller(sim):
    observation = concat([
        robot.projected_gravity(),
        robot.joint_position(default=robot.default_angles),
    ])
    action = actor(observation).action()
    control = robot.default_angles + robot.action_scale * action[robot.motor_order]
    return PolicyController(robot, control=control)
'''

PRESET = """
kind: robot
actionDimension: 3
jointQposOffset: 7
jointQvelOffset: 6
policyJointOrder: [0, 1, 2]
motorJointOrder: [0, 1, 2]
actionScale: 1.0
defaultJointPositions: [0.1, 0.2, 0.3]
"""

MAIN = (
    "from botlab import Simulation\n"
    "from controller import create_controller\n"
    "\n"
    "sim = Simulation.from_project()\n"
    "sim.run(create_controller(sim))\n"
)


@pytest.fixture()
def project_dir(tmp_path: Path) -> Path:
    (tmp_path / "controller.py").write_text(CONTROLLER, encoding="utf-8")
    (tmp_path / "main.py").write_text(MAIN, encoding="utf-8")
    (tmp_path / "robot.preset.yaml").write_text(PRESET, encoding="utf-8")
    robot_dir = tmp_path / "assets" / "robot"
    robot_dir.mkdir(parents=True)
    (robot_dir / "scene.xml").write_text("<mujoco/>", encoding="utf-8")
    model_dir = tmp_path / "assets" / "models"
    model_dir.mkdir(parents=True)
    (model_dir / "policy.onnx").write_bytes(IDENTITY_ONNX)
    return tmp_path


def test_load_project_collects_manifest_and_plan(project_dir: Path):
    project = load_project(project_dir)
    assert project.manifest["project"]["name"] == "Test Duck"
    resources = {item["id"]: item for item in project.manifest["resources"]}
    assert set(resources) == {"assets/robot/scene.xml", "assets/models/policy.onnx"}
    robot = resources["assets/robot/scene.xml"]
    # preset fields merged into config, source stays project-relative
    assert robot["config"]["actionDimension"] == 3
    assert robot["config"]["policyJointOrder"] == [0, 1, 2]
    assert robot["source"] == "assets/robot/scene.xml"
    assert project.compiled_plan["version"] == 1
    assert project.compiled_plan["robot"] == "assets/robot/scene.xml"
    node_types = {node["type"] for node in project.compiled_plan["nodes"]}
    assert "model-onnx" in node_types
    assert "proc-action-hook" in node_types


def test_load_project_scans_asset_directory(project_dir: Path):
    project = load_project(project_dir)
    assert "assets/robot/scene.xml" in project.asset_paths
    assert "assets/models/policy.onnx" in project.asset_paths


def test_missing_asset_fails_load(project_dir: Path):
    (project_dir / "assets" / "models" / "policy.onnx").unlink()
    with pytest.raises(BotLabError, match="does not exist"):
        load_project(project_dir)


def test_nonstandard_main_rejected(project_dir: Path):
    (project_dir / "main.py").write_text("import controller\n", encoding="utf-8")
    with pytest.raises(BotLabError, match="standard main.py"):
        load_project(project_dir)


def test_legacy_yaml_project_rejected(project_dir: Path):
    (project_dir / "botlab.yaml").write_text("botlab: 1\n", encoding="utf-8")
    with pytest.raises(BotLabError, match="legacy"):
        load_project(project_dir)


def test_is_standard_python_main():
    assert is_standard_python_main(MAIN)
    assert is_standard_python_main(MAIN.replace("\n", "\r\n"))
    assert not is_standard_python_main("print('hi')\n")
    assert not is_standard_python_main(None)


def test_canonical_json_sorts_keys_recursively():
    payload = canonical_json({"z": {"b": 1, "a": 2}, "a": [3, {"y": 1, "x": 2}]})
    parsed = json.loads(payload)
    assert list(parsed) == ["a", "z"]
    assert list(parsed["z"]) == ["a", "b"]
    assert list(parsed["a"][1]) == ["x", "y"]


def test_digest_matches_js_stringify():
    # JS: JSON.stringify(canonicalValue({manifest, files: sortedFiles})) with
    # recursively sorted keys, integer floats as ints, no spaces.
    manifest = {
        "botlab": 1,
        "project": {"entry": "main.py", "name": "P"},
        "parameters": {"v": {"default": 0, "max": 1.0, "min": -1.0}},
        "resources": [{"id": "R", "kind": "robot", "source": "s.xml", "config": {"actionDimension": 2}}],
    }
    files = {"main.py": MAIN, "controller.py": CONTROLLER}
    digest = python_release_project_digest(manifest, files)
    expected_js = (
        '{"files":{"controller.py":'
        + json.dumps(CONTROLLER, ensure_ascii=False)
        + ',"main.py":'
        + json.dumps(MAIN, ensure_ascii=False)
        + '},"manifest":{"botlab":1,"parameters":{"v":{"default":0,"max":1,"min":-1}},'
        '"project":{"entry":"main.py","name":"P"},"resources":[{"config":{"actionDimension":2},'
        '"id":"R","kind":"robot","source":"s.xml"}]}}'
    )
    assert digest == hashlib.sha256(expected_js.encode("utf-8")).hexdigest()


def test_create_release_package_roundtrip(project_dir: Path):
    project = load_project(project_dir)
    package = create_release_package(project, metadata={"name": "Test Duck", "author": "  ", "note": 7})
    with zipfile.ZipFile(io.BytesIO(package)) as outer:
        assert outer.namelist() == [EXPORT_MANIFEST_ENTRY, PROJECT_ARCHIVE_ENTRY, COMPILED_ATTACHMENT_ENTRY]
        compiled_bytes = outer.read(COMPILED_ATTACHMENT_ENTRY)
    release = read_release_package(package)

    # export.json: the two other entries by size and digest; blank or non-string
    # metadata is dropped rather than shipped as an empty label.
    export = release["export"]
    assert export["format"] == "botlab-export"
    assert export["version"] == 1
    assert export["metadata"] == {"name": "Test Duck"}
    archive = release["archive"]

    def integrity(data: bytes) -> dict:
        return {
            "algorithm": "SHA-256",
            "byteLength": len(data),
            "digest": hashlib.sha256(data).hexdigest(),
        }

    assert export["project"] == {"path": PROJECT_ARCHIVE_ENTRY, "integrity": integrity(archive)}
    assert export["compiled"] == {"path": COMPILED_ATTACHMENT_ENTRY, "integrity": integrity(compiled_bytes)}

    # compiled.json: the plan, the manifest it was compiled from and the
    # revision (= digest of the archive) the player pins it to.
    compiled = release["compiled"]
    assert compiled["revision"] == export["project"]["integrity"]["digest"]
    assert compiled["manifest"] == project.manifest
    controller = compiled["compiledController"]
    assert controller["kind"] == "policy-controller-plan"
    assert controller["runtime"]["abi"] == 1
    assert controller["projectDigest"] == project.project_digest

    # project.botlab.zip (botlab-project v2): text entries are exactly the
    # project's text files; assets/ holds the declared resources at their
    # project-relative paths, listed with source === path.
    workspace = release["workspace"]
    assert (workspace["format"], workspace["version"]) == ("botlab-project", 2)
    assert (workspace["runtime"], workspace["entry"]) == ("botlab-python", "main.py")
    entries = release["entries"]
    assert set(entries) == {WORKSPACE_ARCHIVE_MANIFEST, *project.files, "assets/robot/scene.xml", "assets/models/policy.onnx"}
    for path, text in project.files.items():
        assert entries[path].decode("utf-8") == text
    assert entries["assets/models/policy.onnx"] == IDENTITY_ONNX
    assert {asset["path"] for asset in workspace["assets"]} == {"assets/robot/scene.xml", "assets/models/policy.onnx"}
    model = next(asset for asset in workspace["assets"] if asset["role"] == "model")
    assert model == {
        "resourceId": "assets/models/policy.onnx",
        "source": "assets/models/policy.onnx",
        "path": "assets/models/policy.onnx",
        "name": "policy.onnx",
        "mimeType": "application/octet-stream",
        "role": "model",
    }


def test_validate_compiled_plan_rejects_unknown_nodes():
    manifest = {"resources": [{"id": "R", "kind": "robot", "source": "s.xml", "config": {}}]}
    plan = {
        "version": 1,
        "robot": "R",
        "nodes": [{"id": "n1", "type": "proc-nonexistent", "data": {}}],
        "edges": [],
        "output": {"kind": "raw", "controlNodeId": "n1", "policyActionNodeId": "n1"},
    }
    with pytest.raises(BotLabError, match="unsupported node type"):
        validate_compiled_plan(plan, manifest)


def test_validate_compiled_plan_requires_single_action_hook():
    manifest = {"resources": [{"id": "R", "kind": "robot", "source": "s.xml", "config": {}}]}
    plan = {
        "version": 1,
        "robot": "R",
        "nodes": [
            {"id": "a", "type": "obs-constant", "data": {}},
            {"id": "b", "type": "proc-action-hook", "data": {}},
            {"id": "c", "type": "proc-action-hook", "data": {}},
        ],
        "edges": [],
        "output": {"kind": "raw", "controlNodeId": "a", "policyActionNodeId": "b"},
    }
    with pytest.raises(BotLabError, match="exactly one proc-action-hook"):
        validate_compiled_plan(plan, manifest)


def test_modify_hook_project_releases_without_a_compiled_plan(modify_project_dir: Path):
    """modify=... keeps the project in Python (the editor runs it in Pyodide,
    `botlab run --native` locally). Publishing must not depend on compiling:
    the package is written for workspace import with `compiled: null` in the
    manifest and no compiled.json, and the site reader refuses it by name."""
    project = load_project(modify_project_dir)
    assert project.plan_has_modifier is True
    assert project.compiled_plan is None
    assert project.manifest["project"]["name"] == "Test Duck"
    assert "controller.py" in project.files

    package = create_release_package(project, metadata={"name": "Test Duck"})
    assert package == create_release_package(project, metadata={"name": "Test Duck"})
    with zipfile.ZipFile(io.BytesIO(package)) as outer:
        assert set(outer.namelist()) == {EXPORT_MANIFEST_ENTRY, PROJECT_ARCHIVE_ENTRY}
        manifest = json.loads(outer.read(EXPORT_MANIFEST_ENTRY))
        with zipfile.ZipFile(io.BytesIO(outer.read(PROJECT_ARCHIVE_ENTRY))) as inner:
            hook_source = inner.read("controller.py").decode("utf-8")
    assert manifest["compiled"] is None
    assert "modify=soften" in hook_source

    with pytest.raises(BotLabError, match="carries no compiled plan"):
        read_project_export(package)


def test_custom_controller_project_releases_without_a_compiled_plan(custom_controller_project_dir: Path):
    """A custom Controller runs entirely in Python (editor Pyodide, `botlab run
    --native` / `--headless` locally). Loading no longer refuses it: the package is
    written for workspace import with `compiled: null` and no compiled.json, and the
    site reader refuses it by name."""
    project = load_project(custom_controller_project_dir)
    assert project.has_custom_controller is True
    assert project.plan_has_modifier is False
    assert project.compiled_plan is None
    assert project.manifest["project"]["name"] == "Test Duck"

    package = create_release_package(project, metadata={"name": "Test Duck"})
    with zipfile.ZipFile(io.BytesIO(package)) as outer:
        assert set(outer.namelist()) == {EXPORT_MANIFEST_ENTRY, PROJECT_ARCHIVE_ENTRY}
        manifest = json.loads(outer.read(EXPORT_MANIFEST_ENTRY))
        with zipfile.ZipFile(io.BytesIO(outer.read(PROJECT_ARCHIVE_ENTRY))) as inner:
            assert "class Hold(Controller)" in inner.read("controller.py").decode("utf-8")
    assert manifest["compiled"] is None

    with pytest.raises(BotLabError, match="carries no compiled plan"):
        read_project_export(package)


def test_named_robot_sensor_identity_is_not_an_asset_path(project_dir):
    controller = CONTROLLER.replace('Robot("assets/robot/scene.xml",', 'Robot("assets/robot/scene.xml", name="G1",')
    controller += '\nfrom botlab import Sensor\ncamera = Sensor(robot, name="Depth", config={"outputMode": "depth"})\n'
    (project_dir / 'controller.py').write_text(controller)
    loaded = load_project(project_dir)
    sensor = next(r for r in loaded.manifest['resources'] if r['kind'] == 'sensor')
    assert sensor['source'] == 'G1'
    assert loaded.compiled_plan['robot'] == 'G1'
    assert 'G1' not in loaded.asset_paths
    assert 'assets/robot/scene.xml' in loaded.asset_paths
    create_release_package(loaded)


def test_sensor_requires_robot_reference(project_dir):
    (project_dir / 'controller.py').write_text(CONTROLLER + '\nfrom botlab import Sensor\ncamera = Sensor("missing", name="Depth")\n')
    with pytest.raises(BotLabError, match='must reference a declared robot'):
        load_project(project_dir)


def test_project_collects_mjcf_sibling_assets(project_dir):
    shared = project_dir / 'assets/shared'
    shared.mkdir()
    (shared / 'body.xml').write_text('<mujoco><worldbody/></mujoco>')
    (shared / 'mesh.obj').write_bytes(b'fixture')
    (project_dir / 'assets/robot/scene.xml').write_text("""<mujoco><compiler meshdir='../shared'/>
      <include file='../shared/body.xml'/><asset><mesh file='mesh.obj'/></asset></mujoco>""")
    loaded = load_project(project_dir)
    assert {'assets/shared/body.xml', 'assets/shared/mesh.obj'} <= set(loaded.asset_paths)


def test_digest_matches_actual_node_for_number_and_key_boundaries():
    import shutil
    import subprocess

    node = shutil.which('node')
    if node is None:
        pytest.skip('Node is needed for the cross-language digest test')
    values = [6.812889478169382e-05, 1e-7, 1e-6, 1e20, 1e21, -0.0, 5e-324,
              1.7976931348623157e308, 333333333.33333329, 1000000000000000128]
    payload = {'values': values, 'keys': {'10': 1, '2': 2, '01': 3, '\U00010000': 4, '\ue000': 5},
               'text': '中文\n\ud800'}
    expected = subprocess.check_output([node, '-e', '''
const fs=require('fs'); const c=v=>Array.isArray(v)?v.map(c):v&&typeof v==='object'?
Object.fromEntries(Object.keys(v).sort().map(k=>[k,c(v[k])])):v;
process.stdout.write(JSON.stringify(c(JSON.parse(fs.readFileSync(0,'utf8')))));
'''], input=json.dumps(payload).encode()).decode()
    assert canonical_json(payload) == expected


def test_public_angular_velocity_marks_body_frame(project_dir: Path):
    controller = project_dir / "controller.py"
    controller.write_text(
        CONTROLLER.replace("robot.projected_gravity()", "robot.base_angular_velocity()"),
        encoding="utf-8",
    )
    project = load_project(project_dir)
    angular_nodes = [
        node for node in project.compiled_plan["nodes"] if node["type"] == "obs-base-ang-vel"
    ]
    assert len(angular_nodes) == 1
    assert angular_nodes[0]["data"]["rootAngularVelocityFrame"] == "body"
# -- nested config/ declarations --------------------------------------------
#
# The same config/*.yaml split the editor templates ship: declaration data
# lives in yaml, controller.py only references it through read_config. The
# CLI has to collect those files into the release like the browser does.

NESTED_CONTROLLER = '''
from botlab import Model, PolicyController, Robot, concat, project, read_config

runtime = read_config("config/runtime.yaml")
project(
    runtime["name"],
    control_hz=runtime["control_hz"],
    physics_hz=runtime["physics_hz"],
    parameters=read_config("config/parameters.yaml"),
)
robot = Robot("assets/robot/scene.xml", preset="robot.preset.yaml")
actor = Model("assets/models/policy.onnx")

def create_controller(sim):
    observation = concat([
        robot.projected_gravity(),
        robot.joint_position(default=robot.default_angles),
    ])
    action = actor(observation).action()
    control = robot.default_angles + robot.action_scale * action[robot.motor_order]
    return PolicyController(robot, control=control)
'''

RUNTIME_YAML = "name: Nested Config Duck\ncontrol_hz: 50\nphysics_hz: 200\n"
PARAMETERS_YAML = "speed:\n  default: 0.4\n  range: [0, 0.5]\n  step: 0.05\n  unit: m/s\n"

# cf149d18… is pinned byte-for-byte in BotLab's pythonRelease.test.ts; change
# the fixtures and both pins must be recomputed together.
PINNED_DIGEST_HEX = "cf149d18d1f6b4363b3a258d93c85cd6d2b7e848f0e5c1456027d20c7259c4d4"


@pytest.fixture()
def nested_config_project(tmp_path: Path) -> Path:
    (tmp_path / "controller.py").write_text(NESTED_CONTROLLER, encoding="utf-8")
    (tmp_path / "main.py").write_text(MAIN, encoding="utf-8")
    (tmp_path / "robot.preset.yaml").write_text(PRESET, encoding="utf-8")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "runtime.yaml").write_text(RUNTIME_YAML, encoding="utf-8")
    (config_dir / "parameters.yaml").write_text(PARAMETERS_YAML, encoding="utf-8")
    robot_dir = tmp_path / "assets" / "robot"
    robot_dir.mkdir(parents=True)
    (robot_dir / "scene.xml").write_text("<mujoco/>", encoding="utf-8")
    model_dir = tmp_path / "assets" / "models"
    model_dir.mkdir(parents=True)
    (model_dir / "policy.onnx").write_bytes(IDENTITY_ONNX)
    return tmp_path


def test_nested_config_project_reads_yaml_declarations(nested_config_project: Path):
    project = load_project(nested_config_project)
    assert project.manifest["project"]["name"] == "Nested Config Duck"
    assert project.manifest["runtime"]["controlHz"] == 50
    assert project.manifest["runtime"]["physicsHz"] == 200
    assert project.manifest["parameters"]["speed"]["default"] == 0.4
    # config/*.yaml travel in files next to the entrypoints, assets stay out
    assert set(project.files) == {
        "main.py",
        "controller.py",
        "robot.preset.yaml",
        "config/runtime.yaml",
        "config/parameters.yaml",
    }
    assert "assets/robot/scene.xml" in project.asset_paths

    # config/*.yaml travel as text entries under their own project path
    release = read_release_package(create_release_package(project))
    assert release["entries"]["config/runtime.yaml"] == RUNTIME_YAML.encode("utf-8")
    assert release["entries"]["config/parameters.yaml"] == PARAMETERS_YAML.encode("utf-8")


def test_nested_python_package_is_collected_and_evicted(tmp_path: Path):
    package_dir = tmp_path / "helpers"
    package_dir.mkdir()
    (package_dir / "__init__.py").write_text("", encoding="utf-8")
    (package_dir / "math.py").write_text("scale = 3.0\n", encoding="utf-8")
    (tmp_path / "controller.py").write_text(CONTROLLER, encoding="utf-8")
    (tmp_path / "main.py").write_text(MAIN, encoding="utf-8")
    (tmp_path / "robot.preset.yaml").write_text(PRESET, encoding="utf-8")
    robot_dir = tmp_path / "assets" / "robot"
    robot_dir.mkdir(parents=True)
    (robot_dir / "scene.xml").write_text("<mujoco/>", encoding="utf-8")
    model_dir = tmp_path / "assets" / "models"
    model_dir.mkdir(parents=True)
    (model_dir / "policy.onnx").write_bytes(IDENTITY_ONNX)

    project = load_project(tmp_path)
    assert set(project.files) == {
        "main.py",
        "controller.py",
        "robot.preset.yaml",
        "helpers/__init__.py",
        "helpers/math.py",
    }
    # nested modules cache under dotted names; eviction must drop those too
    import sys

    sys.modules["helpers"] = object()
    sys.modules["helpers.math"] = object()
    evict_project_modules(tmp_path)
    assert "helpers" not in sys.modules
    assert "helpers.math" not in sys.modules


def test_walk_skips_dot_entries_written_between_builds(nested_config_project: Path):
    first = load_project(nested_config_project)
    # the CLI writes .botlab/project.json (project identity) into a project
    # after the first build, and macOS drops .DS_Store anywhere — neither may
    # change the collected file set or the digest
    identity = nested_config_project / ".botlab"
    identity.mkdir()
    (identity / "project.json").write_text('{"id": "abc"}\n', encoding="utf-8")
    (nested_config_project / ".DS_Store").write_bytes(b"\x00\x01")
    second = load_project(nested_config_project)
    assert second.files == first.files
    assert second.project_digest == first.project_digest


def test_is_project_text_file_mirrors_editor_paths():
    from botlab._project import is_project_text_file

    for relative in (
        "main.py",
        "controller.py",
        "robot.preset.yaml",
        "pkg/helpers.py",
        "config/runtime.yaml",
        "config/nested/deep.toml",
        "config/x.preset.yaml",
        "README.md",
        "notes/说明.md",
        # 根级 scene.xml 在编辑器侧也是文本文件（xml 在扩展名白名单里）
        "scene.xml",
    ):
        assert is_project_text_file(relative), relative
    for relative in (
        "assets/scene.xml",
        "assets/notes.md",
        "botlab/config.yaml",
        "pkg/botlab/helpers.py",
        ".DS_Store",
        "config/.hidden.yaml",
        "scene notes/x.md",
        "config/x.MD",
        "botlab.project.json",
        "/etc/passwd",
        "a/../b.yaml",
        "policy.onnx",
    ):
        assert not is_project_text_file(relative), relative


def test_project_digest_pinned_with_browser_publisher():
    # The hex is pinned in BotLab's pythonRelease.test.ts over byte-identical
    # literals: config/*.yaml inside files is what keeps the CLI-built and
    # browser-published digests of one project equal.
    manifest = {
        "botlab": 1,
        "project": {"entry": "main.py", "name": "Nested Config Duck"},
        "parameters": {
            "speed": {"default": 0.4, "max": 0.5, "min": 0, "step": 0.05, "unit": "m/s"}
        },
        "resources": [],
    }
    files = {
        "main.py": MAIN,
        "controller.py": NESTED_CONTROLLER,
        "config/runtime.yaml": RUNTIME_YAML,
        "config/parameters.yaml": PARAMETERS_YAML,
    }
    assert python_release_project_digest(manifest, files) == PINNED_DIGEST_HEX


def test_project_digest_matches_the_shared_vectors():
    """The vectors BotLab's build-embed.test.mjs and pythonRelease.test.ts
    replay (mirrored by scripts/sync_sdk.py): all three digest copies must
    answer alike."""
    vectors = json.loads(
        (Path(__file__).resolve().parent / "fixtures" / "project-digest-vectors.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(vectors["cases"]) >= 2
    for vector in vectors["cases"]:
        digest = python_release_project_digest(vector["manifest"], vector["files"])
        assert digest == vector["digest"], vector["name"]
    assert vectors["cases"][0]["digest"] == PINNED_DIGEST_HEX


@pytest.mark.parametrize("path", [
    "results/run.1/output.json", "results/botlab/01.2/2-result.json",
    "results/123/0.json", "results/output.json",
])
def test_runtime_result_paths_are_project_text(path):
    from botlab._project import is_project_text_file

    assert is_project_text_file(path)


@pytest.mark.parametrize("path", [
    "results/run.1/helper.py", "results/run.1/robot.preset.yaml",
    "results/run.1/readme.md", "results/../escape.json", "results//out.json",
])
def test_runtime_result_allowance_preserves_other_path_rules(path):
    from botlab._project import is_project_text_file

    assert not is_project_text_file(path)


def test_runtime_results_do_not_change_release_sources_or_digest(project_dir):
    from botlab._runtime._results import write_result_file

    original = load_project(project_dir)
    paths = ["results/output.json", "results/run.1/output.json", "results/botlab/01.2/2-result.json"]
    for value in (None, {"sample": 2}):
        for path in paths:
            content = json.dumps({"format": "botlab.runtime-result", "version": 1, "data": value})
            write_result_file(project_dir, path, content)
        loaded = load_project(project_dir)
        assert loaded.files == original.files
        assert loaded.project_digest == original.project_digest
        assert loaded.compiled_plan == original.compiled_plan
        release = read_release_package(create_release_package(loaded))
        assert not any(name.startswith("results/") for name in release["entries"])
        assert release["compiled"]["compiledController"]["projectDigest"] == original.project_digest


@pytest.mark.parametrize(("path", "content"), [
    ("results/run.1/input.json", '{"calibration": 12}'),
    ("results/output.json", '{broken'),
    pytest.param("results/output.json", "[" * 10000 + "0" + "]" * 10000, id="deep-input"),
    ("results/output.json", '{"format":"other","version":1,"data":null}'),
    ("results/output.json", '{"format":"botlab.runtime-result","version":2,"data":null}'),
    ("results/output.json", '{"format":"botlab.runtime-result","version":true,"data":null}'),
    ("results/output.json", '{"format":"botlab.runtime-result","version":1}'),
    ("results/output.json", '{"format":"botlab.runtime-result","version":1,"data":NaN}'),
    ("results/output.json", '[{"format":"botlab.runtime-result","version":1,"data":null}]'),
    ("input.json", '{"format":"botlab.runtime-result","version":1,"data":null}'),
])
def test_ordinary_or_invalid_result_json_remains_release_input(project_dir, path, content):
    target = project_dir / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    loaded = load_project(project_dir)
    assert loaded.files[path] == content
    release = read_release_package(create_release_package(loaded))
    assert release["entries"][path] == content.encode("utf-8")
    target.write_text(content + "\n")
    assert load_project(project_dir).project_digest != loaded.project_digest


@pytest.mark.parametrize("data", ["null", "false", "0", "[]", "1e999"])
def test_result_envelope_classification_matches_browser_json(project_dir, data):
    target = project_dir / "results/output.json"
    target.parent.mkdir()
    # JSON.parse treats 1.0 as version 1 and accepts overflowing numeric literals.
    target.write_text('{"format":"botlab.runtime-result","version":1.0,"data":' + data + '}')
    assert "results/output.json" not in load_project(project_dir).files
