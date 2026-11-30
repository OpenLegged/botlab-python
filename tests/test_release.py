"""Release package (botlab-export v1) rules beyond the round-trip in
test_project.py: determinism, the assets/ contract of the workspace archive,
and the limits the editor enforces on the packages it imports."""

from __future__ import annotations

import copy
import io
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest

from botlab._host import BotLabError
from botlab._project import load_project, python_release_project_digest
from botlab._release import (
    MAX_COMPILED_ATTACHMENT_BYTES,
    MAX_PROJECT_ARCHIVE_ENTRIES,
    create_release_package,
)
from botlab._site import read_project_export
from tests.conftest import read_release_package


def test_package_is_deterministic(project_dir: Path):
    first = create_release_package(load_project(project_dir), metadata={"name": "Test Duck"})
    second = create_release_package(load_project(project_dir), metadata={"name": "Test Duck"})
    assert first == second
    assert read_project_export(first)["revision"] == read_project_export(second)["revision"]
    # No creation time anywhere: fixed entry timestamps inside and out.
    with zipfile.ZipFile(io.BytesIO(first)) as outer:
        assert {info.date_time for info in outer.infolist()} == {(2000, 1, 1, 0, 0, 0)}
        with zipfile.ZipFile(io.BytesIO(outer.read("project.botlab.zip"))) as inner:
            assert {info.date_time for info in inner.infolist()} == {(2000, 1, 1, 0, 0, 0)}


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        (None, None),
        ({"name": "   "}, None),
        ({"name": 7}, None),
        (
            {"name": " Duck ", "author": "Ada", "description": " x "},
            {"name": "Duck", "author": "Ada", "description": "x"},
        ),
    ],
)
def test_metadata_is_trimmed_and_omitted_when_empty(project_dir: Path, metadata, expected):
    package = create_release_package(load_project(project_dir), metadata=metadata)
    assert ("metadata" in read_release_package(package)["export"]) is (expected is not None)
    assert read_project_export(package)["metadata"] == expected


def test_binary_resource_outside_assets_is_rejected(project_dir: Path):
    """The archive classifies by prefix, so a robot outside assets/ would be
    read back as a text file and break the digest check in the player."""
    (project_dir / "assets" / "robot" / "scene.xml").rename(project_dir / "scene.xml")
    controller = project_dir / "controller.py"
    controller.write_text(
        controller.read_text(encoding="utf-8").replace('Robot("assets/robot/scene.xml"', 'Robot("scene.xml"'),
        encoding="utf-8",
    )
    with pytest.raises(BotLabError, match='source "scene.xml" must be a project file under assets/'):
        create_release_package(load_project(project_dir))


def test_text_entry_under_assets_is_rejected(project_dir: Path):
    project = load_project(project_dir)
    files = {**project.files, "assets/notes.md": "# notes\n"}
    inflated = replace(
        project, files=files, project_digest=python_release_project_digest(project.manifest, files)
    )
    with pytest.raises(BotLabError, match="must not live under assets/.*assets/notes.md"):
        create_release_package(inflated)


def test_shared_resource_file_is_listed_once(project_dir: Path):
    """Two Model resources on one ONNX file: the archive lists the path once
    (under the first declarer); the other resolves through the inventory."""
    controller = project_dir / "controller.py"
    controller.write_text(
        controller.read_text(encoding="utf-8").replace(
            'actor = Model("assets/models/policy.onnx")\n',
            'actor = Model("assets/models/policy.onnx")\ncritic = Model("assets/models/policy.onnx", name="critic")\n',
        ),
        encoding="utf-8",
    )
    package = create_release_package(load_project(project_dir))
    models = [a for a in read_release_package(package)["workspace"]["assets"] if a["role"] == "model"]
    assert [a["path"] for a in models] == ["assets/models/policy.onnx"]
    assert models[0]["resourceId"] == "assets/models/policy.onnx"
    release = read_project_export(package)
    assert [r["id"] for r in release["config"]["project"]["manifest"]["resources"] if r["kind"] == "model"] == [
        "assets/models/policy.onnx",
        "critic",
    ]
    assert [a["path"] for a in release["config"]["assets"] if a["path"].endswith(".onnx")] == [
        "assets/models/policy.onnx"
    ]


def test_mjcf_closure_travels_as_unlisted_inventory(project_dir: Path):
    shared = project_dir / "assets" / "shared"
    shared.mkdir()
    (shared / "body.xml").write_text("<mujoco><worldbody/></mujoco>", encoding="utf-8")
    (shared / "mesh.obj").write_bytes(b"fixture")
    (project_dir / "assets" / "robot" / "scene.xml").write_text(
        "<mujoco><compiler meshdir='../shared'/><include file='../shared/body.xml'/>"
        "<asset><mesh file='mesh.obj'/></asset></mujoco>",
        encoding="utf-8",
    )
    package = create_release_package(load_project(project_dir))
    release = read_release_package(package)
    # Only declared resources are listed; what they include just travels.
    assert {a["path"] for a in release["workspace"]["assets"]} == {
        "assets/robot/scene.xml",
        "assets/models/policy.onnx",
    }
    assert release["entries"]["assets/shared/body.xml"] == b"<mujoco><worldbody/></mujoco>"
    assert release["entries"]["assets/shared/mesh.obj"] == b"fixture"
    # The player's reader inventories every assets/ entry so the includes resolve.
    config = read_project_export(package)["config"]
    assert config["project"]["assetPaths"] == [
        "assets/models/policy.onnx",
        "assets/robot/scene.xml",
        "assets/shared/body.xml",
        "assets/shared/mesh.obj",
    ]
    assert next(a for a in config["assets"] if a["path"] == "assets/shared/mesh.obj") == {
        "resourceId": "file:assets/shared/mesh.obj",
        "source": "assets/shared/mesh.obj",
        "path": "assets/shared/mesh.obj",
    }


def test_declared_file_removed_after_load_is_an_error(project_dir: Path):
    project = load_project(project_dir)
    (project_dir / "assets" / "models" / "policy.onnx").unlink()
    with pytest.raises(BotLabError, match='"assets/models/policy.onnx" is missing or is not a file'):
        create_release_package(project)


def test_archive_entry_limit(project_dir: Path):
    project = load_project(project_dir)
    filler = {f"helpers/m{index:04d}.py": "" for index in range(MAX_PROJECT_ARCHIVE_ENTRIES)}
    files = {**project.files, **filler}
    inflated = replace(
        project, files=files, project_digest=python_release_project_digest(project.manifest, files)
    )
    with pytest.raises(BotLabError, match=f"entries; the editor accepts at most {MAX_PROJECT_ARCHIVE_ENTRIES}"):
        create_release_package(inflated)


def test_compiled_attachment_limit(project_dir: Path):
    project = load_project(project_dir)
    padded = copy.deepcopy(project.compiled_plan)
    padded["nodes"][0]["data"]["padding"] = "x" * MAX_COMPILED_ATTACHMENT_BYTES
    with pytest.raises(BotLabError, match="compiled.json is .* bytes, exceeding the"):
        create_release_package(replace(project, compiled_plan=padded))
