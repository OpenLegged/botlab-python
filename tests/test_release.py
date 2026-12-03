"""Project archive (project.botlab.zip) rules beyond the round-trip in
test_project.py: determinism, the assets/ contract of the archive, the
compiled.json entry's placement and compression, and the limits the editor
enforces on the archives it imports."""

from __future__ import annotations

import io
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest

from botlab._host import BotLabError
from botlab._project import load_project, python_release_project_digest
from botlab._release import (
    COMPILED_PLAN_ENTRY,
    MAX_PROJECT_ARCHIVE_ENTRIES,
    WORKSPACE_ARCHIVE_MANIFEST,
    create_project_archive,
)
from botlab._site import read_project_archive
from tests.conftest import unpack_project_archive


def test_archive_is_deterministic(project_dir: Path):
    first = create_project_archive(load_project(project_dir))
    second = create_project_archive(load_project(project_dir))
    assert first == second
    # No creation time anywhere: fixed entry timestamps.
    with zipfile.ZipFile(io.BytesIO(first)) as archive:
        assert {info.date_time for info in archive.infolist()} == {(2000, 1, 1, 0, 0, 0)}


@pytest.mark.parametrize("compression", ["deflate", "stored"])
def test_compiled_json_is_an_entry_like_the_others(project_dir: Path, compression: str):
    """compiled.json sits between the container manifest and the sorted sources
    and takes the archive's compression method, like every other entry."""
    project = load_project(project_dir)
    package = create_project_archive(project, compression=compression)
    with zipfile.ZipFile(io.BytesIO(package)) as archive:
        names = archive.namelist()
        assert names[:2] == [WORKSPACE_ARCHIVE_MANIFEST, COMPILED_PLAN_ENTRY]
        assert names[2 : 2 + len(project.files)] == sorted(project.files)
        assert names[2 + len(project.files) :] == sorted(project.asset_paths)
        methods = {info.filename: info.compress_type for info in archive.infolist()}
    assert set(methods.values()) == {
        zipfile.ZIP_STORED if compression == "stored" else zipfile.ZIP_DEFLATED
    }


def test_archive_rejects_an_unknown_compression(project_dir: Path):
    with pytest.raises(BotLabError, match="archive compression must be 'deflate' or 'stored'"):
        create_project_archive(load_project(project_dir), compression="lzma")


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
        create_project_archive(load_project(project_dir))


def test_text_entry_under_assets_is_rejected(project_dir: Path):
    project = load_project(project_dir)
    files = {**project.files, "assets/notes.md": "# notes\n"}
    inflated = replace(
        project, files=files, project_digest=python_release_project_digest(project.manifest, files)
    )
    with pytest.raises(BotLabError, match="must not live under assets/.*assets/notes.md"):
        create_project_archive(inflated)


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
    package = create_project_archive(load_project(project_dir))
    models = [a for a in unpack_project_archive(package)["workspace"]["assets"] if a["role"] == "model"]
    assert [a["path"] for a in models] == ["assets/models/policy.onnx"]
    assert models[0]["resourceId"] == "assets/models/policy.onnx"
    release = read_project_archive(package)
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
    package = create_project_archive(load_project(project_dir))
    release = unpack_project_archive(package)
    # Only declared resources are listed; what they include just travels.
    assert {a["path"] for a in release["workspace"]["assets"]} == {
        "assets/robot/scene.xml",
        "assets/models/policy.onnx",
    }
    assert release["entries"]["assets/shared/body.xml"] == b"<mujoco><worldbody/></mujoco>"
    assert release["entries"]["assets/shared/mesh.obj"] == b"fixture"
    # The player's reader inventories every assets/ entry so the includes resolve.
    config = read_project_archive(package)["config"]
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
        create_project_archive(project)


def test_archive_entry_limit(project_dir: Path):
    project = load_project(project_dir)
    filler = {f"helpers/m{index:04d}.py": "" for index in range(MAX_PROJECT_ARCHIVE_ENTRIES)}
    files = {**project.files, **filler}
    inflated = replace(
        project, files=files, project_digest=python_release_project_digest(project.manifest, files)
    )
    with pytest.raises(BotLabError, match=f"entries; the editor accepts at most {MAX_PROJECT_ARCHIVE_ENTRIES}"):
        create_project_archive(inflated)
