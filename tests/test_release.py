"""Project archive (project.botlab.zip) rules beyond the round-trip in
test_project.py: determinism, the botlab-project v1 manifest the editor
writes, the assets/ contract of the archive, and the site's release.zip (the
archive plus its compiled.json)."""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest

from botlab._host import BotLabError
from botlab._project import load_project, python_release_project_digest
from botlab._release import (
    COMPILED_PLAN_ENTRY,
    WORKSPACE_ARCHIVE_MANIFEST,
    create_project_archive,
    create_release_zip,
)
from botlab._site import read_project_archive
from tests.conftest import unpack_project_archive


def _names(package: bytes) -> list[str]:
    with zipfile.ZipFile(io.BytesIO(package)) as archive:
        return archive.namelist()


def test_archive_is_deterministic(project_dir: Path):
    project = load_project(project_dir)
    assert create_project_archive(project) == create_project_archive(project)
    assert create_release_zip(project) == create_release_zip(project)
    # No creation time anywhere: fixed entry timestamps.
    with zipfile.ZipFile(io.BytesIO(create_project_archive(project))) as archive:
        assert {info.date_time for info in archive.infolist()} == {(2000, 1, 1, 0, 0, 0)}


def test_project_archive_is_the_editor_v1_container(project_dir: Path):
    """Manifest field for field what the editor's save writes: format, version,
    the sorted text files, one entry per listed asset, assetBase and
    assetPaths; zip order manifest, sorted text, sorted assets."""
    project = load_project(project_dir)
    package = create_project_archive(project)
    with zipfile.ZipFile(io.BytesIO(package)) as archive:
        manifest = json.loads(archive.read(WORKSPACE_ARCHIVE_MANIFEST))
        assert archive.testzip() is None
    assert _names(package) == [
        WORKSPACE_ARCHIVE_MANIFEST,
        *sorted(project.files),
        *sorted(project.asset_paths),
    ]
    assert list(manifest) == ["format", "version", "files", "assets", "assetBase", "assetPaths"]
    assert (manifest["format"], manifest["version"]) == ("botlab-project", 1)
    assert manifest["files"] == sorted(project.files)
    assert manifest["assetBase"] == "project"
    assert manifest["assetPaths"] == sorted(project.asset_paths)
    assert manifest["assets"] == [
        {
            "resourceId": "assets/robot/scene.xml",
            "source": "assets/robot/scene.xml",
            "path": "assets/robot/scene.xml",
            "name": "scene.xml",
            "mimeType": "application/xml",
            "role": "robot",
        },
        {
            "resourceId": "assets/models/policy.onnx",
            "source": "assets/models/policy.onnx",
            "path": "assets/models/policy.onnx",
            "name": "policy.onnx",
            "mimeType": "application/octet-stream",
            "role": "model",
        },
    ]


def test_project_archive_carries_no_compiled_plan(project_dir: Path):
    """compiled.json belongs to the site's release.zip only: `botlab build`
    writes sources and assets, and the release reader refuses the bare package."""
    package = create_project_archive(load_project(project_dir))
    assert unpack_project_archive(package)["compiled"] is None
    assert COMPILED_PLAN_ENTRY not in _names(package)
    with pytest.raises(BotLabError, match="carries no compiled plan"):
        read_project_archive(package)


def test_release_zip_is_the_package_plus_compiled_json(project_dir: Path):
    """release.zip = the project archive byte for byte, plus its compiled.json
    right after the container manifest, compressed like every other entry."""
    project = load_project(project_dir)
    package = create_project_archive(project)
    release = create_release_zip(project)
    assert _names(release) == [WORKSPACE_ARCHIVE_MANIFEST, COMPILED_PLAN_ENTRY, *_names(package)[1:]]
    with zipfile.ZipFile(io.BytesIO(release)) as archive:
        assert {info.compress_type for info in archive.infolist()} == {zipfile.ZIP_DEFLATED}
    packed = unpack_project_archive(package)
    shipped = unpack_project_archive(release)
    assert {name: data for name, data in shipped["entries"].items() if name != COMPILED_PLAN_ENTRY} == (
        packed["entries"]
    )
    assert set(shipped["compiled"]) == {"manifest", "compiledController"}
    assert shipped["compiled"]["manifest"] == project.manifest
    assert shipped["compiled"]["compiledController"]["projectDigest"] == project.project_digest


def test_release_zip_refuses_a_project_without_a_plan(modify_project_dir: Path):
    """The embed has no Python, so a modify= / custom-Controller project has no
    release.zip; its project archive is written all the same."""
    project = load_project(modify_project_dir)
    with pytest.raises(BotLabError, match="carries no compiled plan"):
        create_release_zip(project)
    assert COMPILED_PLAN_ENTRY not in _names(create_project_archive(project))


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
    release = read_project_archive(create_release_zip(load_project(project_dir)))
    assert [r["id"] for r in release["config"]["project"]["manifest"]["resources"] if r["kind"] == "model"] == [
        "assets/models/policy.onnx",
        "critic",
    ]
    assert [a["path"] for a in release["config"]["assets"] if a["path"].endswith(".onnx")] == [
        "assets/models/policy.onnx"
    ]


def test_mjcf_closure_travels_as_inventory_entries(project_dir: Path):
    shared = project_dir / "assets" / "shared"
    shared.mkdir()
    (shared / "body.xml").write_text("<mujoco><worldbody/></mujoco>", encoding="utf-8")
    (shared / "mesh.obj").write_bytes(b"fixture")
    (project_dir / "assets" / "robot" / "scene.xml").write_text(
        "<mujoco><compiler meshdir='../shared'/><include file='../shared/body.xml'/>"
        "<asset><mesh file='mesh.obj'/></asset></mujoco>",
        encoding="utf-8",
    )
    project = load_project(project_dir)
    release = unpack_project_archive(create_project_archive(project))
    assert release["entries"]["assets/shared/body.xml"] == b"<mujoco><worldbody/></mujoco>"
    assert release["entries"]["assets/shared/mesh.obj"] == b"fixture"
    # Only declared resources are declared; what they include is listed the way
    # the editor lists its own inventory, so the includes resolve on import.
    assert {a["path"] for a in release["workspace"]["assets"]} == {
        "assets/robot/scene.xml",
        "assets/models/policy.onnx",
        "assets/shared/body.xml",
        "assets/shared/mesh.obj",
    }
    assert next(a for a in release["workspace"]["assets"] if a["path"] == "assets/shared/body.xml") == {
        "resourceId": "workspace-asset-assets-shared-body.xml",
        "source": "assets/shared/body.xml",
        "path": "assets/shared/body.xml",
        "name": "body.xml",
        "mimeType": "application/octet-stream",
        "role": "mesh",
    }
    config = read_project_archive(create_release_zip(project))["config"]
    assert config["project"]["assetPaths"] == [
        "assets/models/policy.onnx",
        "assets/robot/scene.xml",
        "assets/shared/body.xml",
        "assets/shared/mesh.obj",
    ]
    assert next(a for a in config["assets"] if a["path"] == "assets/shared/mesh.obj") == {
        "resourceId": "workspace-asset-assets-shared-mesh.obj",
        "source": "assets/shared/mesh.obj",
        "path": "assets/shared/mesh.obj",
        "name": "mesh.obj",
        "mimeType": "application/octet-stream",
        "role": "mesh",
    }


def test_inventory_ids_mirror_the_editor_synthetic_ids(project_dir: Path):
    """The editor's uniqueWorkspaceAssetId, mirrored: the path with slashes as
    dashes, sanitized, under ``workspace-asset-``; ``-2``/``-3`` on collision
    (declared resource ids included), in path order."""
    for path in ("a-b/c.obj", "a/b-c.obj", "a-b/c d (1).obj"):
        target = project_dir / "assets" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"mesh")
    (project_dir / "assets" / "robot" / "scene.xml").write_text(
        "<mujoco><compiler meshdir='../'/><asset>"
        "<mesh file='a-b/c.obj'/><mesh file='a/b-c.obj'/><mesh file='a-b/c d (1).obj'/>"
        "</asset></mujoco>",
        encoding="utf-8",
    )
    controller = project_dir / "controller.py"
    controller.write_text(
        controller.read_text(encoding="utf-8").replace(
            'actor = Model("assets/models/policy.onnx")\n',
            'actor = Model("assets/models/policy.onnx")\n'
            'critic = Model("assets/models/policy.onnx", name="workspace-asset-assets-a-b-c.obj")\n',
        ),
        encoding="utf-8",
    )
    project = load_project(project_dir)
    manifest = unpack_project_archive(create_project_archive(project))["workspace"]
    inventory = [a for a in manifest["assets"] if a["resourceId"].startswith("workspace-asset-")]
    assert [(a["resourceId"], a["path"], a["name"]) for a in inventory] == [
        ("workspace-asset-assets-a-b-c-d-1-.obj", "assets/a-b/c d (1).obj", "c d (1).obj"),
        ("workspace-asset-assets-a-b-c.obj-2", "assets/a-b/c.obj", "c.obj"),
        ("workspace-asset-assets-a-b-c.obj-3", "assets/a/b-c.obj", "b-c.obj"),
    ]
    assert all(
        a == {**a, "source": a["path"], "mimeType": "application/octet-stream", "role": "mesh"}
        for a in inventory
    )
    # Every declared id is reserved, listed or not: the critic shares the actor's
    # ONNX file (listed once, under the first declarer) and still owns its id.
    assert [a["resourceId"] for a in manifest["assets"]] == [
        "assets/robot/scene.xml",
        "assets/models/policy.onnx",
        *[a["resourceId"] for a in inventory],
    ]
    assert "workspace-asset-assets-a-b-c.obj" not in [a["resourceId"] for a in manifest["assets"]]
    read_project_archive(create_release_zip(project))


def test_undeclared_files_under_assets_travel_as_inventory_entries(project_dir: Path):
    """The whole assets/ tree travels, the way the editor lists the folder it
    opens: an undeclared model and a note next to it are inventory entries, so
    a package saved in the editor and one built here carry the same files. The
    project walker's skips apply (ignored directories, OS junk)."""
    models = project_dir / "assets" / "models"
    (models / "unrelated.onnx").write_bytes(b"not declared")
    (models / "notes.md").write_text("# notes\n")
    (models / "__pycache__").mkdir()
    (models / "__pycache__" / "policy.cpython-312.pyc").write_bytes(b"cache")
    (models / ".DS_Store").write_bytes(b"junk")
    project = load_project(project_dir)
    release = unpack_project_archive(create_project_archive(project))
    inventory = [a for a in release["workspace"]["assets"] if a["resourceId"].startswith("workspace-asset-")]
    assert [(a["path"], a["role"]) for a in inventory] == [
        ("assets/models/notes.md", "mesh"),
        ("assets/models/unrelated.onnx", "mesh"),
    ]
    assert release["workspace"]["assetPaths"] == [
        "assets/models/notes.md",
        "assets/models/policy.onnx",
        "assets/models/unrelated.onnx",
        "assets/robot/scene.xml",
    ]
    assert release["entries"]["assets/models/unrelated.onnx"] == b"not declared"
    assert not any("__pycache__" in name or name.endswith(".DS_Store") for name in release["entries"])


def test_declared_file_removed_after_load_is_an_error(project_dir: Path):
    project = load_project(project_dir)
    (project_dir / "assets" / "models" / "policy.onnx").unlink()
    with pytest.raises(BotLabError, match='"assets/models/policy.onnx" is missing or is not a file'):
        create_project_archive(project)


def test_project_and_release_archives_accept_more_than_1024_entries(project_dir: Path):
    project = load_project(project_dir)
    filler = {f"helpers/m{index:04d}.py": "" for index in range(1024)}
    files = {**project.files, **filler}
    inflated = replace(
        project, files=files, project_digest=python_release_project_digest(project.manifest, files)
    )
    assert set(filler) <= set(_names(create_project_archive(inflated)))
    release = create_release_zip(inflated)
    controller = read_project_archive(release)["config"]["project"]["compiledController"]
    assert controller["projectDigest"] == inflated.project_digest


def test_release_accepts_over_512_mib_of_uncompressed_assets(project_dir: Path, monkeypatch):
    release = create_release_zip(load_project(project_dir))
    infolist = zipfile.ZipFile.infolist

    def large_assets(archive):
        # The site reads asset metadata only. Model two 300 MiB assets without allocating them.
        entries = infolist(archive)
        for info in entries:
            if info.filename.startswith("assets/"):
                info.file_size = 300 * 1024 * 1024
        return entries

    monkeypatch.setattr(zipfile.ZipFile, "infolist", large_assets)
    assert len(read_project_archive(release)["config"]["assets"]) == 2


def test_site_rejects_inflated_manifest_before_open(project_dir, monkeypatch):
    release = create_release_zip(load_project(project_dir))
    original = zipfile.ZipFile.infolist

    def inflated(archive):
        entries = original(archive)
        next(item for item in entries if item.filename == WORKSPACE_ARCHIVE_MANIFEST).file_size = 2**32
        return entries

    monkeypatch.setattr(zipfile.ZipFile, "infolist", inflated)
    monkeypatch.setattr(zipfile.ZipFile, "open", lambda *_: pytest.fail("opened oversized entry"))
    with pytest.raises(BotLabError, match="text and JSON exceed"):
        read_project_archive(release)


def test_site_bounds_cumulative_text_without_counting_assets(project_dir, monkeypatch):
    release = create_release_zip(load_project(project_dir))
    with zipfile.ZipFile(io.BytesIO(release)) as archive:
        sizes = [info.file_size for info in archive.infolist() if not info.filename.startswith("assets/")]
    monkeypatch.setattr("botlab._site.MAX_SITE_TEXT_BYTES", sum(sizes))
    read_project_archive(release)
    monkeypatch.setattr("botlab._site.MAX_SITE_TEXT_BYTES", sum(sizes) - 1)
    with pytest.raises(BotLabError, match="text and JSON exceed"):
        read_project_archive(release)
