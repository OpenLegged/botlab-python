"""Site assembly tests: closure scan, archive verification, runtime trimming, layout."""

from __future__ import annotations

import json
import re
import zipfile
from io import BytesIO
from pathlib import Path

import pytest

from botlab._host import BotLabError
from botlab._project import load_project
from botlab._release import (
    COMPILED_PLAN_ENTRY,
    WORKSPACE_ARCHIVE_MANIFEST,
    create_project_archive,
)
from botlab._site import (
    SITE_RUNTIME_MANIFEST_FILE,
    _collect_runtime_closure,
    _scan_chunk_references,
    build_site_directory,
    collect_site_asset_roots,
    parse_site_runtime_manifest,
    read_project_archive,
    site_runtime_facts,
    trim_runtime_closure,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _config(**overrides):
    """The release classification input as read_project_archive hands it over."""
    resources = [
        {"id": "robot", "kind": "robot", "source": "assets/robot/scene.xml"},
        {"id": "policy", "kind": "model", "source": "assets/models/policy.onnx"},
    ]
    config = {
        "project": {
            "manifest": {"project": {"name": "T"}, "resources": resources},
            "assetBase": "project",
            "assetPaths": ["assets/robot/scene.xml", "assets/models/policy.onnx"],
            "compiledController": {"kind": "policy-controller-plan"},
        },
        "assets": [
            {"resourceId": resource["id"], "source": resource["source"], "path": resource["source"]}
            for resource in resources
        ],
    }
    config.update(overrides)
    return config


# Mirrors the `when` tables of BotLab's vite-plugin-site-runtime.ts (see
# tests/fixtures/site-runtime-cases.json); every component names one build file
# the chunk scanner sees and one it does not.
RUNTIME_COMPONENTS = {
    "mujoco:single-threaded": {"when": {"mujocoWasmVariant": ["single-threaded"]}, "files": ["assets/mujoco-Q2.wasm"]},
    "mujoco:multi-threaded": {"when": {"mujocoWasmVariant": []}, "files": ["assets/mujoco-mt-Q3.wasm"]},
    "ort:official-1.24.1": {
        "when": {"onnxRuntimeVariant": ["official-1.24.1"], "modelProviders": ["wasm"]},
        "files": ["assets/ort-official.wasm", "assets/ort-official.bundle.min.js"],
    },
    "ort:wasm": {
        "when": {"onnxRuntimeVariant": ["default"], "modelProviders": ["auto", "webgpu", "wasm"]},
        "files": ["assets/ort-wasm-simd-threaded-X1.wasm", "assets/ort-wasm.bundle.min.js"],
    },
    "ort:webgpu": {
        "when": {"onnxRuntimeVariant": ["default"], "modelProviders": ["auto", "webgpu", "webnn"]},
        "files": ["assets/ort-webgpu-X3.wasm", "assets/ort-webgpu.bundle.min.js"],
    },
}


@pytest.fixture()
def mini_snapshot(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A fake UI snapshot with the shapes the closure scanner and the runtime
    manifest understand. Outside the project directory on purpose: the project
    loader walks everything under it."""
    tmp_path = tmp_path_factory.mktemp("ui-snapshot")
    (tmp_path / "embed.html").write_text(
        '<script type="module" src="./assets/embed-abc.js"></script>'
        '<link rel="manifest" href="./embed.webmanifest">'
        '<link rel="icon" href="favicon.svg">',
        encoding="utf-8",
    )
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "embed-abc.js").write_text(
        'import("./chunk-def.js"); fetch("ort-wasm-simd-threaded-X1.wasm");'
        'fetch("ort-webgpu-X3.wasm"); fetch("mujoco-mt-Q3.wasm");'
        'const ignored = `${root}/dyn.js`; const remote = "https://example.com/x.js";'
        'new URL("mujoco-Q2.wasm", import.meta.url)',
        encoding="utf-8",
    )
    (assets / "chunk-def.js").write_text('load("obj-mesh-Y2.wasm")', encoding="utf-8")
    for component in RUNTIME_COMPONENTS.values():
        for name in component["files"]:
            (tmp_path / name).write_bytes(b"wasm-or-js-bytes")
    for name in ("obj-mesh-Y2.wasm", "editor-main-unused.js"):
        (assets / name).write_bytes(b"wasm-or-js-bytes")
    (tmp_path / "embed.webmanifest").write_text("{}", encoding="utf-8")
    (tmp_path / "favicon.svg").write_text("<svg/>", encoding="utf-8")
    obj_parser = tmp_path / "wasm" / "obj-parser"
    obj_parser.mkdir(parents=True)
    (obj_parser / "objParser.js").write_bytes(b"worker")
    (obj_parser / "objParser.wasm").write_bytes(b"wasm")
    (tmp_path / SITE_RUNTIME_MANIFEST_FILE).write_text(
        json.dumps({"version": 1, "components": RUNTIME_COMPONENTS}), encoding="utf-8"
    )
    return tmp_path


def _rezip(entries: dict[str, bytes]) -> bytes:
    """Zip ``name → bytes`` in the given order (containers keep their entry order)."""
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def _entries_of(package: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(BytesIO(package)) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def _legacy_envelope(archive: bytes) -> bytes:
    """The retired botlab-export release envelope around a project archive."""
    compiled = json.dumps(
        {
            "revision": "0" * 64,
            "manifest": {},
            "compiledController": {"kind": "policy-controller-plan", "projectDigest": "0" * 64, "plan": {}},
        },
        separators=(",", ":"),
    ).encode("utf-8")
    return _rezip({"export.json": b"{}", "project.botlab.zip": archive, "compiled.json": compiled})


def _v1_archive(files: dict[str, str], assets: list[dict], **extra) -> bytes:
    """A workspace archive as the editor's save writes it (botlab-project v1)."""
    manifest = {
        "format": "botlab-project",
        "version": 1,
        "files": sorted(files),
        "assets": assets,
        **extra,
    }
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("botlab.project.json", json.dumps(manifest))
        for name, text in files.items():
            archive.writestr(name, text)
    return buffer.getvalue()


def test_closure_scan_collects_quoted_references_only(mini_snapshot: Path):
    files = {
        item.relative_to(mini_snapshot).as_posix()
        for item in mini_snapshot.rglob("*")
        if item.is_file()
    }
    closure = _collect_runtime_closure(mini_snapshot, files)
    assert "index.html" not in closure
    assert "assets/embed-abc.js" in closure
    assert "assets/chunk-def.js" in closure
    assert "assets/ort-wasm-simd-threaded-X1.wasm" in closure
    assert "assets/ort-webgpu-X3.wasm" in closure
    assert "assets/mujoco-Q2.wasm" in closure
    assert "assets/mujoco-mt-Q3.wasm" in closure
    assert "assets/obj-mesh-Y2.wasm" in closure
    assert "assets/editor-main-unused.js" not in closure
    assert "assets/ort-wasm.bundle.min.js" not in closure
    assert "wasm/obj-parser/objParser.js" in closure
    assert "wasm/obj-parser/objParser.wasm" in closure
    assert "embed.webmanifest" in closure
    assert "favicon.svg" in closure


def test_scan_chunk_references_resolves_relative_to_chunk_dir(mini_snapshot: Path):
    index = {"assets/chunk-def.js", "assets/obj-mesh-Y2.wasm"}
    refs = _scan_chunk_references('load("obj-mesh-Y2.wasm")', "assets/chunk-def.js", index)
    assert refs == {"assets/obj-mesh-Y2.wasm"}


def test_collect_site_asset_roots_rules():
    # Everything the release declares is inside the archive: no site directory.
    assert collect_site_asset_roots(_config()) == set()

    unpackaged = _config()
    unpackaged["assets"] = []
    with pytest.raises(BotLabError, match="not packaged in the project archive"):
        collect_site_asset_roots(unpackaged)

    http = _config()
    http["project"]["manifest"]["resources"][1]["source"] = "https://cdn.example.com/p.onnx"
    with pytest.raises(BotLabError, match="unarchived https:"):
        collect_site_asset_roots(http)

    unsafe = _config()
    unsafe["project"]["assetPaths"] = ["../escape.xml"]
    with pytest.raises(BotLabError, match="assetPaths entry"):
        collect_site_asset_roots(unsafe)

    # A v1 editor archive may sit behind a non-portable assetBase: that tree
    # becomes the site root, plus the directory of any root-level source.
    template = _config()
    template["project"]["assetBase"] = "d/template/"
    template["project"]["manifest"]["resources"].append(
        {"id": "shared", "kind": "mesh", "source": "models/go2/body.obj"}
    )
    assert collect_site_asset_roots(template) == {"d/template", "models/go2"}


def test_read_project_archive_rejects_a_legacy_release():
    package = _rezip(
        {
            "release.json": json.dumps({"format": "botlab-release", "version": 3}).encode("utf-8"),
            "project/main.py": b"print('hi')\n",
        }
    )
    with pytest.raises(BotLabError, match="legacy release.zip"):
        read_project_archive(package)


def test_read_project_archive_rejects_a_legacy_envelope(project_dir: Path):
    """The botlab-export envelope (export.json + project.botlab.zip + compiled.json)
    is not accepted as an archive: rebuild, never unwrap silently."""
    archive = create_project_archive(load_project(project_dir))
    with pytest.raises(BotLabError, match="legacy botlab-export release envelope") as error:
        read_project_archive(_legacy_envelope(archive))
    assert "`botlab build`" in str(error.value)


def test_read_project_archive_rejects_a_v1_editor_archive(project_dir: Path):
    """v1 containers (the editor's save) list their files in the manifest and
    never carry a compiled plan; the site reads v2 only."""
    files = {"main.py": "print('hi')\n", "controller.py": "def create_controller(sim):\n    pass\n"}
    with pytest.raises(BotLabError, match=r"Unsupported project archive: format=botlab-project version=1"):
        read_project_archive(_v1_archive(files, []))


def test_build_site_directory_layout(project_dir: Path, mini_snapshot: Path, tmp_path: Path, monkeypatch):
    from botlab import _site

    monkeypatch.setattr(_site, "ensure_browser_runtime", lambda: mini_snapshot)
    package = create_project_archive(load_project(project_dir))
    out_dir = tmp_path / "site"
    stats = build_site_directory(package, out_dir)

    assert stats["project"] == "Test Duck"
    produced = [item for item in out_dir.rglob("*") if item.is_file()]
    assert stats["files"] == len(produced)
    assert stats["total_bytes"] == sum(item.stat().st_size for item in produced)
    assert (out_dir / "index.html").read_text(encoding="utf-8").startswith("<script")
    # The project travels inside release.zip only.
    assert not (out_dir / "project").exists()
    assert (out_dir / "release.zip").read_bytes() == package
    # The release's engine builds (single-threaded MuJoCo, default ORT with a
    # webgpu model) stay, including files the chunk scanner never saw; the
    # others are dropped.
    assert (out_dir / "assets" / "embed-abc.js").is_file()
    assert (out_dir / "assets" / "ort-wasm-simd-threaded-X1.wasm").is_file()
    assert (out_dir / "assets" / "ort-wasm.bundle.min.js").is_file()
    assert (out_dir / "assets" / "ort-webgpu-X3.wasm").is_file()
    assert (out_dir / "assets" / "mujoco-Q2.wasm").is_file()
    assert (out_dir / "wasm" / "obj-parser" / "objParser.wasm").is_file()
    assert not (out_dir / "assets" / "editor-main-unused.js").exists()
    assert not (out_dir / "assets" / "mujoco-mt-Q3.wasm").exists()
    assert not (out_dir / "assets" / "ort-official.wasm").exists()

    with pytest.raises(BotLabError, match="already exists"):
        build_site_directory(package, out_dir)


def test_build_site_directory_requires_the_runtime_manifest(
    project_dir: Path, mini_snapshot: Path, tmp_path: Path, monkeypatch
):
    from botlab import _site

    monkeypatch.setattr(_site, "ensure_browser_runtime", lambda: mini_snapshot)
    (mini_snapshot / SITE_RUNTIME_MANIFEST_FILE).unlink()
    package = create_project_archive(load_project(project_dir))
    with pytest.raises(BotLabError, match="runtime-variants.json"):
        build_site_directory(package, tmp_path / "site")
    assert not (tmp_path / "site").exists()


def test_build_site_directory_refuses_a_planless_archive(
    modify_project_dir: Path, mini_snapshot: Path, tmp_path: Path, monkeypatch
):
    """A planless archive imports into the editor but cannot be played: the site
    refuses it before anything is written."""
    from botlab import _site

    monkeypatch.setattr(_site, "ensure_browser_runtime", lambda: mini_snapshot)
    package = create_project_archive(load_project(modify_project_dir))
    site = tmp_path / "site"
    with pytest.raises(BotLabError, match="carries no compiled plan"):
        build_site_directory(package, site)
    assert not site.exists()


@pytest.mark.parametrize(
    "tamper",
    [
        "missing-manifest",
        "format",
        "version",
        "no-compiled",
        "compiled-not-json",
        "no-controller",
        "digest-shape",
        "sources",
        "extra-entry",
    ],
)
def test_read_project_archive_verifies_every_part(project_dir: Path, tamper: str):
    package = create_project_archive(load_project(project_dir))
    entries = _entries_of(package)
    workspace = json.loads(entries[WORKSPACE_ARCHIVE_MANIFEST])
    compiled = json.loads(entries[COMPILED_PLAN_ENTRY])

    def dump(value: dict) -> bytes:
        return json.dumps(value, separators=(",", ":")).encode("utf-8")

    if tamper == "missing-manifest":
        del entries[WORKSPACE_ARCHIVE_MANIFEST]
        expected = "is missing botlab.project.json"
    elif tamper == "format":
        workspace["format"] = "botlab-release"
        entries[WORKSPACE_ARCHIVE_MANIFEST] = dump(workspace)
        expected = "Unsupported project archive: format=botlab-release"
    elif tamper == "version":
        workspace["version"] = 1
        entries[WORKSPACE_ARCHIVE_MANIFEST] = dump(workspace)
        expected = "Unsupported project archive: format=botlab-project version=1"
    elif tamper == "no-compiled":
        del entries[COMPILED_PLAN_ENTRY]
        expected = "carries no compiled plan \\(no compiled.json\\)"
    elif tamper == "compiled-not-json":
        entries[COMPILED_PLAN_ENTRY] = b"{"
        expected = "compiled.json is not valid JSON"
    elif tamper == "no-controller":
        del compiled["compiledController"]
        entries[COMPILED_PLAN_ENTRY] = dump(compiled)
        expected = "carries no compiled controller plan"
    elif tamper == "digest-shape":
        compiled["compiledController"]["projectDigest"] = "not-a-digest"
        entries[COMPILED_PLAN_ENTRY] = dump(compiled)
        expected = "projectDigest is invalid"
    elif tamper == "sources":
        # Sources edited after compiling: the plan no longer describes this project.
        entries["controller.py"] += b"\n# edited after compiling\n"
        expected = "captured from different project sources"
    else:
        entries["notes.txt"] = b"added after compiling\n"
        expected = "captured from different project sources"

    with pytest.raises(BotLabError, match=expected):
        read_project_archive(_rezip(entries))


def test_site_runtime_conformance_cases():
    """The same vectors BotLab's scripts/site-runtime.test.mjs runs against
    build-embed-plan.mjs: facts per release, and the component ids a release
    keeps once the closure is trimmed."""
    cases = json.loads((FIXTURES / "site-runtime-cases.json").read_text(encoding="utf-8"))

    # One placeholder file per build, as in the mjs test, so the trimmed closure
    # reads directly as "which builds are needed".
    def file_of(component_id: str) -> str:
        stem = re.sub(r"\W+", "-", component_id)
        return f"assets/{stem}.bin"

    def needed_ids(facts: dict) -> list[str]:
        components = {
            component_id: {"when": when, "files": [file_of(component_id)]}
            for component_id, when in cases["components"].items()
        }
        everything = {file_of(component_id) for component_id in components}
        closure, _dropped = trim_runtime_closure(everything, components, facts)
        return [component_id for component_id in components if file_of(component_id) in closure]

    assert len(cases["cases"]) >= 19
    for case in cases["cases"]:
        config = {"project": {"manifest": {"resources": case["resources"]}}}
        if "error" in case:
            with pytest.raises(BotLabError, match=case["error"]):
                site_runtime_facts(config)
            continue
        facts = site_runtime_facts(config)
        assert facts == case["facts"], case["name"]
        assert needed_ids(facts) == case["needed"], case["name"]


def test_parse_site_runtime_manifest_rejects_instead_of_guessing():
    valid = {"version": 1, "components": {"a": {"when": {"modelProviders": ["wasm"]}, "files": ["assets/a.wasm"]}}}
    assert parse_site_runtime_manifest(valid) == valid["components"]
    for value, message in [
        ({"version": 2, "components": {}}, "not a version 1"),
        ({"version": 1, "components": {"a": {"when": {}, "files": []}}}, 'component "a" is malformed'),
        (
            {"version": 1, "components": {"a": {"when": {"gpuTier": ["high"]}, "files": ["assets/a.wasm"]}}},
            'unsupported condition "gpuTier"',
        ),
        (
            {"version": 1, "components": {"a": {"when": {}, "files": ["../outside.wasm"]}}},
            "not a safe site-relative path",
        ),
    ]:
        with pytest.raises(BotLabError, match=message):
            parse_site_runtime_manifest(value)


def test_trim_runtime_closure_drops_reports_and_keeps_shared_files():
    components = {
        "a": {"when": {"modelProviders": ["wasm"]}, "files": ["assets/a.wasm"]},
        "b": {"when": {"modelProviders": ["webgpu"]}, "files": ["assets/b.wasm", "assets/b.js"]},
    }
    result = trim_runtime_closure(
        {"assets/shared.js", "assets/a.wasm", "assets/b.wasm", "assets/b.js"},
        components,
        {"modelProviders": ["wasm"]},
    )
    assert result.closure == {"assets/a.wasm", "assets/shared.js"}
    assert result.dropped == [{"id": "b", "files": ["assets/b.wasm", "assets/b.js"]}]
