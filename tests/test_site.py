"""Site assembly tests: closure scan, archive verification, runtime trimming, layout."""

from __future__ import annotations

import json
import re
import zipfile
from io import BytesIO
from pathlib import Path

import pytest

from botlab._host import BotLabError
from botlab._project import compiled_controller_envelope, load_project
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


def _v1_archive(
    files: dict[str, str],
    assets: dict[str, bytes] | None = None,
    compiled: bytes | None = None,
    **manifest_extra,
) -> bytes:
    """A ``botlab-project`` v1 archive as the editor's save writes it (every
    asset an inventory entry), with the site-only ``compiled.json`` when given."""
    manifest = {
        "format": "botlab-project",
        "version": 1,
        "files": sorted(files),
        "assets": [
            {
                "resourceId": f"workspace-asset-{path.replace('/', '-')}",
                "source": path,
                "path": path,
                "name": path.rsplit("/", 1)[-1],
                "mimeType": "application/octet-stream",
                "role": "mesh",
            }
            for path in sorted(assets or {})
        ],
        **manifest_extra,
    }
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(WORKSPACE_ARCHIVE_MANIFEST, json.dumps(manifest))
        if compiled is not None:
            archive.writestr(COMPILED_PLAN_ENTRY, compiled)
        for name, text in files.items():
            archive.writestr(name, text)
        for path, data in sorted((assets or {}).items()):
            archive.writestr(path, data)
    return buffer.getvalue()


def _release(project_dir: Path) -> bytes:
    """A site's ``release.zip`` by hand: the project archive with a
    ``compiled.json`` pinned to its sources inserted after the manifest."""
    project = load_project(project_dir)
    compiled = compiled_controller_envelope(project.compiled_plan, project.manifest, project.files)
    entries = _entries_of(create_project_archive(project))
    manifest = entries.pop(WORKSPACE_ARCHIVE_MANIFEST)
    entries[COMPILED_PLAN_ENTRY] = json.dumps(
        {"manifest": project.manifest, "compiledController": compiled}, separators=(",", ":")
    ).encode("utf-8")
    return _rezip({WORKSPACE_ARCHIVE_MANIFEST: manifest, **entries})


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


_FILES = {"main.py": "print('hi')\n", "controller.py": "def create_controller(sim):\n    pass\n"}


@pytest.mark.parametrize("version", [0, 2, 3])
def test_read_project_archive_rejects_any_version_but_one(version: int):
    """There is one container, the editor's botlab-project version 1; the CLI's
    former v2 (runtime / entry, plan inside) is gone with every other version."""
    with pytest.raises(
        BotLabError,
        match=rf"Unsupported project archive: format=botlab-project version={version}; expected botlab-project version 1",
    ):
        read_project_archive(_v1_archive(_FILES, version=version))


def test_read_project_archive_rejects_another_format():
    with pytest.raises(BotLabError, match="Unsupported project archive: format=botlab-release version=1"):
        read_project_archive(_v1_archive(_FILES, format="botlab-release"))


@pytest.mark.parametrize("missing", ["files", "assets"])
def test_read_project_archive_requires_the_file_and_asset_lists(missing: str):
    """A v1 manifest lists everything in the zip; the reader classifies by
    nothing else, so a manifest without the lists is not a project."""
    entries = _entries_of(_v1_archive(_FILES))
    manifest = json.loads(entries[WORKSPACE_ARCHIVE_MANIFEST])
    del manifest[missing]
    entries[WORKSPACE_ARCHIVE_MANIFEST] = json.dumps(manifest).encode("utf-8")
    with pytest.raises(BotLabError, match="must list its files and assets"):
        read_project_archive(_rezip(entries))


def test_read_project_archive_accepts_an_editor_shaped_release(project_dir: Path):
    """Manifest keys the editor adds (sourceCommit, assetDirectories), another
    JSON layout and another entry order do not matter: the manifest lists
    every entry and compiled.json pins the plan to those sources."""
    release = _release(project_dir)
    expected = read_project_archive(release)
    shipped = _entries_of(release)
    manifest = {
        **json.loads(shipped[WORKSPACE_ARCHIVE_MANIFEST]),
        "sourceCommit": "0f" * 20,
        "assetDirectories": ["assets"],
    }
    reordered = {
        **{name: data for name, data in shipped.items() if name.startswith("assets/")},
        **{name: data for name, data in shipped.items() if not name.startswith("assets/")},
        WORKSPACE_ARCHIVE_MANIFEST: json.dumps(manifest, indent=1).encode("utf-8"),
    }
    assert read_project_archive(_rezip(reordered)) == expected


def test_read_project_archive_rejects_an_unlisted_entry(project_dir: Path):
    """Nothing travels unlisted: a zip entry the manifest does not name is not
    read, even when it sits under assets/."""
    entries = _entries_of(_release(project_dir))
    entries["assets/robot/extra.obj"] = b"smuggled"
    with pytest.raises(
        BotLabError, match='entry "assets/robot/extra.obj" is not listed in botlab.project.json'
    ):
        read_project_archive(_rezip(entries))


def test_read_project_archive_rejects_a_file_listed_twice(project_dir: Path):
    entries = _entries_of(_release(project_dir))
    manifest = json.loads(entries[WORKSPACE_ARCHIVE_MANIFEST])
    manifest["files"] = ["main.py", "main.py", *manifest["files"][1:]]
    entries[WORKSPACE_ARCHIVE_MANIFEST] = json.dumps(manifest).encode("utf-8")
    with pytest.raises(BotLabError, match="lists an invalid or duplicate file path 'main.py'"):
        read_project_archive(_rezip(entries))


@pytest.mark.parametrize(
    "mutate, expected",
    [
        (lambda entry: entry.update(role="bin"), "contains an invalid asset entry"),
        (lambda entry: entry.update(name="models/policy.onnx"), "contains an invalid asset entry"),
        (lambda entry: entry.update(path="models/policy.onnx"), "contains an invalid asset entry"),
        (lambda entry: entry.update(path="assets/models/missing.onnx"), 'asset "assets/models/missing.onnx" is missing'),
        (lambda entry: entry.update(resourceId=""), "contains an invalid asset entry"),
    ],
)
def test_read_project_archive_validates_every_asset_entry(project_dir: Path, mutate, expected):
    """Each entry passes the player's readResourceAssetManifestEntry: id, path
    under assets/, a plain name, a mime type, a known role — and the zip has it."""
    entries = _entries_of(_release(project_dir))
    manifest = json.loads(entries[WORKSPACE_ARCHIVE_MANIFEST])
    mutate(next(a for a in manifest["assets"] if a["role"] == "model"))
    entries[WORKSPACE_ARCHIVE_MANIFEST] = json.dumps(manifest).encode("utf-8")
    with pytest.raises(BotLabError, match=expected):
        read_project_archive(_rezip(entries))


def test_build_site_directory_layout(project_dir: Path, mini_snapshot: Path, tmp_path: Path, monkeypatch):
    from botlab import _site

    monkeypatch.setattr(_site, "ensure_browser_runtime", lambda: mini_snapshot)
    release = _release(project_dir)
    out_dir = tmp_path / "site"
    stats = build_site_directory(release, out_dir)

    assert stats["project"] == "Test Duck"
    produced = [item for item in out_dir.rglob("*") if item.is_file()]
    assert stats["files"] == len(produced)
    assert stats["total_bytes"] == sum(item.stat().st_size for item in produced)
    assert (out_dir / "index.html").read_text(encoding="utf-8").startswith("<script")
    # The project travels inside release.zip only: the site's own copy, the
    # project archive plus its compiled.json — never the bare package.
    assert not (out_dir / "project").exists()
    assert (out_dir / "release.zip").read_bytes() == release
    assert COMPILED_PLAN_ENTRY in _entries_of(release)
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
        build_site_directory(release, out_dir)


def test_build_site_directory_requires_the_runtime_manifest(
    project_dir: Path, mini_snapshot: Path, tmp_path: Path, monkeypatch
):
    from botlab import _site

    monkeypatch.setattr(_site, "ensure_browser_runtime", lambda: mini_snapshot)
    (mini_snapshot / SITE_RUNTIME_MANIFEST_FILE).unlink()
    release = _release(project_dir)
    with pytest.raises(BotLabError, match="runtime-variants.json"):
        build_site_directory(release, tmp_path / "site")
    assert not (tmp_path / "site").exists()


def test_build_site_directory_refuses_a_project_archive(
    project_dir: Path, mini_snapshot: Path, tmp_path: Path, monkeypatch
):
    """The bare project archive (no compiled.json) is not a release: the site
    refuses it before anything is written, whatever the project could compile."""
    from botlab import _site

    monkeypatch.setattr(_site, "ensure_browser_runtime", lambda: mini_snapshot)
    package = create_project_archive(load_project(project_dir))
    site = tmp_path / "site"
    with pytest.raises(BotLabError, match="carries no compiled plan"):
        build_site_directory(package, site)
    assert not site.exists()


def test_build_site_directory_refuses_a_planless_project(
    modify_project_dir: Path, mini_snapshot: Path, tmp_path: Path, monkeypatch
):
    """A modify= project has no release.zip to assemble a site around: refused
    before anything is written, while its project archive still builds."""
    from botlab import _site

    monkeypatch.setattr(_site, "ensure_browser_runtime", lambda: mini_snapshot)
    project = load_project(modify_project_dir)
    package = create_project_archive(project)
    assert COMPILED_PLAN_ENTRY not in _entries_of(package)
    with pytest.raises(BotLabError, match="carries no compiled plan"):
        build_site_directory(package, tmp_path / "site")
    assert not (tmp_path / "site").exists()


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
    package = _release(project_dir)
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
        workspace["version"] = 3
        entries[WORKSPACE_ARCHIVE_MANIFEST] = dump(workspace)
        expected = "Unsupported project archive: format=botlab-project version=3"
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
        # Added after compiling: nothing travels unlisted.
        entries["notes.txt"] = b"added after compiling\n"
        expected = 'entry "notes.txt" is not listed in botlab.project.json'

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
