"""Assemble a self-contained static site around a built release package.

``botlab build --site <dir>`` turns a project into a directory that can be
pushed to any static host (GitHub Pages included) with zero configuration:

    <dir>/
    ├── index.html            ← the UI snapshot's embed.html, renamed
    ├── assets/…              ← the embed runtime closure this release can request
    ├── wasm/obj-parser/…     ← the module-string referenced terrain runtime
    └── release.zip           ← the release package, fetched by './release.zip'

Every runtime URL is page-relative, so the site works from a sub-path such as
``user.github.io/<repo>/`` and needs no COOP/COEP headers (the embed runtime
is single-threaded). The project travels inside the package only: the site is
assembled from the ``botlab-export`` envelope itself — verified the way the
embed player verifies it on load — and the optional engine builds are trimmed
with the snapshot's ``runtime-variants.json``. Both mirror BotLab's
``scripts/build-embed-plan.mjs``; ``tests/fixtures/site-runtime-cases.json``
pins the two implementations to the same answers.
"""

from __future__ import annotations

import hashlib
import io
import json
import posixpath
import re
import shutil
import zipfile
import zlib
from pathlib import Path
from typing import Any, NamedTuple

from ._browser_runtime import ensure_browser_runtime
from ._host import BotLabError
from ._project import python_release_project_digest
from ._release import (
    COMPILED_ATTACHMENT_ENTRY,
    EXPORT_MANIFEST_ENTRY,
    MAX_COMPILED_ATTACHMENT_BYTES,
    MAX_PROJECT_ARCHIVE_ENTRIES,
    PROJECT_ARCHIVE_ENTRY,
    PROJECT_EXPORT_FORMAT,
    PROJECT_EXPORT_VERSION,
    WORKSPACE_ARCHIVE_MANIFEST,
)

MAX_RELEASE_ZIP_BYTES = 200 * 1024 * 1024
MAX_RELEASE_UNCOMPRESSED_BYTES = 512 * 1024 * 1024
MAX_EXPORT_MANIFEST_BYTES = 64 * 1024
EXPORT_ENTRIES = frozenset({EXPORT_MANIFEST_ENTRY, PROJECT_ARCHIVE_ENTRY, COMPILED_ATTACHMENT_ENTRY})
ASSETS_PREFIX = "assets/"

SITE_RUNTIME_MANIFEST_FILE = "runtime-variants.json"
SITE_RUNTIME_MANIFEST_VERSION = 1
SITE_RUNTIME_FACTS = frozenset({"mujocoWasmVariant", "onnxRuntimeVariant", "modelProviders"})
MUJOCO_WASM_VARIANTS = ("single-threaded",)

_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
_SHA256_HEX = re.compile(r"^[a-f0-9]{64}$")
_QUOTED_STRING = re.compile(r"[\"'`]([^\"'`\s]{2,160})[\"'`]")
_HTML_REFERENCE = re.compile(r'(?:src|href)="([^"]+)"')


def _is_record(value: Any) -> bool:
    return isinstance(value, dict)


def _is_safe_site_path(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) > 0
        and not value.startswith("/")
        and "\\" not in value
        and not _SCHEME.match(value)
        and all(part not in ("", ".", "..") for part in value.split("/"))
    )


def _require_safe_site_path(value: Any, label: str) -> str:
    if not _is_safe_site_path(value):
        raise BotLabError(f'Release {label} is not a safe site-relative path: "{value}".')
    return value


def _source_scheme(source: str) -> str | None:
    match = _SCHEME.match(source)
    return match.group(0)[:-1].lower() if match else None


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"{value} is not valid JSON")


def _parse_json(data: bytes, label: str, name: str) -> Any:
    subject = f"{label} {name}" if label else name
    try:
        return json.loads(data.decode("utf-8"), parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, ValueError) as error:
        raise BotLabError(f"{subject} is not valid JSON: {error}") from error


def _resolve_relative_reference(raw: str, base_dir: str) -> str | None:
    clean = raw.split("?")[0].split("#")[0]
    if not clean or "${" in clean or _SCHEME.match(clean):
        return None
    if clean.startswith("/"):
        return clean.lstrip("/")
    resolved = base_dir.split("/") if base_dir else []
    for segment in clean.split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            if not resolved:
                return None
            resolved.pop()
        else:
            resolved.append(segment)
    return "/".join(resolved)


def _scan_chunk_references(source: str, chunk_file: str, file_index: set[str]) -> set[str]:
    base_dir = posixpath.dirname(chunk_file)
    references: set[str] = set()
    for match in _QUOTED_STRING.finditer(source):
        resolved = _resolve_relative_reference(match.group(1), "" if base_dir == "." else base_dir)
        if resolved and resolved in file_index:
            references.add(resolved)
    return references


def _collect_runtime_closure(snapshot_dir: Path, file_index: set[str]) -> set[str]:
    html = (snapshot_dir / "embed.html").read_text(encoding="utf-8")
    closure: set[str] = set()
    queue: list[str] = []
    for match in _HTML_REFERENCE.finditer(html):
        resolved = _resolve_relative_reference(match.group(1), "")
        if not resolved:
            continue
        closure.add(resolved)
        if resolved.endswith(".js"):
            queue.append(resolved)
    while queue:
        file = queue.pop()
        path = snapshot_dir / file
        if not path.is_file():
            raise BotLabError(f'UI snapshot closure references missing file "{file}".')
        for reference in _scan_chunk_references(
            path.read_text(encoding="utf-8"), file, file_index
        ):
            if reference in closure:
                continue
            closure.add(reference)
            if reference.endswith(".js"):
                queue.append(reference)
    # The obj-parser worker is referenced by a module string constant
    # ('wasm/obj-parser/objParser.js'), not by the chunk closure; carry it
    # explicitly and fail loudly when the snapshot lacks it.
    if not (snapshot_dir / "wasm/obj-parser/objParser.js").is_file():
        raise BotLabError("UI snapshot is missing wasm/obj-parser/objParser.js (terrain runtime).")
    closure.add("wasm/obj-parser/objParser.js")
    closure.add("wasm/obj-parser/objParser.wasm")
    return closure


# ── Package reading ────────────────────────────────────────────────────────────────────────────


class _ZipReader:
    """A zip whose central directory is validated before anything is inflated:
    entry names, methods and declared sizes are fixed there, and decompression
    admits exactly the declared size."""

    def __init__(self, data: bytes, label: str, *, max_entries: int | None = None):
        self.label = label
        try:
            self.archive = zipfile.ZipFile(io.BytesIO(data))
        except (zipfile.BadZipFile, OSError) as error:
            raise BotLabError(f"{label} is not a valid ZIP archive: {error}") from error
        self.entries: dict[str, zipfile.ZipInfo] = {}
        total_uncompressed = 0
        try:
            for info in self.archive.infolist():
                name = info.filename
                directory = name.endswith("/")
                if directory and (info.file_size or info.compress_size):
                    raise BotLabError(f'{label} directory entry "{name}" carries content.')
                if not _is_safe_site_path(name[:-1] if directory else name) or name in self.entries:
                    raise BotLabError(f'{label} contains an unsafe or duplicate entry "{name}".')
                total_uncompressed += info.file_size
                if total_uncompressed > MAX_RELEASE_UNCOMPRESSED_BYTES:
                    raise BotLabError(f"{label} total uncompressed content exceeds the release limit.")
                if info.flag_bits & 0x1:
                    raise BotLabError(f"{label} encrypted entries are unsupported.")
                if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    raise BotLabError(f"{label} compression method {info.compress_type} is unsupported.")
                if not directory:
                    self.entries[name] = info
            if max_entries is not None and len(self.entries) > max_entries:
                raise BotLabError(f"{label} has {len(self.entries)} entries; at most {max_entries} are accepted.")
        except BaseException:
            self.archive.close()
            raise

    def close(self) -> None:
        self.archive.close()

    def __enter__(self) -> _ZipReader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def read(self, name: str, max_bytes: int) -> bytes:
        info = self.entries.get(name)
        if info is None:
            raise BotLabError(f'{self.label} entry "{name}" is missing.')
        if info.file_size > max_bytes:
            raise BotLabError(f'{self.label} entry "{name}" exceeds the {max_bytes}-byte limit.')
        try:
            with self.archive.open(info) as stream:
                data = stream.read(info.file_size + 1)
        except (zipfile.BadZipFile, RuntimeError, OSError, EOFError, zlib.error) as error:
            raise BotLabError(f'{self.label} entry "{name}" could not be read: {error}') from error
        if len(data) != info.file_size:
            raise BotLabError(f'{self.label} entry "{name}" size does not match its central directory.')
        return data

    def text(self, name: str) -> str:
        return self.read(name, MAX_RELEASE_UNCOMPRESSED_BYTES).decode("utf-8")


def _asset_of(item: Any, reader: _ZipReader, label: str) -> dict[str, str]:
    if not (
        _is_record(item)
        and isinstance(item.get("resourceId"), str)
        and item["resourceId"]
        and isinstance(item.get("source"), str)
        and item["source"]
        and isinstance(item.get("path"), str)
        and item["path"].startswith(ASSETS_PREFIX)
    ):
        raise BotLabError(f"{label} contains an invalid asset entry.")
    _require_safe_site_path(item["path"], "asset path")
    if item["path"] not in reader.entries:
        raise BotLabError(f'{label} asset "{item["path"]}" is missing.')
    return {"resourceId": item["resourceId"], "source": item["source"], "path": item["path"]}


def read_project_archive(data: bytes) -> dict[str, Any]:
    """The ``botlab-project`` container of a release (v1 from the editor's save,
    v2 from ``botlab build``), mirroring ``readProjectArchive`` in BotLab's
    build-embed-plan.mjs: v2 classifies by prefix — every ``assets/`` entry is
    an asset, every other entry a text file; v1 reads both lists from the
    manifest."""
    label = "Project archive"
    with _ZipReader(data, label, max_entries=MAX_PROJECT_ARCHIVE_ENTRIES) as reader:
        if WORKSPACE_ARCHIVE_MANIFEST not in reader.entries:
            raise BotLabError(f"{label} is missing {WORKSPACE_ARCHIVE_MANIFEST}.")
        value = _parse_json(reader.read(WORKSPACE_ARCHIVE_MANIFEST, MAX_RELEASE_UNCOMPRESSED_BYTES), label, WORKSPACE_ARCHIVE_MANIFEST)
        if _is_record(value) and value.get("format") == "botlab-project" and value.get("version") == 2:
            if value.get("runtime") != "botlab-python" or value.get("entry") != "main.py":
                raise BotLabError(f'Unsupported project archive runtime: {value.get("runtime")}.')
            meta: dict[str, dict[str, str]] = {}
            for item in value.get("assets") if isinstance(value.get("assets"), list) else []:
                asset = _asset_of(item, reader, label)
                if asset["path"] in meta:
                    raise BotLabError(f'{label} lists asset "{asset["path"]}" twice.')
                meta[asset["path"]] = asset
            files: dict[str, str] = {}
            assets: list[dict[str, str]] = []
            for name in reader.entries:
                if name == WORKSPACE_ARCHIVE_MANIFEST:
                    continue
                if name.startswith(ASSETS_PREFIX):
                    assets.append(meta.get(name) or {"resourceId": f"file:{name}", "source": name, "path": name})
                else:
                    files[name] = reader.text(name)
            _require_project_files(files, label)
            return {"files": files, "assets": assets, "assetBase": "project", "assetPaths": [a["path"] for a in assets]}

        if not (
            _is_record(value)
            and value.get("format") == "botlab-project"
            and value.get("version") == 1
            and isinstance(value.get("files"), list)
            and isinstance(value.get("assets"), list)
        ):
            raise BotLabError("Unsupported or invalid BotLab project archive.")
        files = {}
        for name in value["files"]:
            if not isinstance(name, str):
                raise BotLabError(f"{label} file path is invalid.")
            files[name] = reader.text(name)
        _require_project_files(files, label)
        assets = [_asset_of(item, reader, label) for item in value["assets"]]
        asset_base = value.get("assetBase")
        if "assetBase" in value and not isinstance(asset_base, str):
            raise BotLabError(f"{label} assetBase is invalid.")
        asset_paths = value.get("assetPaths")
        if "assetPaths" in value and not isinstance(asset_paths, list):
            raise BotLabError(f"{label} assetPaths are invalid.")
        return {
            "files": files,
            "assets": assets,
            "assetBase": asset_base if asset_base is not None else "project",
            "assetPaths": asset_paths if asset_paths is not None else [a["path"] for a in assets],
        }


def _require_project_files(files: dict[str, str], label: str) -> None:
    for required in ("main.py", "controller.py"):
        if required not in files:
            raise BotLabError(f"{label} is missing {required}.")


def _integrity_of(value: Any, label: str, part: str, max_bytes: int) -> dict[str, Any]:
    byte_length = value.get("byteLength") if _is_record(value) else None
    digest = value.get("digest") if _is_record(value) else None
    if not (
        _is_record(value)
        and value.get("algorithm") == "SHA-256"
        and isinstance(byte_length, int)
        and not isinstance(byte_length, bool)
        and byte_length >= 0
        and isinstance(digest, str)
        and _SHA256_HEX.match(digest)
    ):
        raise BotLabError(f"{label} {part} integrity is invalid.")
    if byte_length > max_bytes:
        raise BotLabError(f"{label} {part} exceeds the {max_bytes}-byte limit.")
    return {"byteLength": byte_length, "digest": digest}


def _read_verified(reader: _ZipReader, name: str, integrity: dict[str, Any], label: str, part: str) -> bytes:
    info = reader.entries.get(name)
    if info is None:
        raise BotLabError(f'{label} entry "{name}" is missing.')
    if info.file_size != integrity["byteLength"]:
        raise BotLabError(f"{label} {part} declared size does not match its archive entry.")
    data = reader.read(name, integrity["byteLength"])
    if hashlib.sha256(data).hexdigest() != integrity["digest"]:
        raise BotLabError(f"{label} {part} failed SHA-256 integrity verification.")
    return data


def read_project_export(package: bytes) -> dict[str, Any]:
    """Read and fully verify one release package before anything is copied:
    payload sizes and SHA-256 from export.json, compiled revision against the
    archive bytes, and the compiled plan's projectDigest against the archive's
    own text files — the checks ``readProjectExport`` in BotLab's
    build-embed-plan.mjs runs, so a package the player cannot play fails here
    instead of on the deployed page. A package published without a compiled
    plan (``compiled: null``) is importable but not playable: refused here."""
    label = "Release package"
    if not 0 < len(package) <= MAX_RELEASE_ZIP_BYTES:
        raise BotLabError(f"Release package must be between 1 and {MAX_RELEASE_ZIP_BYTES} bytes.")
    with _ZipReader(package, label) as reader:
        # 带 release.json 的是已退役的旧发布包（v2/v3）：直接说明格式，而不是报一条莫名的多余条目。
        if "release.json" in reader.entries:
            raise BotLabError(
                "Unsupported project export package: a legacy release.zip (with release.json) is "
                "no longer supported. Build the package again with `botlab build`."
            )
        for name in reader.entries:
            if name not in EXPORT_ENTRIES:
                raise BotLabError(f'{label} has an unexpected entry "{name}".')
        manifest = _parse_json(reader.read(EXPORT_MANIFEST_ENTRY, MAX_EXPORT_MANIFEST_BYTES), label, EXPORT_MANIFEST_ENTRY)
        if not (
            _is_record(manifest)
            and manifest.get("format") == PROJECT_EXPORT_FORMAT
            and manifest.get("version") == PROJECT_EXPORT_VERSION
        ):
            shown = manifest if _is_record(manifest) else {}
            raise BotLabError(
                f"Unsupported project export package: format={shown.get('format', 'invalid')} "
                f"version={shown.get('version', 'invalid')}. Build the package again with `botlab build`."
            )
        project, compiled = manifest.get("project"), manifest.get("compiled")
        # 缺键不是「没有计划」：v1 从始就要求这一项，缺了按清单损坏处理；只有显式 null 表示没有附件。
        if not (
            _is_record(project)
            and project.get("path") == PROJECT_ARCHIVE_ENTRY
            and "compiled" in manifest
            and (compiled is None or (_is_record(compiled) and compiled.get("path") == COMPILED_ATTACHMENT_ENTRY))
        ):
            raise BotLabError(f"{label} export manifest entry paths are invalid.")
        if compiled is None:
            # 清单说没有附件，包里却塞了一份：没人会去核对它，不能当它不存在。
            if COMPILED_ATTACHMENT_ENTRY in reader.entries:
                raise BotLabError(
                    f'{label} has "{COMPILED_ATTACHMENT_ENTRY}" but the manifest declares no compiled plan.'
                )
            raise BotLabError(
                "Release package carries no compiled plan: this project runs live Python "
                "(a custom Controller.step() or Signal.action(modify=...)), which the standalone "
                "site cannot execute. Import the package into the BotLab editor to run it."
            )

        # 附件（小）先于归档（大）验收：附件与归档对不上时不白解一次。
        project_integrity = _integrity_of(project.get("integrity"), label, "project archive", MAX_RELEASE_ZIP_BYTES)
        compiled_integrity = _integrity_of(compiled.get("integrity"), label, "compiled attachment", MAX_COMPILED_ATTACHMENT_BYTES)
        attachment = _parse_json(
            _read_verified(reader, COMPILED_ATTACHMENT_ENTRY, compiled_integrity, label, "compiled attachment"),
            label,
            COMPILED_ATTACHMENT_ENTRY,
        )
        revision = attachment.get("revision") if _is_record(attachment) else None
        if not (
            _is_record(attachment)
            and isinstance(revision, str)
            and _SHA256_HEX.match(revision)
            and _is_record(attachment.get("manifest"))
        ):
            raise BotLabError(f"{label} compiled attachment is missing or invalid.")
        if revision != project_integrity["digest"]:
            raise BotLabError(f"{label} compiled attachment revision does not match the project archive.")
        controller = attachment.get("compiledController")
        if not (
            _is_record(controller)
            and controller.get("kind") == "policy-controller-plan"
            and _is_record(controller.get("plan"))
        ):
            raise BotLabError(
                "Release package carries no compiled controller plan. The standalone runtime cannot "
                "execute a live-Python (modify=… / custom Controller) controller."
            )
        project_digest = controller.get("projectDigest")
        if not (isinstance(project_digest, str) and _SHA256_HEX.match(project_digest)):
            raise BotLabError(f"{label} compiled controller projectDigest is invalid.")

        archive = read_project_archive(
            _read_verified(reader, PROJECT_ARCHIVE_ENTRY, project_integrity, label, "project archive")
        )
        if python_release_project_digest(attachment["manifest"], archive["files"]) != project_digest:
            raise BotLabError("Release package compiled plan was captured from different project sources.")
        metadata = manifest.get("metadata")
        return {
            "revision": revision,
            "metadata": metadata if _is_record(metadata) else None,
            "config": {
                "project": {
                    "manifest": attachment["manifest"],
                    "assetBase": archive["assetBase"],
                    "assetPaths": archive["assetPaths"],
                    "compiledController": controller,
                },
                "assets": archive["assets"],
            },
        }


# ── Site asset roots ───────────────────────────────────────────────────────────────────────────

# Pure release classification: the site directories a standalone copy still needs. A resource is
# packaged when an archived asset carries its source as the project path (workspace archives keep
# source === path); packaged and procedural resources need no site directory. Everything else is a
# site-relative path (site-root shared models such as models/g1/…, or template trees behind a
# non-portable assetBase): its directory is copied from the snapshot as a whole, so relative
# includes, meshes and textures keep their resolution root. URL schemes are rejected because
# standalone output promises no network dependency; an unpackaged assets/ path cannot be served by
# any site.
def collect_site_asset_roots(config: dict[str, Any]) -> set[str]:
    project = config.get("project") if _is_record(config) else None
    if not _is_record(project) or not _is_record(project.get("manifest")):
        raise BotLabError("Release project manifest is missing or invalid.")
    assets = config.get("assets")
    if not isinstance(assets, list):
        raise BotLabError("Release assets are missing or invalid.")
    asset_base = project.get("assetBase")
    if asset_base is None or asset_base == "project":
        asset_base = ""
    else:
        asset_base = _require_safe_site_path(re.sub(r"/+$", "", str(asset_base)), "assetBase")
    for asset_path in project.get("assetPaths") or []:
        _require_safe_site_path(asset_path, "assetPaths entry")
    resources = project["manifest"].get("resources")
    if not isinstance(resources, list):
        raise BotLabError("Release resources are missing or invalid.")
    packaged = {asset["source"] for asset in assets if _is_record(asset) and isinstance(asset.get("source"), str)}
    roots: set[str] = set()
    if asset_base:
        roots.add(asset_base)

    def add_site_root(source: str, label: str) -> None:
        scheme = _source_scheme(source)
        if scheme:
            raise BotLabError(
                f'Release {label} uses unarchived {scheme}: source "{source}"; '
                "standalone output must not depend on external or page-lifetime URLs."
            )
        _require_safe_site_path(source, label)
        if source.startswith(ASSETS_PREFIX):
            if asset_base:
                return
            raise BotLabError(f'Release {label} source "{source}" is not packaged in the project archive.')
        directory = posixpath.dirname(source)
        roots.add(source if directory in (".", "") else directory)

    for resource in resources:
        if not (
            _is_record(resource)
            and isinstance(resource.get("id"), str)
            and resource["id"]
            and isinstance(resource.get("kind"), str)
            and isinstance(resource.get("source"), str)
            and resource["source"]
        ):
            raise BotLabError("Release contains an invalid resource declaration.")
        # 传感器按 id 引用机器人，自身不指向文件。
        if resource["kind"] != "sensor" and resource["source"] not in packaged:
            if _source_scheme(resource["source"]) == "procedural":
                if resource["kind"] != "scene":
                    raise BotLabError(f'Release resource "{resource["id"]}" uses procedural:// outside a scene.')
            else:
                add_site_root(resource["source"], f'resource "{resource["id"]}" source')

        config_value = resource.get("config") if _is_record(resource.get("config")) else {}
        if resource["kind"] != "scene" or config_value.get("terrainKind") != "custom-mesh":
            continue
        mesh_source = config_value.get("terrainMeshUrl")
        if not (isinstance(mesh_source, str) and mesh_source):
            mesh_source = config_value.get("terrainAssetPath")
        if not (isinstance(mesh_source, str) and mesh_source):
            raise BotLabError(f'Release custom-mesh scene "{resource["id"]}" has no mesh source.')
        if mesh_source not in packaged:
            add_site_root(mesh_source, f'scene mesh "{resource["id"]}"')
    return roots


# ── Runtime variants ────────────────────────────────────────────────────────────────────────────
# runtime-variants.json (BotLab vite-plugin-site-runtime.ts) lists the optional engine builds of
# the embed runtime and the release facts under which each can be requested. A release selects
# exactly one MuJoCo build and at most two ONNX Runtime builds, so the rest are dropped.


def _execution_provider(value: Any) -> str:
    # Mirror of src/domain/onnx/onnxCommon.ts executionProviderFromData(): anything that is
    # not auto / webnn / wasm (including a missing provider) runs as webgpu.
    if value in ("auto", "webnn", "wasm"):
        return value
    return "webgpu"


def site_runtime_facts(config: dict[str, Any]) -> dict[str, Any]:
    """Release facts the runtime selects engine builds from. Restates, and throws where the
    runtime would throw, so a release that cannot run never gets a site that silently lacks the
    engine:
      mujocoWasmVariant   first robot, default single-threaded
      onnxRuntimeVariant  every robot or none
      modelProviders      per model resource; the official 1.24.1 build only supports wasm"""
    node: Any = config
    for key in ("project", "manifest", "resources"):
        node = node.get(key) if _is_record(node) else None
    resources = node
    if not isinstance(resources, list) or not all(_is_record(resource) for resource in resources):
        raise BotLabError("Release resources are missing or invalid.")
    robots = [resource for resource in resources if resource.get("kind") == "robot"]
    if not robots:
        raise BotLabError("Release has no robot resource.")

    mujoco_config = robots[0].get("config") if _is_record(robots[0].get("config")) else {}
    # JSON null is a value, not "unset": only a missing key takes the default.
    mujoco_wasm_variant = (
        mujoco_config["mujocoWasmVariant"] if "mujocoWasmVariant" in mujoco_config else "single-threaded"
    )
    if mujoco_wasm_variant not in MUJOCO_WASM_VARIANTS:
        raise BotLabError(
            'Release robot mujocoWasmVariant must be "single-threaded", got '
            f"{json.dumps(mujoco_wasm_variant)}."
        )

    configured = [
        robot["config"]["onnxRuntimeVariant"]
        for robot in robots
        if _is_record(robot.get("config")) and "onnxRuntimeVariant" in robot["config"]
    ]
    if configured and any(variant != "official-1.24.1" for variant in configured):
        raise BotLabError('Release robot onnxRuntimeVariant must be "official-1.24.1".')
    onnx_runtime_variant = "official-1.24.1" if configured else "default"

    model_providers = sorted(
        {_execution_provider(resource.get("provider")) for resource in resources if resource.get("kind") == "model"}
    )
    if onnx_runtime_variant == "official-1.24.1" and any(provider != "wasm" for provider in model_providers):
        raise BotLabError(
            "Release uses ONNX Runtime official-1.24.1, which only supports the wasm execution "
            f"provider; model providers are {', '.join(model_providers)}."
        )
    return {
        "mujocoWasmVariant": mujoco_wasm_variant,
        "onnxRuntimeVariant": onnx_runtime_variant,
        "modelProviders": model_providers,
    }


def parse_site_runtime_manifest(value: Any) -> dict[str, dict[str, Any]]:
    if not _is_record(value) or value.get("version") != SITE_RUNTIME_MANIFEST_VERSION or not _is_record(value.get("components")):
        raise BotLabError(
            f"{SITE_RUNTIME_MANIFEST_FILE} is not a version {SITE_RUNTIME_MANIFEST_VERSION} runtime "
            "manifest; update the browser runtime with `botlab ui fetch --archive <archive.zip>`."
        )
    components = value["components"]
    for component_id, component in components.items():
        if (
            not _is_record(component)
            or not _is_record(component.get("when"))
            or not isinstance(component.get("files"), list)
            or not component["files"]
        ):
            raise BotLabError(f'{SITE_RUNTIME_MANIFEST_FILE} component "{component_id}" is malformed.')
        for fact, allowed in component["when"].items():
            # A fact this assembler does not know is a newer manifest: dropping or keeping files
            # on a guess is exactly what the manifest exists to avoid.
            if fact not in SITE_RUNTIME_FACTS or not isinstance(allowed, list):
                raise BotLabError(
                    f'{SITE_RUNTIME_MANIFEST_FILE} component "{component_id}" has an unsupported condition "{fact}".'
                )
        for file in component["files"]:
            _require_safe_site_path(file, f"{component_id} file")
    return components


def _runtime_component_needed(component: dict[str, Any], facts: dict[str, Any]) -> bool:
    for fact, allowed in component["when"].items():
        value = facts[fact]
        if isinstance(value, list):
            if not any(item in allowed for item in value):
                return False
        elif value not in allowed:
            return False
    return True


class SiteRuntimeClosure(NamedTuple):
    closure: set[str]
    dropped: list[dict[str, Any]]


def trim_runtime_closure(
    runtime_closure: set[str], components: dict[str, dict[str, Any]], facts: dict[str, Any]
) -> SiteRuntimeClosure:
    """The closure a release can actually request: the scanned closure minus the files of
    builds the release never selects, plus every file of the builds it does select (so a needed
    engine never depends on the reference scanner having seen it)."""
    trimmed = set(runtime_closure)
    dropped: list[dict[str, Any]] = []
    for component_id, component in components.items():
        if _runtime_component_needed(component, facts):
            trimmed.update(component["files"])
            continue
        files: list[str] = []
        for file in component["files"]:
            if file in trimmed:
                trimmed.remove(file)
                files.append(file)
        if files:
            dropped.append({"id": component_id, "files": files})
    return SiteRuntimeClosure(trimmed, dropped)


# ── Site assembly ──────────────────────────────────────────────────────────────────────────────


def _contained_file(root: Path, relative: str, label: str) -> Path:
    if not _is_safe_site_path(relative):
        raise BotLabError(f'{label} is unsafe: "{relative}".')
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise BotLabError(f'{label} escapes its root: "{relative}".')
    return resolved


def _iter_project_files(root: Path) -> list[str]:
    return sorted(item.relative_to(root).as_posix() for item in root.rglob("*") if item.is_file())


def build_site_directory(package: bytes, out_dir: Path) -> dict[str, Any]:
    """Write the standalone site for one already-built release package."""
    snapshot_dir = ensure_browser_runtime()
    if not (snapshot_dir / "embed.html").is_file():
        raise BotLabError(
            f"Browser runtime is missing embed.html under {snapshot_dir}; "
            "run `botlab ui fetch --archive <archive.zip>`."
        )
    if out_dir.exists():
        raise BotLabError(f"Output directory already exists: {out_dir} (remove it or pass another).")

    release = read_project_export(package)
    config = release["config"]
    metadata = release["metadata"] or {}
    project_name = (
        metadata.get("name")
        or (config["project"]["manifest"].get("project") or {}).get("name")
        or "(unnamed)"
    )

    snapshot_files = _iter_project_files(snapshot_dir)
    file_index = set(snapshot_files)
    closure = _collect_runtime_closure(snapshot_dir, file_index)
    manifest_path = snapshot_dir / SITE_RUNTIME_MANIFEST_FILE
    if not manifest_path.is_file():
        raise BotLabError(
            f"Browser runtime is missing {SITE_RUNTIME_MANIFEST_FILE} under {snapshot_dir}; the site "
            "would ship every engine build. Update the runtime with `botlab ui fetch --archive <archive.zip>`."
        )
    components = parse_site_runtime_manifest(
        _parse_json(manifest_path.read_bytes(), "", SITE_RUNTIME_MANIFEST_FILE)
    )
    closure, _dropped = trim_runtime_closure(closure, components, site_runtime_facts(config))

    copies: list[tuple[Path, str]] = [(snapshot_dir / "embed.html", "index.html")]
    seen_targets: set[str] = {"index.html"}

    def add_copy(source: Path, target: str) -> None:
        if target in seen_targets:
            return
        seen_targets.add(target)
        copies.append((source, target))

    for file in sorted(closure):
        add_copy(_contained_file(snapshot_dir, file, "UI snapshot input"), file)
    for root in sorted(collect_site_asset_roots(config)):
        matches = [root] if root in file_index else [file for file in snapshot_files if file.startswith(f"{root}/")]
        if not matches:
            raise BotLabError(
                f'Release references site asset "{root}" that is missing from the browser runtime '
                "snapshot. Move the asset into the project (assets/…) or update the runtime."
            )
        for file in matches:
            add_copy(_contained_file(snapshot_dir, file, "UI snapshot input"), file)

    written: list[Path] = []
    for source, target in copies:
        destination = _contained_file(out_dir, target, "Output path")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        written.append(destination)
    release_target = _contained_file(out_dir, "release.zip", "Output path")
    release_target.write_bytes(package)
    written.append(release_target)

    return {
        "out_dir": out_dir,
        "project": project_name,
        "files": len(written),
        "total_bytes": sum(path.stat().st_size for path in written),
    }
