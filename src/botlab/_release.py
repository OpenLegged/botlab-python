"""BotLab release package writer (``botlab-export`` v1).

The browser embed runtime and the BotLab editor read one zip with two or three
entries — the same bytes the editor's “下载发布包” writes (BotLab
``src/features/publishing/exportEnvelope.ts``):

    export.json          摘要清单：各项的路径、字节数与 SHA-256；compiled 为 null 表示没有附件
    project.botlab.zip   工作区归档（botlab-project v2）：文本文件 + assets/ 二进制
    compiled.json        可选：{ revision, manifest, compiledController }，由归档自己的文本编译得到

发布只要求工程能在编辑器里跑：导入工作区用的只是归档。编译计划是增量，控制器降解成纯 plan
的工程才带；``Signal.action(modify=...)`` 这类逐帧 Python 编译不出计划，包照样发布，清单里显式写
``compiled: null``——需要计划的读取端（独立站点、embed）明确拒绝，不静默降级。

This module writes it from a loaded project. The workspace archive is the
``botlab-project`` v2 container the editor reserves for this CLI (the editor's
own saves are v1): every entry under ``assets/`` is a binary asset, every
other entry is a UTF-8 text file, and ``botlab.project.json`` lists the
declared resources. Assets keep their project-relative path (``source ===
path``), so MJCF includes, mesh directories and motion folders resolve exactly
as they do in the workspace; binary resources therefore live under ``assets/``
and project text files outside it.

The package is deterministic — the same project snapshot yields the same
bytes (fixed entry timestamps, sorted entries, no creation time) — because
the archive bytes are the release ``revision``.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

from ._host import MOTION_REQUIRED_FILES, BotLabError
from ._project import (
    MAX_PYTHON_RELEASE_PACKAGE_BYTES,
    LoadedProject,
    _is_safe_archive_path,
    compiled_controller_envelope,
)

PROJECT_EXPORT_FORMAT = "botlab-export"
PROJECT_EXPORT_VERSION = 1
EXPORT_MANIFEST_ENTRY = "export.json"
PROJECT_ARCHIVE_ENTRY = "project.botlab.zip"
COMPILED_ATTACHMENT_ENTRY = "compiled.json"
# 与 BotLab exportEnvelope.MAX_COMPILED_ATTACHMENT_BYTES 一致（送审附件请求体上限）。
MAX_COMPILED_ATTACHMENT_BYTES = 8 * 1024 * 1024
# 归档条目数上限，与 BotLab inspectPythonReleaseArchive 一致。
MAX_PROJECT_ARCHIVE_ENTRIES = 1024

WORKSPACE_ARCHIVE_FORMAT = "botlab-project"
WORKSPACE_ARCHIVE_VERSION = 2
WORKSPACE_ARCHIVE_RUNTIME = "botlab-python"
WORKSPACE_ARCHIVE_MANIFEST = "botlab.project.json"
ASSETS_PREFIX = "assets/"
MOTION_METADATA_FILE = "metadata.json"

MIME_BY_ROLE = {
    "model": "application/octet-stream",
    "motion": "application/octet-stream",
    "mesh": "application/octet-stream",
    "robot": "application/xml",
    "scene": "application/xml",
}

# 同一份工程快照必须产出逐字节相同的包：条目时间固定、不写生成时刻。
_ENTRY_DATE_TIME = (2000, 1, 1, 0, 0, 0)
_ENTRY_EXTERNAL_ATTR = 0o100644 << 16
_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def _sha256_integrity(data: bytes) -> dict:
    return {
        "algorithm": "SHA-256",
        "byteLength": len(data),
        "digest": hashlib.sha256(data).hexdigest(),
    }


def _strip_url_extras(source: str) -> str:
    """Drop the registry scheme and URL query/fragment — the parts of a
    source that never name a file on disk."""
    if source.startswith("registry://"):
        source = source[len("registry://"):]
    return source.split("?", 1)[0].split("#", 1)[0]


def _is_npz_motion_source(source: str) -> bool:
    """Mirror the engine's isNpzMotionSource: motion archives package as one
    asset; everything else is the seven-file .bin folder layout. A trailing
    slash means folder, exactly like the engine (URL pathname) and the local
    runtime's ``os.path.isdir`` dispatch."""
    return _strip_url_extras(source).lower().endswith(".npz")


def _write_zip(entries: list[tuple[str, bytes, int]]) -> bytes:
    """A deterministic zip: fixed entry time and mode, entries in the given order."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data, method in entries:
            info = zipfile.ZipInfo(name, date_time=_ENTRY_DATE_TIME)
            info.compress_type = method
            info.create_system = 3
            info.external_attr = _ENTRY_EXTERNAL_ATTR
            archive.writestr(info, data, compresslevel=None if method == zipfile.ZIP_STORED else 6)
    return buffer.getvalue()


def _require_asset_path(path: str, label: str) -> None:
    """The archive classifies by prefix: every ``assets/`` entry is binary, so a
    binary resource cannot live anywhere else."""
    if (
        not _is_safe_archive_path(path)
        or not path.startswith(ASSETS_PREFIX)
        or path == ASSETS_PREFIX
    ):
        raise BotLabError(
            f'{label} "{path}" must be a project file under assets/: the project archive '
            "treats every other path as a text file. Move the file into assets/ and "
            "reference it project-relatively."
        )


def _read_project_file(project_dir: Path, relative: str, label: str) -> bytes:
    path = project_dir / relative
    if not path.is_file():
        raise BotLabError(f'{label} "{relative}" is missing or is not a file in the project.')
    if not path.resolve().is_relative_to(project_dir.resolve()):
        raise BotLabError(f'{label} "{relative}" escapes the project directory.')
    return path.read_bytes()


def _claim(
    project_dir: Path, resource: dict, relative: str, name: str, claimed: set[str], entries: list[dict]
) -> None:
    """List ``relative`` under its declaring resource, once per path.

    Two resources may point at the same file (two Model resources on one ONNX
    file, two motions on one folder). The archive lists a path at most once;
    the other resource resolves through the inventory of ``assets/`` entries
    the same way undeclared MJCF dependencies do.
    """
    if relative in claimed:
        return
    claimed.add(relative)
    data = _read_project_file(project_dir, relative, f'Resource {resource["id"]!r} asset')
    entries.append({
        "resourceId": resource["id"],
        "source": resource["source"],
        "path": relative,
        "name": name,
        "mimeType": MIME_BY_ROLE[resource["kind"]],
        "role": resource["kind"],
        "_buffer": data,
    })


def _pack_resource(project_dir: Path, resource: dict, claimed: set[str]) -> list[dict]:
    """Read one declared resource's bytes from the project directory."""
    kind = resource["kind"]
    if kind == "sensor":
        return []
    source = resource["source"]
    if source.startswith("procedural://"):
        return []
    scheme = _SCHEME.match(source)
    if scheme:
        raise BotLabError(
            f'Resource {resource["id"]!r} loads "{source}" from a {scheme.group(0)} URL. '
            "A release package is self-contained: download the file into assets/ "
            "and reference it project-relatively."
        )
    _require_asset_path(source, f'Resource {resource["id"]!r} source')

    entries: list[dict] = []
    if kind == "motion" and not _is_npz_motion_source(source):
        folder = source.rstrip("/")
        for required in MOTION_REQUIRED_FILES:
            relative = f"{folder}/{required}"
            if not (project_dir / relative).is_file():
                raise BotLabError(
                    f'Resource {resource["id"]!r} motion folder "{folder}" is missing "{required}". '
                    "Motions package either as a single .npz archive (source ending in "
                    f".npz) or as a folder with the required files: {', '.join(MOTION_REQUIRED_FILES)}."
                )
            _claim(project_dir, resource, relative, required, claimed, entries)
        metadata = f"{folder}/{MOTION_METADATA_FILE}"
        if (project_dir / metadata).is_file():
            _claim(project_dir, resource, metadata, MOTION_METADATA_FILE, claimed, entries)
        return entries

    if not (project_dir / source).is_file():
        raise BotLabError(
            f'Resource {resource["id"]!r} source "{source}" is missing or is not a file in the project.'
        )
    _claim(project_dir, resource, source, source.rsplit("/", 1)[-1], claimed, entries)
    return entries


def _workspace_archive(project: LoadedProject, *, compression: str) -> tuple[bytes, list[dict]]:
    """The ``botlab-project`` v2 archive bytes and the manifest's asset entries.

    Text entries are exactly ``project.files``; ``assets/`` entries are every
    declared resource file plus the files they resolve underneath (MJCF
    includes, meshes) — the closure ``load_project`` already computed. Only
    the declared files are listed in the manifest; the rest travel as
    inventory entries.
    """
    text_under_assets = sorted(path for path in project.files if path.startswith(ASSETS_PREFIX))
    if text_under_assets:
        raise BotLabError(
            "Project text files must not live under assets/ (the project archive treats every "
            f"assets/ entry as a binary asset): {', '.join(text_under_assets)}. Move them next "
            "to main.py or into config/."
        )

    claimed: set[str] = set()
    listed: list[dict] = []
    for resource in project.manifest["resources"]:
        listed.extend(_pack_resource(project.project_dir, resource, claimed))
    assets: dict[str, bytes] = {entry["path"]: entry["_buffer"] for entry in listed}

    # Files inside a motion folder that are not part of the layout (.DS_Store,
    # notes) are not part of the motion.
    motion_folders = sorted(
        f'{resource["source"].rstrip("/")}/'
        for resource in project.manifest["resources"]
        if resource["kind"] == "motion" and not _is_npz_motion_source(resource["source"])
    )
    for relative in project.asset_paths:
        if relative in assets or any(relative.startswith(folder) for folder in motion_folders):
            continue
        _require_asset_path(relative, "Project asset")
        assets[relative] = _read_project_file(project.project_dir, relative, "Project asset")

    manifest = {
        "format": WORKSPACE_ARCHIVE_FORMAT,
        "version": WORKSPACE_ARCHIVE_VERSION,
        "runtime": WORKSPACE_ARCHIVE_RUNTIME,
        "entry": "main.py",
        "assets": [{key: value for key, value in entry.items() if key != "_buffer"} for entry in listed],
    }
    stored = compression == "stored"
    method = zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED
    entries: list[tuple[str, bytes, int]] = [
        (WORKSPACE_ARCHIVE_MANIFEST, json.dumps(manifest, indent=2).encode("utf-8"), method)
    ]
    entries.extend((path, project.files[path].encode("utf-8"), method) for path in sorted(project.files))
    entries.extend((path, data, method) for path, data in sorted(assets.items()))
    if len(entries) > MAX_PROJECT_ARCHIVE_ENTRIES:
        raise BotLabError(
            f"Project archive has {len(entries)} entries; the editor accepts at most "
            f"{MAX_PROJECT_ARCHIVE_ENTRIES}. Remove unused files from the project."
        )
    return _write_zip(entries), listed


def create_release_package(
    project: LoadedProject, metadata: dict | None = None, *, compression: str = "deflate"
) -> bytes:
    """Build the ``botlab-export`` v1 package for a loaded project.

    The package always carries the sources; a project whose controller
    degrades to a plan also carries it as ``compiled.json``, which the embed
    runtime executes without Python. A project whose action hook needs a live
    runtime (``modify=...``) has no plan: the package is still written — the
    editor's workspace import only needs the sources — with ``compiled: null``
    in the manifest and no ``compiled.json``, and the readers that need the
    plan (standalone site, embed) refuse it.

    ``compression`` picks the zip method: ``"deflate"`` for publishable
    packages (``botlab build``) and ``"stored"`` for the debug server, which
    rebuilds the package in memory on every source change and cares about
    build latency, not package size.
    """
    if compression not in ("deflate", "stored"):
        raise BotLabError(f"release compression must be 'deflate' or 'stored', got {compression!r}")
    if "panels" in project.manifest:
        from ._host import validate_project_panels

        validate_project_panels(project.manifest["panels"])

    compiled = None
    if project.compiled_plan is not None:
        compiled = compiled_controller_envelope(
            project.compiled_plan, project.manifest, project.files
        )
        if compiled["projectDigest"] != project.project_digest:
            raise BotLabError(
                "Cannot create release package: compiled controller does not match "
                "the current manifest and source files."
            )

    archive, listed = _workspace_archive(project, compression=compression)
    _validate_onnx_assets(listed, compiled)
    if not 0 < len(archive) <= MAX_PYTHON_RELEASE_PACKAGE_BYTES:
        raise BotLabError(
            f"Cannot create release package: project archive is {len(archive)} bytes, "
            f"outside the 1..{MAX_PYTHON_RELEASE_PACKAGE_BYTES}-byte range."
        )

    revision = hashlib.sha256(archive).hexdigest()
    compiled_bytes = None
    if compiled is not None:
        compiled_bytes = json.dumps(
            {
                "revision": revision,
                "manifest": project.manifest,
                "compiledController": compiled,
            },
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        if len(compiled_bytes) > MAX_COMPILED_ATTACHMENT_BYTES:
            raise BotLabError(
                f"Cannot create release package: compiled.json is {len(compiled_bytes)} bytes, "
                f"exceeding the {MAX_COMPILED_ATTACHMENT_BYTES}-byte limit."
            )

    normalized_metadata = {
        key: value.strip()
        for key, value in (metadata or {}).items()
        if isinstance(value, str) and value.strip()
    }
    manifest = {
        "format": PROJECT_EXPORT_FORMAT,
        "version": PROJECT_EXPORT_VERSION,
        **({"metadata": normalized_metadata} if normalized_metadata else {}),
        "project": {"path": PROJECT_ARCHIVE_ENTRY, "integrity": _sha256_integrity(archive)},
        # No plan (modify=... keeps the project in Python): say so explicitly. A missing
        # key reads as a corrupt manifest, not as "no attachment".
        "compiled": None if compiled_bytes is None else {
            "path": COMPILED_ATTACHMENT_ENTRY,
            "integrity": _sha256_integrity(compiled_bytes),
        },
    }
    stored = zipfile.ZIP_STORED
    deflated = zipfile.ZIP_DEFLATED
    entries = [
        (EXPORT_MANIFEST_ENTRY, json.dumps(manifest, indent=2).encode("utf-8"),
         stored if compression == "stored" else deflated),
        # The archive is already compressed; store it as-is.
        (PROJECT_ARCHIVE_ENTRY, archive, stored),
    ]
    if compiled_bytes is not None:
        entries.append(
            (COMPILED_ATTACHMENT_ENTRY, compiled_bytes, stored if compression == "stored" else deflated)
        )
    package = _write_zip(entries)
    if len(package) > MAX_PYTHON_RELEASE_PACKAGE_BYTES:
        raise BotLabError(
            f"Cannot create release package: package is {len(package)} bytes, "
            f"exceeding the {MAX_PYTHON_RELEASE_PACKAGE_BYTES}-byte limit."
        )
    return package


# ── ONNX validation ────────────────────────────────────────────────────────────────────────────


def _optional_onnx_module():
    """The onnx package when installed; validation degrades to a no-op without
    it (packaging itself only needs the model's bytes)."""
    try:
        import onnx
    except ImportError:
        return None
    return onnx


_GRAPH_FACTS_BY_DIGEST: dict[str, tuple[list[str], list[str]]] = {}


def _model_graph_facts(onnx, data: bytes, resource_id: str, digest: str | None):
    """Parse the model once per content digest: (input names, output names).

    The parse plus the external-weights check are the expensive part of
    validation (a full protobuf read); the debug server rebuilds packages on
    every source change, so successful facts are memoized by the digest the
    package entry already computed. Faults are never memoized — they raise
    again on the next build until the bytes change.
    """
    if digest is not None and digest in _GRAPH_FACTS_BY_DIGEST:
        return _GRAPH_FACTS_BY_DIGEST[digest]

    label = f'model resource "{resource_id}"'
    try:
        model = onnx.load_model_from_string(data)
    except Exception as error:
        raise BotLabError(
            f"[botlab] {label} is not a valid ONNX model ({error}). "
            "Export a single ONNX file from your training framework."
        ) from error

    # A model whose weights live in a sibling file loads fine wherever it was
    # exported but breaks every runtime that reads the packaged bytes alone.
    from onnx import external_data_helper

    external = [
        next(
            (item.value for item in tensor.external_data if item.key == "location"),
            tensor.name,
        )
        for tensor in model.graph.initializer
        if external_data_helper.uses_external_data(tensor)
    ]
    if external:
        raise BotLabError(
            f"[botlab] {label} stores weights in external file(s) "
            f"({', '.join(sorted(set(external)))}); the release ships only the "
            "model itself. Inline them before packaging, e.g.\n"
            "  model = onnx.load(path, load_external_data=False)\n"
            "  onnx.external_data_helper.convert_model_from_external_data(model)\n"
            "  onnx.save(model, path)"
        )

    facts = (
        [item.name for item in model.graph.input],
        [item.name for item in model.graph.output],
    )
    if digest is not None:
        _GRAPH_FACTS_BY_DIGEST[digest] = facts
    return facts


def _validate_onnx_model(
    onnx, data: bytes, resource_id: str, calls: list[dict], digest: str | None = None
) -> None:
    label = f'model resource "{resource_id}"'
    input_names, output_names = _model_graph_facts(onnx, data, resource_id, digest)
    if not calls:
        return
    for call in calls:
        declared_input = call.get("inputName")
        if declared_input is not None and declared_input not in input_names:
            raise BotLabError(
                f'[botlab] {label} call declares input_name "{declared_input}" but the '
                f'model inputs are {input_names}. Pass input_name matching the graph.'
            )
        declared_output = call.get("outputName")
        if declared_output is not None and declared_output not in output_names:
            raise BotLabError(
                f'[botlab] {label} call declares output_name "{declared_output}" but the '
                f'model outputs are {output_names}. Pass output_name matching the graph.'
            )


def _model_calls_in_node(data: dict):
    """Every (resourceId, call) pair a model-onnx node declares.

    Covers plain calls (the node's own resourceId plus inputName/outputName)
    and policy banks: each policy names its own resource and input/output
    names, and pipeline stages do the same per stage.
    """
    yield data
    policies = data.get("policies")
    if isinstance(policies, list):
        for policy in policies:
            if not isinstance(policy, dict):
                continue
            if isinstance(policy.get("resourceId"), str):
                yield policy
            pipeline = policy.get("pipeline")
            if isinstance(pipeline, list):
                for stage in pipeline:
                    if isinstance(stage, dict) and isinstance(stage.get("resourceId"), str):
                        yield stage


def _validate_onnx_assets(packed: list[dict], compiled: dict | None) -> None:
    """Deep-check packaged models when the onnx package is available.

    Faults caught here (unparseable files, externalized weights, graph/graph
    name mismatches) otherwise surface deep inside the browser runtime where
    they are much harder to attribute back to the asset.
    """
    onnx = _optional_onnx_module()
    if onnx is None:
        return
    calls: dict[str, list[dict]] = {}
    if compiled is not None:
        for node in compiled.get("plan", {}).get("nodes", []):
            if isinstance(node, dict) and node.get("type") == "model-onnx":
                data = node.get("data") or {}
                for call in _model_calls_in_node(data):
                    resource_id = call.get("resourceId")
                    if isinstance(resource_id, str):
                        calls.setdefault(resource_id, []).append(call)
    for entry in packed:
        if entry["role"] == "model":
            data = entry["_buffer"]
            _validate_onnx_model(
                onnx,
                data,
                entry["resourceId"],
                calls.get(entry["resourceId"], []),
                digest=hashlib.sha256(data).hexdigest(),
            )
