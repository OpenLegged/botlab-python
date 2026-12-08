"""BotLab project archive writer (``botlab-project`` v1) and the site's ``release.zip``.

编辑器「保存项目」、「发布」上传 BotWorld 和 ``botlab build`` 写的是同一份项目包，清单与
BotLab 编辑器写手（``src/app/low-code/workspaceArchive.ts``）逐字段同形：

    botlab.project.json   清单：format / version / files / assets / assetBase / assetPaths
    <text files>          源码（``project.files``），逐个 UTF-8
    assets/**             二进制资产，保持工程相对路径（source === path）

Every entry under ``assets/`` is a binary asset, every other entry is a UTF-8
text file. Assets keep their project-relative path, so MJCF includes, mesh
directories and motion folders resolve exactly as they do in the workspace;
binary resources therefore live under ``assets/`` and project text files
outside it.

项目包不带编译计划。``compiled.json`` 只有 embed 运行时要（它没有 Python），只出现在站点
自己的 ``release.zip`` 里——这才是「发布包」，不上传、留给用户自己托管：

    release.zip = 项目包 + 根级 compiled.json（{ manifest, compiledController }，由归档自己的文本编译得到）

发布只要求工程能在编辑器里跑：``Signal.action(modify=...)`` 这类逐帧 Python 编译不出计划，
项目包照样出；需要计划的读取端（独立站点、``/embed.html`` 预览）明确拒绝，不静默降级。

``compiled.json`` 不在清单的 ``files`` 里：工程目录 walker 在根级跳过它，所以把 release.zip
解回工程目录再 build 一次，``files`` 与 ``project_digest`` 都不变。没有 ``revision`` 键——
归档自己的摘要写不进归档，也不需要：计划通过 ``compiledController.projectDigest`` 钉在它
编译自的那份源码上。

The archive is deterministic — the same project snapshot yields the same
bytes (fixed entry timestamps, sorted entries, no creation time).
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

from ._contract import MOTION_REQUIRED_FILES
from ._errors import BotLabError
from ._project import (
    MAX_PYTHON_RELEASE_PACKAGE_BYTES,
    LoadedProject,
    _is_safe_archive_path,
    compiled_controller_envelope,
)

PROJECT_ARCHIVE_ENTRY = "project.botlab.zip"
# ``release.zip`` 的根条目：派生产物，不是源码。项目包不带它；工程目录 walker 在根级跳过它。
COMPILED_PLAN_ENTRY = "compiled.json"
# 归档条目数上限，与 BotLab inspectPythonReleaseArchive 一致（整份 zip，compiled.json 也算一条）。
MAX_PROJECT_ARCHIVE_ENTRIES = 1024

WORKSPACE_ARCHIVE_FORMAT = "botlab-project"
WORKSPACE_ARCHIVE_VERSION = 1
WORKSPACE_ARCHIVE_MANIFEST = "botlab.project.json"
# 清单的 assetBase：资产路径相对工程根（编辑器的 portable 归档同值）。
WORKSPACE_ASSET_BASE = "project"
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
            "A project archive is self-contained: download the file into assets/ "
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


def _sanitize_segment(value: str, fallback: str) -> str:
    """Editor sanitizeAssetPathSegment, mirrored."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip("-")
    return safe or fallback


def _inventory_entry(path: str, data: bytes, used_resource_ids: set[str]) -> dict:
    """An ``assets/`` file no declared resource names (MJCF includes, meshes,
    textures): listed the way the editor lists its own inventory assets —
    under a synthetic id that cannot collide with a declared resource, with
    the mesh storage role and ``source === path``. No declaration is added."""
    base = f"workspace-asset-{_sanitize_segment(path.replace('/', '-'), 'asset')}"
    resource_id, suffix = base, 2
    while resource_id in used_resource_ids:
        resource_id = f"{base}-{suffix}"
        suffix += 1
    used_resource_ids.add(resource_id)
    return {
        "resourceId": resource_id,
        "source": path,
        "path": path,
        "name": path.rsplit("/", 1)[-1],
        "mimeType": "application/octet-stream",
        "role": "mesh",
        "_buffer": data,
    }


def _workspace_archive(
    project: LoadedProject, *, compression: str, compiled_bytes: bytes | None = None
) -> tuple[bytes, list[dict]]:
    """The ``botlab-project`` v1 archive bytes and the manifest's asset entries.

    Text entries are exactly ``project.files``; ``assets/`` entries are every
    declared resource file plus the files they resolve underneath (MJCF
    includes, meshes) — the closure ``load_project`` already computed. The
    declared files are listed under their resource, the rest as inventory
    entries. ``compiled_bytes`` is the ``compiled.json`` root entry of a
    ``release.zip``, placed right after the container manifest; a project
    archive passes none.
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
    used_resource_ids = {resource["id"] for resource in project.manifest["resources"]}
    for resource in project.manifest["resources"]:
        listed.extend(_pack_resource(project.project_dir, resource, claimed))
    assets: dict[str, bytes] = {entry["path"]: entry["_buffer"] for entry in listed}
    inventory: list[dict] = []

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
        data = _read_project_file(project.project_dir, relative, "Project asset")
        assets[relative] = data
        inventory.append(_inventory_entry(relative, data, used_resource_ids))
    inventory.sort(key=lambda entry: entry["path"])

    manifest = {
        "format": WORKSPACE_ARCHIVE_FORMAT,
        "version": WORKSPACE_ARCHIVE_VERSION,
        "files": sorted(project.files),
        "assets": [
            {key: value for key, value in entry.items() if key != "_buffer"}
            for entry in (*listed, *inventory)
        ],
        "assetBase": WORKSPACE_ASSET_BASE,
        "assetPaths": sorted(assets),
    }
    stored = compression == "stored"
    method = zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED
    entries: list[tuple[str, bytes, int]] = [
        (WORKSPACE_ARCHIVE_MANIFEST, json.dumps(manifest, indent=2).encode("utf-8"), method)
    ]
    if compiled_bytes is not None:
        entries.append((COMPILED_PLAN_ENTRY, compiled_bytes, method))
    entries.extend((path, project.files[path].encode("utf-8"), method) for path in sorted(project.files))
    entries.extend((path, data, method) for path, data in sorted(assets.items()))
    if len(entries) > MAX_PROJECT_ARCHIVE_ENTRIES:
        raise BotLabError(
            f"Project archive has {len(entries)} entries; the editor accepts at most "
            f"{MAX_PROJECT_ARCHIVE_ENTRIES}. Remove unused files from the project."
        )
    return _write_zip(entries), listed


def _compiled_plan(project: LoadedProject) -> tuple[dict, bytes] | None:
    """``(compiledController, compiled.json bytes)`` for a project with a plan.

    The plan is pinned to the sources it was compiled from: the envelope's
    ``projectDigest`` must equal the digest of the manifest and files the
    archive will carry.
    """
    if project.compiled_plan is None:
        return None
    compiled = compiled_controller_envelope(project.compiled_plan, project.manifest, project.files)
    if compiled["projectDigest"] != project.project_digest:
        raise BotLabError(
            "Cannot package the project: compiled controller does not match "
            "the current manifest and source files."
        )
    data = json.dumps(
        {
            "manifest": project.manifest,
            "compiledController": compiled,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return compiled, data


def _package(
    project: LoadedProject, *, compression: str, plan: tuple[dict, bytes] | None, compiled_json: bool
) -> bytes:
    if compression not in ("deflate", "stored"):
        raise BotLabError(f"archive compression must be 'deflate' or 'stored', got {compression!r}")
    if "panels" in project.manifest:
        from ._host import validate_project_panels

        validate_project_panels(project.manifest["panels"])

    # ``plan`` is the project's compiled plan whether or not it is written:
    # the model-call names it declares are validated on every package, so a
    # project archive catches the same faults as its release.zip.
    archive, listed = _workspace_archive(
        project, compression=compression, compiled_bytes=plan[1] if compiled_json else None
    )
    _validate_onnx_assets(listed, None if plan is None else plan[0])
    if not 0 < len(archive) <= MAX_PYTHON_RELEASE_PACKAGE_BYTES:
        raise BotLabError(
            f"Cannot create project archive: archive is {len(archive)} bytes, "
            f"outside the 1..{MAX_PYTHON_RELEASE_PACKAGE_BYTES}-byte range."
        )
    return archive


def create_project_archive(project: LoadedProject, *, compression: str = "deflate") -> bytes:
    """Build the ``botlab-project`` v1 project archive for a loaded project.

    Sources and assets only — the same package the editor's save and publish
    write, with no compiled plan. A project whose action hook needs a live
    runtime (``modify=...`` or a custom ``Controller``) packages the same way;
    the readers that need a plan (standalone site, ``/embed.html`` preview)
    refuse the release, never the package.

    ``compression`` picks the zip method: ``"deflate"`` for archives written
    to disk (``botlab build``) and ``"stored"`` for the debug server, which
    rebuilds in memory on every source change and cares about build latency,
    not package size.
    """
    return _package(project, compression=compression, plan=_compiled_plan(project), compiled_json=False)


def create_release_zip(project: LoadedProject, *, compression: str = "deflate") -> bytes:
    """Build ``release.zip``: the project archive plus its compiled plan as the
    root ``compiled.json`` — the one thing the embed runtime fetches (the
    standalone site, the ``/embed.html`` preview, the debug loop's
    ``/release.zip``), assembled here and never uploaded anywhere.

    A project without a plan is refused by name: the embed runtime has no
    Python. Its project archive still imports into the editor.
    """
    plan = _compiled_plan(project)
    if plan is None:
        raise BotLabError(
            "Project archive carries no compiled plan (no compiled.json): this project runs "
            "live Python (Signal.action(modify=...) or a custom Controller.step()), which the "
            "embed runtime cannot execute. `botlab build` writes its project archive for the "
            "BotLab editor; a site or an /embed.html preview needs a plan."
        )
    return _package(project, compression=compression, plan=plan, compiled_json=True)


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
