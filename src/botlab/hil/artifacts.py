"""Deterministic project builds and atomic, content-addressed target deployments.

The HIL deployment manifest declares the project's resources — models and
data assets alike — as content-addressed blobs. Blob bytes live exactly once in
a shared objects/ store; releases are manifest-only directories. Simulation and
the Python controller continue to execute on the host.

Several processes may share one root (an agent and whatever else deploys into
it): every public operation runs under a cross-process lock
(``ProjectStore.transaction``), and a booting process only reaps staging
directories nobody holds a lease on, never another process's upload in flight.
"""
from __future__ import annotations

import base64
import errno
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path

from .._compat import is_relative_to
from .onnx import require_embedded_tensors
from .protocol import MAX_CHUNK_BYTES, MAX_MODEL_BYTES, SHA256, HilError

PROJECT_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
RESOURCE_KIND = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
STAGING_ID = re.compile(r"^[0-9a-f]{32}$")
# Models stay bounded per deployment because a session may load at most 32;
# data resources (scenes, meshes, sources, ...) are only counted, not loaded.
MAX_MODELS_PER_DEPLOYMENT = 32
MAX_RESOURCES_PER_DEPLOYMENT = 1024
MAX_CONFIG_BYTES = 16384
#: The staged-upload operations ``dispatch_upload`` serves.
UPLOAD_OPS = ("projects.stage", "blob.put", "projects.commit", "projects.cancel")
MANIFEST_KEYS = {
    "schema", "project", "execution_kind", "backend", "resources", "build_id",
    "project_digest", "control_hz", "physics_hz",
}
LEGACY_MANIFEST_KEYS = MANIFEST_KEYS - {"resources"} | {"models"}
MODEL_KINDS = ("model",)
# Declared-only sources (registry:// motions, procedural:// scene terrain) name
# data the declaring host generates or resolves; their parameters live in config,
# never in a packaged blob. Only project-local files ship.
PACKAGEABLE_SCHEME_SEP = "://"

__all__ = [
    "LEGACY_MANIFEST_KEYS",
    "MANIFEST_KEYS",
    "MAX_CONFIG_BYTES",
    "MAX_MODELS_PER_DEPLOYMENT",
    "MAX_RESOURCES_PER_DEPLOYMENT",
    "MODEL_KINDS",
    "PACKAGEABLE_SCHEME_SEP",
    "PROJECT_ID",
    "RESOURCE_KIND",
    "STAGING_ID",
    "UPLOAD_OPS",
    "ProjectStore",
    "atomic_json",
    "build_digest",
    "build_project",
    "build_resource_entries",
    "directory_entries",
    "dispatch_upload",
    "exclusive_lock",
    "file_sha256",
    "regular_path",
    "resources_of",
    "validate_artifact",
    "validate_loaded_project",
    "validate_manifest",
]


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def build_digest(manifest: dict) -> str:
    return hashlib.sha256(_canonical({k: v for k, v in manifest.items() if k != "build_id"})).hexdigest()


def file_sha256(path):
    """Streamed SHA-256 so store objects never load whole into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


_hash_file = file_sha256


def _identity(value):
    if not isinstance(value, str) or not PROJECT_ID.fullmatch(value):
        raise HilError("Invalid project ID")
    return value


def _digest(value):
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise HilError("Invalid build ID")
    return value


def regular_path(path: Path):
    """Reject symlinks in every path component, not just the final filename."""
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise HilError(f"BotLab paths must not contain symlinks: {path.name}")
    return path


_regular = regular_path


def atomic_json(path: Path, value):
    """Write canonical JSON atomically to ``path`` (no symlink components)."""
    regular_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".write-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(_canonical(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


_atomic_json = atomic_json


def _project_identity(directory: Path) -> str:
    """The project's identity is the one that travels with its sources
    (``botlab.identity.json``: ``botlab run`` / ``botlab build`` mint it like
    the editor does on install, every package carries it), so a deployment is
    grouped under the same id whichever machine builds the project."""
    from .._errors import BotLabError
    from .._project import PROJECT_IDENTITY_FILE, ensure_project_identity

    _regular(directory / PROJECT_IDENTITY_FILE)
    try:
        return _identity(ensure_project_identity(directory))
    except BotLabError as exc:
        raise HilError(f"Invalid {PROJECT_IDENTITY_FILE}; preserve or repair the project identity") from exc


def _read_project_identity(directory: Path):
    from .._errors import BotLabError
    from .._project import PROJECT_IDENTITY_FILE, read_project_identity

    _regular(directory / PROJECT_IDENTITY_FILE)
    try:
        return read_project_identity(directory)
    except BotLabError as exc:
        raise HilError(f"Invalid {PROJECT_IDENTITY_FILE}; preserve or repair the project identity") from exc


def _check_expected_sources(expected_sources, actual_sources):
    if expected_sources is None:
        return
    if not isinstance(expected_sources, dict) or not 1 <= len(expected_sources) <= 128:
        raise HilError("Browser sources must contain 1–128 text files")
    total = 0
    for name, source in expected_sources.items():
        if not isinstance(name, str) or not 0 < len(name) <= 512 or not isinstance(source, str):
            raise HilError("Browser sources must map file names to text")
        try:
            total += len(source.encode("utf-8"))
        except UnicodeEncodeError as exc:
            raise HilError("Browser sources must be valid UTF-8 text") from exc
        if total > 4 * 1024 * 1024:
            raise HilError("Browser sources exceed the 4 MiB limit")
    def normalize(files):
        return {name: source.replace("\r\n", "\n").replace("\r", "\n")
                for name, source in files.items()}
    if normalize(expected_sources) != normalize(actual_sources):
        raise HilError("Browser sources differ from the project on disk. "
                       "Save changes to local project files and reload before continuing.")


def _load_declarations(project_dir: Path, expected_sources=None):
    """Read declarations without persisting bytecode or project identity."""
    from .._project import PROJECT_LOAD_LOCK, load_project

    project_dir = Path(project_dir).resolve()
    # The existing declaration compiler temporarily imports project modules.
    with PROJECT_LOAD_LOCK:
        # Timestamp .pyc caches can reuse an old declaration after same-size
        # edits within one second. Read through an empty cache namespace rather
        # than deleting project files, and restore interpreter settings even on
        # failed compilation. HIL declaration checks never persist bytecode.
        with tempfile.TemporaryDirectory(prefix="botlab-build-bytecode-") as bytecode:
            previous_prefix, previous_write = sys.pycache_prefix, sys.dont_write_bytecode
            try:
                sys.pycache_prefix = bytecode
                sys.dont_write_bytecode = True
                project = load_project(project_dir)
            finally:
                sys.pycache_prefix, sys.dont_write_bytecode = previous_prefix, previous_write
        _check_expected_sources(expected_sources, project.files)
    return project


def _resource_content(project_dir, resource):
    candidate = _regular(project_dir / resource["source"])
    if not is_relative_to(candidate.resolve(), project_dir) or not candidate.is_file():
        raise HilError(f"Resource {resource['id']} must be a project-local file")
    return candidate.read_bytes()


def _packageable(resource):
    return PACKAGEABLE_SCHEME_SEP not in str(resource.get("source", ""))


def validate_loaded_project(project_dir: Path, loaded: dict, expected_sources: dict) -> None:
    """Check local execution against a selection without building or selecting it."""
    project_dir = Path(project_dir).resolve()
    try:
        if _read_project_identity(project_dir) != loaded["project_id"]:
            raise HilError("The local project identity does not match the connected project")
        project = _load_declarations(project_dir, expected_sources)
        if project.project_digest != loaded["project_digest"]:
            raise HilError("The local sources do not match the connected project version")
        resources, _ = build_resource_entries(project_dir, project)
        if sorted(resources, key=lambda item: (item["kind"], item["id"])) != loaded["resources"]:
            raise HilError("The local resource files do not match the connected project version")
    except Exception as exc:
        raise HilError("Open the matching local project and sources for the connected version "
                       "before running it. " + str(exc)) from exc


def _maybe_compile_model(
    project_dir: Path,
    resource: dict,
    content: bytes,
    target_accelerators: list[str] | None,
    compile_options: dict | None,
) -> bytes:
    """Auto-compile an ONNX model for a board accelerator when available on host."""
    if not target_accelerators or resource.get("kind") not in MODEL_KINDS:
        return content
    source = str(resource.get("source", ""))
    if not source.lower().endswith(".onnx"):
        return content
    from .compilers import discover_compilers, prepare_model_for_target

    available = discover_compilers()
    compiler_name = next((acc for acc in target_accelerators if acc != "onnxruntime" and acc in available), None)
    if not compiler_name:
        return content
    onnx_path = (project_dir / source).resolve()
    if not onnx_path.is_file():
        return content
    opts = dict(compile_options or {})
    quant = str(opts.pop("quant", "fp16" if compiler_name == "rknn" else "int8"))
    calib = opts.pop("calib_samples", None)
    try:
        artifact = prepare_model_for_target(
            onnx_path, compiler_name, calib_samples=calib, quant=quant, options=opts or None,
        )
    except HilError:
        return content
    return artifact.path.read_bytes() if artifact.path != onnx_path else content


def build_resource_entries(
    project_dir: Path,
    project,
    *,
    target_accelerators: list[str] | None = None,
    compile_options: dict | None = None,
) -> tuple[list[dict], dict]:
    """Content-addressed entries plus contents for every packageable resource.

    The same rule on both packaging channels: a resource ships when its source
    resolves to a project-local file; declared-only sources (registry://,
    procedural://) stay host-local.
    Source files never ship as blobs — the project digest already pins their
    content, and credentials must never ride a deployment.
    """
    project_dir = Path(project_dir).resolve()
    resources, contents = [], {}
    for resource in project.manifest["resources"]:
        if not _packageable(resource):
            continue
        content = _resource_content(project_dir, resource)
        source_path = str(resource.get("source", "")).lower()
        if resource["kind"] in MODEL_KINDS and (not source_path or source_path.endswith(".onnx")):
            require_embedded_tensors(content)
            content = _maybe_compile_model(
                project_dir, resource, content, target_accelerators, compile_options
            )
        digest = hashlib.sha256(content).hexdigest()
        path = f"blobs/{digest}"
        contents[path] = content
        resources.append({"kind": resource["kind"], "id": resource["id"], "sha256": digest,
                          "path": path, "size": len(content),
                          "config": resource.get("config", {})})
    return resources, contents


def build_project(
    project_dir: Path,
    expected_sources: dict | None = None,
    *,
    backend: str = "onnxruntime",
    target_accelerators: list[str] | None = None,
    compile_options: dict | None = None,
) -> dict:
    """Compile declarations and package every project-local resource.

    The identity file is settled before the sources are read: it is a project
    text file (part of ``files`` and of the digest), and ``botlab run`` has
    normally minted it already — building twice must read the same sources.
    """
    if not isinstance(backend, str) or not re.fullmatch(r"[a-zA-Z0-9_.:-]{1,200}", backend):
        raise HilError("Invalid deployment backend name")
    project_dir = Path(project_dir).resolve()
    identity = _project_identity(project_dir)
    project = _load_declarations(project_dir, expected_sources)
    resources, contents = build_resource_entries(
        project_dir, project, target_accelerators=target_accelerators, compile_options=compile_options,
    )
    resources = sorted(resources, key=lambda item: (item["kind"], item["id"]))
    manifest = {"schema": 1, "project": {"id": identity, "name": project.manifest["project"]["name"]},
                "execution_kind": "model-service", "backend": backend,
                "project_digest": project.project_digest,
                "control_hz": project.manifest["runtime"]["controlHz"],
                "physics_hz": project.manifest["runtime"]["physicsHz"],
                "resources": resources}
    manifest["build_id"] = build_digest(manifest)
    artifact = {"manifest": manifest,
                "files": {path: base64.b64encode(content).decode("ascii")
                          for path, content in contents.items()}}
    validate_artifact(artifact)
    return artifact


def resources_of(manifest: dict) -> list[dict]:
    """Normalized resource entries; legacy model-only manifests gain a kind."""
    if "resources" in manifest:
        return manifest["resources"]
    return [{"kind": "model", **entry} for entry in manifest["models"]]


def validate_manifest(value):
    if not isinstance(value, dict):
        raise HilError("Invalid deployment manifest")
    legacy = "models" in value
    expected = LEGACY_MANIFEST_KEYS if legacy else MANIFEST_KEYS
    if set(value) != expected:
        raise HilError("Invalid deployment manifest")
    if value["schema"] != 1 or type(value["schema"]) is not int:
        raise HilError("Unsupported deployment schema")
    if value["execution_kind"] != "model-service":
        raise HilError("This deployment format supports model-service only")
    if not isinstance(value["backend"], str) or not re.fullmatch(r"[a-zA-Z0-9_.:-]{1,200}", value["backend"]):
        raise HilError("Invalid deployment backend name")
    _digest(value["project_digest"])
    for field in ("control_hz", "physics_hz"):
        number = value[field]
        if type(number) not in (int, float) or not math.isfinite(number) or number <= 0:
            raise HilError("Deployment frequencies must be finite positive numbers")
    project = value["project"]
    if not isinstance(project, dict) or set(project) != {"id", "name"}:
        raise HilError("Invalid deployment project")
    _identity(project["id"])
    if not isinstance(project["name"], str) or not 0 < len(project["name"]) <= 256:
        raise HilError("Project name must contain 1–256 characters")
    entries = value["models"] if legacy else value["resources"]
    if not isinstance(entries, list) or not 1 <= len(entries) <= (
            MAX_MODELS_PER_DEPLOYMENT if legacy else MAX_RESOURCES_PER_DEPLOYMENT):
        raise HilError("A deployment requires 1–"
                       f"{MAX_MODELS_PER_DEPLOYMENT if legacy else MAX_RESOURCES_PER_DEPLOYMENT} declared resources")
    identifiers = set()
    paths = {}
    models = 0
    for entry in entries:
        keys = {"id", "sha256", "path", "size", "config"} if legacy else {
            "kind", "id", "sha256", "path", "size", "config"}
        if not isinstance(entry, dict) or set(entry) != keys:
            raise HilError("Invalid deployment resource")
        if not legacy and (not isinstance(entry["kind"], str)
                           or not RESOURCE_KIND.fullmatch(entry["kind"])):
            raise HilError("Deployment resource kind must be a lowercase identifier")
        if not isinstance(entry["config"], dict) or len(_canonical(entry["config"])) > MAX_CONFIG_BYTES:
            raise HilError("Invalid or oversized resource interface configuration")
        identity = entry["id"]
        if not isinstance(identity, str) or not 0 < len(identity) <= 1024 or identity in identifiers:
            raise HilError("Resource IDs must be nonempty and unique")
        identifiers.add(identity)
        digest = _digest(entry["sha256"])
        if not legacy:
            if entry["path"] != f"blobs/{digest}":
                raise HilError("Unsafe deployment resource path")
        elif entry["path"] != f"models/{digest}.onnx":
            raise HilError("Unsafe deployment model path")
        if not legacy and entry["kind"] in MODEL_KINDS:
            models += 1
            if models > MAX_MODELS_PER_DEPLOYMENT:
                raise HilError(f"A deployment declares at most {MAX_MODELS_PER_DEPLOYMENT} models")
        size = entry["size"]
        bounded = type(size) is int and 0 < size and (size <= MAX_MODEL_BYTES or not legacy)
        if not bounded:
            raise HilError("Invalid deployment resource size")
        if entry["path"] in paths and paths[entry["path"]] != size:
            raise HilError("Conflicting deployment resource sizes")
        paths[entry["path"]] = size
    if legacy and sum(paths.values()) > MAX_MODEL_BYTES:
        raise HilError("Legacy deployment exceeds the 32 MiB artifact limit")
    if _digest(value["build_id"]) != build_digest(value):
        raise HilError("Deployment build SHA-256 verification failed")
    return value


def validate_artifact(artifact):
    if not isinstance(artifact, dict) or set(artifact) != {"manifest", "files"}:
        raise HilError("Deployment requires a manifest and files")
    manifest = validate_manifest(artifact["manifest"])
    files = artifact["files"]
    specs = {item["path"]: item for item in resources_of(manifest)}
    if not isinstance(files, dict) or set(files) != set(specs):
        raise HilError("Deployment files must exactly match the declared resources")
    decoded = {}
    for path, item in specs.items():
        encoded = files[path]
        if not isinstance(encoded, str) or len(encoded) > ((item["size"] + 2) // 3) * 4:
            raise HilError("Deployment resource size exceeds manifest")
        try:
            content = base64.b64decode(encoded, validate=True)
        except ValueError as exc:
            raise HilError("Invalid deployment base64") from exc
        if len(content) != item["size"] or hashlib.sha256(content).hexdigest() != item["sha256"]:
            raise HilError("Deployment resource SHA-256 verification failed")
        if item["kind"] in MODEL_KINDS:
            require_embedded_tensors(content)
        decoded[path] = content
    return manifest, decoded


def dispatch_upload(store: ProjectStore, owner, request: dict) -> dict:
    """Dispatch a staged HIL upload. The caller authorizes the manifest backend."""
    if not isinstance(request, dict):
        raise HilError("Invalid deployment request")
    op = request.get("op")
    if op == "projects.stage":
        return store.stage(request.get("manifest"), owner)
    staging = request.get("staging")
    if op == "blob.put":
        encoded = request.get("data")
        if not isinstance(encoded, str) or len(encoded) > ((MAX_CHUNK_BYTES + 2) // 3) * 4:
            raise HilError("Blob chunk must be base64 within the chunk limit")
        try:
            content = base64.b64decode(encoded, validate=True)
        except ValueError as exc:
            raise HilError("Invalid blob chunk base64") from exc
        if not 0 < len(content) <= MAX_CHUNK_BYTES:
            raise HilError("Blob chunk must be nonempty and within the chunk limit")
        return store.put_blob(staging, request.get("sha256"), content, owner)
    if op == "projects.commit":
        return store.commit(staging, owner)
    if op == "projects.cancel":
        return store.cancel(staging, owner)
    raise HilError("Unknown deployment upload operation")


@contextmanager
def exclusive_lock(path: Path, *, wait: bool):
    """A kernel-held lease, released even if the owner process crashes.

    Yields ``True`` when the lock was acquired and ``False`` when ``wait`` is
    false and another holder has it.
    """
    with regular_path(path).open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            # Lock one byte from offset zero. Windows permits locking past EOF.
            stream.seek(0)
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    if not wait:
                        yield False
                        return
                    time.sleep(0.02)
        else:
            import fcntl

            try:
                fcntl.flock(stream, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
            except BlockingIOError:
                yield False
                return
        # Closing the file releases either type of lock.
        yield True


_exclusive = exclusive_lock


_transactions = threading.local()


def _transactional(method):
    @wraps(method)
    def synchronized(self, *args, **kwargs):
        with self.transaction():
            return method(self, *args, **kwargs)

    return synchronized


class ProjectStore:
    """Content-addressed blobs, immutable manifest-only releases, and explicit
    selection, shareable between processes. Blob bytes are stored once under
    objects/<sha256>.bin no matter how many releases reference them."""

    def __init__(self, root: Path):
        self.root = _regular(Path(root).expanduser().absolute()).resolve()
        self.projects = _regular(self.root / "projects")
        self.objects = _regular(self.root / "objects")
        self.staging = _regular(self.root / "staging")
        self._leases = _regular(self.root / ".staging-locks")
        for folder in (self.projects, self.objects, self.staging, self._leases):
            folder.mkdir(parents=True, exist_ok=True)
        self.stagings = {}
        with self.transaction():
            self._migrate_legacy_releases()
            if self._reap_stagings():
                self._collect_objects()

    @contextmanager
    def transaction(self):
        """Serialize access across processes. Nested calls on this thread share a lock.

        Hold this context while copying a release's blobs. Paths alone do not
        pin objects after the context exits. Never hold it across a network wait.
        """
        held = vars(_transactions).setdefault("held", set())
        key = (os.getpid(), self.root)
        if key in held:
            yield self
            return
        with _exclusive(self.root / ".projects.lock", wait=True):
            held.add(key)
            try:
                yield self
            finally:
                held.remove(key)

    def _reap_stagings(self):
        # A live uploader keeps a per-staging lease between chunks while the
        # store lock is free. Never remove another process's pending uploads.
        reaped = False
        for folder in self.staging.iterdir():
            if not folder.is_dir() or folder.is_symlink():
                continue
            if re.fullmatch(r"deploy-[a-z0-9_]{8}", folder.name):
                # Single-frame deploy holds the transaction until publication.
                shutil.rmtree(folder)
                reaped = True
            elif STAGING_ID.fullmatch(folder.name):
                with _exclusive(self._leases / folder.name, wait=False) as acquired:
                    if acquired:
                        shutil.rmtree(folder)
                        reaped = True
        for lease in self._leases.iterdir():
            if STAGING_ID.fullmatch(lease.name) and not (self.staging / lease.name).exists():
                lease.unlink()
        return reaped

    def _end_staging(self, staging_id):
        self.stagings.pop(staging_id)["lease"].close()
        (self._leases / staging_id).unlink(missing_ok=True)

    def _migrate_legacy_releases(self):
        """Move pre-objects release-local model files into the shared store.

        Filenames are their own content hashes (enforced at write time), so a
        rename completes the migration; anything else is left for verify_files
        to surface when that release is actually used.
        """
        for folder in self.projects.iterdir():
            if not PROJECT_ID.fullmatch(folder.name) or not folder.is_dir():
                continue
            for release in _safe_iterdir(folder / "releases"):
                for name in ("models", "blobs"):
                    payloads = release / name
                    if not payloads.is_dir():
                        continue
                    for payload in payloads.iterdir():
                        if payload.is_file() and SHA256.fullmatch(payload.stem):
                            destination = self.objects / f"{payload.stem}.bin"
                            if destination.exists():
                                payload.unlink()
                            else:
                                os.replace(payload, destination)
                    if not any(payloads.iterdir()):
                        payloads.rmdir()

    def project_path(self, project_id):
        return _regular(self.projects / _identity(project_id))

    def release_path(self, project_id, build_id):
        return _regular(self.project_path(project_id) / "releases" / _digest(build_id))

    def object_path(self, sha256):
        return _regular(self.objects / f"{_digest(sha256)}.bin")

    def blob_path(self, entry, release: Path) -> Path:
        """Resolve a manifest entry: shared object first, release-local fallback."""
        shared = self.object_path(entry["sha256"])
        if shared.is_file():
            return shared
        return _regular(release / entry["path"])

    @_transactional
    def current(self, project_id):
        path = _regular(self.project_path(project_id) / "current")
        if not path.exists():
            raise HilError("Project has no deployed release")
        return _digest(json.loads(path.read_text()))

    @_transactional
    def manifest(self, project_id, build_id=None, *, verify_files=False):
        build_id = build_id or self.current(project_id)
        release = self.release_path(project_id, build_id)
        path = _regular(release / "manifest.json")
        if not path.is_file():
            raise HilError("Project release is not deployed")
        manifest = validate_manifest(json.loads(path.read_text()))
        if manifest["project"]["id"] != project_id or manifest["build_id"] != build_id:
            raise HilError("Deployed manifest does not match its release directory")
        if verify_files:
            for entry in resources_of(manifest):
                item = self.blob_path(entry, release)
                if not item.is_file() or item.stat().st_size != entry["size"]:
                    raise HilError("Deployed resource is missing or has changed; redeploy the project")
                if entry["kind"] in MODEL_KINDS:
                    content = item.read_bytes()
                    if hashlib.sha256(content).hexdigest() != entry["sha256"]:
                        raise HilError("Deployed resource SHA-256 verification failed")
                    require_embedded_tensors(content)
                elif _hash_file(item) != entry["sha256"]:
                    raise HilError("Deployed resource SHA-256 verification failed")
        return manifest

    @_transactional
    def select(self, project_id, build_id):
        self.manifest(project_id, build_id, verify_files=True)
        _atomic_json(self.project_path(project_id) / "current", build_id)

    def _write_blob(self, content: bytes, sha256: str):
        digest = _digest(sha256)
        destination = self.object_path(digest)
        if destination.is_file() and destination.stat().st_size == len(content):
            return
        descriptor, temporary = tempfile.mkstemp(prefix=".blob-", dir=self.objects)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def _repair_metadata(self, project_id, build_id, manifest):
        """A process can stop after the immutable directory rename and before
        selecting the initial release. Retrying repairs the metadata."""
        project = self.project_path(project_id)
        if not _regular(project / "project.json").exists():
            _atomic_json(project / "project.json", manifest["project"])
        if not _regular(project / "current").exists():
            _atomic_json(project / "current", build_id)

    def _finish_release(self, staging: Path, manifest):
        project_id, build_id = manifest["project"]["id"], manifest["build_id"]
        release = self.release_path(project_id, build_id)
        # Another staging may have completed shared blobs while this one still
        # held partial uploads. Releases contain metadata only, never parts.
        for part in staging.glob("*.part"):
            _regular(part).unlink()
        _atomic_json(staging / ".deployment.json", {"created_at": time.time()})
        release.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, release)
        _atomic_json(self.project_path(project_id) / "project.json", manifest["project"])
        _atomic_json(self.project_path(project_id) / "current", build_id)

    @_transactional
    def stage(self, manifest, owner):
        """Open a staged deployment: validate the manifest, list missing blobs."""
        manifest = validate_manifest(manifest)
        if self.release_path(manifest["project"]["id"], manifest["build_id"]).exists():
            self.manifest(manifest["project"]["id"], manifest["build_id"], verify_files=True)
            self._repair_metadata(manifest["project"]["id"], manifest["build_id"], manifest)
            return {"already_deployed": True, "project": self.summary(manifest["project"]["id"])}
        missing, listed = [], set()
        for entry in resources_of(manifest):
            digest = entry["sha256"]
            if digest in listed:
                continue
            listed.add(digest)
            shared = self.object_path(digest)
            if not shared.is_file() or shared.stat().st_size != entry["size"]:
                missing.append({"sha256": digest, "size": entry["size"]})
        staging_id = uuid.uuid4().hex
        staging = _regular(self.staging / staging_id)
        staging.mkdir()
        with ExitStack() as lease:
            lease.enter_context(_exclusive(self._leases / staging_id, wait=True))
            _atomic_json(staging / "manifest.json", manifest)
            self.stagings[staging_id] = {"owner": owner, "manifest": manifest,
                                         "received": {}, "lease": lease.pop_all()}
        return {"staging": staging_id, "missing": missing}

    @_transactional
    def put_blob(self, staging_id, sha256, content: bytes, owner):
        """Append one chunk to a staged blob; completes it into objects/ on the
        final chunk. Blobs are verified before they ever enter the store."""
        record = self._staging_record(staging_id, owner)
        manifest, received = record["manifest"], record["received"]
        entry = next((item for item in resources_of(manifest) if item["sha256"] == sha256), None)
        if entry is None:
            raise HilError("Blob is not declared by the staged manifest")
        digest = _digest(sha256)
        # Duplicate-content resources or a re-driven client may re-put a blob
        # that already completed into the store; answer idempotently.
        shared = self.object_path(digest)
        part = _regular(self.staging / staging_id / f"{digest}.part")
        if shared.is_file() and shared.stat().st_size == entry["size"]:
            part.unlink(missing_ok=True)
            received.pop(digest, None)
            return {"received": entry["size"], "complete": True}
        done = received.get(digest, 0) + len(content)
        if done > entry["size"]:
            raise HilError("Blob chunk overflows the declared size")
        with part.open("ab") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        received[digest] = done
        if done < entry["size"]:
            return {"received": done, "complete": False}
        if _hash_file(part) != digest:
            # A corrupt final chunk must not wedge the staging: drop the part
            # and its progress so the client can upload the blob from scratch.
            part.unlink()
            received[digest] = 0
            raise HilError("Blob SHA-256 verification failed")
        os.replace(part, shared)
        return {"received": done, "complete": True}

    @_transactional
    def commit(self, staging_id, owner):
        """Turn a complete staging into an immutable release and select it."""
        manifest = self.staged_manifest(staging_id, owner)
        staging = _regular(self.staging / staging_id)
        for entry in resources_of(manifest):
            shared = self.object_path(entry["sha256"])
            if not shared.is_file() or shared.stat().st_size != entry["size"]:
                raise HilError(f"Blob {entry['sha256']} was not fully uploaded")
            # The staging checks trust size-matching dedup hits; a store object
            # corrupted after upload must not ride them into a release.
            if _hash_file(shared) != entry["sha256"]:
                raise HilError(f"Blob {entry['sha256']} failed SHA-256 verification")
        release = self.release_path(manifest["project"]["id"], manifest["build_id"])
        already = release.exists()
        if already:
            self.manifest(manifest["project"]["id"], manifest["build_id"], verify_files=True)
            shutil.rmtree(staging)
        else:
            self._finish_release(staging, manifest)
        self._end_staging(staging_id)
        return {"project": self.summary(manifest["project"]["id"]), "already_deployed": already}

    @_transactional
    def cancel(self, staging_id, owner):
        self._staging_record(staging_id, owner)
        shutil.rmtree(_regular(self.staging / staging_id))
        self._end_staging(staging_id)
        self._collect_objects()
        return {"cancelled": True}

    @_transactional
    def cancel_stagings(self, owner):
        for staging_id, record in list(self.stagings.items()):
            if record["owner"] is owner:
                shutil.rmtree(_regular(self.staging / staging_id), ignore_errors=True)
                self._end_staging(staging_id)
                self._collect_objects()

    @_transactional
    def staged_manifest(self, staging_id, owner):
        """Return a fresh, validated manifest for this connection's pending upload."""
        record = self._staging_record(staging_id, owner)
        path = _regular(self.staging / staging_id / "manifest.json")
        manifest = validate_manifest(json.loads(path.read_text(encoding="utf-8")))
        if manifest["build_id"] != record["manifest"]["build_id"]:
            raise HilError("Deployment staging manifest changed during upload")
        return manifest

    def _staging_record(self, staging_id, owner):
        if not isinstance(staging_id, str) or not STAGING_ID.fullmatch(staging_id):
            raise HilError("Invalid staging ID")
        record = self.stagings.get(staging_id)
        if record is None or not (self.staging / staging_id).is_dir():
            raise HilError("Unknown or expired deployment staging; stage again")
        if record["owner"] is not owner:
            raise HilError("Deployment staging is owned by another connection")
        return record

    @_transactional
    def read_blob(self, sha256, offset=0, length=None):
        """Serve blob bytes for a release-referenced sha to a connected host."""
        digest = _digest(sha256)
        if not self._is_referenced(digest):
            raise HilError("Blob is not referenced by any deployed release")
        path = self.object_path(digest)
        if not path.is_file():
            raise HilError("Blob is missing from the target store")
        total = path.stat().st_size
        if type(offset) is not int or offset < 0 or offset > total:
            raise HilError("Blob offset must be within the blob")
        if length is None:
            # Unwindowed reads page at the chunk cap so a reply of any blob
            # size stays inside the wire frame limit after base64.
            length = min(total - offset, MAX_CHUNK_BYTES)
        if type(length) is not int or length < 0 or offset + length > total:
            raise HilError("Blob length must fit within the blob")
        with path.open("rb") as stream:
            stream.seek(offset)
            return {"total": total, "data": stream.read(length)}

    @_transactional
    def deploy(self, artifact):
        """Single-frame deployment: validate, store blobs, publish the release."""
        manifest, files = validate_artifact(artifact)
        for content in files.values():
            self._write_blob(content, hashlib.sha256(content).hexdigest())
        staging = Path(tempfile.mkdtemp(prefix="deploy-", dir=self.staging))
        try:
            _atomic_json(staging / "manifest.json", manifest)
            already = self.release_path(manifest["project"]["id"], manifest["build_id"]).exists()
            if already:
                self.manifest(manifest["project"]["id"], manifest["build_id"], verify_files=True)
                self._repair_metadata(manifest["project"]["id"], manifest["build_id"], manifest)
            else:
                self._finish_release(staging, manifest)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        return {"project": self.summary(manifest["project"]["id"]), "already_deployed": already}

    @_transactional
    def summary(self, project_id):
        folder = self.project_path(project_id)
        releases = []
        for release in sorted(_safe_iterdir(folder / "releases")):
            if not SHA256.fullmatch(release.name):
                continue
            manifest = self.manifest(project_id, release.name)
            deployed = _regular(release / ".deployment.json")
            releases.append({"build_id": release.name, "resources": resources_of(manifest),
                             "created_at": json.loads(deployed.read_text())["created_at"]})
        releases.sort(key=lambda item: item["created_at"], reverse=True)
        current = self.current(project_id)
        manifest = self.manifest(project_id, current)
        return {"id": project_id, "name": manifest["project"]["name"],
                "current_build_id": current, "releases": releases, "state": "deployed"}

    @_transactional
    def list(self):
        return [self.summary(folder.name) for folder in sorted(self.projects.iterdir())
                if PROJECT_ID.fullmatch(folder.name) and (folder / "releases").is_dir()
                and any(SHA256.fullmatch(path.name) for path in (folder / "releases").iterdir())]

    def _remove_releases(self, folder: Path):
        # Only what this store owns goes: the releases, the selection and the
        # project descriptor. Anything else in the project folder — run logs,
        # files another tool keeps there — stays.
        releases = _regular(folder / "releases")
        for child in releases.iterdir():
            if SHA256.fullmatch(child.name):
                shutil.rmtree(_regular(child))
        if not any(releases.iterdir()):
            releases.rmdir()
        for name in ("current", "project.json"):
            _regular(folder / name).unlink(missing_ok=True)
        if not any(folder.iterdir()):
            folder.rmdir()

    @_transactional
    def remove(self, project_id, build_id=None):
        folder = self.project_path(project_id)
        if not _regular(folder / "releases").is_dir():
            raise HilError("Project is not deployed")
        if build_id is None:
            self._remove_releases(folder)
        else:
            self.manifest(project_id, build_id)
            current = self.current(project_id)
            releases = [item for item in self.summary(project_id)["releases"]
                        if item["build_id"] != build_id]
            if not releases:
                self._remove_releases(folder)
            else:
                if current == build_id:
                    _atomic_json(folder / "current", releases[0]["build_id"])
                shutil.rmtree(self.release_path(project_id, build_id))
        self._collect_objects()
        return {"removed": True}

    def _referenced_shas(self):
        referenced = set()
        for folder in self.projects.iterdir():
            if not PROJECT_ID.fullmatch(folder.name) or not folder.is_dir():
                continue
            for release in _safe_iterdir(folder / "releases"):
                manifest = _read_manifest(release)
                if manifest is not None:
                    referenced.update(item["sha256"] for item in resources_of(manifest))
        return referenced

    def _is_referenced(self, digest):
        return digest in self._referenced_shas()

    def _collect_objects(self):
        """Delete shared blobs neither a release nor an active staging references."""
        referenced = self._referenced_shas()
        for staging in self.staging.iterdir():
            if STAGING_ID.fullmatch(staging.name):
                manifest = _read_manifest(staging)
                if manifest is not None:
                    referenced.update(item["sha256"] for item in resources_of(manifest))
        for blob in _safe_iterdir(self.objects):
            if (blob.is_file() and blob.suffix == ".bin" and SHA256.fullmatch(blob.stem)
                    and blob.stem not in referenced):
                blob.unlink()

    @_transactional
    def log(self, project_id, session, event, **fields):
        path = _regular(self.project_path(project_id) / "runs" / f"{_identity(session)}.jsonl")
        path.parent.mkdir(exist_ok=True)
        with path.open("ab") as stream:
            stream.write(_canonical({"time": time.time(), "event": event, **fields}) + b"\n")


def directory_entries(folder: Path):
    """Sorted entries of ``folder``, or empty when it does not exist."""
    if not folder.is_dir():
        return []
    return sorted(folder.iterdir())


_safe_iterdir = directory_entries


def _read_manifest(release: Path):
    path = release / "manifest.json"
    if not path.is_file():
        return None
    try:
        return validate_manifest(json.loads(path.read_text()))
    except (HilError, ValueError):
        return None
