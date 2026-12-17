"""A project store shared between processes (Q3, the generic half).

Several processes may point at one root — the agent and whatever else
deploys into it. Every public operation runs under a cross-process lock; a
booting process reaps only the staging directories nobody holds a lease on;
garbage collection sees the uploads other processes have in flight; a
manifest is re-validated when it is used; every resource is verified by
content, models and data alike.
"""

import base64
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from botlab.hil.agent import AgentState
from botlab.hil.artifacts import (
    MAX_CHUNK_BYTES,
    ProjectStore,
    build_digest,
    dispatch_upload,
)
from botlab.hil.protocol import HilError
from tests.test_hil_projects import MODEL, Backend, resource_artifact

STORE_ROOT = Path(__file__).parent.parent / "src"


def python_snippet(code):
    """``python -c`` against this checkout, for a real second process."""
    return [sys.executable, "-c", f"import sys; sys.path.insert(0, {str(STORE_ROOT)!r}); " + code]


def artifact_of(manifest, contents):
    """A single-frame deployment artifact for ``manifest``."""
    return {"manifest": manifest, "files": {
        item["path"]: base64.b64encode(contents[item["sha256"]]).decode()
        for item in manifest["resources"]
    }}


def deploy_resources(store, manifest, contents):
    return store.deploy(artifact_of(manifest, contents))


def open_staging(store, owner, manifest):
    reply = store.stage(manifest, owner)
    assert reply["missing"]
    return reply["staging"]


def test_booting_a_second_store_keeps_a_staging_another_process_holds(tmp_path):
    root = tmp_path / "botlab"
    first = ProjectStore(root)
    owner = object()
    manifest, contents = resource_artifact()
    staging = open_staging(first, owner, manifest)
    # One chunk of the model is in: the upload is in flight.
    first.put_blob(staging, manifest["resources"][0]["sha256"], MODEL, owner)

    # A second process opens the same root while the first still uploads.
    listing = "from pathlib import Path; from botlab.hil.artifacts import ProjectStore; " \
        "import json; store = ProjectStore(Path({root!r})); print(json.dumps(store.list()))"
    result = subprocess.run(python_snippet(listing.format(root=str(root))),
                            capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == []
    assert (root / "staging" / staging).is_dir()
    # The lease file is gone only when the staging is.
    assert (root / ".staging-locks" / staging).exists()

    # The first process finishes its upload and publishes.
    first.put_blob(staging, manifest["resources"][1]["sha256"], contents[manifest["resources"][1]["sha256"]], owner)
    published = first.commit(staging, owner)
    assert published["project"]["id"] == "project-one"
    assert not (root / "staging" / staging).exists()
    assert not (root / ".staging-locks" / staging).exists()


def test_a_staging_nobody_holds_is_reaped_on_boot(tmp_path):
    root = tmp_path / "botlab"
    store = ProjectStore(root)
    manifest, _contents = resource_artifact()
    staging = open_staging(store, object(), manifest)
    lease = root / ".staging-locks" / staging
    assert lease.exists()
    # The owning process is gone: its lease died with its file handle. Here
    # the lease is released the same way, by closing the holder's descriptor;
    # the lease file itself stays behind for the next boot to clean up.
    record = store.stagings.pop(staging)
    record["lease"].close()
    assert lease.exists()
    ProjectStore(root)
    assert not (root / "staging" / staging).exists()
    assert not lease.exists()


def test_the_transaction_lock_serializes_processes(tmp_path):
    root = tmp_path / "botlab"
    store = ProjectStore(root)
    holding = "import time; from pathlib import Path; from botlab.hil.artifacts import ProjectStore; " \
        "store = ProjectStore(Path({root!r})); " \
        "lock = store.transaction(); lock.__enter__(); print('held', flush=True); " \
        "time.sleep(1.2); lock.__exit__(None, None, None)"
    holder = subprocess.Popen(python_snippet(holding.format(root=str(root))),
                              stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        started = time.monotonic()
        with store.transaction():
            waited = time.monotonic() - started
        assert waited >= 0.6, waited
    finally:
        holder.wait(timeout=10)
    # Reentrant on one thread, and the lock is a kernel lease: it is released
    # even if the holder dies.
    with store.transaction():
        with store.transaction():
            pass


def test_staged_manifest_revalidates_the_manifest_on_disk(tmp_path):
    store = ProjectStore(tmp_path / "botlab")
    owner = object()
    manifest, _contents = resource_artifact()
    staging = open_staging(store, owner, manifest)
    assert store.staged_manifest(staging, owner) == manifest
    path = store.staging / staging / "manifest.json"
    swapped = dict(manifest, project=dict(manifest["project"], name="Swapped"))
    swapped["build_id"] = build_digest(swapped)
    path.write_text(json.dumps(swapped))
    with pytest.raises(HilError, match="manifest changed during upload"):
        store.staged_manifest(staging, owner)
    with pytest.raises(HilError, match="owned by another connection"):
        store.staged_manifest(staging, object())


def test_every_resource_is_verified_by_content_not_only_models(tmp_path):
    root = tmp_path / "botlab"
    store = ProjectStore(root)
    manifest, contents = resource_artifact(scene=b"<mujoco><asset/></mujoco>")
    deploy_resources(store, manifest, contents)
    scene = next(item for item in manifest["resources"] if item["kind"] == "scene")
    blob = store.object_path(scene["sha256"])
    blob.write_bytes(b"<mujoco><asset/></mujocoX")  # same length, other bytes
    with pytest.raises(HilError, match="SHA-256 verification failed"):
        store.manifest("project-one", verify_files=True)


def test_gc_sees_the_uploads_other_processes_have_in_flight(tmp_path):
    root = tmp_path / "botlab"
    manifest, contents = resource_artifact()
    uploader = ProjectStore(root)
    owner = object()
    staging = open_staging(uploader, owner, manifest)
    scene = next(item for item in manifest["resources"] if item["kind"] == "scene")
    uploader.put_blob(staging, scene["sha256"], contents[scene["sha256"]], owner)

    # Another process of the same root cancels something of its own and
    # collects garbage: the first process's finished blob is referenced by
    # its staging manifest on disk and must survive.
    other = ProjectStore(root)
    other_owner = object()
    own_manifest, _own_contents = resource_artifact("project-two", revision="second", scene=b"<scene/>")
    own_staging = open_staging(other, other_owner, own_manifest)
    other.cancel(own_staging, other_owner)
    assert uploader.object_path(scene["sha256"]).is_file()
    # Once the staging is gone the blob is garbage.
    uploader.cancel(staging, owner)
    other._collect_objects()
    assert not uploader.object_path(scene["sha256"]).exists()


def test_only_real_releases_are_listed_and_only_owned_files_removed(tmp_path):
    root = tmp_path / "botlab"
    store = ProjectStore(root)
    manifest, contents = resource_artifact()
    deploy_resources(store, manifest, contents)
    # A stray directory under projects/ is not a deployment.
    (root / "projects" / "stray").mkdir()
    assert [project["id"] for project in store.list()] == ["project-one"]
    # Run logs and a file another tool keeps are not the store's to delete.
    logs = root / "projects" / "project-one" / "runs"
    logs.mkdir()
    (logs / "session.jsonl").write_text("{}\n")
    (root / "projects" / "project-one" / "notes.txt").write_text("keep me")
    store.remove("project-one")
    assert (logs / "session.jsonl").read_text() == "{}\n"
    assert (root / "projects" / "project-one" / "notes.txt").read_text() == "keep me"
    assert not (root / "projects" / "project-one" / "releases").exists()
    with pytest.raises(HilError, match="not deployed"):
        store.remove("project-one")


def test_dispatch_upload_serves_the_four_staged_operations(tmp_path):
    store = ProjectStore(tmp_path / "botlab")
    owner = object()
    manifest, contents = resource_artifact()
    staged = dispatch_upload(store, owner, {"op": "projects.stage", "manifest": manifest})
    model = next(item for item in manifest["resources"] if item["kind"] == "model")
    chunk = base64.b64encode(MODEL[:100]).decode()
    reply = dispatch_upload(store, owner, {"op": "blob.put", "staging": staged["staging"],
                                           "sha256": model["sha256"], "data": chunk})
    assert reply == {"received": 100, "complete": False}
    with pytest.raises(HilError, match="nonempty"):
        dispatch_upload(store, owner, {"op": "blob.put", "staging": staged["staging"],
                                       "sha256": model["sha256"], "data": ""})
    with pytest.raises(HilError, match="base64"):
        dispatch_upload(store, owner, {"op": "blob.put", "staging": staged["staging"],
                                       "sha256": model["sha256"], "data": "not*base64"})
    with pytest.raises(HilError, match="chunk limit"):
        dispatch_upload(store, owner, {"op": "blob.put", "staging": staged["staging"],
                                       "sha256": model["sha256"],
                                       "data": "A" * (((MAX_CHUNK_BYTES + 2) // 3) * 4 + 4)})
    with pytest.raises(HilError, match="Unknown deployment upload operation"):
        dispatch_upload(store, owner, {"op": "blob.head", "staging": staged["staging"]})
    with pytest.raises(HilError, match="Invalid deployment request"):
        dispatch_upload(store, owner, "blob.put")
    assert dispatch_upload(store, owner, {"op": "projects.cancel", "staging": staged["staging"]}) == {
        "cancelled": True}


def test_agent_refuses_to_load_a_data_resource_as_a_model(tmp_path):
    state = AgentState(tmp_path / "cache", Backend(), root=tmp_path / "botlab")
    owner = object()
    manifest, contents = resource_artifact()
    state.dispatch(owner, {"op": "projects.deploy", "artifact": artifact_of(manifest, contents)})
    state.dispatch(owner, {"op": "projects.load", "project_id": "project-one",
                           "build_id": manifest["build_id"]})
    session = state.dispatch(owner, {"op": "start"})["session"]
    scene = next(item for item in manifest["resources"] if item["kind"] == "scene")
    with pytest.raises(HilError, match="not part of the loaded deployment"):
        state.dispatch(owner, {"op": "load", "sha256": scene["sha256"], "session": session})


def test_stage_through_the_agent_refuses_a_foreign_backend_before_storing(tmp_path):
    state = AgentState(tmp_path / "cache", Backend(), root=tmp_path / "botlab")
    manifest, _contents = resource_artifact()
    foreign = dict(manifest, backend="something-else")
    with pytest.raises(HilError, match="does not match target backend onnxruntime"):
        state.dispatch(object(), {"op": "projects.stage", "manifest": foreign})
    with pytest.raises(HilError, match="does not match target backend onnxruntime"):
        state.dispatch(object(), {"op": "projects.deploy", "artifact": {"manifest": foreign}})
    with pytest.raises(HilError, match="does not match target backend onnxruntime"):
        state.dispatch(object(), {"op": "projects.stage", "manifest": "not a manifest"})
    assert not list(state.store.staging.iterdir())
