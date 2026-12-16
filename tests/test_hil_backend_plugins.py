"""Tests for generic HilBackend plugin contract, entry points, CPU affinity, and board profiles."""
from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path

import numpy as np
import pytest

from botlab.hil.agent import AgentState
from botlab.hil.artifacts import build_digest, validate_manifest
from botlab.hil.backends import (
    BACKEND_ENTRY_POINT_GROUP,
    HilBackend,
    OnnxRuntimeBackend,
    apply_cpu_affinity,
    create_backend,
    discover_backends,
    parse_backend_options,
    parse_cpu_affinity,
)
from botlab.hil.devices import BOARD_PROFILES
from botlab.hil.protocol import HilError, Message, decode_tensors, encode_tensors
from botlab.hil.targets import validate_target
from botlab.hil.worker import InProcBackend, WorkerBackend


class _DummyNpuBackend:
    def __init__(self, core_mask: int = 1, device: str = "npu0"):
        self.core_mask = core_mask
        self.device = device

    def describe(self):
        return {
            "backend": "dummy-npu",
            "provider": "DummyNPU",
            "core_mask": self.core_mask,
            "device": self.device,
            "dtypes": ["float32"],
            "formats": [".rknn", ".onnx"],
        }

    def load(self, path: Path):
        return "h1", [{"name": "x", "dtype": "float32", "shape": [1, 1]}], [
            {"name": "y", "dtype": "float32", "shape": [1, 1]}
        ]

    def infer(self, handle, inputs):
        return {"y": np.asarray(inputs["x"], dtype=np.float32)}

    def close(self, handle):
        pass


def test_hil_backend_protocol_conformance():
    assert isinstance(OnnxRuntimeBackend(), HilBackend)
    assert isinstance(_DummyNpuBackend(), HilBackend)
    assert ".onnx" in OnnxRuntimeBackend().describe()["formats"]


def test_parse_cpu_affinity():
    assert parse_cpu_affinity(None) is None
    assert parse_cpu_affinity("0-3") == (0, 1, 2, 3)
    assert parse_cpu_affinity("3, 0, 1-2") == (0, 1, 2, 3)
    assert parse_cpu_affinity([2, 0, 2]) == (0, 2)

    for bad in ("", "   ", "3-1", "-1", "0,a", "0-1-2", [], [True], [-1], 42):
        with pytest.raises(HilError):
            parse_cpu_affinity(bad)


def test_parse_backend_options():
    assert parse_backend_options(None) == {}
    assert parse_backend_options(["core_mask=7", "fp16=true", "device=npu0"]) == {
        "core_mask": 7,
        "fp16": True,
        "device": "npu0",
    }
    for bad in (["no_equals"], ["1bad=1"], ["=val"]):
        with pytest.raises(HilError):
            parse_backend_options(bad)


def test_entry_point_backend_discovery_and_options(monkeypatch):
    class FakeEP:
        name = "dummy-npu"
        group = BACKEND_ENTRY_POINT_GROUP

        def load(self):
            return _DummyNpuBackend

    def fake_entry_points(*, group=None):
        return [FakeEP()] if group == BACKEND_ENTRY_POINT_GROUP else []

    monkeypatch.setattr(importlib.metadata, "entry_points", fake_entry_points)
    found = discover_backends()
    assert "onnxruntime" in found
    assert "dummy-npu" in found

    backend = create_backend("dummy-npu", {"core_mask": 7, "device": "rk3588-npu"})
    desc = backend.describe()
    assert desc["backend"] == "dummy-npu"
    assert desc["core_mask"] == 7
    assert desc["device"] == "rk3588-npu"

    with pytest.raises(HilError, match="Unknown backend"):
        create_backend("nonexistent-backend")


def test_worker_cpu_affinity_pinning():
    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("CPU affinity requires Linux sched_getaffinity")
    available = sorted(os.sched_getaffinity(0))
    target_cpus = available[: min(2, len(available))]

    # Direct helper check (restore immediately).
    original = os.sched_getaffinity(0)
    try:
        pinned = apply_cpu_affinity(tuple(target_cpus))
        assert pinned == tuple(target_cpus)
    finally:
        os.sched_setaffinity(0, original)

    worker = WorkerBackend("onnxruntime", options={"threads": 1, "cpu_affinity": target_cpus})
    try:
        meta = worker.describe()
        assert meta["cpu_affinity"] == target_cpus
    finally:
        worker.reset()


def test_manifest_accepts_non_onnxruntime_backend():
    manifest = {
        "schema": 1,
        "project": {"id": "demo-proj", "name": "Demo"},
        "execution_kind": "model-service",
        "backend": "rknn",
        "project_digest": "a" * 64,
        "control_hz": 50,
        "physics_hz": 200,
        "resources": [
            {
                "kind": "model",
                "id": "policy",
                "sha256": "b" * 64,
                "path": "blobs/" + "b" * 64,
                "size": 128,
                "config": {},
            }
        ],
    }
    manifest["build_id"] = build_digest(manifest)
    validate_manifest(manifest)

    bad = dict(manifest, backend="bad backend!")
    bad["build_id"] = build_digest(bad)
    with pytest.raises(HilError, match="Invalid deployment backend"):
        validate_manifest(bad)


def test_board_profiles_support_rk3588_and_jetson():
    assert {"generic-linux", "rdk-x5", "rk3588", "jetson"}.issubset(BOARD_PROFILES)
    for profile in ("generic-linux", "rdk-x5", "rk3588", "jetson"):
        target = validate_target(
            {
                "id": f"board-{profile}",
                "name": f"Board {profile}",
                "transport": "ssh",
                "profile": profile,
                "backend": "rknn" if profile == "rk3588" else "onnxruntime",
                "ssh": {"host": "10.42.0.102", "user": "orangepi"},
            }
        )
        assert target["profile"] == profile


def test_inproc_backend_and_infer_batch(tmp_path):
    import base64
    import hashlib

    model_path = Path(__file__).parent / "assets" / "identity.onnx"
    content = model_path.read_bytes()
    sha = hashlib.sha256(content).hexdigest()

    backend = InProcBackend("onnxruntime", options={"threads": 1})
    assert backend.describe()["worker_mode"] == "inproc"
    state = AgentState(tmp_path / "models", backend, root=tmp_path / "botlab")
    owner = object()
    session = state.dispatch(owner, {"op": "start"})["session"]
    loaded = state.dispatch(
        owner,
        {"op": "load", "session": session, "sha256": sha, "data": base64.b64encode(content).decode()},
    )
    in_specs, out_specs = loaded["inputs"], loaded["outputs"]
    in_name, out_name = in_specs[0]["name"], out_specs[0]["name"]

    d1, s1 = encode_tensors({in_name: np.array([[2.5]], dtype=np.float32)}, in_specs)
    d2, s2 = encode_tensors({in_name: np.array([[-4.0]], dtype=np.float32)}, in_specs)
    req = Message(
        {
            "op": "infer_batch",
            "session": session,
            "seq": 0,
            "items": [
                {"model": sha, "inputs": d1},
                {"model": sha, "inputs": d2},
            ],
        },
        memoryview(b"".join(s1 + s2)),
    )
    reply = state.dispatch(owner, req)
    assert reply["calls"] == 2
    assert len(reply["items"]) == 2
    raw = memoryview(b"".join(reply.sections))
    off = 0
    vals = []
    for item in reply["items"]:
        size = sum(d["parameters"]["binary_data_size"] for d in item["outputs"])
        out = decode_tensors(item["outputs"], raw[off:off + size], out_specs)
        vals.append(float(out[out_name][0, 0]))
        off += size
    assert vals == [2.5, -4.0]
    state.dispatch(owner, {"op": "stop", "session": session})

