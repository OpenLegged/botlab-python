"""Tests for HybridBackend (--backend auto), BpuBackend, and HilCompiler auto-routing."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from botlab.hil.backends import HilBackend, HybridBackend, create_backend
from botlab.hil.bpu_backend import BpuBackend
from botlab.hil.compilers import (
    CompiledArtifact,
    HilCompiler,
    discover_compilers,
    prepare_model_for_target,
    should_offload_to_npu,
)
from botlab.hil.protocol import HilError

MODEL_PATH = Path(__file__).parent / "assets" / "identity.onnx"


def test_hybrid_backend_auto_runs_onnx():
    backend = create_backend("auto", {"threads": 1})
    assert isinstance(backend, HybridBackend)
    assert isinstance(backend, HilBackend)
    desc = backend.describe()
    assert desc["backend"] == "auto"
    assert "onnxruntime" in desc["accelerators"]
    assert ".onnx" in desc["formats"]

    handle, in_ports, out_ports = backend.load(MODEL_PATH)
    out = backend.infer(handle, {in_ports[0]["name"]: np.array([[3.25]], dtype=np.float32)})
    np.testing.assert_allclose(out[out_ports[0]["name"]], np.array([[3.25]], dtype=np.float32))
    backend.close(handle)


def test_bpu_backend_with_mock_hbm_runtime(monkeypatch, tmp_path):
    captured = {}

    class FakeHbmRuntime:
        def __init__(self, path):
            captured["path"] = path
            self.model_names = ["policy_bpu"]
            self.input_names = {"policy_bpu": ["obs"]}
            self.input_shapes = {"policy_bpu": {"obs": [1, 4]}}
            self.output_names = {"policy_bpu": ["actions"]}
            self.output_shapes = {"policy_bpu": {"actions": [1, 2]}}

        def set_scheduling_params(self, **kwargs):
            captured["sched"] = kwargs

        def run(self, feeds):
            x = feeds["policy_bpu"]["obs"]
            return {"policy_bpu": {"actions": x[:, :2] * 2.0}}

    fake_mod = types.ModuleType("hbm_runtime")
    fake_mod.HB_HBMRuntime = FakeHbmRuntime
    monkeypatch.setitem(sys.modules, "hbm_runtime", fake_mod)

    backend = BpuBackend(bpu_cores=[0], priority=10)
    assert isinstance(backend, HilBackend)
    desc = backend.describe()
    assert desc["backend"] == "bpu"
    assert desc["formats"] == [".bin", ".hbm"]
    assert desc["bpu_cores"] == [0]

    dummy_bin = tmp_path / "policy.bin"
    dummy_bin.write_bytes(b"HBM_FAKE")
    handle, ins, outs = backend.load(dummy_bin)
    assert captured["sched"] == {"bpu_cores": [0], "priority": 10}
    assert ins == [{"name": "obs", "dtype": "float32", "shape": [1, 4]}]
    assert outs == [{"name": "actions", "dtype": "float32", "shape": [1, 2]}]

    out = backend.infer(handle, {"obs": np.array([[1.0, -2.0, 0.5, 0.0]], dtype=np.float32)})
    np.testing.assert_allclose(out["actions"], np.array([[2.0, -4.0]], dtype=np.float32))
    backend.close(handle)


def test_should_offload_to_npu_heuristic(tmp_path):
    small = tmp_path / "small.onnx"
    small.write_bytes(b"0" * 1000)
    large = tmp_path / "large.onnx"
    large.write_bytes(b"0" * 3_000_000)

    offload_small, _ = should_offload_to_npu(small, [{"name": "obs", "shape": [1, 324]}])
    assert offload_small is False

    offload_depth, _ = should_offload_to_npu(small, [{"name": "depth", "shape": [1, 58, 87]}])
    assert offload_depth is True

    offload_large, _ = should_offload_to_npu(large, [{"name": "obs", "shape": [1, 1728]}])
    assert offload_large is True


def test_prepare_model_for_target_routes_caches_and_gates(monkeypatch, tmp_path):
    assert {"rknn", "bpu"}.issubset(discover_compilers())

    # 1. Small MLP stays on CPU automatically without invoking compiler.
    cpu_art = prepare_model_for_target(MODEL_PATH, "rknn", cache_dir=tmp_path / "cache")
    assert cpu_art.backend == "onnxruntime"
    assert cpu_art.format == ".onnx"

    # 2. Forced NPU compile caches artifact on second call.
    compile_calls = {"n": 0}

    class FakeCompiler:
        name = "fake-npu"
        target_format = ".rknn"

        def compile(self, onnx_path, output_dir, *, calib_samples=None, quant="int8", options=None):
            compile_calls["n"] += 1
            output_dir.mkdir(parents=True, exist_ok=True)
            out = output_dir / "model.rknn"
            out.write_bytes(b"RKNN_OK")
            return CompiledArtifact(
                path=out, format=".rknn", backend="fake-npu", quant=quant,
                inputs=[{"name": "x", "dtype": "float32", "shape": [1, 1]}],
                outputs=[{"name": "y", "dtype": "float32", "shape": [1, 1]}],
                cosine_sim=0.9995, reason="ok",
            )

    assert isinstance(FakeCompiler(), HilCompiler)
    monkeypatch.setattr("botlab.hil.compilers.create_compiler", lambda _name: FakeCompiler())

    first = prepare_model_for_target(MODEL_PATH, "fake-npu", force_npu=True, cache_dir=tmp_path / "cache")
    second = prepare_model_for_target(MODEL_PATH, "fake-npu", force_npu=True, cache_dir=tmp_path / "cache")
    assert first.backend == "fake-npu" and first.format == ".rknn"
    assert second.backend == "fake-npu" and "(cached)" in second.reason
    assert compile_calls["n"] == 1

    # 3. Low INT8 cosine_sim automatically falls back to CPU!
    class LowAccCompiler(FakeCompiler):
        def compile(self, onnx_path, output_dir, *, calib_samples=None, quant="int8", options=None):
            art = super().compile(onnx_path, output_dir, calib_samples=calib_samples, quant=quant, options=options)
            return CompiledArtifact(**{**art.__dict__, "cosine_sim": 0.88})

    monkeypatch.setattr("botlab.hil.compilers.create_compiler", lambda _name: LowAccCompiler())
    gated = prepare_model_for_target(MODEL_PATH, "low-acc", force_npu=True, cache_dir=tmp_path / "cache2")
    assert gated.backend == "onnxruntime"
    assert "accuracy gate" in gated.reason

    with pytest.raises(HilError):
        BpuBackend(bpu_cores=[])
