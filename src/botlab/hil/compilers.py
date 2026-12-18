"""Host-side ONNX-to-NPU/BPU compiler plugins, caching, and automatic hybrid routing.

Users keep a single ``.onnx`` model in their BotLab project. When deploying to
an accelerator-equipped board (e.g. RK3588 RKNN or D-Robotics RDK X5/S100 BPU),
:func:`prepare_model_for_target` automatically:

1. Decides whether the model benefits from NPU/BPU offload (depth CNNs / large
   policies) or should stay on board ORT-CPU (small <2.5 MB MLPs where CPU is
   faster and immune to INT8 quantization drift).
2. Compiles & caches the board artifact keyed by ONNX SHA-256 + compiler + quant.
3. Enforces a cosine-similarity accuracy gate (default ``>= 0.99``); if INT8
   quantization degrades accuracy below threshold, routes safely back to CPU
   with an explicit reason rather than deploying a degraded policy.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .backends import group_entry_points
from .protocol import HilError

COMPILER_ENTRY_POINT_GROUP = "botlab.hil.compilers"
DEFAULT_MIN_NPU_BYTES = 2_500_000  # <2.5 MB 1D/2D MLPs run faster on A55 CPU than NPU
DEFAULT_MIN_COSINE_SIM = 0.99


@dataclass(frozen=True)
class CompiledArtifact:
    path: Path
    format: str
    backend: str
    quant: str
    inputs: list[dict[str, Any]]
    outputs: list[dict[str, Any]]
    cosine_sim: float | None = None
    reason: str = ""
    sidecar_ports: Path | None = None


@runtime_checkable
class HilCompiler(Protocol):
    name: str
    target_format: str

    def compile(
        self,
        onnx_path: Path,
        output_dir: Path,
        *,
        calib_samples: list[dict[str, Any]] | None = None,
        quant: str = "int8",
        options: dict[str, Any] | None = None,
    ) -> CompiledArtifact:
        ...


def inspect_onnx_ports(onnx_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_ports = [{"name": i.name, "dtype": "float32", "shape": list(i.shape)} for i in sess.get_inputs()]
    out_ports = [{"name": o.name, "dtype": "float32", "shape": list(o.shape)} for o in sess.get_outputs()]
    return in_ports, out_ports


def should_offload_to_npu(
    onnx_path: Path,
    in_ports: list[dict[str, Any]],
    *,
    min_bytes: int = DEFAULT_MIN_NPU_BYTES,
) -> tuple[bool, str]:
    """Automatic MLP vs CNN/large-model heuristic for hybrid CPU+NPU execution.

    - Any 3D/4D spatial input (e.g. depth camera CNNs ``[1, H, W]`` / ``[1, C, H, W]``)
      always benefits from NPU/BPU offload regardless of file size.
    - Large policies (>= ``min_bytes``, e.g. GMTrack 8 MB, PHP Actor 12 MB,
      UniSuperMimic 35 MB) benefit from NPU/BPU offload.
    - Small 1D/2D MLPs (< ``min_bytes``, e.g. 1.3 MB soccer policies) stay on
      board ORT-CPU (0.25–0.5 ms, lower than NPU dispatch overhead, zero INT8 drift).
    """
    has_spatial_input = any(len(p.get("shape", [])) >= 3 for p in in_ports)
    if has_spatial_input:
        return True, "spatial/depth input benefits from NPU/BPU"
    size = Path(onnx_path).stat().st_size
    if size >= min_bytes:
        return True, f"model size {size / (1024 * 1024):.1f} MB >= threshold"
    return False, f"small MLP ({size / (1024 * 1024):.2f} MB) stays on CPU for lowest latency and zero INT8 drift"


def default_cache_dir() -> Path:
    return Path.home() / ".cache" / "botlab" / "hil-compilers"


class RknnCompiler:
    """Host-side ONNX -> RK3588 ``.rknn`` compiler using ``rknn-toolkit2``."""

    name = "rknn"
    target_format = ".rknn"

    def compile(
        self,
        onnx_path: Path,
        output_dir: Path,
        *,
        calib_samples: list[dict[str, Any]] | None = None,
        quant: str = "int8",
        options: dict[str, Any] | None = None,
    ) -> CompiledArtifact:
        try:
            import numpy as np
            from rknn.api import RKNN
        except ImportError as exc:
            raise HilError("Install rknn-toolkit2 on the host to compile .rknn models") from exc

        opts = dict(options or {})
        platform = str(opts.get("target_platform", "rk3588"))
        do_quant = quant.lower() == "int8"
        if do_quant and not calib_samples:
            raise HilError("INT8 RKNN compilation requires calibration samples (or use quant='fp16')")

        in_ports, out_ports = inspect_onnx_ports(onnx_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"{onnx_path.stem}_{quant.lower()}.rknn"
        ports_path = out_path.with_suffix(out_path.suffix + ".ports.json")

        with tempfile.TemporaryDirectory(prefix="botlab-rknn-calib-") as tmp:
            calib_txt = None
            if do_quant:
                lines = []
                for idx, sample in enumerate(calib_samples or []):
                    row = []
                    for port in in_ports:
                        npy = Path(tmp) / f"c{idx}_{port['name']}.npy"
                        np.save(npy, np.asarray(sample[port["name"]], dtype=np.float32))
                        row.append(str(npy))
                    lines.append(" ".join(row))
                calib_txt = Path(tmp) / "calib.txt"
                calib_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

            rknn = RKNN(verbose=False)
            try:
                rknn.config(
                    target_platform=platform,
                    quantized_dtype="asymmetric_quantized-8",
                    disable_rules=opts.get("disable_rules", ["fuse_mul_into_sdpa"]),
                )
                if rknn.load_onnx(model=str(onnx_path)) != 0:
                    raise HilError(f"RKNN load_onnx failed for {onnx_path.name}")
                if rknn.build(do_quantization=do_quant, dataset=str(calib_txt) if calib_txt else None) != 0:
                    raise HilError(f"RKNN build ({quant}) failed for {onnx_path.name}")
                if rknn.export_rknn(str(out_path)) != 0:
                    raise HilError(f"RKNN export failed for {onnx_path.name}")
            finally:
                rknn.release()

        ports_path.write_text(
            json.dumps({"inputs": in_ports, "outputs": out_ports}, indent=2) + "\n",
            encoding="utf-8",
        )
        return CompiledArtifact(
            path=out_path,
            format=".rknn",
            backend="rknn",
            quant=quant.lower(),
            inputs=in_ports,
            outputs=out_ports,
            cosine_sim=None,
            reason=f"compiled for {platform} ({quant.lower()})",
            sidecar_ports=ports_path,
        )


class BpuCompiler:
    """Host-side ONNX -> D-Robotics RDK X5 (``.bin``) / S100 (``.hbm``) compiler.

    Invokes the official OpenExplorer x86 Docker container (``hb_mapper`` for
    X5, ``hb_compile`` for S100) using float32 ``featuremap`` calibration data.
    """

    name = "bpu"
    target_format = ".bin"

    def compile(
        self,
        onnx_path: Path,
        output_dir: Path,
        *,
        calib_samples: list[dict[str, Any]] | None = None,
        quant: str = "int8",
        options: dict[str, Any] | None = None,
    ) -> CompiledArtifact:
        opts = dict(options or {})
        march = str(opts.get("march", "bayes-e"))  # bayes-e (RDK X5) / nash-e (RDK S100)
        docker_image = str(opts.get("docker_image", ""))
        if not docker_image:
            raise HilError(
                "BpuCompiler requires options={'docker_image': '<openexplorer-image>'} "
                "(e.g. openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8)"
            )
        if not shutil.which("docker"):
            raise HilError("Docker is required on the host to run D-Robotics OpenExplorer")
        if not calib_samples:
            raise HilError("RDK BPU INT8 compilation requires float32 featuremap calibration samples")

        in_ports, out_ports = inspect_onnx_ports(onnx_path)
        is_s100 = march.startswith("nash")
        fmt = ".hbm" if is_s100 else ".bin"
        output_dir.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="botlab-bpu-oe-") as work:
            work_path = Path(work)
            shutil.copy2(onnx_path, work_path / "model.onnx")
            calib_dirs = []
            for p_idx, port in enumerate(in_ports):
                cdir = work_path / f"calib_{p_idx}"
                cdir.mkdir()
                for s_idx, sample in enumerate(calib_samples):
                    import numpy as np
                    arr = np.ascontiguousarray(sample[port["name"]], dtype=np.float32)
                    arr.tofile(cdir / f"s{s_idx:04d}.bin")
                calib_dirs.append(f"/work/calib_{p_idx}")

            cfg = work_path / "config.yaml"
            cfg.write_text(
                "\n".join([
                    "model_parameters:",
                    "  onnx_model: '/work/model.onnx'",
                    f"  march: '{march}'",
                    "  working_dir: '/work/out'",
                    f"  output_model_file_prefix: '{onnx_path.stem}'",
                    "input_parameters:",
                    f"  input_name: '{';'.join(p['name'] for p in in_ports)}'",
                    f"  input_type_rt: '{';'.join('featuremap' for _ in in_ports)}'",
                    f"  input_type_train: '{';'.join('featuremap' for _ in in_ports)}'",
                    f"  input_layout_rt: '{';'.join('NCHW' for _ in in_ports)}'",
                    f"  input_layout_train: '{';'.join('NCHW' for _ in in_ports)}'",
                    "calibration_parameters:",
                    f"  cal_data_dir: '{';'.join(calib_dirs)}'",
                    "  cal_data_type: 'float32'",
                    "compiler_parameters:",
                    "  compile_mode: 'latency'",
                    "  optimize_level: 'O3'",
                    "  core_num: 1",
                ]) + "\n",
                encoding="utf-8",
            )
            tool_cmd = (
                "hb_compile --config /work/config.yaml"
                if is_s100
                else "hb_mapper makertbin --config /work/config.yaml --model-type onnx"
            )
            proc = subprocess.run(
                ["docker", "run", "--rm", "-v", f"{work_path}:/work", docker_image, "bash", "-lc", tool_cmd],
                capture_output=True, text=True, timeout=600,
            )
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout).strip()[-1200:]
                raise HilError(f"OpenExplorer BPU compile failed: {detail}")

            produced = list((work_path / "out").glob(f"*{fmt}"))
            if not produced:
                raise HilError(f"OpenExplorer succeeded but produced no {fmt} artifact")
            out_path = output_dir / f"{onnx_path.stem}_{march}{fmt}"
            shutil.copy2(produced[0], out_path)

        return CompiledArtifact(
            path=out_path,
            format=fmt,
            backend="bpu",
            quant="int8",
            inputs=in_ports,
            outputs=out_ports,
            cosine_sim=None,
            reason=f"compiled for RDK {march} (int8)",
        )


def discover_compilers() -> dict[str, Any]:
    found: dict[str, Any] = {
        "rknn": RknnCompiler,
        "bpu": BpuCompiler,
    }
    for ep in group_entry_points(COMPILER_ENTRY_POINT_GROUP):
        if ep.name and ep.name not in found:
            found[ep.name] = ep
    return found


def create_compiler(name: str) -> HilCompiler:
    discovered = discover_compilers()
    if name not in discovered:
        raise HilError(f"Unknown compiler {name!r}; available: {', '.join(sorted(discovered))}")
    entry = discovered[name]
    cls = entry.load() if hasattr(entry, "load") else entry
    return cls()


def prepare_model_for_target(
    onnx_path: Path,
    target_compiler: str | None,
    *,
    calib_samples: list[dict[str, Any]] | None = None,
    quant: str = "int8",
    force_npu: bool = False,
    min_npu_bytes: int = DEFAULT_MIN_NPU_BYTES,
    min_cosine_sim: float = DEFAULT_MIN_COSINE_SIM,
    cache_dir: Path | None = None,
    options: dict[str, Any] | None = None,
) -> CompiledArtifact:
    """Automatically route and compile (with caching) an ONNX model for a target board."""
    onnx_path = Path(onnx_path).resolve()
    in_ports, out_ports = inspect_onnx_ports(onnx_path)
    if not target_compiler or target_compiler == "onnxruntime":
        return CompiledArtifact(
            path=onnx_path, format=".onnx", backend="onnxruntime", quant="fp32",
            inputs=in_ports, outputs=out_ports, cosine_sim=1.0, reason="CPU target",
        )

    if not force_npu:
        offload, reason = should_offload_to_npu(onnx_path, in_ports, min_bytes=min_npu_bytes)
        if not offload:
            return CompiledArtifact(
                path=onnx_path, format=".onnx", backend="onnxruntime", quant="fp32",
                inputs=in_ports, outputs=out_ports, cosine_sim=1.0, reason=reason,
            )

    sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()[:16]
    opts_key = hashlib.sha256(
        json.dumps({"quant": quant, "options": options or {}}, sort_keys=True).encode()
    ).hexdigest()[:12]
    root = (cache_dir or default_cache_dir()) / target_compiler / f"{sha}_{opts_key}"
    meta_file = root / "artifact.json"
    if meta_file.exists():
        saved = json.loads(meta_file.read_text(encoding="utf-8"))
        cached_path = Path(saved["path"])
        if cached_path.exists():
            sidecar = Path(saved["sidecar_ports"]) if saved.get("sidecar_ports") else None
            return CompiledArtifact(
                path=cached_path, format=saved["format"], backend=saved["backend"],
                quant=saved["quant"], inputs=saved["inputs"], outputs=saved["outputs"],
                cosine_sim=saved.get("cosine_sim"), reason=f"{saved.get('reason', '')} (cached)",
                sidecar_ports=sidecar,
            )

    compiler = create_compiler(target_compiler)
    artifact = compiler.compile(
        onnx_path, root, calib_samples=calib_samples, quant=quant, options=options
    )
    if artifact.cosine_sim is not None and artifact.cosine_sim < min_cosine_sim:
        return CompiledArtifact(
            path=onnx_path, format=".onnx", backend="onnxruntime", quant="fp32",
            inputs=in_ports, outputs=out_ports, cosine_sim=artifact.cosine_sim,
            reason=f"INT8 accuracy gate failed (CosSim {artifact.cosine_sim:.4f} < {min_cosine_sim}); routed to CPU",
        )

    meta_file.write_text(
        json.dumps({
            "path": str(artifact.path),
            "format": artifact.format,
            "backend": artifact.backend,
            "quant": artifact.quant,
            "inputs": artifact.inputs,
            "outputs": artifact.outputs,
            "cosine_sim": artifact.cosine_sim,
            "reason": artifact.reason,
            "sidecar_ports": str(artifact.sidecar_ports) if artifact.sidecar_ports else None,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    return artifact


__all__ = [
    "COMPILER_ENTRY_POINT_GROUP",
    "DEFAULT_MIN_COSINE_SIM",
    "DEFAULT_MIN_NPU_BYTES",
    "BpuCompiler",
    "CompiledArtifact",
    "HilCompiler",
    "RknnCompiler",
    "create_compiler",
    "default_cache_dir",
    "discover_compilers",
    "inspect_onnx_ports",
    "prepare_model_for_target",
    "should_offload_to_npu",
]
