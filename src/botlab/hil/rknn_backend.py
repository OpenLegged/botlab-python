"""Optional Rockchip RKNN NPU backend implementing :class:`HilBackend`.

Requires ``rknn-toolkit-lite2`` (and ``librknnrt.so``) on the target board.
Enable via ``--backend botlab.hil.rknn_backend:create_backend`` (or register in
a board-side package under the ``botlab.hil.backends`` entry-point group).
"""
from __future__ import annotations

import ctypes
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .._compat import zip
from .protocol import HilError

_CDLL_PATCHED = False


def _ensure_isolated_librknnrt() -> None:
    """Allow an isolated v2.x librknnrt.so to override an outdated /usr/lib copy."""
    global _CDLL_PATCHED
    if _CDLL_PATCHED:
        return
    candidates = [
        os.environ.get("BOTLAB_LIBRKNNRT", ""),
        str(Path.home() / "botlab/rknn-deps/lib/librknnrt.so"),
    ]
    custom = next((p for p in candidates if p and Path(p).is_file()), None)
    if not custom:
        return
    orig_cdll = ctypes.CDLL

    def _patched_cdll(name, *args, **kwargs):
        if isinstance(name, str) and name.endswith("librknnrt.so"):
            name = custom
        return orig_cdll(name, *args, **kwargs)

    ctypes.CDLL = _patched_cdll
    _CDLL_PATCHED = True


@dataclass
class _RknnHandle:
    runtime: Any
    input_ports: list[dict[str, Any]]
    output_ports: list[dict[str, Any]]
    nhwc_inputs: list[bool]


def _query_rknn_ports(runtime: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[bool]]:
    """Query input/output port metadata directly from the loaded RKNN runtime."""
    rt = getattr(runtime, "rknn_runtime", None)
    if rt is None or not callable(getattr(rt, "get_in_out_num", None)):
        raise HilError("RKNN runtime does not expose tensor metadata query API")
    n_in, n_out = rt.get_in_out_num()
    in_ports: list[dict[str, Any]] = []
    nhwc_inputs: list[bool] = []
    for idx in range(n_in):
        attr = rt.get_tensor_attr(idx, is_output=False)
        name = attr.name.decode("utf-8", "replace").rstrip("\x00") if isinstance(attr.name, (bytes, bytearray)) else str(attr.name)
        dims = [int(d) for d in attr.dims[: attr.n_dims]]
        # RKNN_TENSOR_NHWC == 1; BotLab ONNX contract uses NCHW for 4D tensors.
        is_nhwc = getattr(attr, "fmt", 0) == 1 and len(dims) == 4
        if is_nhwc:
            dims = [dims[0], dims[3], dims[1], dims[2]]
        in_ports.append({"name": name, "dtype": "float32", "shape": dims})
        nhwc_inputs.append(is_nhwc)
    out_ports: list[dict[str, Any]] = []
    for idx in range(n_out):
        attr = rt.get_tensor_attr(idx, is_output=True)
        name = attr.name.decode("utf-8", "replace").rstrip("\x00") if isinstance(attr.name, (bytes, bytearray)) else str(attr.name)
        dims = [int(d) for d in attr.dims[: attr.n_dims]]
        out_ports.append({"name": name, "dtype": "float32", "shape": dims})
    return in_ports, out_ports, nhwc_inputs


class RknnBackend:
    """RK3588 / RK3576 / RK3568 NPU execution backend (INT8 / FP16 ``.rknn``)."""

    def __init__(self, *, core_mask: int = 0, data_format: str = "nchw"):
        if type(core_mask) is not int or not 0 <= core_mask <= 7:
            raise HilError("RKNN core_mask must be an integer between 0 and 7")
        if data_format not in ("nchw", "nhwc"):
            raise HilError("RKNN data_format must be 'nchw' or 'nhwc'")
        _ensure_isolated_librknnrt()
        try:
            import numpy as np
            from rknnlite.api import RKNNLite
        except ImportError as exc:
            raise HilError(
                "Install numpy and rknn-toolkit-lite2 on the RK3588 target to use RknnBackend"
            ) from exc
        self.np = np
        self.RKNNLite = RKNNLite
        self.core_mask = core_mask
        self.data_format = data_format

    def describe(self) -> dict[str, Any]:
        return {
            "backend": "rknn",
            "provider": "RKNNLiteNPU",
            "core_mask": self.core_mask,
            "data_format": self.data_format,
            "dtypes": ["float32"],
            "formats": [".rknn"],
        }

    def load(self, path: Path):
        model_path = Path(path)
        rknn = self.RKNNLite(verbose=False)
        ret = rknn.load_rknn(str(model_path))
        if ret != 0:
            raise HilError(f"RKNN load_rknn failed with code {ret}")
        ret = rknn.init_runtime(core_mask=self.core_mask)
        if ret != 0:
            rknn.release()
            raise HilError(f"RKNN init_runtime failed with code {ret}")

        ports_path = model_path.with_suffix(model_path.suffix + ".ports.json")
        if ports_path.exists():
            meta = json.loads(ports_path.read_text(encoding="utf-8"))
            input_ports = meta["inputs"]
            output_ports = meta["outputs"]
            try:
                _, _, nhwc_inputs = _query_rknn_ports(rknn)
            except HilError:
                nhwc_inputs = [False] * len(input_ports)
        else:
            input_ports, output_ports, nhwc_inputs = _query_rknn_ports(rknn)
        return _RknnHandle(rknn, input_ports, output_ports, nhwc_inputs), input_ports, output_ports

    def _prepare_inputs(self, handle: _RknnHandle, inputs: dict[str, Any]) -> tuple[list[Any], str]:
        ordered = []
        any_nhwc = any(handle.nhwc_inputs)
        for port, is_nhwc in zip(handle.input_ports, handle.nhwc_inputs, strict=True):
            arr = self.np.asarray(inputs[port["name"]], dtype=self.np.float32)
            if is_nhwc and arr.ndim == 4:
                arr = self.np.transpose(arr, (0, 2, 3, 1))
            ordered.append(self.np.ascontiguousarray(arr, dtype=self.np.float32))
        return ordered, "nhwc" if any_nhwc else self.data_format

    def infer(self, handle: _RknnHandle, inputs: dict[str, Any]) -> dict[str, Any]:
        ordered, fmt = self._prepare_inputs(handle, inputs)
        outputs = handle.runtime.inference(inputs=ordered, data_format=fmt)
        if outputs is None or len(outputs) != len(handle.output_ports):
            raise HilError("RKNN inference returned unexpected output count")
        return {
            port["name"]: self.np.asarray(val, dtype=self.np.float32).reshape(port["shape"])
            for port, val in zip(handle.output_ports, outputs, strict=True)
        }

    def infer_timed(self, handle: _RknnHandle, inputs: dict[str, Any], timing: dict) -> dict[str, Any]:
        t0 = time.perf_counter()
        ordered, fmt = self._prepare_inputs(handle, inputs)
        t1 = time.perf_counter()
        outputs = handle.runtime.inference(inputs=ordered, data_format=fmt)
        t2 = time.perf_counter()
        if outputs is None or len(outputs) != len(handle.output_ports):
            raise HilError("RKNN inference returned unexpected output count")
        result = {
            port["name"]: self.np.asarray(val, dtype=self.np.float32).reshape(port["shape"])
            for port, val in zip(handle.output_ports, outputs, strict=True)
        }
        t3 = time.perf_counter()
        timing.update(
            unbox_ms=(t1 - t0) * 1000,
            run_ms=(t2 - t1) * 1000,
            box_ms=(t3 - t2) * 1000,
        )
        return result

    def close(self, handle: _RknnHandle) -> None:
        if handle.runtime is not None:
            handle.runtime.release()
            handle.runtime = None


def create_backend(**options: Any) -> RknnBackend:
    return RknnBackend(**options)


__all__ = [
    "RknnBackend",
    "create_backend",
]
