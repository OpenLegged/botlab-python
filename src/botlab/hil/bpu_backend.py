"""Optional D-Robotics RDK BPU backend implementing :class:`HilBackend`.

Uses the official ``hbm_runtime.HB_HBMRuntime`` Python API, which supports both
RDK X5 (``.bin`` via libdnn) and RDK S100/S100P (``.hbm`` via libhbucp) with
one uniform interface. Lazily imports ``hbm_runtime`` so CPU-only boards incur
zero extra dependencies.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .protocol import HilError


@dataclass
class _BpuHandle:
    runtime: Any
    model_name: str
    input_ports: list[dict[str, Any]]
    output_ports: list[dict[str, Any]]


def _static_shape(shape: Any, port_name: str) -> list[int]:
    dims = [int(d) for d in shape]
    if not dims or any(d <= 0 for d in dims):
        raise HilError(f"BPU port {port_name!r} requires static positive dimensions, got {dims}")
    return dims


class BpuBackend:
    """D-Robotics RDK X5 / S100 BPU execution backend (INT8 ``.bin`` / ``.hbm``)."""

    def __init__(self, *, bpu_cores: list[int] | None = None, priority: int | None = None):
        if bpu_cores is not None and (
            not isinstance(bpu_cores, list)
            or not bpu_cores
            or any(type(c) is not int or c < 0 for c in bpu_cores)
        ):
            raise HilError("BPU bpu_cores must be a non-empty list of non-negative integers")
        if priority is not None and (type(priority) is not int or not 0 <= priority <= 255):
            raise HilError("BPU priority must be an integer between 0 and 255")
        try:
            import numpy as np
            from hbm_runtime import HB_HBMRuntime
        except ImportError as exc:
            raise HilError(
                "Install numpy and hbm_runtime (hobot-spdev / hobot-dnn) on the RDK board to use BpuBackend"
            ) from exc
        self.np = np
        self.HB_HBMRuntime = HB_HBMRuntime
        self.bpu_cores = list(bpu_cores) if bpu_cores is not None else None
        self.priority = priority

    def describe(self) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "backend": "bpu",
            "provider": "HB_HBMRuntime",
            "dtypes": ["float32"],
            "formats": [".bin", ".hbm"],
        }
        if self.bpu_cores is not None:
            meta["bpu_cores"] = list(self.bpu_cores)
        if self.priority is not None:
            meta["priority"] = self.priority
        return meta

    def load(self, path: Path):
        model_path = Path(path)
        runtime = self.HB_HBMRuntime(str(model_path))
        if self.bpu_cores is not None or self.priority is not None:
            sched: dict[str, Any] = {}
            if self.bpu_cores is not None:
                sched["bpu_cores"] = self.bpu_cores
            if self.priority is not None:
                sched["priority"] = self.priority
            if callable(getattr(runtime, "set_scheduling_params", None)):
                runtime.set_scheduling_params(**sched)

        model_names = list(runtime.model_names)
        if not model_names:
            raise HilError(f"BPU artifact {model_path.name} contains no models")
        model_name = model_names[0]

        in_names = list(runtime.input_names[model_name])
        in_shapes = runtime.input_shapes[model_name]
        out_names = list(runtime.output_names[model_name])
        out_shapes = runtime.output_shapes[model_name]

        input_ports = [
            {"name": name, "dtype": "float32", "shape": _static_shape(in_shapes[name], name)}
            for name in in_names
        ]
        output_ports = [
            {"name": name, "dtype": "float32", "shape": _static_shape(out_shapes[name], name)}
            for name in out_names
        ]
        return _BpuHandle(runtime, model_name, input_ports, output_ports), input_ports, output_ports

    def infer(self, handle: _BpuHandle, inputs: dict[str, Any]) -> dict[str, Any]:
        feeds = {
            p["name"]: self.np.ascontiguousarray(inputs[p["name"]], dtype=self.np.float32)
            for p in handle.input_ports
        }
        raw = handle.runtime.run({handle.model_name: feeds})
        model_out = raw[handle.model_name] if handle.model_name in raw else raw
        return {
            p["name"]: self.np.asarray(model_out[p["name"]], dtype=self.np.float32).reshape(p["shape"])
            for p in handle.output_ports
        }

    def infer_timed(self, handle: _BpuHandle, inputs: dict[str, Any], timing: dict) -> dict[str, Any]:
        t0 = time.perf_counter()
        feeds = {
            p["name"]: self.np.ascontiguousarray(inputs[p["name"]], dtype=self.np.float32)
            for p in handle.input_ports
        }
        t1 = time.perf_counter()
        raw = handle.runtime.run({handle.model_name: feeds})
        t2 = time.perf_counter()
        model_out = raw[handle.model_name] if handle.model_name in raw else raw
        result = {
            p["name"]: self.np.asarray(model_out[p["name"]], dtype=self.np.float32).reshape(p["shape"])
            for p in handle.output_ports
        }
        t3 = time.perf_counter()
        timing.update(
            unbox_ms=(t1 - t0) * 1000,
            run_ms=(t2 - t1) * 1000,
            box_ms=(t3 - t2) * 1000,
        )
        return result

    def close(self, handle: _BpuHandle) -> None:
        handle.runtime = None


def create_backend(**options: Any) -> BpuBackend:
    return BpuBackend(**options)


__all__ = [
    "BpuBackend",
    "create_backend",
]
