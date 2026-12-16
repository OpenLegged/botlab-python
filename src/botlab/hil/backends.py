"""Execution plugins. A factory returns an object implementing describe/load/infer/close.

load(path) returns (handle, inputs, outputs); infer(handle, named_tensors)
returns named float32 ndarrays. Only explicit --backend module:factory imports
plugin code.
"""
from __future__ import annotations

import importlib
import time
from pathlib import Path

from ._onnx import require_embedded_tensors
from .protocol import HilError

PROVIDERS = {"cpu": "CPUExecutionProvider", "xnnpack": "XnnpackExecutionProvider"}


class OnnxRuntimeBackend:
    def __init__(self, *, threads: int = 2, provider: str = "cpu"):
        if type(threads) is not int or not 1 <= threads <= 64:
            raise HilError("ORT threads must be an integer between 1 and 64")
        if provider not in PROVIDERS:
            raise HilError(f"Unsupported ORT provider {provider!r}; choose cpu or xnnpack")
        try:
            import numpy as np
            import onnxruntime as ort
        except ImportError as exc:
            raise HilError("Install numpy and onnxruntime on the target to use this backend") from exc
        self.np, self.ort = np, ort
        self.threads = threads
        self.provider = PROVIDERS[provider]
        available = ort.get_available_providers()
        if self.provider not in available:
            raise HilError(
                f"ORT provider {self.provider} is not available in this onnxruntime build; "
                f"available: {', '.join(available)}")
        self.available = available

    def describe(self):
        return {"backend": "onnxruntime", "provider": self.provider,
                "providers": list(self.available), "intra_op_threads": self.threads,
                "inter_op_threads": 1, "dtypes": ["float32"]}

    def load(self, path: Path):
        options = self.ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.inter_op_num_threads = 1
        content = path.read_bytes()
        require_embedded_tensors(content)
        providers = [self.provider]
        if self.provider == "XnnpackExecutionProvider":
            providers = [("XnnpackExecutionProvider", {"intra_op_num_threads": self.threads}),
                         "CPUExecutionProvider"]
        session = self.ort.InferenceSession(content, sess_options=options, providers=providers)

        def ports(items):
            result = []
            for item in items:
                if item.type != "tensor(float)":
                    raise HilError(f"Unsupported port {item.name}: {item.type}; HIL v2 requires float32")
                result.append({"name": item.name, "dtype": "float32", "shape": list(item.shape)})
            return result
        return session, ports(session.get_inputs()), ports(session.get_outputs())

    def _feeds(self, inputs):
        return {name: self.np.ascontiguousarray(value, dtype=self.np.float32)
                for name, value in inputs.items()}

    def _outputs(self, handle, values):
        return {meta.name: self.np.asarray(value, dtype=self.np.float32)
                for meta, value in zip(handle.get_outputs(), values, strict=True)}

    def infer(self, handle, inputs):
        feeds = self._feeds(inputs)
        values = handle.run(None, feeds)
        return self._outputs(handle, values)

    def infer_timed(self, handle, inputs, timing):
        started = time.perf_counter()
        feeds = self._feeds(inputs)
        unboxed = time.perf_counter()
        values = handle.run(None, feeds)
        ran = time.perf_counter()
        result = self._outputs(handle, values)
        boxed = time.perf_counter()
        timing.update(unbox_ms=(unboxed - started) * 1000, run_ms=(ran - unboxed) * 1000,
                      box_ms=(boxed - ran) * 1000)
        return result

    def close(self, handle):
        pass  # Removing the final handle releases the ORT session.


def create_backend(name: str, options: dict | None = None):
    if name == "onnxruntime":
        return OnnxRuntimeBackend(**(options or {}))
    if ":" not in name:
        raise HilError("Backend must be onnxruntime or module:factory")
    module, factory = name.split(":", 1)
    backend = getattr(importlib.import_module(module), factory)()
    for method in ("describe", "load", "infer", "close"):
        if not callable(getattr(backend, method, None)):
            raise HilError(f"Backend is missing {method}()")
    return backend
