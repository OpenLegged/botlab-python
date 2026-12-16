"""Execution plugins. A factory returns an object implementing describe/load/infer/close.

load(path) returns (handle, inputs, outputs); infer(handle, named_tensors)
returns named float32 ndarrays. Only explicit --backend module:factory imports
plugin code.
"""
from __future__ import annotations

import importlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._onnx import require_embedded_tensors
from .protocol import HilError

PROVIDERS = {"cpu": "CPUExecutionProvider", "xnnpack": "XnnpackExecutionProvider"}


def _static_positive_shape(shape: list[Any]) -> tuple[int, ...] | None:
    if not shape or any(type(dim) is not int or dim <= 0 for dim in shape):
        return None
    return tuple(shape)


@dataclass
class _OnnxHandle:
    session: Any
    io_binding: Any | None
    input_buffers: dict[str, Any] | None
    output_buffers: dict[str, Any] | None


class OnnxRuntimeBackend:
    def __init__(
        self,
        *,
        threads: int = 2,
        provider: str = "cpu",
        allow_spinning: bool = False,
        io_binding: bool = True,
    ):
        if type(threads) is not int or not 1 <= threads <= 64:
            raise HilError("ORT threads must be an integer between 1 and 64")
        if provider not in PROVIDERS:
            raise HilError(f"Unsupported ORT provider {provider!r}; choose cpu or xnnpack")
        if not isinstance(allow_spinning, bool):
            raise HilError("ORT allow_spinning must be a boolean")
        if not isinstance(io_binding, bool):
            raise HilError("ORT io_binding must be a boolean")
        try:
            import numpy as np
            import onnxruntime as ort
        except ImportError as exc:
            raise HilError("Install numpy and onnxruntime on the target to use this backend") from exc
        self.np, self.ort = np, ort
        self.threads = threads
        self.provider = PROVIDERS[provider]
        self.allow_spinning = allow_spinning
        self.io_binding = io_binding
        available = ort.get_available_providers()
        if self.provider not in available:
            raise HilError(
                f"ORT provider {self.provider} is not available in this onnxruntime build; "
                f"available: {', '.join(available)}")
        self.available = available

    def describe(self):
        return {
            "backend": "onnxruntime",
            "provider": self.provider,
            "providers": list(self.available),
            "intra_op_threads": self.threads,
            "inter_op_threads": 1,
            "allow_spinning": self.allow_spinning,
            "io_binding": self.io_binding,
            "graph_optimization": "all",
            "dtypes": ["float32"],
        }

    def load(self, path: Path):
        options = self.ort.SessionOptions()
        # XNNPACK maintains its own intra-op pool; official ORT tuning keeps ORT's
        # CPU pool at 1 thread to prevent dual thread-pool oversubscription.
        options.intra_op_num_threads = 1 if self.provider == "XnnpackExecutionProvider" else self.threads
        options.inter_op_num_threads = 1
        options.execution_mode = self.ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = self.ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.add_session_config_entry(
            "session.intra_op.allow_spinning", "1" if self.allow_spinning else "0"
        )
        content = path.read_bytes()
        require_embedded_tensors(content)
        providers: list[Any] = [self.provider]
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

        input_ports = ports(session.get_inputs())
        output_ports = ports(session.get_outputs())
        handle = self._build_handle(session, input_ports, output_ports)
        return handle, input_ports, output_ports

    def _build_handle(self, session, input_ports, output_ports) -> _OnnxHandle:
        if not self.io_binding:
            return _OnnxHandle(session=session, io_binding=None, input_buffers=None, output_buffers=None)
        in_shapes = [(p["name"], _static_positive_shape(p["shape"])) for p in input_ports]
        out_shapes = [(p["name"], _static_positive_shape(p["shape"])) for p in output_ports]
        if any(s is None for _, s in in_shapes) or any(s is None for _, s in out_shapes):
            return _OnnxHandle(session=session, io_binding=None, input_buffers=None, output_buffers=None)
        io = session.io_binding()
        input_buffers = {}
        output_buffers = {}
        for name, shape in in_shapes:
            buf = self.np.empty(shape, dtype=self.np.float32)
            io.bind_cpu_input(name, buf)
            input_buffers[name] = buf
        for name, shape in out_shapes:
            buf = self.np.empty(shape, dtype=self.np.float32)
            io.bind_output(name, "cpu", 0, self.np.float32, shape, buf.ctypes.data)
            output_buffers[name] = buf
        return _OnnxHandle(
            session=session,
            io_binding=io,
            input_buffers=input_buffers,
            output_buffers=output_buffers,
        )

    def _feeds(self, inputs):
        return {name: self.np.ascontiguousarray(value, dtype=self.np.float32)
                for name, value in inputs.items()}

    def _outputs(self, session, values):
        return {meta.name: self.np.asarray(value, dtype=self.np.float32)
                for meta, value in zip(session.get_outputs(), values, strict=True)}

    def infer(self, handle: _OnnxHandle, inputs):
        if handle.io_binding is not None:
            for name, buf in handle.input_buffers.items():
                self.np.copyto(buf, inputs[name])
            handle.session.run_with_iobinding(handle.io_binding)
            return dict(handle.output_buffers)
        feeds = self._feeds(inputs)
        values = handle.session.run(None, feeds)
        return self._outputs(handle.session, values)

    def infer_timed(self, handle: _OnnxHandle, inputs, timing):
        started = time.perf_counter()
        if handle.io_binding is not None:
            for name, buf in handle.input_buffers.items():
                self.np.copyto(buf, inputs[name])
            unboxed = time.perf_counter()
            handle.session.run_with_iobinding(handle.io_binding)
            ran = time.perf_counter()
            result = dict(handle.output_buffers)
            boxed = time.perf_counter()
        else:
            feeds = self._feeds(inputs)
            unboxed = time.perf_counter()
            values = handle.session.run(None, feeds)
            ran = time.perf_counter()
            result = self._outputs(handle.session, values)
            boxed = time.perf_counter()
        timing.update(unbox_ms=(unboxed - started) * 1000, run_ms=(ran - unboxed) * 1000,
                      box_ms=(boxed - ran) * 1000)
        return result

    def close(self, handle: _OnnxHandle):
        handle.io_binding = None
        handle.input_buffers = None
        handle.output_buffers = None
        handle.session = None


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
