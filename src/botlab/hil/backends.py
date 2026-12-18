"""Execution plugins.

load(path) returns (handle, inputs, outputs); infer(handle, named_tensors)
returns named float32 ndarrays. Any board-side inference package (e.g. RKNN,
Horizon BPU, TensorRT) can implement :class:`HilBackend` and register a factory
under the ``botlab.hil.backends`` Python entry-point group, or be loaded
directly via ``--backend module:factory``.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import inspect
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .._compat import zip
from .onnx import require_embedded_tensors
from .protocol import HilError

CPU_PROVIDER = "CPUExecutionProvider"
BACKEND_ENTRY_POINT_GROUP = "botlab.hil.backends"
_OPTION_KEY_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


@runtime_checkable
class HilBackend(Protocol):
    """Board-side inference backend contract.

    External packages installed on a target board implement this protocol
    and register a factory via ``[project.entry-points."botlab.hil.backends"]``.
    """

    def describe(self) -> dict[str, Any]:
        """Return JSON-serializable backend metadata (must include ``backend``)."""
        ...

    def load(self, path: Path) -> tuple[Any, list[dict[str, Any]], list[dict[str, Any]]]:
        """Load a model artifact and return ``(handle, input_ports, output_ports)``."""
        ...

    def infer(self, handle: Any, inputs: dict[str, Any]) -> dict[str, Any]:
        """Run synchronous inference on named float32 ndarrays."""
        ...

    def close(self, handle: Any) -> None:
        """Release model handle resources."""
        ...


def parse_cpu_affinity(spec: str | list[int] | tuple[int, ...] | None) -> tuple[int, ...] | None:
    """Parse a Linux CPU list (e.g. ``'0-3'``, ``'0,2,3'``, ``[0, 1]``) into sorted CPU IDs."""
    if spec is None:
        return None
    cpus: set[int] = set()
    if isinstance(spec, str):
        text = spec.strip()
        if not text:
            raise HilError("CPU affinity must be a non-empty CPU list such as '0-3' or '0,2'")
        for part in text.split(","):
            token = part.strip()
            if not token:
                raise HilError(f"Invalid CPU affinity segment in {spec!r}")
            if "-" in token:
                bounds = token.split("-")
                if len(bounds) != 2 or not bounds[0].isdigit() or not bounds[1].isdigit():
                    raise HilError(f"Invalid CPU range {token!r} in CPU affinity")
                start, end = int(bounds[0]), int(bounds[1])
                if start > end or end > 4096:
                    raise HilError(f"Invalid CPU range {token!r} in CPU affinity")
                cpus.update(range(start, end + 1))
            else:
                if not token.isdigit():
                    raise HilError(f"Invalid CPU index {token!r} in CPU affinity")
                cpu = int(token)
                if cpu > 4096:
                    raise HilError(f"Invalid CPU index {token!r} in CPU affinity")
                cpus.add(cpu)
    elif isinstance(spec, (list, tuple)):
        if not spec:
            raise HilError("CPU affinity list must not be empty")
        for item in spec:
            if type(item) is not int or item < 0 or item > 4096:
                raise HilError(f"Invalid CPU index {item!r} in CPU affinity")
            cpus.add(item)
    else:
        raise HilError("CPU affinity must be a CPU list string (e.g. '0-3') or list of integers")
    return tuple(sorted(cpus))


def apply_cpu_affinity(cpus: tuple[int, ...] | None) -> tuple[int, ...] | None:
    """Pin the current process to ``cpus`` via ``os.sched_setaffinity``."""
    if cpus is None:
        return None
    if not hasattr(os, "sched_setaffinity"):
        raise HilError("CPU affinity is not supported on this platform")
    try:
        os.sched_setaffinity(0, set(cpus))
        return tuple(sorted(os.sched_getaffinity(0)))
    except (OSError, ValueError) as exc:
        raise HilError(f"Failed to set CPU affinity to {list(cpus)}: {exc}") from exc


def parse_backend_options(items: list[str] | None) -> dict[str, Any]:
    """Parse repeatable ``KEY=VALUE`` CLI flags into a backend options dict."""
    if not items:
        return {}
    result: dict[str, Any] = {}
    for raw in items:
        if not isinstance(raw, str) or "=" not in raw:
            raise HilError(f"Backend option must be KEY=VALUE, got {raw!r}")
        key, value_text = raw.split("=", 1)
        key = key.strip()
        if not _OPTION_KEY_RE.fullmatch(key):
            raise HilError(f"Invalid backend option name {key!r}")
        try:
            value = json.loads(value_text)
        except ValueError:
            value = value_text
        result[key] = value
    return result


def _detect_model_format(path: Path) -> str:
    """Identify model format by binary header magic first, then file extension."""
    try:
        head = path.read_bytes()[:16]
    except OSError:
        head = b""
    if head.startswith(b"RKNN"):
        return ".rknn"
    if head.startswith(b"HBM"):
        return ".hbm"
    suffix = path.suffix.lower()
    if suffix in (".onnx", ".rknn", ".bin", ".hbm"):
        return suffix
    return ".onnx"


class HybridBackend:
    """Auto-detecting multi-accelerator backend (``--backend auto``).

    Probes available board runtimes (always ``onnxruntime`` CPU, plus ``rknn``
    or ``bpu`` when their native SDKs are installed) and dispatches each model
    by format so small MLPs run on CPU while CNNs / large policies run on NPU/BPU
    within the same HIL session.
    """

    def __init__(self, *, threads: int = 2, allow_spinning: bool = False, io_binding: bool = True,
                 core_mask: int = 7, bpu_cores: list[int] | None = None):
        self._backends: dict[str, Any] = {}
        self._by_format: dict[str, Any] = {}
        cpu = OnnxRuntimeBackend(threads=threads, allow_spinning=allow_spinning, io_binding=io_binding)
        self._register("onnxruntime", cpu)

        try:
            from .rknn_backend import RknnBackend
            self._register("rknn", RknnBackend(core_mask=core_mask))
        except HilError:
            pass

        try:
            from .bpu_backend import BpuBackend
            self._register("bpu", BpuBackend(bpu_cores=bpu_cores))
        except HilError:
            pass

    def _register(self, name: str, backend: Any) -> None:
        self._backends[name] = backend
        for fmt in backend.describe().get("formats", []):
            self._by_format[fmt] = backend

    def describe(self) -> dict[str, Any]:
        cpu_desc = self._backends["onnxruntime"].describe()
        accelerators = list(self._backends)
        formats = sorted(self._by_format)
        return {
            **cpu_desc,
            "backend": "auto",
            "provider": "+".join(b.describe().get("provider", k) for k, b in self._backends.items()),
            "accelerators": accelerators,
            "formats": formats,
        }

    def load(self, path: Path):
        model_path = Path(path)
        fmt = _detect_model_format(model_path)
        backend = self._by_format.get(fmt)
        if backend is None:
            supported = ", ".join(sorted(self._by_format))
            raise HilError(f"No backend available for format {fmt!r} (available: {supported})")
        inner_handle, in_ports, out_ports = backend.load(model_path)
        return (backend, inner_handle), in_ports, out_ports

    def infer(self, handle, inputs):
        backend, inner = handle
        return backend.infer(inner, inputs)

    def infer_timed(self, handle, inputs, timing):
        backend, inner = handle
        if callable(getattr(backend, "infer_timed", None)):
            return backend.infer_timed(inner, inputs, timing)
        return backend.infer(inner, inputs)

    def close(self, handle):
        backend, inner = handle
        backend.close(inner)


def group_entry_points(group: str) -> list:
    """Installed entry points of ``group``, on every supported Python.

    ``importlib.metadata.entry_points`` only takes the ``group`` keyword from
    Python 3.10; 3.8 and 3.9 return the mapping of every group instead.
    """
    try:
        return list(importlib.metadata.entry_points(group=group))
    except TypeError:  # Python 3.8 and 3.9
        return list(importlib.metadata.entry_points().get(group, ()))


def discover_backends() -> dict[str, Any]:
    """Return built-in and installed ``botlab.hil.backends`` entry-point factories."""
    found: dict[str, Any] = {
        "auto": HybridBackend,
        "onnxruntime": OnnxRuntimeBackend,
        "rknn": "botlab.hil.rknn_backend:create_backend",
        "bpu": "botlab.hil.bpu_backend:create_backend",
    }
    for ep in group_entry_points(BACKEND_ENTRY_POINT_GROUP):
        if ep.name and ep.name not in found:
            found[ep.name] = ep
    return found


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
        allow_spinning: bool = False,
        io_binding: bool = True,
    ):
        if type(threads) is not int or not 1 <= threads <= 64:
            raise HilError("ORT threads must be an integer between 1 and 64")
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
        self.provider = CPU_PROVIDER
        self.allow_spinning = allow_spinning
        self.io_binding = io_binding
        available = ort.get_available_providers()
        if self.provider not in available:
            raise HilError(
                f"ORT provider {self.provider} is not available in this onnxruntime build; "
                f"available: {', '.join(available)}")

    def describe(self=None):
        return {
            "backend": "onnxruntime",
            "provider": self.provider if self is not None else CPU_PROVIDER,
            "intra_op_threads": self.threads if self is not None else 2,
            "inter_op_threads": 1,
            "allow_spinning": self.allow_spinning if self is not None else False,
            "io_binding": self.io_binding if self is not None else True,
            "graph_optimization": "all",
            "dtypes": ["float32"],
            "formats": [".onnx"],
        }

    def load(self, path: Path):
        options = self.ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.inter_op_num_threads = 1
        options.execution_mode = self.ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = self.ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.add_session_config_entry(
            "session.intra_op.allow_spinning", "1" if self.allow_spinning else "0"
        )
        content = path.read_bytes()
        require_embedded_tensors(content)
        session = self.ort.InferenceSession(content, sess_options=options, providers=[self.provider])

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


def _call_factory(factory: Any, options: dict[str, Any]) -> Any:
    if not options:
        return factory()
    sig = inspect.signature(factory)
    accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_kwargs or all(k in sig.parameters for k in options):
        return factory(**options)
    raise HilError(
        f"Backend factory does not accept options: {', '.join(sorted(options))}"
    )


def create_backend(name: str, options: dict | None = None):
    opts = dict(options or {})
    if name == "onnxruntime":
        return OnnxRuntimeBackend(**opts)
    discovered = discover_backends()
    if name in discovered:
        entry = discovered[name]
        if isinstance(entry, str) and ":" in entry:
            module, factory_name = entry.split(":", 1)
            factory = getattr(importlib.import_module(module), factory_name)
        else:
            factory = entry if callable(entry) else entry.load()
        backend = _call_factory(factory, opts)
    elif ":" in name:
        module, factory_name = name.split(":", 1)
        factory = getattr(importlib.import_module(module), factory_name)
        backend = _call_factory(factory, opts)
    else:
        available = ", ".join(sorted(discovered))
        raise HilError(
            f"Unknown backend {name!r}; expected one of [{available}] or module:factory"
        )
    for method in ("describe", "load", "infer", "close"):
        if not callable(getattr(backend, method, None)):
            raise HilError(f"Backend is missing {method}()")
    return backend


__all__ = [
    "BACKEND_ENTRY_POINT_GROUP",
    "HilBackend",
    "HybridBackend",
    "OnnxRuntimeBackend",
    "apply_cpu_affinity",
    "create_backend",
    "discover_backends",
    "group_entry_points",
    "parse_backend_options",
    "parse_cpu_affinity",
]
