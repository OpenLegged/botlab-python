"""Built-in ONNX Runtime backend implementing :class:`InferenceBackend`.

Supports any installed ORT Execution Provider with optional per-EP
``provider_options``. When an explicit provider is requested (anything other
than ``"auto"``), initialization failures and silent CPU fallbacks raise
immediately via ``disable_fallback()`` and an active-provider check.
"""
from __future__ import annotations

import platform
from collections.abc import Mapping, Sequence
from typing import Any

from .._inference_backends import (
    BoundInference,
    ModelSource,
    PortMeta,
    normalize_dtype_name,
)


def _port_meta(port: Any) -> PortMeta:
    raw_type = str(getattr(port, "type", "") or "")
    is_tensor = raw_type.startswith("tensor(") and raw_type.endswith(")")
    dtype = normalize_dtype_name(raw_type)
    raw_shape = getattr(port, "shape", None)
    shape = tuple(raw_shape) if raw_shape is not None else ()
    return PortMeta(name=str(port.name), dtype=dtype, shape=shape, is_tensor=is_tensor)


def _validate_threads(value: Any) -> int | None:
    if value is None:
        return None
    if type(value) is not int or not 1 <= value <= 64:
        raise ValueError(f"intra_op_threads must be an integer between 1 and 64, got {value!r}")
    return value


def _validate_provider_options(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("provider_options must be a mapping")
    return dict(value)


def _validate_fallback_providers(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError("fallback_providers must be a sequence of non-empty EP names")
    result: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"fallback_providers entries must be non-empty strings, got {item!r}")
        name = item.strip()
        if name not in result:
            result.append(name)
    return tuple(result)


class OnnxRuntimeSession:
    """``InferenceSession`` wrapper over a bound ONNX Runtime session."""

    def __init__(self, bound: Any, info: dict[str, Any]):
        self._bound = bound
        self.info: dict[str, Any] = dict(info)
        self._inputs = tuple(_port_meta(port) for port in bound.get_inputs())
        self._outputs = tuple(_port_meta(port) for port in bound.get_outputs())
        self._closed = False

    def _ensure_open(self) -> None:
        if self._closed or self._bound is None:
            raise RuntimeError("OnnxRuntimeSession is closed")

    def get_inputs(self) -> tuple[PortMeta, ...]:
        self._ensure_open()
        return self._inputs

    def get_outputs(self) -> tuple[PortMeta, ...]:
        self._ensure_open()
        return self._outputs

    def bind(self, shapes: Mapping[str, tuple[int, ...]]) -> BoundInference:
        self._ensure_open()
        return self._bound.bind(shapes)

    def get_providers(self) -> list[str]:
        self._ensure_open()
        return list(self._bound.get_providers())

    def get_session_options(self) -> Any:
        self._ensure_open()
        return self._bound.get_session_options()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            bound, self._bound = self._bound, None
            if bound is not None and callable(getattr(bound, "close", None)):
                bound.close()


class OnnxRuntimeBackend:
    """Multi-EP ONNX Runtime backend with bound buffers and strict fallback checks."""

    name = "onnxruntime"

    def __init__(
        self,
        *,
        provider: str = "auto",
        provider_options: Mapping[str, Any] | None = None,
        fallback_providers: Sequence[str] | None = None,
        intra_op_threads: int | None = None,
        cpu_optimized: bool = False,
        allow_spinning: bool | None = None,
    ):
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError("ORT provider must be a non-empty string")
        if not isinstance(cpu_optimized, bool):
            raise ValueError("cpu_optimized must be a boolean")
        if allow_spinning is not None and not isinstance(allow_spinning, bool):
            raise ValueError("allow_spinning must be a boolean or None")
        self.provider = provider.strip()
        self.provider_options = _validate_provider_options(provider_options)
        self.fallback_providers = _validate_fallback_providers(fallback_providers)
        self.intra_op_threads = _validate_threads(intra_op_threads)
        self.cpu_optimized = cpu_optimized
        self.allow_spinning = allow_spinning

    @staticmethod
    def _import_ort():
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("onnxruntime is not installed") from exc
        return ort

    def describe(self) -> dict[str, Any]:
        ort = self._import_ort()
        available = list(ort.get_available_providers())
        meta: dict[str, Any] = {
            "backend": self.name,
            "provider": self.provider,
            "runtime_version": getattr(ort, "__version__", "unknown"),
            "hardware": platform.machine() or "unknown",
            "available_providers": available,
            "formats": [".onnx"],
            "dtypes": [
                "float32", "float64", "float16", "bool",
                "int8", "uint8", "int16", "uint16",
                "int32", "uint32", "int64", "uint64",
            ],
        }
        if self.provider_options is not None:
            meta["provider_options"] = dict(self.provider_options)
        if self.fallback_providers:
            meta["fallback_providers"] = list(self.fallback_providers)
        if self.intra_op_threads is not None:
            meta["intra_op_threads"] = self.intra_op_threads
        if self.cpu_optimized:
            meta["cpu_optimized"] = True
        if self.allow_spinning is not None:
            meta["allow_spinning"] = self.allow_spinning
        return meta

    def open(
        self, model: ModelSource, options: Mapping[str, Any] | None = None
    ) -> OnnxRuntimeSession:
        ort = self._import_ort()
        from ._ort_binding import bound_session, configure_cpu_options

        opts = dict(options or {})
        provider = opts.get("provider", self.provider)
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError(f"ORT provider must be a non-empty string, got {provider!r}")
        provider = provider.strip()

        provider_options = _validate_provider_options(
            opts["provider_options"] if "provider_options" in opts else self.provider_options
        )
        fallback_providers = _validate_fallback_providers(
            opts["fallback_providers"] if "fallback_providers" in opts else self.fallback_providers
        )
        threads = _validate_threads(
            opts["intra_op_threads"] if "intra_op_threads" in opts else self.intra_op_threads
        )
        cpu_optimized = opts.get("cpu_optimized", self.cpu_optimized)
        if not isinstance(cpu_optimized, bool):
            raise ValueError("cpu_optimized must be a boolean")
        allow_spinning = opts.get("allow_spinning", self.allow_spinning)
        if allow_spinning is not None and not isinstance(allow_spinning, bool):
            raise ValueError("allow_spinning must be a boolean or None")

        available = list(ort.get_available_providers())
        if provider != "auto":
            if provider not in available:
                raise RuntimeError(
                    f"ORT provider {provider!r} is unavailable. "
                    f"Installed providers: {', '.join(available)}"
                )
            primary: Any = (provider, dict(provider_options)) if provider_options else provider
            extras = [ep for ep in fallback_providers if ep != provider]
            missing_extras = [ep for ep in extras if ep not in available]
            if missing_extras:
                raise RuntimeError(
                    f"ORT fallback provider(s) {', '.join(missing_extras)} unavailable. "
                    f"Installed providers: {', '.join(available)}"
                )
            providers: list[Any] = [primary, *extras]
        else:
            if fallback_providers:
                raise ValueError("fallback_providers requires an explicit primary provider")
            selected_auto = (
                "CPUExecutionProvider"
                if "CPUExecutionProvider" in available
                else (available[0] if available else "CPUExecutionProvider")
            )
            providers = (
                [(selected_auto, dict(provider_options))]
                if provider_options
                else [selected_auto]
            )

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads is not None:
            sess_options.intra_op_num_threads = threads
        provider_names = [item[0] if isinstance(item, tuple) else item for item in providers]
        if cpu_optimized and provider_names == ["CPUExecutionProvider"]:
            configure_cpu_options(sess_options)
        if allow_spinning is not None:
            sess_options.add_session_config_entry(
                "session.intra_op.allow_spinning", "1" if allow_spinning else "0"
            )

        session = ort.InferenceSession(
            model.onnx_bytes, sess_options=sess_options, providers=providers
        )
        active = list(session.get_providers())
        if provider != "auto":
            if not active or active[0] != provider:
                raise RuntimeError(
                    f"ORT provider {provider!r} failed to initialize. ORT selected {active}"
                )
            if not fallback_providers:
                session.disable_fallback()

        info: dict[str, Any] = {
            "backend": self.name,
            "provider": active[0] if active else provider,
            "providers": active,
            "runtime_version": getattr(ort, "__version__", "unknown"),
            "intra_op_threads": sess_options.intra_op_num_threads or "auto",
            "onnx_sha256": model.onnx_sha256,
        }
        if model.resource_id:
            info["resource_id"] = model.resource_id
        if provider_options:
            info["provider_options"] = dict(provider_options)
        if fallback_providers:
            info["fallback_providers"] = [ep for ep in fallback_providers if ep != provider]
        if cpu_optimized and provider_names == ["CPUExecutionProvider"]:
            info["cpu_optimized"] = True
        return OnnxRuntimeSession(bound_session(session, info=info), info)


def create_backend(**options: Any) -> OnnxRuntimeBackend:
    return OnnxRuntimeBackend(**options)


__all__ = [
    "OnnxRuntimeBackend",
    "OnnxRuntimeSession",
    "create_backend",
]
