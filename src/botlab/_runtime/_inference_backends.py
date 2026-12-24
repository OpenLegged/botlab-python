"""Hardware-agnostic pluggable inference backend contract, discovery, and router.

User projects stay pure ``.onnx`` with no vendor fields in the public SDK.
Any runtime (built-in ONNX Runtime EPs or independent board/accelerator plugin
packages) implements :class:`InferenceBackend` / :class:`InferenceSession` /
:class:`BoundInference` and registers a factory under the
``botlab.inference.backends`` entry-point group (or is loaded as
``module:factory``).
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import inspect
import json
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

BACKEND_ENTRY_POINT_GROUP = "botlab.inference.backends"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Canonical dtype -> ONNX element type string used by ORT port metadata and _model.py.
_CANONICAL_TO_ONNX_TYPE: dict[str, str] = {
    "float32": "float",
    "float64": "double",
    "float16": "float16",
    "bool": "bool",
    "int8": "int8",
    "uint8": "uint8",
    "int16": "int16",
    "uint16": "uint16",
    "int32": "int32",
    "uint32": "uint32",
    "int64": "int64",
    "uint64": "uint64",
}

_ONNX_TYPE_TO_CANONICAL: dict[str, str] = {
    onnx_name: canonical for canonical, onnx_name in _CANONICAL_TO_ONNX_TYPE.items()
}


def normalize_dtype_name(raw: str) -> str:
    """Normalize an ONNX or NumPy dtype name (e.g. ``tensor(float)`` -> ``float32``)."""
    text = str(raw or "").strip()
    if text.startswith("tensor(") and text.endswith(")"):
        text = text[7:-1].strip()
    return _ONNX_TYPE_TO_CANONICAL.get(text, text)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class PortMeta:
    """Normalized tensor port metadata shared across inference backends."""

    name: str
    dtype: str
    shape: tuple[int | str, ...]
    is_tensor: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("PortMeta.name must be a non-empty string")
        normalized_dtype = normalize_dtype_name(self.dtype)
        if not normalized_dtype:
            raise ValueError(f'PortMeta "{self.name}" requires a dtype')
        object.__setattr__(self, "dtype", normalized_dtype)
        object.__setattr__(self, "shape", tuple(self.shape))

    @property
    def type(self) -> str:
        """ONNX-compatible type string (e.g. ``tensor(float)``) for ``_model.py``."""
        if not self.is_tensor:
            return self.dtype
        onnx_type = _CANONICAL_TO_ONNX_TYPE.get(self.dtype, self.dtype)
        return f"tensor({onnx_type})"


@dataclass(frozen=True)
class ModelSource:
    """Input model descriptor handed to :meth:`InferenceBackend.open`."""

    resource_id: str
    onnx_bytes: bytes
    onnx_sha256: str
    artifact_path: Path | None = None
    artifact_meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.onnx_bytes, (bytes, bytearray, memoryview)):
            raise TypeError("ModelSource.onnx_bytes must be bytes-like")
        if not isinstance(self.onnx_sha256, str) or not _SHA256_RE.fullmatch(self.onnx_sha256):
            raise ValueError(f"Invalid ModelSource.onnx_sha256: {self.onnx_sha256!r}")
        if self.artifact_path is not None and not isinstance(self.artifact_path, Path):
            object.__setattr__(self, "artifact_path", Path(self.artifact_path))
        if not isinstance(self.artifact_meta, Mapping):
            raise TypeError("ModelSource.artifact_meta must be a mapping")
        object.__setattr__(self, "artifact_meta", dict(self.artifact_meta))

    @classmethod
    def from_bytes(
        cls,
        resource_id: str,
        onnx_bytes: bytes,
        *,
        artifact_path: Path | str | None = None,
        artifact_meta: Mapping[str, Any] | None = None,
    ) -> ModelSource:
        raw = bytes(onnx_bytes)
        return cls(
            resource_id=resource_id,
            onnx_bytes=raw,
            onnx_sha256=_sha256_bytes(raw),
            artifact_path=Path(artifact_path) if artifact_path is not None else None,
            artifact_meta=dict(artifact_meta or {}),
        )


@dataclass(frozen=True)
class ModelBinding:
    """Per-model backend selection keyed by ``onnx_sha256``."""

    backend: str
    options: Mapping[str, Any] = field(default_factory=dict)
    artifact_path: Path | None = None
    artifact_meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.backend, str) or not self.backend.strip():
            raise ValueError("ModelBinding.backend must be a non-empty string")
        object.__setattr__(self, "backend", self.backend.strip())
        if not isinstance(self.options, Mapping):
            raise TypeError("ModelBinding.options must be a mapping")
        object.__setattr__(self, "options", dict(self.options))
        if self.artifact_path is not None and not isinstance(self.artifact_path, Path):
            object.__setattr__(self, "artifact_path", Path(self.artifact_path))
        if not isinstance(self.artifact_meta, Mapping):
            raise TypeError("ModelBinding.artifact_meta must be a mapping")
        object.__setattr__(self, "artifact_meta", dict(self.artifact_meta))

    @property
    def spec(self) -> dict[str, Any]:
        """Minimal metadata dict compatible with ``controller_inference_info()``."""
        return {"backend": self.backend}


@runtime_checkable
class BoundInference(Protocol):
    """Pre-allocated inference buffers and synchronous run handle."""

    inputs: Mapping[str, Any]
    outputs: Mapping[str, Any]

    def run(self) -> None:
        """Execute one synchronous inference over the bound buffers."""
        ...


@runtime_checkable
class InferenceSession(Protocol):
    """Loaded model session exposing static port metadata and ``bind()``."""

    info: Mapping[str, Any]

    def get_inputs(self) -> Sequence[PortMeta]:
        ...

    def get_outputs(self) -> Sequence[PortMeta]:
        ...

    def bind(self, shapes: Mapping[str, tuple[int, ...]]) -> BoundInference:
        ...

    def close(self) -> None:
        ...


@runtime_checkable
class InferenceBackend(Protocol):
    """Pluggable native or runtime inference backend contract."""

    name: str

    def describe(self) -> dict[str, Any]:
        ...

    def open(
        self, model: ModelSource, options: Mapping[str, Any] | None = None
    ) -> InferenceSession:
        ...


def group_entry_points(group: str) -> list[Any]:
    """Installed entry points of ``group`` across Python 3.8–3.13."""
    try:
        return list(importlib.metadata.entry_points(group=group))
    except TypeError:  # Python 3.8 and 3.9 return a mapping keyed by group
        return list(importlib.metadata.entry_points().get(group, ()))


def discover_inference_backends() -> dict[str, Any]:
    """Return built-in ``onnxruntime`` and installed ``botlab.inference.backends`` entry points."""
    from ._processors._ort_backend import OnnxRuntimeBackend

    found: dict[str, Any] = {"onnxruntime": OnnxRuntimeBackend}
    for ep in group_entry_points(BACKEND_ENTRY_POINT_GROUP):
        if ep.name and ep.name not in found:
            found[ep.name] = ep
    return found


def _load_import_spec(spec: str) -> Any:
    if ":" not in spec:
        raise ValueError(f"Expected module:factory import spec, got {spec!r}")
    module_name, attr_path = spec.split(":", 1)
    if not module_name or not attr_path:
        raise ValueError(f"Expected module:factory import spec, got {spec!r}")
    try:
        target: Any = importlib.import_module(module_name)
    except ImportError as exc:
        raise ValueError(f"Cannot import backend module {module_name!r}: {exc}") from exc
    for part in attr_path.split("."):
        try:
            target = getattr(target, part)
        except AttributeError as exc:
            raise ValueError(f"Backend factory {spec!r} not found: {exc}") from exc
    if not callable(target):
        raise ValueError(f"Backend factory {spec!r} is not callable")
    return target


def _call_factory(factory: Any, options: dict[str, Any]) -> Any:
    if not callable(factory):
        raise ValueError(f"Backend factory {factory!r} is not callable")
    if not options:
        return factory()
    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory(**options)
    accepts_kwargs = any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    )
    if accepts_kwargs or all(key in sig.parameters for key in options):
        return factory(**options)
    unsupported = sorted(key for key in options if key not in sig.parameters)
    raise ValueError(
        f"Backend factory does not accept option(s): {', '.join(unsupported)}"
    )


def _validate_backend_instance(name: str, backend: Any) -> InferenceBackend:
    for method in ("describe", "open"):
        if not callable(getattr(backend, method, None)):
            raise ValueError(f"Inference backend {name!r} is missing callable {method}()")
    return backend


def create_inference_backend(
    name: str, options: Mapping[str, Any] | None = None
) -> InferenceBackend:
    """Resolve and instantiate a registered backend or ``module:factory``."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Backend name must be a non-empty string")
    spec = name.strip()
    opts = dict(options or {})
    discovered = discover_inference_backends()
    if spec in discovered:
        entry = discovered[spec]
        if isinstance(entry, str):
            factory = _load_import_spec(entry)
        elif callable(entry):
            factory = entry
        elif callable(getattr(entry, "load", None)):
            factory = entry.load()
        else:
            raise ValueError(f"Invalid backend registry entry for {spec!r}")
    elif ":" in spec:
        factory = _load_import_spec(spec)
    else:
        available = ", ".join(sorted(discovered))
        raise ValueError(
            f"Unknown inference backend {spec!r}; expected one of [{available}] or module:factory"
        )
    backend = _call_factory(factory, opts)
    return _validate_backend_instance(spec, backend)


def _coerce_binding(entry: Any) -> ModelBinding:
    """Normalize a per-model binding entry into :class:`ModelBinding`."""
    if isinstance(entry, ModelBinding):
        return entry
    if hasattr(entry, "spec") and isinstance(entry.spec, Mapping):
        spec = dict(entry.spec)
        return ModelBinding(
            backend=spec.get("backend"),
            options=spec.get("options") or {},
            artifact_path=getattr(entry, "artifact_path", spec.get("artifact_path")),
            artifact_meta=getattr(entry, "artifact_meta", spec.get("artifact_meta") or {}),
        )
    if isinstance(entry, Mapping):
        return ModelBinding(
            backend=entry.get("backend"),
            options=entry.get("options") or {},
            artifact_path=entry.get("artifact_path"),
            artifact_meta=entry.get("artifact_meta") or {},
        )
    raise TypeError(f"Invalid backend binding entry: {entry!r}")


class BackendRouter:
    """Per-model inference backend router keyed by ``onnx_sha256``.

    Hosts (such as OMO) own hardware probing and compiled artifact caching,
    then hand a mapping of ``onnx_sha256 -> ModelBinding`` to this router.
    Any explicit binding or non-default backend failure raises immediately;
    it never falls back silently to CPU.
    """

    def __init__(
        self,
        *,
        bindings: Mapping[str, ModelBinding | Mapping[str, Any]] | None = None,
        default_backend: str = "onnxruntime",
        default_options: Mapping[str, Any] | None = None,
        backend_resolver: Callable[[str, Mapping[str, Any] | None], InferenceBackend] | None = None,
        backends: Mapping[str, InferenceBackend] | None = None,
        prefix: str = "OMO",
    ):
        if not isinstance(default_backend, str) or not default_backend.strip():
            raise ValueError("default_backend must be a non-empty string")
        self.default_backend = default_backend.strip()
        self.default_options = dict(default_options) if default_options is not None else None
        self.prefix = prefix
        self._resolver = backend_resolver or create_inference_backend
        self._injected: dict[str, InferenceBackend] = {}
        self._bindings: dict[str, ModelBinding] = {}
        self._backends: dict[tuple[str, str], InferenceBackend] = {}
        self._lock = threading.RLock()
        if backends:
            for name, instance in backends.items():
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("Injected backend name must be a non-empty string")
                self._injected[name.strip()] = _validate_backend_instance(name.strip(), instance)
        if bindings:
            for digest, binding in bindings.items():
                self.bind(digest, binding)

    def bind(self, onnx_sha256: str, binding: ModelBinding | Mapping[str, Any]) -> None:
        """Register an explicit backend binding for a model SHA-256 digest."""
        if not isinstance(onnx_sha256, str) or not _SHA256_RE.fullmatch(onnx_sha256):
            raise ValueError(f"Invalid onnx_sha256 for backend binding: {onnx_sha256!r}")
        coerced = _coerce_binding(binding)
        with self._lock:
            self._bindings[onnx_sha256] = coerced

    def selected(self) -> dict[str, ModelBinding]:
        """Return a snapshot of explicit per-model bindings keyed by ``onnx_sha256``."""
        with self._lock:
            return dict(self._bindings)

    def _get_backend(
        self, name: str, options: Mapping[str, Any] | None = None
    ) -> InferenceBackend:
        opts = dict(options or {})
        with self._lock:
            injected = self._injected.get(name)
            if injected is not None:
                return injected
            cache_key = (name, _canonical_json(opts))
            backend = self._backends.get(cache_key)
            if backend is not None:
                return backend
            backend = _validate_backend_instance(name, self._resolver(name, opts))
            self._backends[cache_key] = backend
            return backend

    def _open_with_binding(self, model: ModelSource, binding: ModelBinding) -> InferenceSession:
        artifact_meta = dict(model.artifact_meta)
        artifact_meta.update(binding.artifact_meta)
        effective = ModelSource(
            resource_id=model.resource_id,
            onnx_bytes=model.onnx_bytes,
            onnx_sha256=model.onnx_sha256,
            artifact_path=binding.artifact_path if binding.artifact_path is not None else model.artifact_path,
            artifact_meta=artifact_meta,
        )
        backend = self._get_backend(binding.backend, binding.options)
        return backend.open(effective, binding.options)

    def open(self, model: ModelSource) -> InferenceSession:
        """Open ``model`` through its explicit binding or ``default_backend``."""
        with self._lock:
            binding = self._bindings.get(model.onnx_sha256)
        if binding is not None:
            return self._open_with_binding(model, binding)
        backend = self._get_backend(self.default_backend, self.default_options)
        return backend.open(model, dict(self.default_options or {}))

    def open_model(
        self,
        model_bytes: bytes,
        *,
        resource_id: str = "",
        artifact_path: Path | str | None = None,
        artifact_meta: Mapping[str, Any] | None = None,
    ) -> InferenceSession:
        """Open raw ONNX bytes through this router."""
        model = ModelSource.from_bytes(
            resource_id,
            model_bytes,
            artifact_path=artifact_path,
            artifact_meta=artifact_meta,
        )
        return self.open(model)

    def open_selected(
        self, onnx_bytes: bytes, selections: Mapping[str, Any] | None = None
    ) -> InferenceSession | None:
        """``configure_inference`` hook.

        Returns ``None`` only when a model has no explicit binding and this
        router uses the plain default ``onnxruntime`` backend with no
        ``default_options``, allowing :class:`OnnxSessionPool` to apply its
        environment/request ORT policy.
        """
        model = ModelSource.from_bytes("", onnx_bytes)
        raw = selections.get(model.onnx_sha256) if selections else None
        if raw is None:
            with self._lock:
                raw = self._bindings.get(model.onnx_sha256)
        if raw is not None:
            return self._open_with_binding(model, _coerce_binding(raw))
        if self.default_backend != "onnxruntime" or self.default_options is not None:
            backend = self._get_backend(self.default_backend, self.default_options)
            return backend.open(model, dict(self.default_options or {}))
        return None

    def as_inference_policy(self, prefix: str | None = None) -> dict[str, Any]:
        """Keyword arguments for :func:`botlab.inference.configure_inference`."""
        return {
            "prefix": prefix or self.prefix,
            "selected": self.selected,
            "open_selected": self.open_selected,
            "session_type": InferenceSession,
        }

    def install(self, prefix: str | None = None) -> None:
        """Wire this router into process-wide ``configure_inference(...)``."""
        from ._inference import configure_inference

        configure_inference(**self.as_inference_policy(prefix=prefix))

    def describe_backends(self) -> list[dict[str, Any]]:
        """Describe all injected, instantiated, and configured backends."""
        with self._lock:
            seen_ids: set[int] = set()
            descriptions: list[dict[str, Any]] = []
            candidates: list[InferenceBackend] = [
                *self._injected.values(),
                *self._backends.values(),
            ]
            # Ensure default and explicitly bound backends are included in reports.
            pending: list[tuple[str, Mapping[str, Any] | None]] = [
                (self.default_backend, self.default_options),
                *((b.backend, b.options) for b in self._bindings.values()),
            ]
            for name, opts in pending:
                if name in self._injected:
                    continue
                cache_key = (name, _canonical_json(dict(opts or {})))
                if cache_key not in self._backends:
                    backend = _validate_backend_instance(name, self._resolver(name, dict(opts or {})))
                    self._backends[cache_key] = backend
                    candidates.append(backend)
            for backend in candidates:
                ident = id(backend)
                if ident in seen_ids:
                    continue
                seen_ids.add(ident)
                descriptions.append(dict(backend.describe()))
            return descriptions


__all__ = [
    "BACKEND_ENTRY_POINT_GROUP",
    "BackendRouter",
    "BoundInference",
    "InferenceBackend",
    "InferenceSession",
    "ModelBinding",
    "ModelSource",
    "PortMeta",
    "create_inference_backend",
    "discover_inference_backends",
    "group_entry_points",
    "normalize_dtype_name",
]
