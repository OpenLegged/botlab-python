"""ONNX session pool and execution-provider request mapping."""

import json
import os
import sys
from contextlib import ExitStack

from .. import _deps
from .._inference import controller_inference_info, policy

_PROVIDER_CHOICES = ("auto", "cpu", "cuda", "wasm", "webgpu", "webnn")

_NATIVE_PROVIDER_MAPPING = {
    "auto": "auto",
    "cpu": "cpu",
    "cuda": "cuda",
    # Public Model providers describe browser execution. Preserve their intent
    # without expanding that API with native-only names: WASM is CPU, WebGPU is
    # the native CUDA path, and WebNN has no native ORT equivalent.
    "wasm": "cpu",
    "webgpu": "cuda",
    "webnn": "auto",
}

# onnxruntime names ONNX element types 'float'/'double'; the TypeScript engine
# calls the same metadata 'float32'/'float64'.
_ONNX_ELEMENT_TYPE_NAMES = {"float": "float32", "double": "float64"}


def _normalized_provider(raw):
    if raw is None or raw == "":
        return "auto"
    if not isinstance(raw, str) or raw.strip().lower() not in _PROVIDER_CHOICES:
        raise ValueError(
            "[ModelProcessor] executionProvider must be one of "
            f"{list(_PROVIDER_CHOICES)} when provided"
        )
    return raw.strip().lower()


def _native_provider_request(raw):
    requested = _normalized_provider(raw)
    warning = None
    if requested == "webnn":
        warning = (
            'browser model provider "webnn" has no native onnxruntime '
            "equivalent; using the native host provider policy"
        )
    return _NATIVE_PROVIDER_MAPPING[requested], warning


def _io_metadata(args, kind, resource_id):
    """Normalized ``{name, is_tensor, type, shape}`` entries for one session side."""
    if not args:
        raise ValueError(
            f'[ModelProcessor] ONNX model resource "{resource_id}" has no {kind} names'
        )
    entries = []
    for arg in args:
        type_name = str(getattr(arg, "type", "") or "")
        is_tensor = type_name.startswith("tensor(") and type_name.endswith(")")
        element_type = type_name[7:-1] if is_tensor else type_name
        entries.append(
            {
                "name": str(arg.name),
                "is_tensor": is_tensor,
                "type": _ONNX_ELEMENT_TYPE_NAMES.get(element_type, element_type),
                "shape": list(arg.shape) if getattr(arg, "shape", None) is not None else None,
            }
        )
    return entries


def _default_session_factory(model_bytes, providers, config):
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    if "intra_op_threads" in config:
        options.intra_op_num_threads = config["intra_op_threads"]
    provider_names = [item[0] if isinstance(item, tuple) else item for item in providers]
    if config.get("cpu_optimized") and provider_names == ["CPUExecutionProvider"]:
        from ._ort_binding import configure_cpu_options

        configure_cpu_options(options)
    provider_options = config.get("provider_options")
    ort_providers = (
        [
            (p, dict(provider_options)) if idx == 0 and isinstance(p, str) else p
            for idx, p in enumerate(providers)
        ]
        if provider_options
        else providers
    )
    session = onnxruntime.InferenceSession(
        model_bytes, sess_options=options, providers=ort_providers
    )
    active = list(session.get_providers())
    if config["provider"] != "auto":
        # A registered EP can still fail to initialize its device libraries.
        # ORT may silently retry construction with the CPU provider.
        if not active or active[0] != config["provider"]:
            raise RuntimeError(
                f"{policy().prefix}_ORT_PROVIDER={config['provider']} failed to initialize. ORT selected {active}"
            )
        if not config.get("fallback_providers"):
            session.disable_fallback()
    # Every model node runs the session through its bound buffers; nothing else runs it.
    from ._ort_binding import bound_session

    info = {
        "backend": "onnxruntime",
        "providers": active,
        "intra_op_threads": options.intra_op_num_threads or "auto",
    }
    if active:
        info["provider"] = active[0]
    if provider_options:
        info["provider_options"] = dict(provider_options)
    if config.get("cpu_optimized") and provider_names == ["CPUExecutionProvider"]:
        info["cpu_optimized"] = True
    return bound_session(session, info=info)


def _session_info(session):
    if isinstance(session, policy().session_type):
        return dict(session.info)
    # These are registered EPs in priority order, not per-operator placement.
    return {
        "providers": session.get_providers(),
        "intra_op_threads": session.get_session_options().intra_op_num_threads or "auto",
    }


class OnnxSessionPool:
    """One onnxruntime session per model resource id, loaded from file bytes.

    The browser preloads project model resources into a registry keyed by
    resource id; this pool is the local equivalent. The first ``get`` for an id
    reads the model file. A matching board selection takes precedence over
    the ORT policy. All other models select providers through ``_deps.select_execution_providers``,
    including its warning for CUDA fallback. Later ``get`` calls reuse the session
    for this resource until the project closes.
    """

    def __init__(self, session_factory=None, available_providers=None):
        self._sessions = {}
        self._session_factory = session_factory
        self._available_providers = available_providers

    def get(self, resource_id, model_path, requested="auto"):
        session = self._sessions.get(resource_id)
        if session is not None:
            return session
        if not isinstance(model_path, str) or not model_path.strip():
            raise ValueError(
                f'[ModelProcessor] ONNX model resource "{resource_id}" has no model path'
            )
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f'[ModelProcessor] ONNX model resource "{resource_id}" model file '
                f'not found: "{model_path}"'
            )
        with open(model_path, "rb") as handle:
            model_bytes = handle.read()
        provider = _native_provider_request(requested)
        available = self._available_execution_providers()
        selections = policy().selected()
        config = controller_inference_info(available=available, selections=selections)
        try:
            session = None
            if self._session_factory is None and policy().open_selected is not None:
                session = policy().open_selected(model_bytes, selections)
            if session is None and self._session_factory is None:
                session = self._configured_backend_session(resource_id, model_bytes)
            if session is None:
                session = self._ort_session(resource_id, model_bytes, provider, available, config)
        except Exception as error:
            raise RuntimeError(
                f'[ModelProcessor] ONNX model resource "{resource_id}" failed to '
                f'load from "{model_path}": {error}'
            ) from error
        self._sessions[resource_id] = session
        if self._session_factory is None and policy().open_selected is not None:
            print(f"{policy().prefix.lower()}-inference:", json.dumps({resource_id: _session_info(session)}), file=sys.stderr)
        return session

    def _configured_backend_session(self, resource_id, model_bytes):
        """Open the model on the backend named by ``{prefix}_BACKEND``, or None for ORT."""
        from .._inference import configured_backend
        from .._inference_backends import ModelSource

        backend = configured_backend()
        if backend is None:
            return None
        return backend.open(ModelSource.from_bytes(resource_id, model_bytes))

    def _ort_session(self, resource_id, model_bytes, provider, available, config):
        requested, compatibility_warning = provider
        if config["provider"] == "auto":
            # Installed hardware alone must never opt a model into acceleration:
            # with a board policy, only its verified selection may leave the CPU.
            if requested == "cpu":
                available = [p for p in available if p == "CPUExecutionProvider"]
            elif requested != "cuda" and policy().open_selected is not None:
                available = [p for p in available if p == "CPUExecutionProvider"]
            providers, selection_warning = _deps.select_execution_providers(available, requested)
            for warning in (compatibility_warning, selection_warning):
                if warning:
                    print(f'[ModelProcessor] ONNX model resource "{resource_id}": {warning}')
        else:
            providers = [config["provider"], *config.get("fallback_providers", ())]
        if self._session_factory is not None:
            return self._session_factory(model_bytes, providers)
        return _default_session_factory(model_bytes, providers, config)

    def peek(self, resource_id):
        """The session loaded for ``resource_id``, or None: looked up, never loaded. What a node
        asks every step to know whether the session it runs on is still the pool's."""
        return self._sessions.get(resource_id)

    def session_info(self):
        """Snapshot at policy startup, never in the control loop."""
        return {key: _session_info(session) for key, session in self._sessions.items()}

    def _available_execution_providers(self):
        if self._available_providers is not None:
            return list(self._available_providers)
        import onnxruntime

        return onnxruntime.get_available_providers()

    def clear(self):
        """Drop every cached session; later ``get`` calls reload from disk.

        ``botlab-run`` loads one project per process so the cache never
        goes stale, but repeatable open/close cycles (``botlab.open_headless``)
        re-fetch the same resource ids against different files — a run that
        closes must not leave its sessions behind for the next one.
        """
        sessions, self._sessions = self._sessions, {}
        with ExitStack() as stack:
            for session in sessions.values():
                if isinstance(session, policy().session_type) or callable(getattr(session, "close", None)):
                    stack.callback(session.close)


_SHARED_SESSION_POOL = None


def shared_session_pool():
    """The process-wide pool model nodes reuse, like the browser's registry."""
    global _SHARED_SESSION_POOL
    if _SHARED_SESSION_POOL is None:
        _SHARED_SESSION_POOL = OnnxSessionPool()
    return _SHARED_SESSION_POOL
