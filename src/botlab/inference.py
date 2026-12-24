"""Host configuration, pluggable backend contract, and inspection for model inference."""
from ._runtime._inference import configure_inference, controller_inference_info
from ._runtime._inference_backends import (
    BACKEND_ENTRY_POINT_GROUP,
    BackendRouter,
    BoundInference,
    InferenceBackend,
    InferenceSession,
    ModelBinding,
    ModelSource,
    PortMeta,
    create_inference_backend,
    discover_inference_backends,
)
from ._runtime._processors._model_session import OnnxSessionPool, shared_session_pool
from ._runtime._processors._ort_backend import OnnxRuntimeBackend, OnnxRuntimeSession

__all__ = [
    "BACKEND_ENTRY_POINT_GROUP",
    "BackendRouter",
    "BoundInference",
    "InferenceBackend",
    "InferenceSession",
    "ModelBinding",
    "ModelSource",
    "OnnxRuntimeBackend",
    "OnnxRuntimeSession",
    "OnnxSessionPool",
    "PortMeta",
    "configure_inference",
    "controller_inference_info",
    "create_inference_backend",
    "discover_inference_backends",
    "shared_session_pool",
]
