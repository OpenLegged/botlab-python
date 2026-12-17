"""Controller-side model configuration shared by model nodes and Model.predict."""

import os
import re
from typing import NamedTuple


class InferencePolicy(NamedTuple):
    prefix: str
    selected: object
    open_selected: object
    session_type: type


_policy = InferencePolicy("BOTLAB", dict, None, type(None))


def configure_inference(*, prefix, selected, open_selected, session_type):
    """Register a trusted process-local model adapter before opening a project.

    The selector maps model digests to verified selections. The opener receives
    the ONNX bytes and this map and can return None for unselected models.
    """
    global _policy
    if not isinstance(prefix, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", prefix):
        raise ValueError("Invalid inference environment prefix")
    if not callable(selected) or not callable(open_selected) or not isinstance(session_type, type):
        raise TypeError("Expected a selector, session opener and session type")
    _policy = InferencePolicy(prefix, selected, open_selected, session_type)


def policy():
    return _policy


def controller_inference_info(*, available=None, selections=None):
    """Requested policy only. Each loaded model reports the actual ORT session.

    Do not probe ORT at gateway startup unless the operator pinned a provider.
    A board override is a local process setting, never a deployment parameter.
    """
    prefix = _policy.prefix
    provider = os.environ.get(f"{prefix}_ORT_PROVIDER", "auto")
    info = {"provider": provider}
    if selections is None and os.environ.get(f"{prefix}_ACCELERATORS"):
        selections = _policy.selected()
    if selections:
        info["accelerators"] = [
            {"onnx_sha256": key, "backend": item.spec["backend"]} for key, item in selections.items()
        ]
    cpu_opt = os.environ.get(f"{prefix}_ORT_CPU_OPT", "0")
    if cpu_opt not in ("0", "1"):
        raise ValueError(f"{prefix}_ORT_CPU_OPT must be 0 or 1")
    if cpu_opt == "1":
        info["cpu_optimized"] = True
    threads = os.environ.get(f"{prefix}_ORT_THREADS")
    if threads is not None:
        if not re.fullmatch(r"[1-9][0-9]?", threads) or int(threads) > 64:
            raise ValueError(f"{prefix}_ORT_THREADS must be an integer between 1 and 64")
        info["intra_op_threads"] = int(threads)
    if provider != "auto":
        if available is None:
            try:
                import onnxruntime
            except ImportError as exc:
                raise ValueError(f"{prefix}_ORT_PROVIDER requires onnxruntime on the controller") from exc
            available = onnxruntime.get_available_providers()
        if provider not in available:
            raise ValueError(
                f"{prefix}_ORT_PROVIDER={provider!r} is unavailable. Installed providers: {', '.join(available)}"
            )
    return info
