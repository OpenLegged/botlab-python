"""Dependency probing and selection for the botlab local runtime.

This module must stay importable without any runtime extras installed: the
decision functions are pure and the import probe runs the actual imports.
Failure is explicit — missing dependencies raise with the install command,
CUDA falls back to CPU only with a visible warning (a documented contract,
never a silent default).
"""

import importlib

RUNTIME_REQUIREMENTS = ("numpy", "mujoco", "onnxruntime", "websockets")

RUNTIME_INSTALL_HINT = (
    'From the matching botlab-python checkout, run python -m pip install ".[runtime]"'
)


class RuntimeDependenciesError(RuntimeError):
    """Local runtime extras are missing; the offline host cannot run physics."""


def describe_missing(missing):
    if not missing:
        return None
    names = ", ".join(missing)
    return f"local simulation needs {names}, which are not installed. {RUNTIME_INSTALL_HINT}"


def auto_execution_providers(available):
    """Installed accelerator EPs in ORT's order, then CPU as the last resort.

    ORT lists CPU first when only CPU is installed; any other installed local EP
    (a vendor wheel's) is an accelerator and is tried before CPU. The remote
    Azure provider is not a local accelerator. CPU stays last so operators a
    vendor EP cannot run fall back per node.
    """
    providers = [
        ep for ep in available
        if ep not in ("CPUExecutionProvider", "AzureExecutionProvider")
    ]
    providers.append("CPUExecutionProvider")
    return providers


def select_execution_providers(available, requested="auto"):
    """Pick onnxruntime execution providers, preferring CUDA when present.

    Returns (providers, warning); warning is None unless the user explicitly
    asked for CUDA and it is unavailable, in which case the fallback to CPU
    is reported so it can be surfaced, not swallowed.
    """
    providers = auto_execution_providers(available)
    if requested == "cuda" and "CUDAExecutionProvider" in providers:
        providers = ["CUDAExecutionProvider", *(ep for ep in providers if ep != "CUDAExecutionProvider")]
    warning = None
    if requested == "cuda" and "CUDAExecutionProvider" not in providers:
        warning = (
            "CUDAExecutionProvider requested but not available in this "
            "onnxruntime build; falling back to CPUExecutionProvider. Install "
            "onnxruntime-gpu with a matching CUDA/cuDNN for GPU inference."
        )
    return providers, warning


class _ProbeResult:
    def __init__(self, available, missing):
        self.available = available
        self.missing = missing


def probe_runtime_deps():
    available = []
    missing = []
    for name in RUNTIME_REQUIREMENTS:
        try:
            importlib.import_module(name)
            available.append(name)
        except ImportError:
            missing.append(name)
    return _ProbeResult(available, missing)


def require_runtime_deps(available, missing):
    report = describe_missing(missing)
    if report is not None:
        raise RuntimeDependenciesError(report)
    return available
