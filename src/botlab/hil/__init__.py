"""Generic hardware-in-the-loop connection and inference services."""
from .backends import (
    BACKEND_ENTRY_POINT_GROUP,
    HilBackend,
    HybridBackend,
    OnnxRuntimeBackend,
    apply_cpu_affinity,
    create_backend,
    discover_backends,
    parse_backend_options,
    parse_cpu_affinity,
)
from .compilers import (
    COMPILER_ENTRY_POINT_GROUP,
    BpuCompiler,
    CompiledArtifact,
    HilCompiler,
    RknnCompiler,
    create_compiler,
    discover_compilers,
    prepare_model_for_target,
    should_offload_to_npu,
)
from .host import HilHost
from .protocol import HilError

__all__ = [
    "BACKEND_ENTRY_POINT_GROUP",
    "COMPILER_ENTRY_POINT_GROUP",
    "BpuCompiler",
    "CompiledArtifact",
    "HilBackend",
    "HilCompiler",
    "HilError",
    "HilHost",
    "HybridBackend",
    "OnnxRuntimeBackend",
    "RknnCompiler",
    "apply_cpu_affinity",
    "create_backend",
    "create_compiler",
    "discover_backends",
    "discover_compilers",
    "parse_backend_options",
    "parse_cpu_affinity",
    "prepare_model_for_target",
    "should_offload_to_npu",
]
