"""Public plan execution-kernel extension point.

Register a process-wide kernel with :func:`register_plan_kernel`; every plan
compiled afterwards is described (:mod:`botlab.plan_description`) and handed
to :meth:`PlanKernel.compile`. A kernel returns a runner or raises
:class:`PlanKernelUnsupported`; ``PlanExecutor.kernel`` is a
:class:`KernelBinding` saying whether the kernel runs the plan and, when not,
the explicit reason. Nothing falls back silently.

The implementation lives in ``botlab._runtime._executor``; this module is the
stable public import path and re-exports the contract verbatim.
"""

from ._runtime._executor import (
    KernelBinding,
    PlanExecutor,
    PlanKernel,
    PlanKernelUnsupported,
    register_plan_kernel,
    registered_plan_kernel,
)

__all__ = [
    "KernelBinding",
    "PlanExecutor",
    "PlanKernel",
    "PlanKernelUnsupported",
    "register_plan_kernel",
    "registered_plan_kernel",
]
