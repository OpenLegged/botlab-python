"""Public plan-description contract for plan execution kernels.

A compiled plan is described as plain, versioned data so an alternative
executor (a native plan kernel) can run the built-in node types without
reading private processor attributes. Import the description types and
operations from here:

- :data:`PLAN_DESCRIPTION_VERSION` — bump when an operation, its fields or
  its meaning changes.
- :class:`PlanDescription`, :class:`PlanStep`, :class:`PlanLink`,
  :class:`PlanGuard`, :data:`PlanOperation` and :data:`OPERATION_NAMES`.
- The operation dataclasses: :class:`ObservationOp`, :class:`ModelOp`,
  :class:`ClockOp`, :class:`ScalarOp`, :class:`AffineOp`,
  :class:`VectorMathOp`, :class:`ClampOp`, :class:`ReorderOp`,
  :class:`MuxOp`, :class:`MotionSampleOp`, :class:`HistoryOp`,
  :class:`PositionPdOp` and :class:`PassthroughOp`.

The implementation lives in ``botlab._runtime._plan_description``; this
module is the stable public import path and re-exports it verbatim.
"""

from ._runtime._plan_description import (
    OPERATION_NAMES,
    PLAN_DESCRIPTION_VERSION,
    AffineOp,
    ClampOp,
    ClockOp,
    HistoryOp,
    ModelOp,
    MotionSampleOp,
    MuxOp,
    ObservationOp,
    PassthroughOp,
    PlanDescription,
    PlanGuard,
    PlanLink,
    PlanOperation,
    PlanStep,
    PositionPdOp,
    ReorderOp,
    ScalarOp,
    VectorMathOp,
)

__all__ = [
    "OPERATION_NAMES",
    "PLAN_DESCRIPTION_VERSION",
    "AffineOp",
    "ClampOp",
    "ClockOp",
    "HistoryOp",
    "ModelOp",
    "MotionSampleOp",
    "MuxOp",
    "ObservationOp",
    "PassthroughOp",
    "PlanDescription",
    "PlanGuard",
    "PlanLink",
    "PlanOperation",
    "PlanStep",
    "PositionPdOp",
    "ReorderOp",
    "ScalarOp",
    "VectorMathOp",
]
