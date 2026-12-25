"""A stable, versioned description of what every step of a compiled plan does.

The local runtime executes a plan with its Python processors. A *plan
execution kernel* — a native implementation of the built-in node types — can
execute the same plan faster, but it must not reach into the processors'
private attributes to learn what a step computes: those are implementation
details that change with every refactor, and a kernel reading them silently
falls back to Python the day they move. This module is the contract instead:
for each step of a compiled plan it publishes, as plain public data, the
operation the step performs and the parameters a kernel needs to reproduce it
— or ``None`` and the reason when the step is not a static built-in.

The structure is versioned (:data:`PLAN_DESCRIPTION_VERSION`). A kernel
checks the version first and refuses what it does not know
(:class:`botlab._runtime._executor.PlanKernelUnsupported`); botlab-python
tests lock the description of every built-in processor, so a change to the
output is a change to this contract.
"""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Union

import numpy as np

from ..sdk._runtime_types import Frame
from ._observations import REGISTRY as _OBSERVATIONS
from ._observations import ObservationProcessor
from ._processors._math import ClampProcessor, ClockProcessor, MathProcessor, VectorMathProcessor
from ._processors._model import ModelProcessor
from ._processors._motion_reference import MotionSampleProcessor, _MotionData
from ._processors._output import ActionHookProcessor, ControlMergeProcessor
from ._processors._parts import MuxProcessor, ReorderProcessor
from ._processors._pd import PDProcessor, _PDController
from ._processors._temporal import HistoryProcessor

if TYPE_CHECKING:
    from collections.abc import Callable

#: Bumped whenever an operation type, a field or its meaning changes.
#: Kernels refuse descriptions of a version they were not written for.
PLAN_DESCRIPTION_VERSION = 1


def _same_value(a, b) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (
            isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
            and a.dtype == b.dtype and a.shape == b.shape
            and bool(np.array_equal(a, b, equal_nan=True))
        )
    return a == b


def _array_op(cls):
    """A frozen operation with ndarray fields, compared field by field.

    The dataclass-generated ``__eq__`` compares fields as a tuple, which for
    ndarray fields relies on identity short-circuiting before Python 3.13 and
    raises "truth value of an array is ambiguous" from 3.13 on. Equality here
    is exact: same dtype, same shape, same elements (NaN equal to NaN).
    Operations holding arrays are not hashable.
    """
    cls = dataclass(frozen=True, eq=False)(cls)
    names = tuple(field.name for field in fields(cls))

    def __eq__(self, other):
        if type(other) is not type(self):
            return NotImplemented
        return all(_same_value(getattr(self, n), getattr(other, n)) for n in names)

    cls.__eq__ = __eq__
    cls.__hash__ = None
    return cls


# ---------------------------------------------------------------------------
# Operations: what one step computes, as plain data
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ObservationOp:
    """A passive holder: the snapshot producer fills the output buffer
    (``observation_bindings``); the step's own compute does nothing."""


@dataclass(frozen=True)
class ModelOp:
    """An ONNX inference the processor runs itself (its session, its
    diagnostics). A kernel counts the call and leaves the run to Python."""


@dataclass(frozen=True)
class ClockOp:
    """The step's frame index or time written as one float32."""
    unit: str  # "steps" or "seconds"
    frame_type: type  # the Frame class the index/time are read from


@dataclass(frozen=True)
class ScalarOp:
    """``output[i] = input[i] * scale + offset``, two Python floats
    (calculated in binary64, stored float32)."""
    scale: float
    offset: float


@_array_op
class AffineOp:
    """``output = input * scale + offset`` elementwise (float64 operands,
    float32 store)."""
    scale: np.ndarray
    offset: np.ndarray


@dataclass(frozen=True)
class VectorMathOp:
    """Elementwise ``left <operation> right`` on two input vectors."""
    operation: str  # a key of VectorMathProcessor._OPERATIONS
    left_dim: int
    right_dim: int


@_array_op
class ClampOp:
    """``output = clip(input, minimum, maximum)`` (float32 or float64 limits)."""
    minimum: np.ndarray
    maximum: np.ndarray


@_array_op
class ReorderOp:
    """``output[i] = input[indices[i]]``."""
    indices: np.ndarray  # int64, the source index of every output element
    input_dim: int


@dataclass(frozen=True)
class MuxOp:
    """Concatenate the input slots into one vector, each starting at its offset."""
    offsets: tuple[int, ...]  # per input slot


@_array_op
class MotionSampleOp:
    """One row of ``frames`` by the frame coordinate, nearest or linear
    between two rows, through ``columns`` (a half-open column span)."""
    frames: np.ndarray  # float32, (frame_count, columns)
    frame_count: int
    fps: float
    column_start: int
    column_stop: int


@_array_op
class HistoryOp:
    """A whole-ring history: the output is the ring buffer read oldest first
    from the next write slot (isaacgym, oldest-first, no sampling offsets)."""
    ring: np.ndarray  # float32, the live buffer the kernel rotates in place
    initial_fill_value: np.ndarray | None
    item_size: int
    source_buffer_size: int
    sample_decimation: int


@_array_op
class PositionPdOp:
    """``tau = clip((target - qpos) * kps - qvel * kds, effort_min, effort_max)``
    for ``dof_count`` joints, fixed gains."""
    target_dof_pos: np.ndarray  # float32, the default target
    dof_count: int
    kps: np.ndarray  # float64
    kds: np.ndarray  # float64
    effort_min: np.ndarray  # float64
    effort_max: np.ndarray  # float64


@dataclass(frozen=True)
class PassthroughOp:
    """Copy the single input to the output unchanged (an action hook without a
    ``run`` callable, a control merge without a joint mapping). ``input_dims``
    is the slot width list as the processor was initialised with it."""
    length: int
    input_dims: tuple[int, ...]


PlanOperation = Union[
    ObservationOp, ModelOp, ClockOp, ScalarOp, AffineOp, VectorMathOp, ClampOp,
    ReorderOp, MuxOp, MotionSampleOp, HistoryOp, PositionPdOp, PassthroughOp,
]

#: Operation type -> the name kernels know it by (stable across refactors).
OPERATION_NAMES = {
    ObservationOp: "observation",
    ModelOp: "model",
    ClockOp: "clock",
    ScalarOp: "scalar",
    AffineOp: "affine",
    VectorMathOp: "vector",
    ClampOp: "clamp",
    ReorderOp: "reorder",
    MuxOp: "mux",
    MotionSampleOp: "motion",
    HistoryOp: "history",
    PositionPdOp: "pd",
    PassthroughOp: "copy",
}


# ---------------------------------------------------------------------------
# The description of one step and of a plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanGuard:
    """One live precondition of a step's operation: ``owner.attribute`` must
    still be ``expected`` (by identity) for the described operation to be what
    the processor does. A kernel rechecks the guards of every step it
    accelerates — before each run, or whenever it caches a derived view."""

    owner: object
    attribute: str
    expected: object

    def holds(self) -> bool:
        current = getattr(self.owner, self.attribute, _MISSING)
        if current is self.expected:
            return True
        # A bound method fetched again is a new object that compares equal
        # to the one seen; anything else is a different value.
        return (isinstance(current, types.MethodType) and isinstance(self.expected, types.MethodType)
                and current == self.expected)


_MISSING = object()


@dataclass(frozen=True)
class PlanLink:
    """One input of a step: slot ``target_slot`` reads ``source``'s output
    slot ``source_slot`` (read live at every step: a processor may replace
    its buffers)."""

    source: PlanStep
    source_slot: int
    target_slot: int


@dataclass(frozen=True)
class PlanStep:
    """One step of a compiled plan, in execution order."""

    index: int
    node_id: str
    kind: str  # the plan node type
    processor: object  # the live Python processor: output_buffers, compute, reset
    links: tuple[PlanLink, ...]
    input_slots: int
    operation: PlanOperation | None
    unsupported: str | None  # why ``operation`` is None
    processor_class: type
    compute: Callable  # the class's compute the description was made for
    uses_frame: bool
    guards: tuple[PlanGuard, ...]

    def still_described(self) -> bool:
        """Whether the processor still is what was described: the same class,
        its ``compute`` not overridden on the instance or wrapped, and every
        guard holding."""
        processor = self.processor
        if type(processor) is not self.processor_class:
            return False
        if "compute" in vars(processor):
            return False
        compute = getattr(self.processor_class, "compute", None)
        if (compute is not self.compute or getattr(compute, "__wrapped__", None) is not None
                or bool(getattr(processor, "uses_frame", False)) != self.uses_frame):
            return False
        return all(guard.holds() for guard in self.guards)

    def inputs(self) -> list:
        """The step's input list filled from the current source buffers, in
        slot order (empty when the step has no links)."""
        if not self.links:
            return []
        inputs = [None] * self.input_slots
        for link in self.links:
            inputs[link.target_slot] = link.source.processor.output_buffers[link.source_slot]
        return inputs

    def run(self, inputs, frame=None) -> None:
        """Run the step's Python compute — the fallback a kernel calls when a
        guard stopped holding (``ValueError`` naming the node, as the
        executor raises)."""
        try:
            if frame is not None and self.uses_frame:
                self.processor.compute(inputs, frame)
            else:
                self.processor.compute(inputs)
        except Exception as error:
            raise ValueError(f"Node {self.node_id} ({self.kind}) compute failed: {error}") from error


@dataclass(frozen=True)
class PlanDescription:
    """A whole compiled plan: its steps in execution order and the version of
    this structure."""

    version: int
    steps: tuple[PlanStep, ...]

    def unsupported(self) -> dict[str, str]:
        """``{node_id: reason}`` for every step that is not a static built-in."""
        return {step.node_id: step.unsupported for step in self.steps
                if step.operation is None and step.unsupported is not None}

    def snapshot(self) -> dict:
        """A JSON-serializable lock of the description: node ids, kinds,
        operation names and their parameters as lists (arrays by value, the
        ring/frames buffers by shape). Tests compare snapshots verbatim."""
        def array(values):
            if values is None:
                return None
            values = np.asarray(values)
            return {"dtype": str(values.dtype), "shape": list(values.shape),
                    "values": values.tolist()}

        def plain(value):
            if isinstance(value, np.ndarray):
                return array(value)
            if isinstance(value, type):
                return value.__name__
            if isinstance(value, tuple):
                return [plain(item) for item in value]
            return value

        steps = []
        for step in self.steps:
            entry = {
                "index": step.index, "id": step.node_id, "kind": step.kind,
                "links": [[link.source.index, link.source_slot, link.target_slot]
                          for link in step.links],
                "inputs": step.input_slots, "uses_frame": step.uses_frame,
                "guards": len(step.guards),
            }
            operation = step.operation
            if operation is None:
                entry["operation"] = None
                entry["unsupported"] = step.unsupported
            else:
                entry["operation"] = OPERATION_NAMES[type(operation)]
                entry["params"] = {
                    name: plain(value)
                    for name, value in vars(operation).items()
                    if name not in ("ring", "frames")
                }
                if isinstance(operation, (HistoryOp, MotionSampleOp)):
                    buffer = operation.ring if isinstance(operation, HistoryOp) else operation.frames
                    entry["params"]["buffer"] = {"dtype": str(buffer.dtype), "shape": list(buffer.shape)}
            steps.append(entry)
        return {"version": self.version, "steps": steps}


# ---------------------------------------------------------------------------
# Describing the built-in processors
# ---------------------------------------------------------------------------


def _original(owner, *names):
    """Reject overrides already present when the plan is compiled: a method
    replaced on the instance, a class method that is not the one this module
    was written for, or a wrapper around it."""
    cls = type(owner)
    for name in names:
        method = getattr(cls, name, None)
        if (name in vars(owner) or getattr(method, "__module__", None) != cls.__module__
                or hasattr(method, "__wrapped__")):
            return False
    return True


def _guards(owner, *names):
    return tuple(PlanGuard(owner, name, getattr(owner, name)) for name in names)


def _arrays(dtype, *values):
    return all(type(value) is np.ndarray and value.dtype == dtype for value in values)


def _sizes(*values):
    # Native kernels read exact Python integers into fixed-width slots.
    return all(type(value) is int and 0 < value <= sys.maxsize for value in values)


def _describe(kind, processor):
    """``(operation, guards)`` for one built-in processor, ``(None, reason)``
    when its configuration is not one a kernel can take over."""
    cls = type(processor)
    if cls is not _BUILTINS.get(kind) or not _original(processor, "compute"):
        return None, "not the built-in processor for this node type, or compute overridden"
    extra = ()
    if cls is ObservationProcessor:
        operation = ObservationOp()
    elif cls is ModelProcessor:
        operation = ModelOp()
    elif cls is ClockProcessor:
        if processor.uses_frame is not True or processor._unit not in ("steps", "seconds"):
            return None, "clock does not read the frame index or time"
        operation = ClockOp(processor._unit, Frame)
        extra = _guards(processor, "_unit", "uses_frame")
    elif cls is MathProcessor:
        scale, offset = processor._scale, processor._offset
        if type(scale) is type(offset) is float:
            operation = ScalarOp(scale, offset)
        elif _arrays(np.float64, scale, offset):
            operation = AffineOp(scale, offset)
        else:
            return None, "math operands are neither two floats nor two float64 arrays"
        extra = _guards(processor, "_scale", "_offset")
    elif cls is VectorMathProcessor:
        name = getattr(processor, "_operation", None)
        if (type(name) is not str or name not in cls._OPERATIONS
                or processor._apply is not cls._OPERATIONS[name]
                or not _sizes(processor._left_dim, processor._right_dim)):
            return None, "vector math operation or dimensions are not static"
        operation = VectorMathOp(name, processor._left_dim, processor._right_dim)
        extra = _guards(processor, "_operation", "_apply", "_left_dim", "_right_dim")
    elif cls is ClampProcessor:
        low, high = processor._min_values, processor._max_values
        if any(type(v) is not np.ndarray or v.dtype not in (np.float32, np.float64)
               for v in (low, high)):
            return None, "clamp limits are not float32/float64 arrays"
        operation = ClampOp(low, high)
        extra = _guards(processor, "_min_values", "_max_values")
    elif cls is ReorderProcessor:
        if not _arrays(np.int64, processor._indices) or not _sizes(processor._input_dim):
            return None, "reorder indices are not an int64 array"
        operation = ReorderOp(processor._indices, processor._input_dim)
        extra = _guards(processor, "_indices", "_input_dim")
    elif cls is MuxProcessor:
        offsets = processor._offsets
        if type(offsets) is not list or any(type(x) is not int for x in offsets):
            return None, "mux offsets are not a list of ints"
        operation = MuxOp(tuple(offsets))
        extra = _guards(processor, "_offsets")
    elif cls is MotionSampleProcessor:
        motion, columns = processor._motion, processor._columns
        if (
            processor._interpolation != "nearest" or processor._loop is not False
            or processor._channel == "body_quaternion" or type(motion) is not _MotionData
            or type(motion.fps) is not float or not _sizes(motion.frame_count)
            or not _arrays(np.float32, processor._frames)
            or not _original(processor, "_frame_coordinate")
        ):
            return None, "motion sampling interpolates, loops or carries non-static data"
        if type(columns) is not slice:
            return None, "motion columns are gathered, not one contiguous span"
        if columns.step is not None or not _sizes(columns.stop) or type(columns.start) is not int:
            return None, "motion column span is not a plain contiguous slice"
        if not 0 <= columns.start < columns.stop:
            return None, "motion column span is empty"
        operation = MotionSampleOp(
            processor._frames, motion.frame_count, motion.fps, columns.start, columns.stop,
        )
        extra = _guards(processor, "_frames", "_columns", "_motion", "_interpolation",
                        "_channel", "_loop", "_frame_coordinate")
        extra += _guards(motion, "frame_count", "fps")
    elif cls is HistoryProcessor:
        if (
            getattr(processor, "_whole_ring", False) is not True
            or not _arrays(np.float32, processor._ring)
            or not _sizes(processor._item_size, processor._source_buffer_size,
                          processor._sample_decimation)
            or (processor._initial_fill_value is not None
                and not _arrays(np.float32, processor._initial_fill_value))
            or not _original(processor, "_fill_initial_history")
        ):
            return None, "history is not a whole ring with static sizes"
        operation = HistoryOp(
            processor._ring, processor._initial_fill_value, processor._item_size,
            processor._source_buffer_size, processor._sample_decimation,
        )
        extra = _guards(processor, "_whole_ring", "_ring", "_initial_fill_value", "_item_size",
                        "_source_buffer_size", "_sample_decimation", "_fill_initial_history")
    elif cls is PDProcessor:
        controller = processor._controller
        if (
            processor._pd_type != "position" or processor._target_blend_steps != 0
            or processor._kps_input_slot is not None or processor._kds_input_slot is not None
            or processor._tau_ff is not None
            or type(controller) is not _PDController or not _sizes(controller._dof_count)
            or not _original(controller, "compute")
            or not _original(processor, "_compute_position", "_pd_input", "_position_target")
            or not _arrays(np.float32, processor._target_dof_pos)
            or not _arrays(np.float64, controller._kps64, controller._kds64,
                           controller._effort_min64, controller._effort_max64)
        ):
            return None, "PD blends targets, takes dynamic gains or applies feedforward"
        operation = PositionPdOp(
            processor._target_dof_pos, controller._dof_count, controller._kps64,
            controller._kds64, controller._effort_min64, controller._effort_max64,
        )
        extra = _guards(processor, "_pd_type", "_controller", "_target_dof_pos",
                        "_target_blend_steps", "_kps_input_slot", "_kds_input_slot",
                        "_tau_ff", "_tau_ff_input_slot", "_compute_position", "_pd_input", "_position_target")
        extra += _guards(controller, "compute", "_dof_count", "_kps64", "_kds64",
                         "_effort_min64", "_effort_max64")
    elif cls is ActionHookProcessor:
        if processor.run is not None or not _sizes(processor._expected_length) or not _original(processor, "_input"):
            return None, "action hook runs a Python callable"
        operation = PassthroughOp(processor._expected_length, ())
        extra = _guards(processor, "run", "_expected_length", "_input")
    elif cls is ControlMergeProcessor:
        dims = processor._input_dims
        if (type(dims) is not list or len(dims) != 1 or not _sizes(dims[0])
                or processor._joint2motor_idx is not None):
            return None, "control merge maps joints to motors or takes several inputs"
        operation = PassthroughOp(dims[0], (dims[0],))
        extra = _guards(processor, "_joint2motor_idx", "_input_dims")
    else:  # pragma: no cover - every entry of _BUILTINS is handled above
        return None, "no description for this built-in"
    return operation, extra


_BUILTINS = {
    **_OBSERVATIONS,
    "proc-clock": ClockProcessor,
    "proc-math": MathProcessor,
    "proc-vector-math": VectorMathProcessor,
    "proc-clamp": ClampProcessor,
    "proc-motion-sample": MotionSampleProcessor,
    "proc-reorder": ReorderProcessor,
    "proc-mux": MuxProcessor,
    "proc-history": HistoryProcessor,
    "proc-action-hook": ActionHookProcessor,
    "proc-pd": PDProcessor,
    "out-mujoco": ControlMergeProcessor,
    "model-onnx": ModelProcessor,
}


def describe_step(index, node_id, kind, processor, links, input_slots):
    """Describe one compiled step.

    ``links`` is ``((source PlanStep, source slot, target slot), ...)``. The
    operation is ``None`` when ``processor`` is not a built-in of its node
    type or its configuration is not static; ``unsupported`` then says why.
    """
    if kind in _BUILTINS:
        operation, guards = _describe(kind, processor)
        reason = None if operation is not None else guards
    else:
        operation, guards, reason = None, (), "not a built-in node type"
    return PlanStep(
        index=index, node_id=node_id, kind=kind, processor=processor,
        links=tuple(PlanLink(source, source_slot, target_slot)
                    for source, source_slot, target_slot in links),
        input_slots=input_slots, operation=operation, unsupported=reason,
        processor_class=type(processor), compute=getattr(type(processor), "compute", None),
        uses_frame=bool(getattr(processor, "uses_frame", False)), guards=guards,
    )
