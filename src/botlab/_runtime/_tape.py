"""Plan arithmetic as instruction rows for one compiled loop.

Everything is prepared when the plan compiles: consecutive nodes the loop knows become rows of
integers and constants, and their outputs, rings and targets become views of one float32 array.
A control step then runs each stretch of rows in a single call of ``_tape_kernel.run``, which
Numba compiles once per installation.

The order of the schedule does not change and the results are the processors' own bits. When a
processor would reject an input, the loop stops before that node and the processor itself runs,
so the error, and the state left behind, are its own as well.

A unit reads its inputs from the processors' current buffers at every step, into one block. The
one exception is a constant the plan holds (``PlanExecutor._hold_constants``: nothing downstream
writes into it, so ``fill_observation`` leaves its buffer in place): its part of the block is
written only when the buffer object changes.

Numba is optional (``botlab-python[fast]``). Without it ``_batch`` groups the nodes with NumPy.
"""

import logging
import math
import os
import weakref
from copy import copy
from functools import partial
from operator import is_not

import numpy as np

from ._observations import ObservationProcessor
from ._processors._math import (
    ClampProcessor,
    ClockProcessor,
    MathProcessor,
    PhaseClockProcessor,
    SignalFilterProcessor,
    SignalMathProcessor,
    SpatialMathProcessor,
    VectorMathProcessor,
)
from ._processors._modes import ModeSelectProcessor, RuleIndexProcessor
from ._processors._motion_reference import MotionSampleProcessor
from ._processors._parts import (
    CompareProcessor,
    LogicProcessor,
    MuxProcessor,
    OneHotProcessor,
    ReorderProcessor,
    RerouteProcessor,
    ResizeProcessor,
    SignalLabelProcessor,
    WhereProcessor,
)
from ._processors._pd import PDProcessor, _PDController
from ._processors._signal_sampling import SampleHoldProcessor
from ._processors._temporal import DelayProcessor, HistoryProcessor

#: Switch for the compiled loop (tests turn it off to get the other paths).
ENABLED = True

#: The fewest nodes in a row worth one call of the loop.
MIN_NODES = 2

#: Where the loop reads an observation processor's buffer: processor -> [(unit, slot, offset,
#: length)], for the observation program (``_observe``) to write those places itself.
_READERS = weakref.WeakKeyDictionary()


def readers_of(processor):
    """The compiled loop's places that read ``processor``'s buffer, live units only."""
    entries = _READERS.get(processor)
    if not entries:
        return ()
    live = []
    for entry in entries:
        unit = entry[0]()
        if unit is not None:
            live.append((unit, *entry[1:]))
    if len(live) != len(entries):
        _READERS[processor] = [entry for entry in entries if entry[0]() is not None]
    return live

_FLOAT32 = np.dtype(np.float32)
_kernel = None


def kernel():
    """The compiled loop's module, or ``None`` where Numba cannot provide it."""
    global _kernel
    if _kernel is None:
        try:
            if os.environ.get("BOTLAB_COMPILED_LOOP") == "0":
                raise ImportError("BOTLAB_COMPILED_LOOP is 0")
            import numba

            if numba.config.DISABLE_JIT:
                raise ImportError("NUMBA_DISABLE_JIT is set")
            from . import _tape_kernel
        except ImportError as error:
            _kernel = False
            logging.getLogger(__name__).info("control plans run without the compiled loop: %s", error)
        except RuntimeError as error:  # Numba found no writable directory for its cache.
            _kernel = False
            logging.getLogger(__name__).warning("control plans run without the compiled loop: %s", error)
        else:
            _kernel = _tape_kernel
    return _kernel or None


class _Tables:
    """What the rows refer to. Offsets are handed out while lowering, arrays are made by ``bind``."""

    def __init__(self):
        self.rows, self.ints, self.reals = [], [], []
        self.size = self.state_size = self.table_size = 0
        self._frames, self._frames_at = [], {}
        self._outputs = {}  # id(processor) -> where a lowered node writes
        self._adopted = []  # (holder, name, array, offset)
        self.start_unit()

    def start_unit(self, members=()):
        """Give the outputs this unit reads from nodes outside the loop one block of ``values``.

        A held constant (``ObservationProcessor._constant_hold``: filled once until a
        reset or a replay's ``set_data``) comes after every other read, so that
        ``run`` copies the rest in without touching its part of the block."""
        inside = {id(member[2]) for member in members if type(member[2]) is not ObservationProcessor}
        self.reads = {}  # (id(processor), slot) -> (processor, slot, offset, length)
        # The observations come after the rest of what is read afresh, as one stretch: what the
        # observation program writes itself (``TapeUnit.feed``) leaves a block that is still
        # contiguous, copied in one call.
        for held, observation in ((False, False), (False, True), (True, False), (True, True)):
            for member in members:
                for processor, slot, _ in member[3]:
                    key = (id(processor), slot)
                    if (key not in self.reads and id(processor) not in inside
                            and id(processor) not in self._outputs and _is_held(processor) == held
                            and (type(processor) is ObservationProcessor) == observation):
                        length = len(processor.output_buffers[slot])
                        self.reads[key] = (processor, slot, self._reserve(length), length)
        self.live = []  # (offset in reals, the array to copy there before every call)
        self.borrowed = []  # (processor, attribute names, offset in the state table)
        self.state_begin = self.state_size

    def int_list(self, values):
        offset = len(self.ints)
        self.ints.extend(int(value) for value in values)
        return offset

    def real_list(self, *arrays):
        offset = len(self.reals)
        for array in arrays:
            self.reals.extend(np.asarray(array, dtype=np.float64).reshape(-1).tolist())
        return offset

    def frames(self, array):
        """The offset of a frame table, stored once however many nodes read it."""
        key = (array.ctypes.data, array.shape, array.strides)
        if key not in self._frames_at:
            self._frames_at[key] = self.table_size
            self._frames.append(array)
            self.table_size += array.size
        return self._frames_at[key]

    def _reserve(self, length):
        offset, self.size = self.size, self.size + length
        return offset

    def adopt(self, holder, name, array):
        """Move an array that a processor keeps into ``values``."""
        offset = self._reserve(array.size)
        self._adopted.append((holder, name, array, offset))
        return offset

    def output(self, processor):
        known = self._outputs.get(id(processor))
        if known is not None:
            return known
        buffers = processor.output_buffers
        self._outputs[id(processor)] = offset = self.adopt(buffers, 0, buffers[0])
        return offset

    def source(self, processor, slot):
        """Where an input is read."""
        if id(processor) in self._outputs:
            return self._outputs[id(processor)]
        return self.reads[id(processor), slot][2]

    def keep_state(self, processor, *names):
        """Counters live on the processor, where ``reset`` finds them: the loop's state table is
        bound to them (``TapeUnit.bind``), so both count in the same places."""
        offset = self.state_size
        self.state_size += len(names)
        self.borrowed.append((processor, names, offset))
        return offset

    def scratch_state(self):
        """A state slot the loop owns for one unit (a selector's chosen source)."""
        offset = self.state_size
        self.state_size += 1
        return offset

    def bind(self, undo=None):
        """Allocate everything and move the adopted arrays: ``(code, ints, reals, table, values, state)``."""
        values = np.zeros(self.size, dtype=np.float32)
        for holder, name, array, offset in self._adopted:
            view = values[offset:offset + array.size]
            view[:] = array
            if undo is not None:
                undo(holder, name, array, view)
            if isinstance(holder, list):
                holder[name] = view
            else:
                setattr(holder, name, view)
        frames = [np.ascontiguousarray(array, dtype=np.float32).reshape(-1) for array in self._frames]
        return (
            np.array(self.rows, dtype=np.int64).reshape(-1, 10), np.array(self.ints, dtype=np.int64),
            np.array(self.reals, dtype=np.float64),
            np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32),
            values, np.zeros(self.state_size, dtype=np.int64),
        )


class _Trial(_Tables):
    """Tells whether a node can be lowered. Nothing it lays out is used."""

    def source(self, processor, slot):
        return 0


class _Rejected(Exception):
    """This node stays with its processor."""


def _need(condition):
    if not condition:
        raise _Rejected


def _positive(*values):
    return all(type(value) is int and value > 0 for value in values)


# Each function below lowers one processor class: it reads the static configuration that ``init``
# left, checks that it is a case the loop implements, and appends the node's rows.


def _lower_scalar_math(k, t, p, inputs, dims, row):
    n = p.output_buffers[0].size
    _need(len(inputs) == 1 and dims[0] == n)
    if type(p._scale) is float and type(p._offset) is float:
        _need(n == 1)
        row(k.SCALAR, a=inputs[0](), n=n, reals=t.real_list([p._scale, p._offset]))
    else:
        _need(p._scale.shape == p._offset.shape == (n,))
        row(k.AFFINE, a=inputs[0](), n=n, reals=t.real_list(p._scale, p._offset))


def _lower_vector_math(k, t, p, inputs, dims, row):
    _need(dims == [p._left_dim, p._right_dim] and p._apply is p._OPERATIONS[p._operation])
    kind = {"add": k.ADD, "subtract": k.SUBTRACT, "multiply": k.MULTIPLY, "divide": k.DIVIDE}[p._operation]
    n = max(dims)
    row(k.VECTOR, a=inputs[0](), b=inputs[1](), c=kind, n=n,
        ints=t.int_list([dims[0] == n, dims[1] == n]))


def _lower_signal_math(k, t, p, inputs, dims, row):
    operation = p._operation
    _need(dims == p._input_dims)
    if operation == "dot":
        # NumPy adds fewer than eight values one after the other, and more of them pairwise.
        _need(p._width < 8)
        steps = [p._width if dim // p._width == p._batch_count else 0 for dim in dims]
        row(k.REDUCE, a=inputs[0](), b=inputs[1](), c=k.DOT, n=p._width,
            ints=t.int_list([p._batch_count, *steps]))
        return
    if operation == "cross":
        _need(p._batch_count == 1)
        row(k.REDUCE, a=inputs[0](), b=inputs[1](), c=k.CROSS)
        return
    kinds = {"abs": k.ABS, "sqrt": k.SQRT, "min": k.MIN, "max": k.MAX, "sum": k.SUM, "norm": k.NORM,
             "normalize": k.NORMALIZE}
    _need(operation in kinds and (operation in ("abs", "sqrt", "min", "max") or p._width < 8))
    row(k.REDUCE, a=inputs[0](), c=kinds[operation], n=p._width, ints=t.int_list([p._batch_count]))


def _lower_spatial(k, t, p, inputs, dims, row):
    kind = getattr(k, p._operation.upper(), None)
    _need(kind is not None and p._batch_count == 1 and dims == p._input_dims)
    row(k.SPATIAL, n=kind, **dict(zip("abc", (source() for source in inputs))))


def _lower_compare(k, t, p, inputs, dims, row):
    kinds = {"gt": k.GT, "gte": k.GTE, "lt": k.LT, "lte": k.LTE, "eq": k.EQ, "ne": k.NE}
    _need(all(dim == 1 for dim in dims) and len(dims) == (2 if p._constant is None else 1))
    if p._constant is None:
        row(k.COMPARE, a=inputs[0](), b=inputs[1](), c=kinds[p._operator])
    else:
        row(k.COMPARE, a=inputs[0](), b=-1, c=kinds[p._operator], reals=t.real_list([p._constant]))


def _lower_logic(k, t, p, inputs, dims, row):
    _need(dims and all(dim == 1 for dim in dims))
    row(k.LOGIC, c={"all": k.ALL, "any": k.ANY, "not": k.NOT}[p._operator], n=len(dims),
        ints=t.int_list([source() for source in inputs]))


def _lower_where(k, t, p, inputs, dims, row):
    _need(dims == [1, p._dim, p._dim])
    row(k.WHERE, a=inputs[0](), b=inputs[1](), c=inputs[2](), n=p._dim)


def _lower_mode_select(k, t, p, inputs, dims, row):
    modes = p._slot_modes[:len(inputs) - 2]
    _need(len(inputs) >= 2 and inputs[0] and inputs[1] and dims[0] == 1 and dims[1] == p._dim)
    _need(all(type(mode) is int and abs(mode) < 2 ** 53 for mode in [p._passive_mode, *modes]))
    hold = inputs[1]()
    cases = [p._passive_mode, hold, len(modes)]
    for mode, source, dim in zip(modes, inputs[2:], dims[2:]):
        _need(source is None or dim == p._dim)
        cases += [mode, hold if source is None else source()]
    row(k.SELECT, a=inputs[0](), n=p._dim, ints=t.int_list(cases))


def _lower_clock(k, t, p, inputs, dims, row):
    _need(not inputs and p._unit in ("seconds", "steps"))
    row(k.CLOCK, c=p._unit == "seconds")


def _lower_motion(k, t, p, inputs, dims, row):
    motion, frames, columns = p._motion, p._frames, p._columns
    linear = p._interpolation == "linear"
    method = k.LINEAR if linear else k.NEAREST
    _need(dims == [1] and motion is not None and (linear or p._interpolation == "nearest"))
    _need(type(frames) is np.ndarray and frames.dtype == _FLOAT32 and frames.ndim == 2)
    _need(type(motion.fps) is float and math.isfinite(motion.fps) and motion.fps > 0)
    _need(_positive(motion.frame_count) and len(frames) == motion.frame_count)
    if type(columns) is slice:
        columns = np.arange(columns.start, columns.stop)
    if p._nearest_frames is not None and linear:
        method = k.SLERP
    elif p._nearest_frames is not None:
        # Nearest quaternion samples are looked up in the frames normalized at init.
        frames, columns = p._nearest_frames, np.arange(columns.size)
    contiguous = bool(np.all(np.diff(columns) == 1))
    base = t.frames(frames)
    row(k.MOTION, a=inputs[0](), n=columns.size, reals=t.real_list([motion.fps]), ints=t.int_list([
        motion.frame_count, p._loop, method, base, frames.shape[1], columns[0] if contiguous else -1,
        *([] if contiguous else columns),
    ]))


def _lower_history(k, t, p, inputs, dims, row):
    size = p.output_buffers[0].size
    reset = inputs[1]() if len(inputs) > 1 and inputs[1] else -1
    _need(dims[0] == p._item_size and dims[1:] in ([], [1])
          and _positive(p._item_size, p._source_buffer_size, p._sample_decimation))
    fill = p._initial_fill_value
    ring = t.adopt(p, "_ring", p._ring)
    gather = [] if p._whole_ring else [*p._slot_deltas[p._frame_of], *p._within_of]
    row(k.HISTORY, a=inputs[0](), b=reset, n=p._item_size, reals=0 if fill is None else t.real_list(fill),
        ints=t.int_list([p._source_buffer_size, p._sample_decimation, fill is not None, ring, size,
                         p._whole_ring, *gather]),
        state=t.keep_state(p, "_cursor", "_step_count", "_has_sample"))


def _lower_delay(k, t, p, inputs, dims, row):
    age = inputs[1]() if len(inputs) > 1 and inputs[1] else -1
    _need(dims[0] == p._dim and dims[1:] in ([], [0], [1]) and type(p._total_steps) is int)
    ring = t.adopt(p, "_ring", p._ring)
    row(k.DELAY, a=inputs[0](), b=age, n=p._dim,
        ints=t.int_list([p._total_steps, ring, p._prime_with_first_sample]),
        state=t.keep_state(p, "_cursor", "_primed"))


def _lower_clamp(k, t, p, inputs, dims, row):
    n = p.output_buffers[0].size
    if p._dynamic_limits:
        _need(len(dims) == 3 and dims[0] == n and dims[1] in (1, n) and dims[2] in (1, n))
        row(k.CLAMP, a=inputs[0](), b=inputs[1](), c=inputs[2](), n=n,
            ints=t.int_list([dims[1], dims[2]]))
        return
    low, high = p._min_values, p._max_values
    _need(dims == [n] and low.shape == high.shape == (n,))
    offset = t.real_list(low, high)
    # The limits may be the caller's own arrays, changed between steps.
    t.live += [(offset, low), (offset + n, high)]
    row(k.CLAMP, a=inputs[0](), b=-1, c=-1, n=n, reals=offset)


def _lower_pd(k, t, p, inputs, dims, row):
    gains = p._controller
    n = p._dof_count
    _need(p._pd_type == "position" and p._target_blend_steps == 0 and type(gains) is _PDController)
    slots = (p._kps_input_slot, p._kds_input_slot)
    _need(len(dims) >= 3 and all(dim == n for dim in dims))
    offsets = [t.adopt(p, "_target_dof_pos", p._target_dof_pos)]
    for name, slot in zip(("_kps", "_kds"), slots):
        array = getattr(gains, name)
        # The gains of a signal are kept where the substep view reads them.
        offsets.append(t.adopt([array], 0, array) if slot is None else t.adopt(gains, name, array))
    offsets += [-1 if slot is None else inputs[slot]() for slot in slots]
    tau_ff = getattr(p, "_tau_ff", None)
    tau_ff_slot = getattr(p, "_tau_ff_input_slot", None)
    offsets.append(-1 if tau_ff is None else t.adopt(p, "_tau_ff", tau_ff))
    offsets.append(-1 if tau_ff_slot is None else inputs[tau_ff_slot]())
    row(k.PD, a=inputs[0](), b=inputs[1](), c=inputs[2](), n=n, ints=t.int_list(offsets),
        reals=t.real_list(gains._effort_min64, gains._effort_max64))


def _lower_reorder(k, t, p, inputs, dims, row):
    _need(dims == [p._input_dim])
    row(k.GATHER, n=p._indices.size, ints=t.int_list(p._indices + inputs[0]()))


def _lower_mux(k, t, p, inputs, dims, row):
    _need(inputs and len(inputs) == len(p._offsets) and sum(dims) == p.output_buffers[0].size)
    for source, dim, offset in zip([source() for source in inputs], dims, p._offsets):
        row(k.COPY, shift=offset, a=source, n=dim)


def _lower_one_hot(k, t, p, inputs, dims, row):
    _need(dims == [1])
    row(k.ONE_HOT, a=inputs[0](), n=p.output_buffers[0].size)


def _lower_resize(k, t, p, inputs, dims, row):
    width, height, out_width, out_height = p._input_width, p._input_height, p._output_width, p._output_height
    _need(dims == [width * height * p._channels])
    if width == out_width and height == out_height and not p._flip_x and not p._flip_y:
        row(k.COPY, a=inputs[0](), n=dims[0])
        return
    row(k.RESIZE, a=inputs[0](), reals=t.real_list(p._wx, p._wy), ints=t.int_list([
        p._channels, p._layout == "chw", width, height, out_width, out_height,
        *p._x0, *p._x1, *p._y0, *p._y1,
    ]))


def _lower_rule_index(k, t, p, inputs, dims, row):
    _need(dims == [p._input_dim])
    kinds = {"gt": k.GT, "gte": k.GTE, "lt": k.LT, "lte": k.LTE, "eq": k.EQ, "ne": k.NE}
    values = [value for value, _ in p._rules] + [p._default_value]

    def tokens(condition):
        if condition[0] == "leaf":
            _, index, operator, expected = condition
            values.append(expected)
            return [kinds[operator], index, len(values) - 1]
        _need(len(condition[1]) < 32)
        nested = [token for item in condition[1] for token in tokens(item)]
        return [*nested, k.EVERY if condition[0] == "all" else k.SOME, len(condition[1])]

    def depth(condition):
        if condition[0] == "leaf":
            return 1
        return max(position + depth(item) for position, item in enumerate(condition[1]))

    _need(all(depth(condition) < 60 for _, condition in p._rules))
    rules = [tokens(condition) for _, condition in p._rules]
    row(k.RULE, a=inputs[0](), n=dims[0], reals=t.real_list(values),
        ints=t.int_list([len(rules), *(token for rule in rules for token in (len(rule), *rule))]))


def _lower_phase_clock(k, t, p, inputs, dims, row):
    _need(dims == [1] and p._period_steps > 0)
    row(k.PHASE_CLOCK, a=inputs[0](), n=2, reals=t.real_list([float(p._period_steps)]))


def _lower_signal_filter(k, t, p, inputs, dims, row):
    _need(p._kind == "ema" and dims == [p._input_dim] and p._input_dim > 0)
    row(k.EMA_FILTER, a=inputs[0](), n=p._input_dim, reals=t.real_list([float(p._alpha)]),
        state=t.keep_state(p, "_has_previous"))


def _lower_sample_hold(k, t, p, inputs, dims, row):
    _need(dims == [p._input_dim] and p._input_dim > 0 and p._every > 0)
    row(k.SAMPLE_HOLD, a=inputs[0](), n=p._input_dim, ints=t.int_list([int(p._every)]),
        state=t.keep_state(p, "_phase"))


_LOWERINGS = {
    MathProcessor: _lower_scalar_math, VectorMathProcessor: _lower_vector_math,
    SignalMathProcessor: _lower_signal_math, SpatialMathProcessor: _lower_spatial,
    CompareProcessor: _lower_compare, LogicProcessor: _lower_logic, WhereProcessor: _lower_where,
    ModeSelectProcessor: _lower_mode_select, ClockProcessor: _lower_clock,
    PhaseClockProcessor: _lower_phase_clock, SignalFilterProcessor: _lower_signal_filter,
    SampleHoldProcessor: _lower_sample_hold,
    MotionSampleProcessor: _lower_motion, HistoryProcessor: _lower_history,
    DelayProcessor: _lower_delay, ClampProcessor: _lower_clamp, PDProcessor: _lower_pd,
    ReorderProcessor: _lower_reorder, MuxProcessor: _lower_mux, OneHotProcessor: _lower_one_hot,
    ResizeProcessor: _lower_resize, RuleIndexProcessor: _lower_rule_index,
}
_ORIGINAL = {cls: cls.compute for cls in (ObservationProcessor, *_LOWERINGS)}
_ORIGINAL_SELECTOR = (ModeSelectProcessor.selected_slot, ModeSelectProcessor.compute_selected)


def _original(cls):
    if cls not in _ORIGINAL or vars(cls).get("compute") is not _ORIGINAL[cls]:
        return False
    if cls is ModeSelectProcessor:
        selected_slot, compute_selected = _ORIGINAL_SELECTOR
        return (vars(cls).get("selected_slot") is selected_slot
                and vars(cls).get("compute_selected") is compute_selected)
    return True


def _overridden(processor):
    """Whether an instance replaced a method the lowering (or ``_run_entry``) calls."""
    if "compute" in vars(processor):
        return True
    return type(processor) is ModeSelectProcessor and (
        "selected_slot" in vars(processor) or "compute_selected" in vars(processor)
    )


def _lower_rows(k, t, processor, links, inputs):
    """The rows of one node, or ``None`` when it stays with its processor."""
    cls = type(processor)
    if cls not in _ORIGINAL or not _original(cls) or _overridden(processor):
        return None
    if cls is ObservationProcessor:
        return [] if not links else None  # Filled from outside, its compute does nothing.
    buffers = processor.output_buffers
    if len(buffers) != 1 or not _is_signal(buffers[0]):
        return None
    sources, dims = [None] * len(inputs), [0] * len(inputs)
    for source, slot, target in links:
        buffer = source.output_buffers[slot]
        if not _is_signal(buffer):
            return None
        sources[target] = partial(t.source, source, slot)
        dims[target] = buffer.size
    if None in sources and cls not in (ModeSelectProcessor, DelayProcessor):
        return None
    rows = []

    def row(op, *, shift=0, a=0, b=0, c=0, n=1, ints=0, reals=0, state=0):
        rows.append((op, shift, a, b, c, n, ints, reals, state))

    try:
        _LOWERINGS[cls](k, t, processor, sources, dims, row)
    except _Rejected:
        return None
    return rows


def _lower(k, t, number, step):
    """Append the rows of node ``number`` of a unit. ``False`` when it stays with its processor."""
    _, _, processor, links, inputs = step
    rows = _lower_rows(k, t, processor, links, inputs)
    if rows is None:
        return False
    if type(processor) is ObservationProcessor:
        return True
    out = t.output(processor)
    t.rows += [(op, number, out + shift, a, b, c, n, ints, reals, state)
               for op, shift, a, b, c, n, ints, reals, state in rows]
    return True


def _lower_branching(k, t, branching, new_group):
    """Lower a selector and its on-demand branches, or ``None`` to keep the Python item.

    The selector first stores the input offset it picked in a scratch state slot; every branch
    sits behind a guard row that skips it unless its output offset was picked, so an unselected
    branch's rows never run; a final row copies the picked offset (zeros for passive).
    A skipped branch leaves its processor's output buffer untouched, exactly like
    :func:`botlab._runtime._executor._run_entry`."""
    selector_step = branching.step
    selector = selector_step[2]
    links = branching.links
    branches = branching.branches
    inputs = selector_step[4]
    if type(selector) is not ModeSelectProcessor or not _original(ModeSelectProcessor):
        return None
    if _overridden(selector) or getattr(selector, "uses_frame", False):
        return None
    buffers = selector.output_buffers
    if len(buffers) != 1 or not _is_signal(buffers[0]) or buffers[0].size != selector._dim:
        return None
    n_slots = len(inputs)
    if n_slots < 2:
        return None
    link_info = {}
    for source, source_slot, target in links:
        source_outputs = source.output_buffers
        if not 0 <= source_slot < len(source_outputs):
            return None
        buffer = source_outputs[source_slot]
        if not _is_signal(buffer) or not 0 <= target < n_slots:
            return None
        link_info[target] = (source, source_slot, buffer.size)
    present, dims = [False] * n_slots, [0] * n_slots
    branch_slots = {}
    branch_order = []
    for slot, (branch_step, source, source_slot) in branches.items():
        if not 0 <= slot < n_slots or source is not branch_step[2] or source_slot != 0:
            return None
        if slot in link_info:
            return None
        outputs = source.output_buffers
        if not outputs or not _is_signal(outputs[0]):
            return None
        present[slot], dims[slot] = True, outputs[0].size
        branch_slots[slot] = source
        if all(known[1] is not source for known in branch_order):
            branch_order.append((branch_step, source))
    for slot, (_source, _source_slot, size) in link_info.items():
        if slot in branches:
            return None
        present[slot], dims[slot] = True, size
    if not (present[0] and present[1]) or dims[0] != 1 or dims[1] != selector._dim:
        return None
    modes = selector._slot_modes[:n_slots - 2]
    if not all(type(mode) is int and abs(mode) < 2 ** 53
               for mode in [selector._passive_mode, *modes]):
        return None
    if any(present[slot] and dims[slot] != selector._dim for slot in range(2, n_slots)):
        return None
    branch_rows = {}
    for branch_step, source in branch_order:
        rows = _lower_rows(k, t, source, branch_step[3], branch_step[4])
        if rows is None:
            return None
        branch_rows[id(source)] = rows
    branch_out = {id(source): t.output(source) for _step, source in branch_order}
    selector_out = t.output(selector)
    offsets = [None] * n_slots
    for slot in range(n_slots):
        if slot in branch_slots:
            offsets[slot] = branch_out[id(branch_slots[slot])]
        elif slot in link_info:
            source, source_slot, _size = link_info[slot]
            offsets[slot] = t.source(source, source_slot)
    hold = offsets[1]
    cases = [selector._passive_mode, hold, len(modes)]
    for index, mode in enumerate(modes):
        slot = index + 2
        source = offsets[slot] if present[slot] else None
        cases += [mode, hold if source is None else source]
    cases_at = t.int_list(cases)
    scratch = t.scratch_state()
    decision_group = new_group()
    branch_groups = {id(source): new_group() for _step, source in branch_order}
    base = len(t.rows)
    rows = [(k.DECIDE, decision_group, 0, offsets[0], 0, 0, 1, cases_at, 0, scratch)]
    emitted = []
    for branch_step, source in branch_order:
        group = branch_groups[id(source)]
        expected = branch_out[id(source)]
        guard = len(rows)
        rows.append((k.GUARD, group, 0, expected, 0, 0, 1, 0, 0, scratch))
        for op, shift, a, b, c, n, ints, reals, state in branch_rows[id(source)]:
            rows.append((op, group, expected + shift, a, b, c, n, ints, reals, state))
        resume = base + len(rows)
        rows[guard] = (k.GUARD, group, 0, expected, resume, 0, 1, 0, 0, scratch)
        emitted.append((group, branch_step, resume))
    rows.append((k.EMIT, decision_group, selector_out, 0, 0, 0, selector._dim, 0, 0, scratch))
    t.rows.extend(rows)
    return {"decision_group": decision_group, "branches": emitted}


def _is_signal(buffer):
    return type(buffer) is np.ndarray and buffer.dtype == _FLOAT32 and buffer.ndim == 1 and buffer.size > 0


def _is_held(processor):
    return getattr(processor, "_constant_hold", False)


class TapeUnit:
    """A stretch of consecutive nodes run by one call of the compiled loop."""

    def __init__(self, k, t, items, run_step):
        self._run_step = run_step
        self.members = []
        seen = set()
        for item in items:
            for member in ((item,) if type(item) is tuple else item.members):
                if id(member[2]) not in seen:
                    seen.add(id(member[2]))
                    self.members.append(member)
        t.start_unit(self.members)
        begin = len(t.rows)
        self._actions = {}
        groups = iter(range(1 << 60))

        def new_group():
            return next(groups)

        # The action table is separate from ``members``: a lowered branch's rows belong to the
        # branch step, the selector's decision and output rows to the selector item.
        for item in items:
            if type(item) is tuple:
                number = new_group()
                if not _lower(k, t, number, item):
                    raise RuntimeError(f"[botlab] node {item[0]!r} changed while its plan was compiled")
                self._actions[number] = ("step", item, len(t.rows))
            else:
                layout = _lower_branching(k, t, item, new_group)
                if layout is None:
                    raise RuntimeError(f"[botlab] node {item.step[0]!r} changed while its plan was compiled")
                end = len(t.rows)
                self._actions[layout["decision_group"]] = ("entry", item, end)
                for group, branch_step, resume in layout["branches"]:
                    self._actions[group] = ("step", branch_step, resume)
        self._range = (begin, len(t.rows))
        reads = list(t.reads.values())
        # Held constants keep one buffer; everything else is read afresh every step.
        self._held = [read for read in reads if _is_held(read[0])]
        self._live = [read for read in reads if not _is_held(read[0])]
        self._limits, self._borrowed = t.live, list(t.borrowed)
        self._state_range = slice(t.state_begin, t.state_size)
        self._classes = {type(member[2]) for member in self.members}
        self.recheck()

    def bind(self, run, code, *tables, undo=None):
        ints, reals, _table, values, state = tables
        self._run, self._code, self._tables = run, code, tables
        #: The loop's own block: where the observation program writes what it feeds this unit.
        self.values = values
        self._state_base = self._state_range.start
        self._state = state[self._state_range]
        self._limits = [(reals[offset:offset + array.size], array) for offset, array in self._limits]
        # The counters the kernel counts with are the processors' own from here on.
        for processor, names, offset in self._borrowed:
            counters, place = processor._counters, state[offset:offset + len(names)]
            if undo is not None:
                # A reduced program's table: the counts go back to the enclosing one on exit.
                undo(counters, "array", counters.array, place)
            counters.bind(place)
        self._numbers = self._code[:, 1].tolist()  # the member of every row, as a Python list
        # Read afresh every step (``_live``, (processor, slot, offset, length)) and copied in
        # one call per contiguous stretch (``_copies``); what the observation program writes
        # itself (``_fed``) is copied by no one.
        self._fed = []
        self._plan()
        for read in self._live:
            if type(read[0]) is ObservationProcessor:
                unit = weakref.ref(self)
                entries = _READERS.setdefault(read[0], [])
                if not any(entry[0] is unit and entry[1] == read[1] for entry in entries):
                    entries.append((unit, *read[1:]))
        # Each part of the block is contiguous: ``start_unit`` reserves the held reads last.
        if self._held:
            first, last = self._held[0], self._held[-1]
            self._held_block = values[first[2]:last[2] + last[3]]
            self._held = [(processor, slot) for processor, slot, *_ in self._held]
            self._held_buffers = None  # nothing copied in yet

    def _plan(self):
        """What is copied in at every run: ``_live`` in stretches of neighbouring places."""
        live = self._live
        self._lengths = [read[3] for read in live]
        self._live_slots = tuple((read[0], read[1]) for read in live)
        self._fed_checks = tuple((read[0], read[1], read[4]) for read in self._fed)
        self._copies = []
        begin = 0
        while begin < len(live):
            end = begin
            while (end + 1 < len(live)
                   and live[end + 1][2] == live[end][2] + live[end][3]):
                end += 1
            first, last = live[begin], live[end]
            self._copies.append((begin, end + 1, self.values[first[2]:last[2] + last[3]]))
            begin = end + 1

    def feed(self, processor, slot, view, program):
        """The observation program ``program`` writes this unit's place for ``processor``'s buffer
        ``slot`` itself from now on: the place is ``(offset, length)``, or ``None`` if the unit
        does not read it. The unit keeps the program alive as long as it is fed by it, and
        checks every step that the processor still holds ``view`` as that buffer."""
        for read in self._fed:
            if read[0] is processor and read[1] == slot:
                return read[2], read[3]
        for read in self._live:
            if read[0] is processor and read[1] == slot:
                self._live.remove(read)
                self._fed.append((*read, view, program))
                self._plan()
                return read[2], read[3]
        return None

    def unfeed(self, processor, slot, program=None):
        """The program no longer writes that place: the buffer is copied in again."""
        for read in self._fed:
            if read[0] is processor and read[1] == slot and (program is None or read[5] is program):
                self._fed.remove(read)
                self._live.append(read[:4])
                self._live.sort(key=lambda read: read[2])
                self._plan()
                return

    def without_observations(self, needed):
        """Share the compiled tables when only passive, unlinked sources disappear."""
        unit = copy(self)
        unit.members = [m for m in self.members if id(m[2]) in needed]
        if not unit.members:
            return None
        unit.recheck()
        unit.drop_holds()
        return unit

    def recheck(self):
        """Look for a replaced ``compute`` again at the next step (after compiling and every
        reset): ``_replaced`` is unknown (None) until a step asks."""
        self._replaced, self._checked = None, False

    def _look(self):
        """Whether a member replaced its ``compute``, and whether its class still has the one the
        rows were lowered from: settled once, and again after the next ``recheck``."""
        self._replaced = (any(_overridden(member[2]) for member in self.members)
                          or not all(map(_original, self._classes)))
        self._checked = True

    def drop_holds(self):
        """The executor stopped holding these constants: copy them in again at the next run."""
        self._held_buffers = None

    def run(self, frame):
        """Compute every member. ``False``, with nothing done, when the executor has to do it."""
        if self._replaced is None:
            self._look()
        if self._replaced:
            return False
        for processor, slot, view in self._fed_checks:
            if processor.output_buffers[slot] is not view:
                # Something handed the processor another buffer without a fill (a replay driving
                # the executor directly): the program no longer writes this place. Python runs
                # the stretch from here; the next fill builds the program again around it.
                return False
        live_slots = self._live_slots
        if live_slots:
            buffers = [processor.output_buffers[slot] for processor, slot in live_slots]
            if [len(b) for b in buffers] != self._lengths or not self._copy_in(buffers, self._copies):
                return False
        held = self._held
        if held:
            buffers = [processor.output_buffers[slot] for processor, slot in held]
            # A held constant keeps its buffer until a reset or a replay's set_data
            # hands it another: only then is its part of the block written again.
            if self._held_buffers is None or any(map(is_not, buffers, self._held_buffers)):
                if not self._copy_in(buffers, ((0, len(buffers), self._held_block),)):
                    return False
                self._held_buffers = buffers
        for view, limits in self._limits:
            view[:] = limits
        time, index = (math.nan, math.nan) if frame is None else (float(frame.time), float(frame.index))
        begin, end = self._range
        tables, run, actions, numbers = self._tables, self._run, self._actions, self._numbers
        stopped = run(self._code, begin, end, *tables, time, index)
        # The processor of this row's step decides: it raises, or computes what the loop would not.
        while stopped >= 0:
            kind, target, begin = actions[numbers[stopped]]
            if kind == "step":
                self._run_step(target, frame)
            else:
                target.run(frame)
            stopped = run(self._code, begin, end, *tables, time, index)
        return True

    @staticmethod
    def _copy_in(buffers, copies):
        try:
            for begin, end, block in copies:
                np.concatenate(buffers[begin:end], out=block, casting="no")
        except (TypeError, ValueError):  # Not one-dimensional float32: the processors decide.
            return False
        return True


def _is_branching(item):
    return type(item) is not tuple and hasattr(item, "branches") and hasattr(item, "step")


def build_program(steps, run_step, undo=None):
    """The schedule as plain steps and :class:`TapeUnit` stretches, or ``None`` when there are none.

    A selector with its on-demand branches (``PlanExecutor._Branching``) is lowered into the
    same rows as the steps around it when the selector and every branch can be; otherwise it
    is kept as it is and runs by Python between the stretches."""
    k = kernel() if ENABLED else None
    if k is None:
        return None
    program, stretch = [], []
    nodes = 0
    trial, t = _Trial(), _Tables()

    def close():
        nonlocal nodes
        if nodes >= MIN_NODES:
            program.append(TapeUnit(k, t, list(stretch), run_step))
        else:
            program.extend(stretch)
        stretch.clear()
        nodes = 0

    for step in steps:
        if type(step) is tuple:
            if _lower(k, trial, 0, step):
                stretch.append(step)
                nodes += 1
                continue
        elif _is_branching(step):
            if _lower_branching(k, trial, step, lambda: 0) is not None:
                stretch.append(step)
                nodes += len(step.members)
                continue
        close()
        program.append(step)
    close()
    units = [item for item in program if type(item) is TapeUnit]
    if not units:
        return None
    tables = t.bind(undo)
    for unit in units:
        unit.bind(k.run, *tables, undo=undo)
    return program


def compile_kernels():
    """Fill Numba's cache with every compiled function of this package. False without Numba."""
    if kernel() is None:
        return False
    from . import _observe_kernel  # noqa: F401  (compiled as it is imported)

    return True


if __name__ == "__main__":
    # Ahead of the first controller: none compiles anything as it starts.
    raise SystemExit(0 if compile_kernels() else "the compiled loop needs Numba: pip install 'botlab-python[fast]'")
