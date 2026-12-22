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
from functools import partial
from operator import is_not

import numpy as np

from ._observations import ObservationProcessor
from ._processors._math import (
    ClampProcessor,
    ClockProcessor,
    MathProcessor,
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
    ResizeProcessor,
    WhereProcessor,
)
from ._processors._pd import PDProcessor, _PDController
from ._processors._temporal import DelayProcessor, HistoryProcessor

#: Switch for the compiled loop (tests turn it off to get the other paths).
ENABLED = True

#: The fewest nodes in a row worth one call of the loop.
MIN_NODES = 2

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
        for held in (False, True):
            for member in members:
                for processor, slot, _ in member[3]:
                    key = (id(processor), slot)
                    if (key not in self.reads and id(processor) not in inside
                            and id(processor) not in self._outputs and _is_held(processor) == held):
                        length = len(processor.output_buffers[slot])
                        self.reads[key] = (processor, slot, self._reserve(length), length)
        self.live = []  # (offset in reals, the array to copy there before every call)
        self.borrowed = []  # (processor, attribute names), in the order of the state table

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
        buffers = processor.output_buffers
        self._outputs[id(processor)] = offset = self.adopt(buffers, 0, buffers[0])
        return offset

    def source(self, processor, slot):
        """Where an input is read."""
        if id(processor) in self._outputs:
            return self._outputs[id(processor)]
        return self.reads[id(processor), slot][2]

    def keep_state(self, processor, *names):
        """Counters live on the processor, where ``reset`` finds them. The loop borrows them per call."""
        offset, self.state_size = self.state_size, self.state_size + len(names)
        self.borrowed.append((processor, names))
        return offset

    def bind(self):
        """Allocate everything and move the adopted arrays: ``(code, ints, reals, table, values, state)``."""
        values = np.zeros(self.size, dtype=np.float32)
        for holder, name, array, offset in self._adopted:
            view = values[offset:offset + array.size]
            view[:] = array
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
    _need(dims == [p._item_size] and _positive(p._item_size, p._source_buffer_size, p._sample_decimation))
    fill = p._initial_fill_value
    ring = t.adopt(p, "_ring", p._ring)
    gather = [] if p._whole_ring else [*p._slot_deltas[p._frame_of], *p._within_of]
    row(k.HISTORY, a=inputs[0](), n=p._item_size, reals=0 if fill is None else t.real_list(fill),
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
    low, high = p._min_values, p._max_values
    _need(dims == [n] and low.shape == high.shape == (n,))
    offset = t.real_list(low, high)
    # The limits may be the caller's own arrays, changed between steps.
    t.live += [(offset, low), (offset + n, high)]
    row(k.CLAMP, a=inputs[0](), n=n, reals=offset)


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


_LOWERINGS = {
    MathProcessor: _lower_scalar_math, VectorMathProcessor: _lower_vector_math,
    SignalMathProcessor: _lower_signal_math, SpatialMathProcessor: _lower_spatial,
    CompareProcessor: _lower_compare, LogicProcessor: _lower_logic, WhereProcessor: _lower_where,
    ModeSelectProcessor: _lower_mode_select, ClockProcessor: _lower_clock,
    MotionSampleProcessor: _lower_motion, HistoryProcessor: _lower_history,
    DelayProcessor: _lower_delay, ClampProcessor: _lower_clamp, PDProcessor: _lower_pd,
    ReorderProcessor: _lower_reorder, MuxProcessor: _lower_mux, OneHotProcessor: _lower_one_hot,
    ResizeProcessor: _lower_resize, RuleIndexProcessor: _lower_rule_index,
}
_ORIGINAL = {cls: cls.compute for cls in (ObservationProcessor, *_LOWERINGS)}


def _original(cls):
    return vars(cls).get("compute") is _ORIGINAL[cls]


def _lower(k, t, number, step):
    """Append the rows of node ``number`` of a unit. ``False`` when it stays with its processor."""
    _, _, processor, links, inputs = step
    cls = type(processor)
    if cls not in _ORIGINAL or not _original(cls) or "compute" in vars(processor):
        return False
    if cls is ObservationProcessor:
        return not links  # Filled from outside, its compute does nothing.
    buffers = processor.output_buffers
    if len(buffers) != 1 or not _is_signal(buffers[0]):
        return False
    sources, dims = [None] * len(inputs), [0] * len(inputs)
    for source, slot, target in links:
        buffer = source.output_buffers[slot]
        if not _is_signal(buffer):
            return False
        sources[target] = partial(t.source, source, slot)
        dims[target] = buffer.size
    if None in sources and cls not in (ModeSelectProcessor, DelayProcessor):
        return False
    rows = []

    def row(op, *, shift=0, a=0, b=0, c=0, n=1, ints=0, reals=0, state=0):
        rows.append((op, number, shift, a, b, c, n, ints, reals, state))

    try:
        _LOWERINGS[cls](k, t, processor, sources, dims, row)
    except _Rejected:
        return False
    out = t.output(processor)
    t.rows += [(op, member, out + shift, *rest) for op, member, shift, *rest in rows]
    return True


def _is_signal(buffer):
    return type(buffer) is np.ndarray and buffer.dtype == _FLOAT32 and buffer.ndim == 1 and buffer.size > 0


def _is_held(processor):
    return getattr(processor, "_constant_hold", False)


class TapeUnit:
    """A stretch of consecutive nodes run by one call of the compiled loop."""

    def __init__(self, k, t, members, run_step):
        self.members = members
        self._run_step = run_step
        t.start_unit(members)
        begin = len(t.rows)
        for number, member in enumerate(members):
            if not _lower(k, t, number, member):
                raise RuntimeError(f"[botlab] node {member[0]!r} changed while its plan was compiled")
        self._range = (begin, len(t.rows))
        reads = list(t.reads.values())
        # Held constants keep one buffer; everything else is read afresh every step.
        self._held = [read for read in reads if _is_held(read[0])]
        self._live = [read for read in reads if not _is_held(read[0])]
        self._limits, self._borrowed = t.live, t.borrowed
        size = sum(len(names) for _, names in self._borrowed)
        self._state = slice(t.state_size - size, t.state_size)
        self._classes = {type(member[2]) for member in members}
        self.recheck()

    def bind(self, run, code, *tables):
        ints, reals, _table, values, state = tables
        self._run, self._code, self._tables = run, code, tables
        self._state = state[self._state]
        self._limits = [(reals[offset:offset + array.size], array) for offset, array in self._limits]
        # Each part of the block is contiguous: ``start_unit`` reserves the held reads last.
        if self._live:
            first, last = self._live[0], self._live[-1]
            self._block = values[first[2]:last[2] + last[3]]
            self._lengths = [length for *_, length in self._live]
            self._live = [(processor, slot) for processor, slot, *_ in self._live]
        if self._held:
            first, last = self._held[0], self._held[-1]
            self._held_block = values[first[2]:last[2] + last[3]]
            self._held = [(processor, slot) for processor, slot, *_ in self._held]
            self._held_buffers = None  # nothing copied in yet

    def recheck(self):
        """Look for a replaced ``compute`` again at the next step (after compiling and every reset)."""
        self._checked = False

    def drop_holds(self):
        """The executor stopped holding these constants: copy them in again at the next run."""
        self._held_buffers = None

    def _intact(self):
        if not self._checked:
            self._replaced = any("compute" in vars(member[2]) for member in self.members)
            self._checked = True
        return not self._replaced and all(map(_original, self._classes))

    def run(self, frame):
        """Compute every member. ``False``, with nothing done, when the executor has to do it."""
        if not self._intact():
            return False
        if self._live:
            buffers = [processor.output_buffers[slot] for processor, slot in self._live]
            if list(map(len, buffers)) != self._lengths or not self._copy_in(buffers, self._block):
                return False
        if self._held:
            buffers = [processor.output_buffers[slot] for processor, slot in self._held]
            # A held constant keeps its buffer until a reset or a replay's set_data
            # hands it another: only then is its part of the block written again.
            if self._held_buffers is None or any(map(is_not, buffers, self._held_buffers)):
                if not self._copy_in(buffers, self._held_block):
                    return False
                self._held_buffers = buffers
        for view, limits in self._limits:
            view[:] = limits
        time, index = (math.nan, math.nan) if frame is None else (float(frame.time), float(frame.index))
        begin, end = self._range
        while begin < end:
            if self._borrowed:
                self._state[:] = [getattr(processor, name) for processor, names in self._borrowed for name in names]
            stopped = self._run(self._code, begin, end, *self._tables, time, index)
            if self._borrowed:
                self._return_state()
            if stopped < 0:
                break
            # The processor of this node decides: it raises, or computes what the loop would not.
            number = self._code[stopped, 1]
            self._run_step(self.members[number], frame)
            begin = self._first_row_after(number)
        return True

    @staticmethod
    def _copy_in(buffers, block):
        try:
            np.concatenate(buffers, out=block, casting="no")
        except (TypeError, ValueError):  # Not one-dimensional float32: the processors decide.
            return False
        return True

    def _return_state(self):
        values = iter(self._state.tolist())
        for processor, names in self._borrowed:
            for name in names:
                value = next(values)
                setattr(processor, name, bool(value) if name in _FLAGS else value)

    def _first_row_after(self, number):
        begin, end = self._range
        return begin + int(np.searchsorted(self._code[begin:end, 1], number, side="right"))


_FLAGS = ("_has_sample", "_primed")


def build_program(steps, run_step):
    """The schedule as plain steps and :class:`TapeUnit` stretches, or ``None`` when there are none.

    An item that is not a step (a selector with its on-demand branches,
    ``PlanExecutor._Branching``) is kept as it is: it runs by Python between the
    stretches, which keeps a branch's inputs ahead of it and its readers after."""
    k = kernel() if ENABLED else None
    if k is None:
        return None
    program, stretch = [], []
    trial, t = _Trial(), _Tables()

    def close():
        if len(stretch) >= MIN_NODES:
            program.append(TapeUnit(k, t, list(stretch), run_step))
        else:
            program.extend(stretch)
        stretch.clear()

    for step in steps:
        if type(step) is tuple and _lower(k, trial, 0, step):
            stretch.append(step)
        else:
            close()
            program.append(step)
    close()
    units = [item for item in program if type(item) is TapeUnit]
    if not units:
        return None
    tables = t.bind()
    for unit in units:
        unit.bind(k.run, *tables)
    return program


if __name__ == "__main__":
    # Compile the loop into Numba's cache ahead of the first controller.
    raise SystemExit(0 if kernel() else "the compiled loop needs Numba: pip install 'botlab-python[fast]'")
