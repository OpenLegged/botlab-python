"""Batched execution of same-kind plan nodes for the local executor.

A compiled plan lists its nodes one by one, and a graph that samples a motion
for dozens of time offsets or selects one of several references per joint group
holds hundreds of identical small nodes. Run one at a time, each costs a Python
call, input checks and a handful of tiny NumPy calls. This module groups
nodes of the same kind that sit on the same dependency level (so none of them
reads another) and runs each group as one *unit*: the inputs are gathered
once, one vectorized computation covers every member, and the results land in
the members' own output buffers.

The contract with the per-node processors is bit-for-bit equality and the same
errors: a unit only takes the step when every member passes its checks. On
anything it does not handle (a non-finite input, a changed buffer length, a
processor whose ``compute`` was replaced) it reports so, and the executor runs
everything not yet done node by node in schedule order, which raises exactly the
error, from the node, that the per-node executor raises first.

Outputs of grouped nodes become views of one float32 arena, so a later group
can read a whole set of them with one fancy index instead of collecting
hundreds of buffers. The processors keep their ``output_buffers`` lists; only the
array behind a slot is replaced by an equal-length view.

Only the local executor without a registered plan kernel runs units. ``available_metrics``
schedules, traces (``execution_data``) and kernel-run plans keep the per-node path.
"""

import heapq
import math

import numpy as np

from ._observations import ObservationProcessor
from ._processors._math import MathProcessor, SpatialMathProcessor, VectorMathProcessor
from ._processors._modes import ModeSelectProcessor
from ._processors._modes_common import _trunc
from ._processors._motion_reference import MotionSampleProcessor
from ._processors._parts import CompareProcessor, WhereProcessor

#: Switch for the whole mechanism (tests turn it off to get the per-node reference).
ENABLED = True

#: Smallest group worth a vectorized pass; smaller sets stay on the per-node path.
MIN_GROUP = 4

#: Decision plans cached per row-select unit before it stops remembering new ones.
_PLAN_CACHE_LIMIT = 256

_SPATIAL_BATCH_OPERATIONS = (
    "quat_multiply", "quat_inverse", "quat_rotate", "quat_rotate_inverse", "quat_to_matrix",
    "quat_to_rotation6d", "quat_to_tangent_normal", "relative_position", "relative_quaternion",
)


class _Arena:
    """One float32 array the outputs of grouped nodes are carved from."""

    def __init__(self, undo=None):
        self._undo = undo
        self.size = 0
        self.data = None
        self._views = {}

    def reserve(self, length):
        offset = self.size
        self.size += length
        return offset

    def allocate(self):
        self.data = np.zeros(self.size, dtype=np.float32)

    def view(self, offset, length):
        return self.data[offset:offset + length]

    def bind_output(self, buffers, view, offset):
        if self._undo is not None:
            view[:] = buffers[0]
            self._undo(buffers, 0, buffers[0], view)
        buffers[0] = view
        self._views[id(view)] = (offset, view)

    def offset_of(self, buffer):
        """The arena offset of ``buffer`` when it is a view handed out here."""
        entry = self._views.get(id(buffer))
        if entry is None or entry[1] is not buffer:
            return None
        return entry[0]


class _Unit:
    """One group of nodes run together. Subclasses fill ``_run``."""

    def __init__(self, members):
        self.members = members
        processors = [member[2] for member in members]
        self._class = type(processors[0])
        self._compute = self._class.compute
        self._dicts = [vars(processor) for processor in processors]

    def recheck(self):
        """Grouped nodes look for a replaced ``compute`` at every step."""

    def _intact(self):
        if self._class.compute is not self._compute:
            return False
        for attributes in self._dicts:
            if "compute" in attributes:
                return False
        return True

    def run(self, _frame=None):
        """Compute every member; ``False`` when the executor must run them one by one."""
        return self._intact() and self._run()

    def reserve(self, arena):
        pass

    def bind(self, arena):
        pass

    def prepare(self, arena):
        pass

    def _set_outputs(self, arena, outputs):
        """Hand each member ``(offset, length)`` of the arena as its output buffer."""
        for member, (offset, length) in zip(self.members, outputs):
            view = arena.view(offset, length)
            arena.bind_output(member[2].output_buffers, view, offset)


def _single_output(processor):
    return len(processor.output_buffers) == 1 and type(processor.output_buffers[0]) is np.ndarray \
        and processor.output_buffers[0].dtype == np.float32 and processor.output_buffers[0].ndim == 1


# ---------------------------------------------------------------------------
# Passive observation sources
# ---------------------------------------------------------------------------


class _PassiveUnit(_Unit):
    """Observation nodes: the snapshot producer fills their buffers, their ``compute`` does nothing.

    The unit stands in for all of them and only checks that none was given a ``compute`` of its own.
    """

    def _run(self):
        return True


class _PassiveFactory:
    unit = _PassiveUnit
    min_size = 1

    @staticmethod
    def signature(step):
        _, _, processor, links, _ = step
        if (
            type(processor) is not ObservationProcessor or "compute" in vars(processor) or links
            or ObservationProcessor.compute is not _ORIGINAL_OBSERVATION_COMPUTE
            or getattr(processor, "uses_frame", False)
        ):
            return None
        return ()


_ORIGINAL_OBSERVATION_COMPUTE = ObservationProcessor.compute


# ---------------------------------------------------------------------------
# Motion sampling
# ---------------------------------------------------------------------------


class _MotionUnit(_Unit):
    """Nearest-frame motion sampling for many nodes at once.

    Each node reads one row of its channel at a frame index derived from a time
    signal. The index arithmetic is the processor's own, once per distinct time
    signal; the rows of all nodes with the same width are one ``take`` on a table
    holding every distinct channel selection side by side.
    """

    def __init__(self, members):
        super().__init__(members)
        processors = [member[2] for member in members]
        self._keys = []
        key_of = {}
        key_index = []
        selections = {}
        selection_of = []
        for member, processor in zip(members, processors):
            source, slot, _ = member[3][0]
            loop = processor._loop
            key = (id(source), slot, processor._motion.fps, processor._motion.frame_count, loop)
            if key not in key_of:
                key_of[key] = len(self._keys)
                self._keys.append((source, slot, processor._motion, loop))
            key_index.append(key_of[key])
            columns = processor._columns
            span = (columns.start, columns.stop) if type(columns) is slice else tuple(columns.tolist())
            quaternion = processor._nearest_frames is not None
            frames = processor._frames
            selection = ((frames.ctypes.data, frames.shape, frames.strides), span, quaternion)
            if selection not in selections:
                if quaternion:
                    table = processor._nearest_frames.astype(np.float32)
                else:
                    table = np.ascontiguousarray(processor._frames[:, columns], dtype=np.float32)
                selections[selection] = (len(selections), table)
            selection_of.append(selections[selection][0])
        self._key_values = np.zeros(len(self._keys), dtype=np.int64)
        # Without looping the frame index of every time signal is a few array operations.
        self._vector = not any(loop for _, _, _, loop in self._keys)
        self._times = _Gather([(source, slot, 0) for source, slot, _, _ in self._keys], 1)
        self._fps = np.array([motion.fps for _, _, motion, _ in self._keys], dtype=np.float64)
        self._last = np.array([motion.frame_count - 1 for _, _, motion, _ in self._keys], dtype=np.float64)
        # Nodes of one width share one table: the selections of each motion (same frame
        # count) are stacked side by side, and the motions one below the other.
        by_width = {}
        for number, (processor, key, selection) in enumerate(zip(processors, key_index, selection_of)):
            width = processor.output_buffers[0].size
            by_width.setdefault(width, []).append((number, key, selection, processor._frames.shape[0]))
        tables = {}
        for identifier, table in selections.values():
            tables[identifier] = table
        self._classes = []
        for width, entries in by_width.items():
            motions = {}
            for _, _, selection, frames in entries:
                motions.setdefault(frames, set()).add(selection)
            parts, places, base = [], {}, 0
            for frames, chosen in motions.items():
                used = sorted(chosen)
                stacked = np.stack([tables[selection] for selection in used], axis=1)
                parts.append(stacked.reshape(frames * len(used), width))
                places[frames] = (base, len(used), {selection: place for place, selection in enumerate(used)})
                base += frames * len(used)
            self._classes.append({
                "width": width,
                "table": np.ascontiguousarray(np.concatenate(parts)),
                "keys": np.array([key for _, key, _, _ in entries], dtype=np.int64),
                "strides": np.array([places[frames][1] for _, _, _, frames in entries], dtype=np.int64),
                "offsets": np.array(
                    [places[frames][0] + places[frames][2][selection] for _, _, selection, frames in entries],
                    dtype=np.int64,
                ),
                "rows": np.zeros(len(entries), dtype=np.int64),
                "numbers": [number for number, _, _, _ in entries],
            })

    def reserve(self, arena):
        for entry in self._classes:
            entry["base"] = arena.reserve(entry["width"] * len(entry["numbers"]))

    def bind(self, arena):
        for entry in self._classes:
            width = entry["width"]
            count = len(entry["numbers"])
            block = arena.view(entry["base"], width * count).reshape(count, width)
            entry["block"] = block
            for row, number in enumerate(entry["numbers"]):
                view = block[row]
                buffers = self.members[number][2].output_buffers
                arena.bind_output(buffers, view, entry["base"] + row * width)

    def prepare(self, arena):
        self._times.prepare(arena)

    def _run(self):
        values = self._key_values
        if self._vector:
            times = self._times.read()
            if times is None:
                return False
            times = times[:, 0]
            if not math.isfinite(times.sum()):
                return False
            coordinate = np.minimum(np.maximum(times * self._fps, 0.0), self._last)
            values[:] = np.minimum(np.floor(coordinate + 0.5), self._last)
            return self._take()
        try:
            for position, (source, slot, motion, loop) in enumerate(self._keys):
                buffer = source.output_buffers[slot]
                if len(buffer) != 1:
                    return False
                time_value = float(buffer[0])
                if not math.isfinite(time_value):
                    return False
                count = motion.frame_count
                if loop:
                    period = count / motion.fps
                    coordinate = (((time_value % period) + period) % period) * motion.fps
                    index = math.floor(coordinate + 0.5) % count
                else:
                    coordinate = min(max(time_value * motion.fps, 0.0), count - 1)
                    index = min(math.floor(coordinate + 0.5), count - 1)
                values[position] = index
        except (ArithmeticError, ValueError):
            return False
        return self._take()

    def _take(self):
        values = self._key_values
        for entry in self._classes:
            rows = entry["rows"]
            np.take(values, entry["keys"], out=rows, mode="clip")
            rows *= entry["strides"]
            rows += entry["offsets"]
            np.take(entry["table"], rows, axis=0, out=entry["block"], mode="clip")
        return True


class _MotionFactory:
    processor = MotionSampleProcessor
    unit = _MotionUnit

    @staticmethod
    def signature(step):
        _, _, processor, links, _ = step
        if type(processor) is not MotionSampleProcessor or "compute" in vars(processor):
            return None
        if len(links) != 1 or links[0][2] != 0 or getattr(processor, "uses_frame", False):
            return None
        motion, columns, frames = processor._motion, processor._columns, processor._frames
        if (
            processor._interpolation != "nearest" or motion is None or frames is None
            or type(frames) is not np.ndarray or frames.dtype != np.float32 or frames.ndim != 2
            or type(processor._loop) is not bool or not _single_output(processor)
            or processor.output_buffers[0].size == 0
            or type(motion.fps) is not float or type(motion.frame_count) is not int
            or MotionSampleProcessor._frame_coordinate is not _ORIGINAL_FRAME_COORDINATE
            or "_frame_coordinate" in vars(processor)
        ):
            return None
        if type(columns) is not slice and type(columns) is not np.ndarray:
            return None
        return ()


_ORIGINAL_FRAME_COORDINATE = MotionSampleProcessor._frame_coordinate


# ---------------------------------------------------------------------------
# Row selection: mode-select and where
# ---------------------------------------------------------------------------


class _SelectUnit(_Unit):
    """Nodes that copy one of several inputs (or zeros) to their output.

    Which input each node copies depends only on a few scalar signals (a mode
    code, a condition), usually shared by many nodes. The unit reads those
    scalars, and for each distinct combination builds once the index arrays that
    move every chosen row in one gather and one scatter.
    """

    #: ``decide(processor, links)`` returns the ``(source index, slot)`` of the deciding input.
    def __init__(self, members):
        super().__init__(members)
        self._decisions = []
        decision_of = {}
        self._node_decision = []
        for member in members:
            source, slot, _ = self._decision_link(member)
            key = (id(source), slot)
            if key not in decision_of:
                decision_of[key] = len(self._decisions)
                self._decisions.append((source, slot))
            self._node_decision.append(decision_of[key])
        self._widths = [member[2].output_buffers[0].size for member in members]
        self._cache = {}
        self._guards = []
        self._arena = None

    def reserve(self, arena):
        self._base = arena.reserve(sum(self._widths))

    def bind(self, arena):
        offset = self._base
        outputs = []
        for width in self._widths:
            outputs.append((offset, width))
            offset += width
        self._set_outputs(arena, outputs)
        self._outputs = outputs

    def prepare(self, arena):
        self._arena = arena
        # Inputs outside the arena must keep their width: the per-node checks read them live.
        for member in self.members:
            for source, slot, target in member[3]:
                if target == 0:
                    continue
                if arena.offset_of(source.output_buffers[slot]) is None:
                    self._guards.append((source, slot, self._expected_width(member, target)))

    def _run(self):
        for source, slot, width in self._guards:
            if len(source.output_buffers[slot]) != width:
                return False
        values = []
        for source, slot in self._decisions:
            decoded = self._decode(source.output_buffers[slot])
            if decoded is None:
                return False
            values.append(decoded)
        key = tuple(values)
        plan = self._cache.get(key)
        if plan is None:
            plan = self._build_plan(key)
            if len(self._cache) < _PLAN_CACHE_LIMIT:
                self._cache[key] = plan
        destination, origin, zeros, slow = plan
        data = self._arena.data
        if destination is not None:
            data[destination] = data[origin]
        if zeros is not None:
            data[zeros] = 0.0
        for view, source, slot in slow:
            buffer = source.output_buffers[slot]
            if len(buffer) != len(view):
                return False
            view[:] = buffer
        return True

    def _build_plan(self, key):
        arena = self._arena
        destinations, origins, zeros, slow = [], [], [], []
        for number, member in enumerate(self.members):
            offset, width = self._outputs[number]
            choice = self._choose(member, key[self._node_decision[number]])
            if choice is None:
                zeros.append(np.arange(offset, offset + width))
                continue
            source, slot = choice
            buffer = source.output_buffers[slot]
            origin = arena.offset_of(buffer)
            if origin is None:
                slow.append((member[2].output_buffers[0], source, slot))
            else:
                destinations.append(np.arange(offset, offset + width))
                origins.append(np.arange(origin, origin + width))
        return (
            np.concatenate(destinations) if destinations else None,
            np.concatenate(origins) if origins else None,
            np.concatenate(zeros) if zeros else None,
            tuple(slow),
        )


class _ModeSelectUnit(_SelectUnit):
    @staticmethod
    def _decision_link(member):
        for link in member[3]:
            if link[2] == 0:
                return link
        raise ValueError("mode-select without a mode input")

    @staticmethod
    def _decode(buffer):
        if len(buffer) < 1:
            return None
        return _trunc(float(buffer[0]))

    @staticmethod
    def _expected_width(member, target):
        return member[2]._dim

    def _choose(self, member, mode):
        processor = member[2]
        if mode == processor._passive_mode:
            return None
        sources = {target: (source, slot) for source, slot, target in member[3]}
        hold = sources[1]
        slots = min(len(member[4]), 2 + len(processor._slot_modes))
        for slot in range(2, slots):
            if mode != processor._slot_modes[slot - 2]:
                continue
            return sources.get(slot, hold)
        return hold


class _ModeSelectFactory:
    unit = _ModeSelectUnit

    @staticmethod
    def signature(step):
        _, _, processor, links, inputs = step
        if type(processor) is not ModeSelectProcessor or "compute" in vars(processor):
            return None
        targets = [link[2] for link in links]
        if (
            getattr(processor, "uses_frame", False) or 0 not in targets or 1 not in targets
            or len(set(targets)) != len(targets) or not _single_output(processor)
            or processor.output_buffers[0].size != processor._dim
        ):
            return None
        return ()


class _WhereUnit(_SelectUnit):
    @staticmethod
    def _decision_link(member):
        return next(link for link in member[3] if link[2] == 0)

    @staticmethod
    def _decode(buffer):
        if len(buffer) != 1:
            return None
        value = float(buffer[0])
        if not math.isfinite(value):
            return None
        return value != 0

    @staticmethod
    def _expected_width(member, target):
        return member[2]._dim

    def _choose(self, member, condition):
        sources = {target: (source, slot) for source, slot, target in member[3]}
        return sources[1] if condition else sources[2]


class _WhereFactory:
    unit = _WhereUnit

    @staticmethod
    def signature(step):
        _, _, processor, links, _ = step
        if type(processor) is not WhereProcessor or "compute" in vars(processor):
            return None
        if (
            getattr(processor, "uses_frame", False) or sorted(link[2] for link in links) != [0, 1, 2]
            or not _single_output(processor) or processor.output_buffers[0].size != processor._dim
        ):
            return None
        return ()


# ---------------------------------------------------------------------------
# Spatial math
# ---------------------------------------------------------------------------


# Index tables that turn the component formulas of the per-node processors into a few array
# operations. Every table keeps the processors' operation order, so the bits stay the same:
# ``x - y`` is ``x + (-y)`` exactly, and sums over four terms run left to right.
_CROSS_FIRST = np.array([1, 2, 0, 2, 0, 1], dtype=np.intp)
_CROSS_SECOND = np.array([2, 0, 1, 1, 2, 0], dtype=np.intp)
# Hamilton product, term ``m`` of component ``k`` is ``sign * a[first] * b[second]``.
_PRODUCT_FIRST = np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3], dtype=np.intp)
_PRODUCT_SECOND = np.array([0, 1, 2, 3, 1, 0, 3, 2, 2, 3, 0, 1, 3, 2, 1, 0], dtype=np.intp)
_PRODUCT_SIGN = np.array([1, -1, -1, -1, 1, 1, 1, -1, 1, -1, 1, 1, 1, 1, -1, 1], dtype=np.float64)
# Rotation matrix terms yy zz xy wz xz wy yz wx xx, each ``a * b * (2 / |q|^2)``.
_MATRIX_FIRST = np.array([2, 3, 1, 0, 1, 0, 2, 0, 1], dtype=np.intp)
_MATRIX_SECOND = np.array([2, 3, 2, 3, 3, 2, 3, 1, 1], dtype=np.intp)
# Tangent and normal columns m00 m10 m20 m02 m12 m22 as ``left + sign * right``, over the nine
# terms followed by ``1 - yy`` and ``1 - xx``.
_TANGENT_LEFT = np.array([9, 2, 4, 4, 6, 10], dtype=np.intp)
_TANGENT_RIGHT = np.array([1, 3, 5, 5, 7, 0], dtype=np.intp)
_ONE_MINUS = np.array([0, 8], dtype=np.intp)
_TANGENT_SIGN = np.array([-1.0, 1.0, -1.0, 1.0, -1.0, -1.0])
_CONJUGATE = np.array([1.0, -1.0, -1.0, -1.0])


def _cross_rows(a, b):
    """``np.cross`` of ``(n, 3)`` rows with the same per-element operations."""
    products = a.take(_CROSS_FIRST, axis=1) * b.take(_CROSS_SECOND, axis=1)
    return products[:, :3] - products[:, 3:]


def _rotate_inverse_rows(quaternions, norm_squared, vectors, inverse):
    """``_math._quat_rotate`` for ``(n, 4)`` quaternions and ``(n, 3)`` vectors."""
    axis = -quaternions[:, 1:4] if inverse else quaternions[:, 1:4]
    tangent = 2.0 * _cross_rows(axis, vectors)
    return vectors + (quaternions[:, 0:1] * tangent + _cross_rows(axis, tangent)) / norm_squared[:, None]


def _product_rows(a, b):
    """``_quat.quat_multiply`` of ``(n, 4)`` rows."""
    terms = a.take(_PRODUCT_FIRST, axis=1) * b.take(_PRODUCT_SECOND, axis=1) * _PRODUCT_SIGN
    return terms.reshape(-1, 4, 4).sum(axis=2)


def _tangent_normal_rows(quaternions, norm_squared):
    """The first and third matrix columns of ``(n, 4)`` quaternions, ``(n, 6)``."""
    terms = quaternions.take(_MATRIX_FIRST, axis=1) * quaternions.take(_MATRIX_SECOND, axis=1) * (2.0 / norm_squared)[:, None]
    wide = np.concatenate((terms, 1.0 - terms.take(_ONE_MINUS, axis=1)), axis=1)
    return wide.take(_TANGENT_LEFT, axis=1) + wide.take(_TANGENT_RIGHT, axis=1) * _TANGENT_SIGN


def _rotation_matrices(quaternions, norm_squared):
    """Row-major ``(n, 9)`` rotation matrices of ``n`` wxyz quaternions.

    ``_math._quat_matrix`` broadcasts a ``(n, 1)`` scale against ``(n,)`` columns,
    which only works for one quaternion; this is the same formula per row.
    """
    scale = 2.0 / norm_squared
    w, x, y, z = quaternions[:, 0], quaternions[:, 1], quaternions[:, 2], quaternions[:, 3]
    xx, yy, zz = x * x * scale, y * y * scale, z * z * scale
    xy, xz, yz = x * y * scale, x * z * scale, y * z * scale
    wx, wy, wz = w * x * scale, w * y * scale, w * z * scale
    matrix = np.empty((quaternions.shape[0], 9), dtype=np.float64)
    matrix[:, 0] = 1.0 - yy - zz
    matrix[:, 1] = xy - wz
    matrix[:, 2] = xz + wy
    matrix[:, 3] = xy + wz
    matrix[:, 4] = 1.0 - xx - zz
    matrix[:, 5] = yz - wx
    matrix[:, 6] = xz - wy
    matrix[:, 7] = yz + wx
    matrix[:, 8] = 1.0 - xx - yy
    return matrix


class _Gather:
    """The first ``width`` values of one input slot of every member, as float64 rows.

    Inputs that are arena views come out of one fancy index; others are read
    from their live buffers.
    """

    def __init__(self, links, width):
        self._links = links
        self._width = width
        self._fixed = None

    def prepare(self, arena):
        offsets = [arena.offset_of(source.output_buffers[slot]) for source, slot, _ in self._links]
        if all(offset is not None for offset in offsets):
            columns = np.arange(self._width)
            self._fixed = (arena.data, np.array(offsets, dtype=np.int64)[:, None] + columns)

    def read(self):
        """``(n, width)`` float64, or ``None`` when an input changed its length."""
        if self._fixed is not None:
            data, index = self._fixed
            return data.take(index).astype(np.float64)
        buffers = [source.output_buffers[slot] for source, slot, _ in self._links]
        width = self._width
        for buffer in buffers:
            if len(buffer) != width:
                return None
        return np.array(buffers, dtype=np.float32).astype(np.float64)


def _links_for(members, slot):
    return [next(link for link in member[3] if link[2] == slot) for member in members]


class _BlockUnit(_Unit):
    """A unit whose members' outputs are rows of one ``(n, width)`` arena block."""

    def __init__(self, members, width):
        super().__init__(members)
        self._out = width
        self._gathers = []

    def reserve(self, arena):
        self._base = arena.reserve(self._out * len(self.members))

    def bind(self, arena):
        count = len(self.members)
        self._block = arena.view(self._base, self._out * count).reshape(count, self._out)
        self._set_outputs(arena, [(self._base + row * self._out, self._out) for row in range(count)])

    def prepare(self, arena):
        for gather in self._gathers:
            gather.prepare(arena)

    def _inputs(self):
        arrays = []
        for gather in self._gathers:
            values = gather.read()
            if values is None:
                return None
            arrays.append(values)
        return arrays


class _SpatialUnit(_BlockUnit):
    """One ``proc-spatial-math`` operation over many single-batch nodes."""

    def __init__(self, members):
        processor = members[0][2]
        super().__init__(members, processor._output_width)
        self._operation = processor._operation
        self._gathers = [
            _Gather(_links_for(members, slot), dim) for slot, dim in enumerate(processor._input_dims)
        ]
        edges = np.cumsum([0] + list(processor._input_dims))
        self._slices = [slice(int(low), int(high)) for low, high in zip(edges[:-1], edges[1:])]

    def _run(self):
        arrays = self._inputs()
        if arrays is None:
            return False
        rows = arrays[0] if len(arrays) == 1 else np.concatenate(arrays, axis=1)
        # Squares of finite float32 values are finite in float64, so a zero test is all a norm needs.
        if not math.isfinite(rows.sum()):
            return False
        columns = self._slices
        operation = self._operation
        if operation in ("quat_multiply", "relative_quaternion"):
            first, second = rows[:, columns[0]], rows[:, columns[1]]
            first_norm = (first * first).sum(axis=1)
            second_norm = (second * second).sum(axis=1)
            if not first_norm.all() or not second_norm.all():
                return False
            if operation == "quat_multiply":
                result = _product_rows(first, second)
            else:
                inverse = (second * _CONJUGATE) / second_norm[:, None]
                result = _product_rows(inverse, first)
        elif operation == "relative_position":
            q = rows[:, columns[2]]
            norm_squared = (q * q).sum(axis=1)
            if not norm_squared.all():
                return False
            result = _rotate_inverse_rows(q, norm_squared, rows[:, columns[0]] - rows[:, columns[1]], True)
        else:
            q = rows[:, columns[0]]
            norm_squared = (q * q).sum(axis=1)
            if not norm_squared.all():
                return False
            if operation == "quat_inverse":
                result = (q * _CONJUGATE) / norm_squared[:, None]
            elif operation in ("quat_rotate", "quat_rotate_inverse"):
                result = _rotate_inverse_rows(q, norm_squared, rows[:, columns[1]], operation == "quat_rotate_inverse")
            elif operation == "quat_to_tangent_normal":
                result = _tangent_normal_rows(q, norm_squared)
            else:
                flat = _rotation_matrices(q, norm_squared)
                result = flat[:, [0, 1, 3, 4, 6, 7]] if operation == "quat_to_rotation6d" else flat
        self._block[:] = result
        return math.isfinite(self._block.sum(dtype=np.float64))


class _SpatialFactory:
    unit = _SpatialUnit

    @staticmethod
    def signature(step):
        _, _, processor, links, _ = step
        if type(processor) is not SpatialMathProcessor or "compute" in vars(processor):
            return None
        operation = processor._operation
        if (
            operation not in _SPATIAL_BATCH_OPERATIONS or processor._batch_count != 1
            or getattr(processor, "uses_frame", False) or not _single_output(processor)
            or len(links) != len(processor._input_dims)
            or sorted(link[2] for link in links) != list(range(len(processor._input_dims)))
            or processor.output_buffers[0].size != processor._output_width
        ):
            return None
        return (operation,)


# ---------------------------------------------------------------------------
# Elementwise arithmetic and comparisons
# ---------------------------------------------------------------------------


class _AffineUnit(_BlockUnit):
    """``proc-math`` on scalar signals: ``float(x) * scale + offset`` per node."""

    def __init__(self, members):
        super().__init__(members, 1)
        self._gathers = [_Gather(_links_for(members, 0), 1)]
        self._scale = np.array([member[2]._scale for member in members], dtype=np.float64)
        self._offset = np.array([member[2]._offset for member in members], dtype=np.float64)
        self._guards = [(member[2], member[2]._scale, member[2]._offset) for member in members]

    def _run(self):
        for processor, scale, offset in self._guards:
            if processor._scale is not scale or processor._offset is not offset:
                return False
        arrays = self._inputs()
        if arrays is None:
            return False
        self._block[:] = arrays[0] * self._scale[:, None] + self._offset[:, None]
        return True


class _AffineFactory:
    unit = _AffineUnit

    @staticmethod
    def signature(step):
        _, _, processor, links, _ = step
        if type(processor) is not MathProcessor or "compute" in vars(processor):
            return None
        if (
            getattr(processor, "uses_frame", False) or len(links) != 1 or links[0][2] != 0
            or type(processor._scale) is not float or type(processor._offset) is not float
            or not _single_output(processor) or processor.output_buffers[0].size != 1
        ):
            return None
        return ()


class _VectorMathUnit(_BlockUnit):
    """``proc-vector-math`` for many nodes of one operation and pair of widths."""

    def __init__(self, members):
        processor = members[0][2]
        super().__init__(members, max(processor._left_dim, processor._right_dim))
        self._apply = processor._apply
        self._gathers = [
            _Gather(_links_for(members, 0), processor._left_dim),
            _Gather(_links_for(members, 1), processor._right_dim),
        ]
        self._guards = [(member[2], member[2]._apply) for member in members]

    def _run(self):
        for processor, apply in self._guards:
            if processor._apply is not apply:
                return False
        arrays = self._inputs()
        if arrays is None:
            return False
        with np.errstate(divide="ignore", invalid="ignore"):
            self._block[:] = self._apply(arrays[0], arrays[1])
        return True


class _VectorMathFactory:
    unit = _VectorMathUnit

    @staticmethod
    def signature(step):
        _, _, processor, links, _ = step
        if type(processor) is not VectorMathProcessor or "compute" in vars(processor):
            return None
        if (
            getattr(processor, "uses_frame", False) or sorted(link[2] for link in links) != [0, 1]
            or processor._apply not in VectorMathProcessor._OPERATIONS.values()
            or not _single_output(processor)
            or processor.output_buffers[0].size != max(processor._left_dim, processor._right_dim)
        ):
            return None
        return (processor._operation, processor._left_dim, processor._right_dim)


class _CompareUnit(_BlockUnit):
    """``proc-compare`` against a constant or a second scalar signal."""

    def __init__(self, members):
        super().__init__(members, 1)
        processor = members[0][2]
        self._operator = processor._operator
        self._constant = processor._constant
        self._gathers = [_Gather(_links_for(members, 0), 1)]
        if self._constant is None:
            self._gathers.append(_Gather(_links_for(members, 1), 1))
        self._guards = [(member[2], member[2]._operator, member[2]._constant) for member in members]

    def _run(self):
        for processor, operator, constant in self._guards:
            if processor._operator != operator or processor._constant != constant:
                return False
        arrays = self._inputs()
        if arrays is None:
            return False
        left = arrays[0][:, 0]
        if not np.isfinite(left).all():
            return False
        if self._constant is None:
            right = arrays[1][:, 0]
            if not np.isfinite(right).all():
                return False
        else:
            right = self._constant
        operator = self._operator
        if operator == "gt":
            result = left > right
        elif operator == "gte":
            result = left >= right
        elif operator == "lt":
            result = left < right
        elif operator == "lte":
            result = left <= right
        elif operator == "eq":
            result = left == right
        else:
            result = left != right
        self._block[:, 0] = result
        return True


class _CompareFactory:
    unit = _CompareUnit

    @staticmethod
    def signature(step):
        _, _, processor, links, _ = step
        if type(processor) is not CompareProcessor or "compute" in vars(processor):
            return None
        wanted = [0] if processor._constant is not None else [0, 1]
        if (
            getattr(processor, "uses_frame", False) or sorted(link[2] for link in links) != wanted
            or processor._operator not in CompareProcessor._OPERATORS
            or CompareProcessor._compare is not _ORIGINAL_COMPARE
            or not _single_output(processor) or processor.output_buffers[0].size != 1
        ):
            return None
        return (processor._operator, processor._constant)


_ORIGINAL_COMPARE = CompareProcessor._compare


_FACTORIES = (
    _PassiveFactory, _MotionFactory, _ModeSelectFactory, _WhereFactory, _SpatialFactory,
    _AffineFactory, _VectorMathFactory, _CompareFactory,
)


# ---------------------------------------------------------------------------
# The program
# ---------------------------------------------------------------------------


def build_program(steps, undo=None):
    """Order ``steps`` into a list of plain steps and units, or ``None``.

    ``steps`` are the executor's ``(node_id, kind, processor, links, inputs)``
    tuples in execution order. Plain steps stay in their order; each unit runs
    right after the last of its inputs is ready. ``None`` means nothing was
    worth grouping.

    An item that is not a step (a selector with its on-demand branches,
    ``PlanExecutor._Branching``: ``step`` is its own step, ``sources`` every
    processor it reads, the branches' inputs included) is kept as it is and
    runs in Python like a plain step, after the units that feed it.
    """
    if not ENABLED:
        return None
    count = len(steps)
    index_of = {
        id(step[2] if type(step) is tuple else step.step[2]): index for index, step in enumerate(steps)
    }
    sources = []
    for step in steps:
        row = []
        for source in ([link[0] for link in step[3]] if type(step) is tuple else step.sources):
            position = index_of.get(id(source))
            if position is None:
                return None
            row.append(position)
        sources.append(row)
    level = [0] * count
    for index in range(count):
        for position in sources[index]:
            if position >= index:
                return None
            level[index] = max(level[index], level[position] + 1)

    groups = {}
    for index, step in enumerate(steps):
        if type(step) is not tuple:
            continue
        for factory in _FACTORIES:
            signature = factory.signature(step)
            if signature is not None:
                groups.setdefault((factory, signature, level[index]), []).append(index)
                break
    chosen = [
        (key, members) for key, members in groups.items()
        if len(members) >= getattr(key[0], "min_size", MIN_GROUP)
    ]
    if not chosen:
        return None

    unit_of = {}
    units = []
    for (factory, _signature, _level), members in chosen:
        unit = factory.unit([steps[index] for index in members])
        for index in members:
            unit_of[index] = len(units)
        units.append((unit, members))

    arena = _Arena(undo)
    for unit, _ in units:
        unit.reserve(arena)
    arena.allocate()
    for unit, _ in units:
        unit.bind(arena)
    for unit, _ in units:
        unit.prepare(arena)

    # Order the contracted graph: units go as soon as their inputs are done,
    # plain steps in their original order.
    items = [("s", index) for index in range(count) if index not in unit_of]
    items += [("u", number) for number in range(len(units))]
    node_of = {}
    for index in range(count):
        node_of[index] = ("u", unit_of[index]) if index in unit_of else ("s", index)
    dependents = {item: [] for item in items}
    pending = {item: 0 for item in items}
    for index in range(count):
        target = node_of[index]
        for position in sources[index]:
            origin = node_of[position]
            if origin != target:
                dependents[origin].append(target)
                pending[target] += 1

    def priority(item):
        kind, number = item
        return (-1, number) if kind == "u" else (0, number)

    ready = [(priority(item), item) for item in items if pending[item] == 0]
    heapq.heapify(ready)
    program = []
    while ready:
        _, item = heapq.heappop(ready)
        program.append(steps[item[1]] if item[0] == "s" else units[item[1]][0])
        for target in dependents[item]:
            pending[target] -= 1
            if pending[target] == 0:
                heapq.heappush(ready, (priority(target), target))
    if len(program) != len(items):
        raise RuntimeError("[SimulationEngine] Cycle in the batched plan")
    return program
