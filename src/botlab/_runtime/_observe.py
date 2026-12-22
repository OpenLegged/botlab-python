"""Observation bindings as rows of one compiled program (see ``_observe_kernel``).

The bindings a state feeds directly — joint positions and velocities, the base height and
velocities, projected gravity, the IMU vector and the last action, each with its index map,
default angles and scale — are lowered once into rows of integers and constants. Their outputs
are views of one float32 array and become the processors' own ``output_buffers[0]``. A step then
writes ``qpos`` / ``qvel`` / the action into resident buffers and makes one call; the call also
checks the state as it enters (finite coordinates, unit quaternions) and every value it writes.

What the program does not read (commands, cameras, scans, queries, sensor readings, a binding
with a body target) stays with ``fill_observation``, which runs for those bindings after the
call, in their order.

The configuration is read when the program is built. It is built again when the list of
bindings, a binding, a processor's output buffer is replaced, or after a reset: a few ``is``
comparisons per step, never a comparison of the configuration dictionaries — a binding whose
configuration is edited in place while it runs keeps its program (the edit applies after a
reset).

Numba is optional for a local run (``botlab-python[fast]``): without it there is no runner, and
every binding goes through ``fill_observation`` as before.
"""

from operator import is_ as is_same

import numpy as np

from . import _tape
from ._observations import SET_DATA, SET_OUTPUT_DATA, ObservationProcessor, fill_observation
from ._observations._kinematics import _has_root_free_joint
from ._observations._values import _mapping, _number

_FLOAT32 = np.dtype(np.float32)

#: The kernel's constants, resolved with it (``_observe_kernel`` names them the same).
DOF_POS, DOF_VEL, BASE_HEIGHT, BASE_ANG_VEL_BODY, ACTIONS = range(5)
BASE_LIN_VEL, BASE_ANG_VEL, PROJECTED_GRAVITY, IMU = range(5, 9)
ENTRY_QPOS, ENTRY_QVEL, ENTRY_QUATERNION, SLICE_QPOS, SLICE_QVEL, SLICE_ACTION, OUTPUT = range(1, 8)
SCALAR_DEFAULTS, SCALAR_SCALE = 1, 2
SCRATCH = 7
_COLUMN = 9


class ObservationError(ValueError):
    """A state or a result the program refuses: it names the node, the buffer and the index."""


def kernel():
    """The compiled observation program's module, or ``None`` where Numba cannot provide it.

    The same switch and cache as the compiled loop's (``_tape.kernel``), so the two are settled
    together, once."""
    if _tape.kernel() is None:
        return None
    from . import _observe_kernel

    return _observe_kernel


def quaternions_of(model):
    """Where ``qpos`` holds every quaternion the state must have unit: a floating base's and
    each ball joint's, the rule ``omo.observations`` validates by."""
    import mujoco

    places = []
    for joint in range(int(model.njnt)):
        kind = model.jnt_type[joint]
        if kind == mujoco.mjtJoint.mjJNT_FREE:
            places.append(int(model.jnt_qposadr[joint]) + 3)
        elif kind == mujoco.mjtJoint.mjJNT_BALL:
            places.append(int(model.jnt_qposadr[joint]))
    return places


def _usable_action(last_action):
    """``None`` (no action yet: zeros) or a 1-D float32 array; anything else is ``fill_observation``'s."""
    return last_action is None or (
        type(last_action) is np.ndarray and last_action.ndim == 1 and last_action.dtype == _FLOAT32
    )


def _mapping_tables(length, config, node):
    """``(indices, defaults, scale)`` of one binding: the index map and the float32 tables.

    ``None`` when the configuration is one the parser refuses: ``fill_observation`` then raises
    its error at the step that reads it."""
    try:
        with np.errstate(over="raise", under="raise", invalid="raise"):
            gather, defaults, scale = _mapping(length, config.get("indices"), config.get("defaultAngles"), config.get("scale"))
    except (ValueError, TypeError, OverflowError, FloatingPointError):
        return None
    indices = np.arange(length, dtype=np.int64) if gather is None else np.asarray(gather, dtype=np.int64)
    tables = []
    for values in (defaults, scale):
        if values is None:
            tables.append((None, []))
        elif np.ndim(values) == 0:
            tables.append((np.float32(values), []))
        else:
            tables.append((None, np.asarray(values, dtype=np.float64).reshape(-1).tolist()))
    return indices, tables[0], tables[1]


class _Scope:
    """The lengths of a whole state, for the readers' free-joint test."""

    def __init__(self, nq, nv):
        self.qpos, self.qvel = np.zeros(nq), np.zeros(nv)


def _slice_end(config, start, length, node, label):
    """``_dim_bounded_end`` of a binding: ``start`` + its dim, to the end of the buffer without one."""
    raw = config.get("dim")
    if raw is None or raw == "":
        return length
    dim = _number(raw)
    if not np.isfinite(dim) or dim <= 0:
        raise ObservationError(
            f"[observations] node {node}: observation dimension must be positive, got {raw}"
        )
    end = start + int(np.floor(dim))
    if end > length:
        raise ObservationError(
            f"[observations] node {node}: data.{label} slice {start}:{end} exceeds length {length}"
        )
    return end


def _lower(binding, model, scope, nq, nv):
    """The row of one binding, or ``None`` when it stays with ``fill_observation``:
    ``(kind, start, vstart, length, indices, defaults, scale)``."""
    if type(binding) is not dict:
        return None
    kind, config, processor = binding["type"], binding["data"], binding["processor"]
    if (type(config) is not dict or type(processor) is not ObservationProcessor
            or "set_data" in vars(processor) or "set_output_data" in vars(processor)
            # A wrapped accessor, on the instance or the class, fills every binding itself.
            or ObservationProcessor.set_data is not SET_DATA
            or ObservationProcessor.set_output_data is not SET_OUTPUT_DATA
            or len(processor.output_buffers) != 1 or binding.get("namePrefix")):
        return None
    if (config.get("imuSensors") or config.get("targetKind") == "body"
            or config.get("gravityTargetKind") == "body"):
        return None
    p, v = binding.get("qposOffset", 0), binding.get("qvelOffset", 0)
    if type(p) is not int or type(v) is not int:
        return None
    node = binding["nodeId"]
    free = _has_root_free_joint(model, scope, {"qposOffset": p, "qvelOffset": v})
    if kind == "obs-dof-pos":
        start = p + (7 if free else 0)
        row, length = (DOF_POS, start, v), _slice_end(config, start, nq, node, "qpos") - start
    elif kind == "obs-dof-vel":
        start = v + (6 if free else 0)
        row, length = (DOF_VEL, p, start), _slice_end(config, start, nv, node, "qvel") - start
    elif not free:
        return None  # the base of a fixed-base robot is read from body data, not from qpos
    elif kind == "obs-base-height":
        row, length = (BASE_HEIGHT, p + 2, v), 1
    elif kind == "obs-base-lin-vel":
        row, length = (BASE_LIN_VEL, p, v), 3
    elif kind == "obs-base-ang-vel":
        frame = config.get("rootAngularVelocityFrame")
        if frame == "body":
            row, length = (BASE_ANG_VEL_BODY, p, v + 3), 3
        elif frame is None:
            row, length = (BASE_ANG_VEL, p, v), 3
        else:
            raise ObservationError(
                f"[observations] node {node}: rootAngularVelocityFrame must be body"
            )
    elif kind == "obs-projected-gravity":
        row, length = (PROJECTED_GRAVITY, p, v), 3
    elif kind == "obs-imu":
        row, length = (IMU, p, v), 7
    elif kind == "obs-actions":
        dim = config.get("dim")
        if type(dim) is not int or dim <= 0:
            return None
        row, length = (ACTIONS, p, v), dim
    else:
        return None
    if length <= 0:
        return None
    tables = _mapping_tables(length, config, node)
    if tables is None:
        return None
    indices, defaults, scale = tables
    return (*row, length, indices, defaults, scale)


class ObservationProgram:
    """The supported bindings of one list as rows over one block of outputs.

    ``skip`` lists the bindings another filler writes (a page's subscription): they are left
    alone, like the ones the program cannot read.
    """

    def __init__(self, bindings, model, quaternions=None, skip=()):
        run = kernel()
        if run is None:
            raise RuntimeError("[botlab] the observation program needs Numba: pip install 'botlab-python[fast]'")
        nq, nv = int(model.nq), int(model.nv)
        self.bindings, self.skip = bindings, frozenset(skip)
        self._items = tuple(bindings)
        self.has_actions = False
        rows, ints, reals, adopted, rest, self._of_row = [], [], [], [], [], []
        size = 0
        scope = _Scope(nq, nv)
        for index, binding in enumerate(bindings):
            row = None if index in self.skip else _lower(binding, model, scope, nq, nv)
            if row is None:
                rest.append((index, binding))
                continue
            kind, start, vstart, length, indices, defaults, scale = row
            n = indices.size
            ints.append(length)
            ints.extend(indices.tolist())
            gather = len(ints) - n - 1
            flags, columns = 0, []
            for which, (value, table) in enumerate((defaults, scale)):
                if value is None and not table:
                    columns.append(-1)
                elif value is not None:
                    columns.append(len(reals))
                    reals.append(float(value))
                    flags |= SCALAR_DEFAULTS if which == 0 else SCALAR_SCALE
                else:
                    columns.append(len(reals))
                    reals.extend(table)
            rows.append((kind, size, n, start, vstart, flags, gather, columns[0], columns[1]))
            self._of_row.append(index)
            self.has_actions |= kind == ACTIONS
            adopted.append((binding["processor"], binding["processor"].output_buffers))
            size += n
        self.values = np.zeros(size + SCRATCH, dtype=_FLOAT32)
        self.code = np.array(rows, dtype=np.int64).reshape(-1, _COLUMN)
        self.ints = np.array(ints, dtype=np.int64)
        self.reals = np.array(reals, dtype=np.float64)
        self.qpos, self.qvel = np.zeros(nq, dtype=np.float64), np.zeros(nv, dtype=np.float64)
        self.action = np.zeros(0, dtype=_FLOAT32)
        self.quaternions = np.array(
            quaternions_of(model) if quaternions is None else quaternions, dtype=np.int64
        ).reshape(-1)
        self.rest = tuple(rest)
        #: The bindings the program writes (a frozenset: a filler asks per binding).
        self.written = frozenset(self._of_row)
        # The outputs become the processors' own buffers: what reads them sees every step's values.
        self._adopted = tuple(
            (processor, buffers, self.values[out:out + n])
            for (processor, buffers), (_k, out, n, *_rest) in zip(adopted, rows)
        )
        for _processor, buffers, view in self._adopted:
            buffers[0] = view
        self._run = run.run

    def intact(self):
        """Whether what the program was built from is still what it runs: the same binding dicts,
        and each supported processor still holding its view as ``output_buffers[0]``."""
        bindings = self.bindings
        return (len(bindings) == len(self._items) and all(map(is_same, bindings, self._items))
                and all(buffers is processor.output_buffers and buffers[0] is view
                        for processor, buffers, view in self._adopted))

    def run(self, qpos, qvel, last_action, entry):
        """One call over the state. ``entry`` is set for a simulation state (whole-state checks)."""
        np.copyto(self.qpos, qpos)
        np.copyto(self.qvel, qvel)
        action, length = self.action, 0
        if last_action is not None:
            length = last_action.size
            if length > action.size:
                self.action = action = np.zeros(length, dtype=_FLOAT32)
            np.copyto(action[:length], last_action)
        result = self._run(self.code, self.ints, self.reals, self.qpos, self.qvel, action,
                           self.values, self.quaternions, entry, length)
        if result:
            raise self._error(result)

    def _error(self, result):
        kind, row, index = result >> 48, (result >> 24) & 0xFFFFFF, result & 0xFFFFFF
        if kind == ENTRY_QPOS:
            return ObservationError(f"[observations] non-finite simulation coordinates: qpos[{index}]")
        if kind == ENTRY_QVEL:
            return ObservationError(f"[observations] non-finite simulation coordinates: qvel[{index}]")
        if kind == ENTRY_QUATERNION:
            place = int(self.quaternions[index])
            return ObservationError(
                f"[observations] qpos[{place}:{place + 4}] is not a unit quaternion (a floating base or a ball joint)"
            )
        binding = self.bindings[self._of_row[row]]
        where = f'node {binding["nodeId"]} ({binding["type"]})'
        if kind == SLICE_QPOS:
            return ObservationError(f"[observations] {where}: data.qpos[{index}] must be finite")
        if kind == SLICE_QVEL:
            return ObservationError(f"[observations] {where}: data.qvel[{index}] must be finite")
        if kind == SLICE_ACTION:
            return ObservationError(f"[observations] {where}: last action value {index} must be finite")
        return ObservationError(f"[observations] {where}: value {index} is not finite")


class ObservationRunner:
    """The program of one list of bindings, built again when the list, a binding, a processor or
    an output buffer is replaced, or after a reset (``reset``)."""

    def __init__(self, model, quaternions=None):
        self._model, self._quaternions = model, quaternions
        self._program = None

    def reset(self):
        self._program = None

    def program(self, bindings, skip=()):
        program = self._program
        if (program is None or program.bindings is not bindings or program.skip != frozenset(skip)
                or not program.intact()):
            self._program = program = ObservationProgram(bindings, self._model, self._quaternions, skip)
        return program

    @staticmethod
    def usable(program, last_action):
        """Whether the program can run for this action: a group's action per robot or a list is
        ``fill_observation``'s, and with it every binding of the list, in order."""
        return not program.has_actions or _usable_action(last_action)
        # A controller group hands its actions as a mapping by owner: then obs-actions (and
        # with it every binding) stays with fill_observation, which reads the owner's vector.

    def fill(self, bindings, context, skip=(), entry=1):
        """Fill every binding of the list from ``context["data"]`` and ``context["last_action"]``."""
        program = self.program(bindings, skip)
        last_action = context.get("last_action")
        data = context["data"]
        if self.usable(program, last_action):
            program.run(data.qpos, data.qvel, last_action if program.has_actions else None, entry)
            pending = program.rest
        else:
            pending = tuple((index, binding) for index, binding in enumerate(bindings)
                            if index not in program.skip)
        for _index, binding in pending:
            fill_observation(binding, context)
