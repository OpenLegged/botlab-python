"""Observation bindings as rows of one compiled program (see ``_observe_kernel``).

The bindings a state feeds directly — joint positions and velocities, the base height and
velocities, projected gravity, the IMU vector, the last action and the command nodes without
physical input, each with its index map, default angles and scale — are lowered once into rows
of integers and constants. Their outputs are views of one float32 array and become the
processors' own ``output_buffers[0]``. A step then writes ``qpos`` / ``qvel`` / the action and
the command nodes' inputs into resident buffers and makes one call; the call also checks the
state as it enters (finite coordinates, unit quaternions) and every value it writes.

Where a plan's compiled loop reads one of those buffers, the row writes the loop's own block
as well (``_tape.TapeUnit.feed``), and the loop copies nothing for it.

What the program does not read (cameras, scans, queries, sensor readings, a binding with a body
target, a command node driven by a keyboard, a gamepad or the page's touch buttons) stays with
``fill_observation``, which runs for those bindings after the call, in their order.

The configuration is read when the program is built. It is built again when the list of
bindings, a binding, a processor's output buffer is replaced, or after a reset: a few ``is``
comparisons per step, never a comparison of the configuration dictionaries — a binding whose
configuration is edited in place while it runs keeps its program (the edit applies after a
reset).

Numba is optional for a local run (``botlab-python[fast]``): without it there is no runner, and
every binding goes through ``fill_observation`` as before.
"""

import math
from collections.abc import Mapping
from operator import is_ as is_same

import numpy as np

from . import _tape
from ._command_input import (
    _INPUT,
    BUTTON_MODES,
    GAMEPAD_BUTTON_INDEX,
    _manual_active_by_node,
    _readback,
    gamepad_button_pressed,
    touch_bindings_from_config,
)
from ._observations import SET_DATA, SET_OUTPUT_DATA, ObservationProcessor, fill_observation
from ._observations._commands import (
    _INJECTED_COMMANDS,
    DEFAULT_COMMAND_DIM,
    DEFAULT_HEADING_STIFFNESS,
    DEFAULT_POSE_VELOCITY_LOOKAHEAD,
    DEFAULT_POSE_VELOCITY_STIFFNESS,
    DEFAULT_TARGET_DISTANCE_THRESHOLD,
    _command_key_list,
    _compiled_pose_states,
    _first_present,
    _non_negative_finite_number,
    _parse_root_x_ranges,
    _positive_finite_number,
    command_axis_config,
)
from ._observations._kinematics import _has_root_free_joint
from ._observations._values import (
    _error,
    _is_integer,
    _mapping,
    _number,
    configured_dim,
    constant_vector,
    parse_number_list,
    vector_from,
)

_FLOAT32 = np.dtype(np.float32)
#: The modes that read the keyboard, a gamepad or the touch buttons: ``fill_observation``'s.
INTERACTIVE_MODES = ("keyboard", "keyboard-gamepad", "gamepad")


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


def _mapping_tables(length, config):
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


def _raw_slice_end(config, start, length, node, label):
    """``_raw_state_end`` of an ``obs-qpos`` / ``obs-qvel`` binding, or ``None`` if invalid."""
    raw_indices = config.get("indices")
    if raw_indices is not None:
        try:
            indices = parse_number_list(raw_indices, "indices")
        except ValueError:
            return None
        if indices:
            if any(value < 0 or not _is_integer(value) for value in indices):
                return None
            end = start + int(max(indices)) + 1
            if end > length:
                return None
            return end
    try:
        return _slice_end(config, start, length, node, label)
    except ObservationError:
        return None


# --- obs-commands without physical input -------------------------------------------------------
#
# What ``_write_command_parameters``, ``_mapped_command_vector`` and ``_pose_velocity_command_vector``
# read of a node's configuration, once. Whatever they would refuse is kept with the step that
# first reads it, as the exception the program raises then.


class _Command:
    """An obs-commands node (``commandMode`` static): its baseline, its key mappings and its
    pose tracking, as the step computes them."""

    def __init__(self, node, dim, axes):
        self.node, self.dim, self.axes = node, dim, axes  # axes: (parameter name, constant)
        self.mappings, self.pose, self.touch, self.mapped = [], None, False, False


def _mapping_plan(mapping, index, dim, free):
    """One ``commandMappings`` entry, or ``None`` when it needs body data (a fixed-base robot's
    position) so the whole node stays with ``fill_observation``."""
    label = f"commandMappings[{index}]"
    entry = {"invalid": 0, "error": None, "all": (), "any": (), "button": None, "ranges": (),
             "kind": 0, "table": None}
    if not isinstance(mapping, dict):
        entry["invalid"], entry["error"] = 1, _error("mujocoObservations", f"{label} must be an object")
        return entry
    try:
        entry["all"] = _command_key_list(_first_present(mapping, ("keys", "allKeys")), index, "keys")
        entry["any"] = _command_key_list(
            _first_present(mapping, ("key", "anyKey", "anyKeys")), index, "anyKeys")
    except ValueError as error:
        entry["invalid"], entry["error"] = 1, error
        return entry
    button = mapping.get("button")
    if isinstance(button, str) and button:
        if button not in GAMEPAD_BUTTON_INDEX:  # read once the mapping's keys are pressed
            entry["invalid"], entry["error"] = 4, _error("gamepadCommands", f"unknown gamepad button {button}")
            return entry
        entry["button"] = button
    try:  # what is read once the mapping is active: where the robot has to be
        entry["ranges"] = (
            _parse_root_x_ranges(_first_present(mapping, ("rootXRange", "rootRange")), f"{label}.rootXRange")
            + _parse_root_x_ranges(_first_present(mapping, ("rootXRanges", "rootRanges")), f"{label}.rootXRanges"))
    except ValueError as error:
        entry["invalid"], entry["error"] = 2, error
        return entry
    if entry["ranges"] and not free:
        return None
    try:  # what is read once it applies: what it writes
        entry["kind"], entry["table"] = _write_plan(mapping, dim, label)
    except ValueError as error:
        entry["invalid"], entry["error"] = 3, error
    return entry


def _write_plan(mapping, dim, label):
    """``_write_command_mapping`` over a ``dim`` long output: ``(kind, table)``, the values as
    float32 (0) or ``(index, value)`` (1)."""
    values = mapping.get("values")
    if values is not None:
        return 0, [float(value) for value in vector_from(values, dim, f"{label}.values")]
    index = _number(mapping.get("index"))
    if not _is_integer(index) or index < 0 or index >= dim:
        raise _error("mujocoObservations", f"{label}.index must be an integer in [0, {dim - 1}]")
    raw_value = mapping.get("value")
    value = 1.0 if raw_value is None or raw_value == "" else _number(raw_value)
    if not math.isfinite(value):
        raise _error("mujocoObservations", f"{label}.value must be finite")
    return 1, (float(int(index)), value)


def _pose_plan(config, dim, node):
    """``poseVelocityCommand``: the three axes, their bounds and the five settings."""
    if not node:
        raise _error("mujocoObservations", "poseVelocityCommand obs-commands requires nodeId")
    axes = command_axis_config(config, dim)
    settings = (
        _non_negative_finite_number(config.get("yawMinForwardVelocity"), "yawMinForwardVelocity", 0),
        _positive_finite_number(config.get("targetLookahead"), "targetLookahead", DEFAULT_POSE_VELOCITY_LOOKAHEAD),
        _positive_finite_number(config.get("velocityControlStiffness"), "velocityControlStiffness",
                                DEFAULT_POSE_VELOCITY_STIFFNESS),
        _positive_finite_number(config.get("headingControlStiffness"), "headingControlStiffness",
                                DEFAULT_HEADING_STIFFNESS),
        _non_negative_finite_number(config.get("targetDisThreshold"), "targetDisThreshold",
                                    DEFAULT_TARGET_DISTANCE_THRESHOLD),
    )
    return axes["indices"], [*axes["min"], *axes["max"], *settings]


def _command_plan(node, config, free):
    """What an obs-commands node computes each step, or ``None`` when it stays with
    ``fill_observation``: a physical-input mode, or a pose or a range that needs body data."""
    mode = config.get("commandMode")
    if mode in BUTTON_MODES or mode in INTERACTIVE_MODES:
        return None
    dim = configured_dim(config, DEFAULT_COMMAND_DIM)
    names = config.get("parameterNames")
    if not isinstance(names, (list, tuple)) or any(not isinstance(item, str) for item in names):
        raise _error("botlab", "obs-commands parameterNames must be a string list")
    constants = [0.0] * len(names)
    if any(name == "" for name in names):
        raw_min = config.get("cmdMin")
        if not isinstance(raw_min, (list, tuple)) or len(raw_min) != len(names):
            raise _error("botlab", "obs-commands constant axes require a cmdMin vector matching dim")
        constants = [float(item) for item in raw_min]
    plan = _Command(node, dim, [(name, constants[k]) for k, name in enumerate(names)])
    if config.get("commandEncoding") in ("one-hot", "mapped") or config.get("encoding") in ("one-hot", "mapped"):
        # The mapped stage answers alone: no touch buttons and no pose tracking after it. An
        # injected vector (``set_injected_command``) covers a mapped node and only one.
        plan.mapped = True
        raw_mappings = _first_present(config, ("commandMappings", "commandMap", "mappings"))
        if raw_mappings is None or raw_mappings == "":
            return plan
        if not isinstance(raw_mappings, (list, tuple)):
            raise _error("mujocoObservations", "commandMappings must be an array")
        for index, mapping in enumerate(raw_mappings):
            entry = _mapping_plan(mapping, index, dim, free)
            if entry is None:
                return None
            plan.mappings.append(entry)
        return plan
    if config.get("poseVelocityCommand") in (True, "true", 1, "1"):
        if dim < 3:
            raise _error("mujocoObservations", "poseVelocityCommand requires command dim >= 3")
        if not free:
            return None
        plan.pose = _pose_plan(config, dim, node)
    # The page's touch buttons override the vector when they are on: such a step is fill_observation's.
    plan.touch = dim >= 3 or touch_bindings_from_config(config) is not None
    return plan


def _lower(binding, model, scope, nq, nv, multi_action_slots=None):
    """The row of one binding, or ``None`` when it stays with ``fill_observation``: a
    ``(kind, start, vstart, length, indices, defaults, scale)`` for what the state feeds, or a
    :class:`_Command` for a command node."""
    if type(binding) is not dict:
        return None
    kind, config, processor = binding["type"], binding["data"], binding["processor"]
    if (type(config) is not dict or type(processor) is not ObservationProcessor
            or "set_data" in vars(processor) or "set_output_data" in vars(processor)
            # A wrapped accessor, on the instance or the class, fills every binding itself.
            or ObservationProcessor.set_data is not SET_DATA
            or ObservationProcessor.set_output_data is not SET_OUTPUT_DATA
            or len(processor.output_buffers) != 1):
        return None
    p, v = binding.get("qposOffset", 0), binding.get("qvelOffset", 0)
    if type(p) is not int or type(v) is not int:
        return None
    node = binding["nodeId"]
    free = _has_root_free_joint(model, scope, {"qposOffset": p, "qvelOffset": v})
    if kind == "obs-commands":
        plan = _command_plan(node, config, free)
        return None if plan is None else (plan, p, v)
    if kind == "obs-constant":
        # Written again every step, so the plan's hold on it (``_constant_hold``) needs no fill.
        try:
            return ("constant", 0, 0, constant_vector(config).tolist())
        except ValueError:
            return None  # fill_observation raises the declaration's error at the step
    if (config.get("imuSensors") or config.get("targetKind") == "body"
            or config.get("gravityTargetKind") == "body"):
        return None
    if kind == "obs-qpos":
        end = _raw_slice_end(config, p, nq, node, "qpos")
        if end is None:
            return None
        row, length = ("dof-pos", p, v), end - p
    elif kind == "obs-qvel":
        end = _raw_slice_end(config, v, nv, node, "qvel")
        if end is None:
            return None
        row, length = ("dof-vel", p, v), end - v
    elif kind == "obs-dof-pos":
        start = p + (7 if free else 0)
        row, length = ("dof-pos", start, v), _slice_end(config, start, nq, node, "qpos") - start
    elif kind == "obs-dof-vel":
        start = v + (6 if free else 0)
        row, length = ("dof-vel", p, start), _slice_end(config, start, nv, node, "qvel") - start
    elif kind == "obs-actions":  # the last action: nothing of the robot's base
        dim = config.get("dim")
        if type(dim) is not int or dim <= 0:
            return None
        if multi_action_slots is not None and binding.get("owner"):
            owner = binding["owner"]
            slot = multi_action_slots.get(owner)
            if slot is None:
                offset = sum(d for _off, d in multi_action_slots.values())
                multi_action_slots[owner] = (offset, dim)
                row, length = ("actions", offset, dim), dim
            else:
                offset, slot_dim = slot
                if slot_dim < dim:
                    return None
                row, length = ("actions", offset, slot_dim), dim
        else:
            row, length = ("actions", 0, 0), dim
    elif not free:
        return None  # the base of a fixed-base robot is read from body data, not from qpos
    elif kind == "obs-base-height":
        row, length = ("base-height", p + 2, v), 1
    elif kind == "obs-base-lin-vel":
        row, length = ("base-lin-vel", p, v), 3
    elif kind == "obs-base-ang-vel":
        frame = config.get("rootAngularVelocityFrame")
        if frame == "body":
            row, length = ("base-ang-vel-body", p, v + 3), 3
        elif frame is None:
            row, length = ("base-ang-vel", p, v), 3
        else:
            raise ObservationError(
                f"[observations] node {node}: rootAngularVelocityFrame must be body"
            )
    elif kind == "obs-projected-gravity":
        row, length = ("projected-gravity", p, v), 3
    elif kind == "obs-imu":
        row, length = ("imu", p, v), 7
    else:
        return None
    if length <= 0:
        return None
    tables = _mapping_tables(length, config)
    if tables is None:
        return None
    indices, defaults, scale = tables
    return (*row, length, indices, defaults, scale)


#: The kernel's row kinds, by the names ``_lower`` gives them.
_KINDS = ("dof-pos", "dof-vel", "base-height", "base-ang-vel-body", "actions", "base-lin-vel",
          "base-ang-vel", "projected-gravity", "imu", "command", "constant")


class ObservationProgram:
    """The supported bindings of one list as rows over one block of outputs.

    ``skip`` lists the bindings another filler writes (a page's subscription): they are left
    alone, like the ones the program cannot read.
    """

    def __init__(self, bindings, model, quaternions=None, skip=()):
        run = kernel()
        if run is None:
            raise RuntimeError("[botlab] the observation program needs Numba: pip install 'botlab-python[fast]'")
        kinds = {name: getattr(run, kind) for name, kind in zip(
            _KINDS, ("DOF_POS", "DOF_VEL", "BASE_HEIGHT", "BASE_ANG_VEL_BODY", "ACTIONS", "BASE_LIN_VEL",
                     "BASE_ANG_VEL", "PROJECTED_GRAVITY", "IMU", "COMMAND", "CONSTANT"))}
        nq, nv = int(model.nq), int(model.nv)
        self.bindings, self.skip = bindings, frozenset(skip)
        self._items = tuple(bindings)
        self.has_actions = False
        rows, ints, reals, adopted, rest, self._of_row = [], [], [], [], [], []
        size = 0
        scope = _Scope(nq, nv)
        # What the command rows read every step, and keep between steps.
        slots, keys, buttons, commands = [], {}, {}, []
        self._errors, self._names, poses = {}, {}, []
        multi_owner = len({b.get("owner") for b in bindings if type(b) is dict and b.get("owner")}) > 1
        multi_action_slots = {} if multi_owner else None
        for index, binding in enumerate(bindings):
            row = None if index in self.skip else _lower(binding, model, scope, nq, nv, multi_action_slots)
            if row is None:
                rest.append((index, binding))
                continue
            kind, start, vstart = row[:3]
            number = len(rows)
            if isinstance(kind, _Command):
                plan = kind
                n = plan.dim
                # The command table: the axes' baseline, then the key mappings, then the pose.
                at = len(ints)
                ints.append(len(plan.axes))
                constants = []
                for name, constant in plan.axes:
                    if name == "":
                        ints.extend((0, 0))
                    else:
                        ints.extend((1, len(slots)))
                        slots.append(name)
                    constants.append(constant)
                defaults = len(reals)
                reals.extend(constants)
                ints.append(len(plan.mappings))
                tuples_at = len(ints)
                ints.append(0)  # where the mappings' own places start, set once the keys are in
                row_errors, entries = [], []
                for entry in plan.mappings:  # the keys' flags first, then the mappings' own places
                    all_at = self._key_flags(entry["all"], keys, ints)
                    any_at = self._key_flags(entry["any"], keys, ints)
                    button = -1
                    if entry["button"] is not None:
                        # The button's flag is one per mapped button, after the keys' flags.
                        buttons.setdefault(entry["button"], len(buttons))
                        button = len(ints)
                        ints.append(-1)
                    ranges = entry["ranges"]
                    ranges_at = len(reals)
                    reals.extend(value for pair in ranges for value in pair)
                    table_at, one_hot = len(reals), 0
                    if entry["table"] is not None:
                        one_hot = entry["kind"]
                        reals.extend(entry["table"] if one_hot == 0 else [entry["table"][0], entry["table"][1]])
                    entries.append((all_at, len(entry["all"]), any_at, len(entry["any"]), button, ranges_at,
                                    len(ranges), entry["invalid"], one_hot, table_at))
                    row_errors.append(entry["error"])
                for position, entry in enumerate(entries):
                    if entry[4] >= 0:
                        ints[entry[4]] = len(keys) + buttons[plan.mappings[position]["button"]]
                ints[tuples_at] = len(ints)
                for entry in entries:
                    ints.extend(entry)
                self._errors[number] = row_errors
                if plan.pose is None:
                    ints.extend((0, -1, -1, -1))
                else:
                    indices, settings = plan.pose
                    p = len(ints)
                    ints.extend((1, 3 * len(poses), p + 4, len(reals)))
                    ints.extend(indices)
                    reals.extend(settings)
                    poses.append((binding["nodeId"], 3 * len(poses)))
                commands.append((number, binding["nodeId"], plan))
                self._names[number] = [name for name, _constant in plan.axes]
                _manual_active_by_node[binding["nodeId"]] = False  # no physical input: never active
                row_kind, gather, flags, scale, command_at = "command", at, 0, -1, at
            elif kind == "constant":
                row_kind, n = "constant", len(row[3])
                gather, flags, scale, command_at = 0, 0, -1, -1
                defaults = len(reals)
                reals.extend(row[3])
            else:
                row_kind = kind
                length, indices, defaults_table, scale_table = row[3:]
                n = indices.size
                ints.append(length)
                ints.extend(indices.tolist())
                gather = len(ints) - n - 1
                flags, columns = 0, []
                for which, (value, table) in enumerate((defaults_table, scale_table)):
                    if value is None and not table:
                        columns.append(-1)
                    elif value is not None:
                        columns.append(len(reals))
                        reals.append(float(value))
                        flags |= run.SCALAR_DEFAULTS if which == 0 else run.SCALAR_SCALE
                    else:
                        columns.append(len(reals))
                        reals.extend(table)
                defaults, scale = columns
                command_at = -1
            self.has_actions |= row_kind == "actions"
            rows.append([kinds[row_kind], size, n, start, vstart, flags, gather, defaults, scale, command_at, -1])
            self._of_row.append(index)
            adopted.append((binding["processor"], binding["processor"].output_buffers, size, n))
            size += n
        self.values = np.zeros(size + run.SCRATCH, dtype=_FLOAT32)
        self.params = np.zeros(len(slots), dtype=np.float64)
        # One flag per mapped key, then one per mapped gamepad button.
        self.flags = np.zeros(len(keys) + len(buttons), dtype=np.int8)
        self._buttons = tuple((name, len(keys) + index) for name, index in buttons.items())
        self.state = np.zeros(3 * len(poses), dtype=np.float64)
        for node, offset in poses:
            _compiled_pose_states[node] = self.state[offset:offset + 3]
        self.rowflags = np.zeros(len(rows), dtype=np.int8)
        self._slots, self._keys, self._pressed = tuple(slots), keys, None
        # The outputs become the processors' own buffers: what reads them sees every step's values.
        self._adopted = tuple(
            (processor, buffers, self.values[out:out + n])
            for (processor, buffers, out, n), row in zip(adopted, rows)
        )
        for _processor, buffers, view in self._adopted:
            buffers[0] = view
        # Where a plan's compiled loop reads a buffer, the row writes the loop's block as well.
        self._fed, extra = [], self.values
        for (processor, _buffers, _view), row in zip(self._adopted, rows):
            readers = _tape.readers_of(processor)
            if readers and extra is self.values:
                extra = readers[0][0].values
            for unit, slot, offset, length in readers:
                if slot == 0 and length == row[run.N] and unit.values is extra:
                    row[run.EXTRA] = len(ints)
                    ints.extend((1, offset))
                    unit.feed(processor, slot, _view, self)
                    self._fed.append((unit, processor, slot))
                    break
        self.extra = extra
        self.code = np.array(rows, dtype=np.int64).reshape(-1, run.WIDTH)
        self.ints = np.array(ints, dtype=np.int64)
        self.reals = np.array(reals, dtype=np.float64)
        self.qpos, self.qvel = np.zeros(nq, dtype=np.float64), np.zeros(nv, dtype=np.float64)
        self.multi_actions = tuple(
            (owner, offset, dim) for owner, (offset, dim) in (multi_action_slots or {}).items()
        )
        multi_total = sum(dim for _owner, _offset, dim in self.multi_actions)
        self.action = np.zeros(multi_total, dtype=_FLOAT32)
        self.quaternions = np.array(
            quaternions_of(model) if quaternions is None else quaternions, dtype=np.int64
        ).reshape(-1)
        self.rest = tuple(rest)
        #: The bindings the program writes (a frozenset: a filler asks per binding).
        self.written = frozenset(self._of_row)
        self._commands = tuple(
            (number, node, self.values[rows[number][1]:rows[number][1] + rows[number][2]], plan.touch,
             plan.mapped)
            for number, node, plan in commands)
        self._touch_rows = any(touch for _n, _node, _view, touch, _mapped in self._commands)
        self._last, self._skipped, self.skipped = {}, (), ()
        self._released = False
        self._run, self._k = run.run, run

    @staticmethod
    def _key_flags(codes, keys, ints):
        """The offset in ``ints`` of these keys' flags (one flag per distinct code)."""
        at = len(ints)
        ints.extend(keys.setdefault(code, len(keys)) for code in codes)
        return at

    def intact(self):
        """Whether what the program was built from is still what it runs: the same binding dicts,
        and each supported processor still holding its view as ``output_buffers[0]``."""
        bindings = self.bindings
        return (not self._released and len(bindings) == len(self._items)
                and all(map(is_same, bindings, self._items))
                and all(buffers is processor.output_buffers and buffers[0] is view
                        for processor, buffers, view in self._adopted))

    def release(self):
        """The program no longer runs: the compiled loop copies what it was fed again, and the
        program is not used again (a filler that bypasses it calls this before ``fill_observation``
        hands the processors other buffers)."""
        self._released = True
        for unit, processor, slot in self._fed:
            unit.unfeed(processor, slot, self)
        self._fed = []

    def run(self, qpos, qvel, last_action, entry, read=None):
        """One call over the state. ``entry`` is set for a simulation state (whole-state checks);
        ``read`` gives a named parameter's value (the context's ``parameters``)."""
        if qpos is not self.qpos:  # a filler may have filled the buffers itself
            np.copyto(self.qpos, qpos)
            np.copyto(self.qvel, qvel)
        action, length = self.action, 0
        if last_action is not None:
            if self.multi_actions:
                length = action.size
                for owner, offset, dim in self.multi_actions:
                    raw = last_action[owner]
                    if raw is None:
                        action[offset:offset + dim] = 0.0
                    else:
                        n = raw.size
                        action[offset:offset + n] = raw
                        if n < dim:
                            action[offset + n:offset + dim] = 0.0
            else:
                length = last_action.size
                if length > action.size:
                    self.action = action = np.zeros(length, dtype=_FLOAT32)
                np.copyto(action[:length], last_action)
        params = self.params
        if params.size:
            if read is None:
                raise ObservationError(
                    "[botlab] obs-commands requires a parameters callable in the observation context"
                )
            for slot, name in enumerate(self._slots):
                params[slot] = read(name)
        flags = self.flags
        if self._keys:
            pressed = _INPUT["pressed_keys"]
            if pressed is not self._pressed and pressed != self._pressed:
                for code, index in self._keys.items():
                    flags[index] = code in pressed
                self._pressed = pressed
        for name, index in self._buttons:
            flags[index] = gamepad_button_pressed(name)
        self._leave()
        result = self._run(self.code, self.ints, self.reals, self.qpos, self.qvel, action,
                           self.values, self.quaternions, entry, length, params, flags, self.state,
                           self.rowflags, self.extra)
        if result:
            raise self._error(result)
        for number, node, view, _touch, _mapped in self._commands:
            if number in self._skipped:  # fill_observation reports that one, and readopt notes it
                continue
            data = view.tobytes()
            if data != self._last.get(node):
                self._last[node] = data
                _readback[node] = {name: float(view[k]) for k, name in enumerate(self._names[number])
                                   if name and k < view.size}

    def _leave(self):
        """The command rows ``fill_observation`` fills this step: one with an injected vector, or
        one the page's touch buttons override. Looked for only when a command node could be one."""
        if not self._commands:
            return
        touch = self._touch_rows and _INPUT["touch_enabled"]
        injected = _INJECTED_COMMANDS
        now = [number for number, node, _view, capable, mapped in self._commands
               if (mapped and node in injected) or (touch and capable)]
        if now != self._skipped:
            rowflags = self.rowflags
            for number in self._skipped:
                rowflags[number] = 0
            for number in now:
                rowflags[number] = self._k.SKIP
            self._skipped = now
            self.skipped = tuple(self._of_row[number] for number in now)

    def readopt(self):
        """After ``fill_observation`` filled the rows left to it: their vectors go into the
        program's buffers, which stay the processors' own, and where the compiled loop reads them."""
        extra, values, commands = self.extra, self.values, self._commands
        for number in self._skipped:
            processor, _buffers, view = self._adopted[number]
            np.copyto(view, processor.output_buffers[0])
            processor.output_buffers[0] = view
            for _row, node, command_view, _touch, _mapped in commands:
                if command_view is view:
                    self._last[node] = view.tobytes()  # what fill_observation reported
            copies = self.code[number, self._k.EXTRA]
            if copies >= 0 and extra is not values:
                for d in range(self.ints[copies]):
                    where = self.ints[copies + 1 + d]
                    extra[where:where + view.size] = view

    def _error(self, result):
        k = self._k
        kind, row, index = result >> 48, (result >> 24) & 0xFFFFFF, result & 0xFFFFFF
        if kind == k.ENTRY_QPOS:
            return ObservationError(f"[observations] non-finite simulation coordinates: qpos[{index}]")
        if kind == k.ENTRY_QVEL:
            return ObservationError(f"[observations] non-finite simulation coordinates: qvel[{index}]")
        if kind == k.ENTRY_QUATERNION:
            place = int(self.quaternions[index])
            return ObservationError(
                f"[observations] qpos[{place}:{place + 4}] is not a unit quaternion (a floating base or a ball joint)"
            )
        binding = self.bindings[self._of_row[row]]
        where = f'node {binding["nodeId"]} ({binding["type"]})'
        if kind == k.COMMAND_MAPPING:
            return self._errors[row][index]
        if kind == k.SLICE_QPOS:
            return ObservationError(f"[observations] {where}: data.qpos[{index}] must be finite")
        if kind == k.SLICE_QVEL:
            return ObservationError(f"[observations] {where}: data.qvel[{index}] must be finite")
        if kind == k.SLICE_ACTION:
            return ObservationError(f"[observations] {where}: last action value {index} must be finite")
        return ObservationError(f"[observations] {where}: value {index} is not finite")


class ObservationRunner:
    """The program of one list of bindings, built again when the list, a binding, a processor or
    an output buffer is replaced, or after a reset (``reset``)."""

    def __init__(self, model, quaternions=None):
        self._model, self._quaternions = model, quaternions
        self._program = None

    def reset(self):
        self._release()
        self._program = None

    def _release(self):
        if self._program is not None:
            self._program.release()

    def program(self, bindings, skip=()):
        program = self._program
        if (program is None or program.bindings is not bindings or program.skip != frozenset(skip)
                or not program.intact()):
            self._release()
            self._program = program = ObservationProgram(bindings, self._model, self._quaternions, skip)
        return program

    @staticmethod
    def usable(program, last_action):
        """Whether the program can run for this action: single-robot uses a 1-D float32 array;
        multi-robot groups accept a per-owner mapping of 1-D float32 arrays."""
        if not program.has_actions:
            return True
        if program.multi_actions:
            if last_action is None:
                return True
            if not isinstance(last_action, Mapping):
                return False
            for owner, _offset, dim in program.multi_actions:
                if owner not in last_action:
                    return False
                raw = last_action[owner]
                if raw is not None and not (
                    type(raw) is np.ndarray and raw.ndim == 1 and raw.dtype == _FLOAT32 and raw.size <= dim
                ):
                    return False
            return True
        return _usable_action(last_action)

    def fill(self, bindings, context, skip=(), entry=1):
        """Fill every binding of the list from ``context["data"]`` and ``context["last_action"]``."""
        program = self.program(bindings, skip)
        last_action = context.get("last_action")
        data = context["data"]
        if self.usable(program, last_action):
            program.run(data.qpos, data.qvel, last_action if program.has_actions else None, entry,
                        context.get("parameters"))
            pending = tuple(program.rest) + tuple((index, bindings[index]) for index in program.skipped)
        else:
            # Every binding by fill_observation, which hands the processors other buffers: the
            # loop copies them itself again, and the program is built anew at the next step.
            program.release()
            pending = tuple((index, binding) for index, binding in enumerate(bindings)
                            if index not in program.skip)
        for _index, binding in pending:
            fill_observation(binding, context)
        if program.skipped:
            program.readopt()
