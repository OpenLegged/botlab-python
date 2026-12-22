"""obs-commands vector assembly (mujocoObservationCommands.ts local subset mirror)
and the CLI/AI command injection behind it. Physical keyboard / gamepad / touch
input lives in ``_command_input``, which wraps this module's mapped and
pose-velocity stages.
"""

import math
import re
from functools import lru_cache

import numpy as np

from ._kinematics import _base_body_index, _has_root_free_joint
from ._values import (
    _error,
    _first_present,
    _flat,
    _is_integer,
    _number,
    parse_number_list,
    vector_from,
)

DEFAULT_COMMAND_DIM = 5


# ---------------------------------------------------------------------------
# mujocoObservationCommands.ts mirror — local (non-interactive) subset
# ---------------------------------------------------------------------------

# mujocoObservationCommands.ts pose-velocity constants (config keys keep
# camelCase).
DEFAULT_POSE_VELOCITY_LOOKAHEAD = 2.0
DEFAULT_POSE_VELOCITY_STIFFNESS = 2.0
DEFAULT_HEADING_STIFFNESS = 2.0
DEFAULT_TARGET_DISTANCE_THRESHOLD = 0.4
FORWARD_ACTIVE_EPSILON = 1e-4
YAW_ACTIVE_EPSILON = 1e-4

# keyboardCommands.ts commandAxisConfig defaults.
_DEFAULT_COMMAND_AXIS_MIN = (-1.0, -1.0, -1.0)
_DEFAULT_COMMAND_AXIS_MAX = (1.0, 1.0, 1.0)
_DEFAULT_COMMAND_AXIS_INDICES = (0, 1, 2)


def _clamp(value, minimum, maximum):
    return min(max(value, minimum), maximum)


def _wrap_pi(value):
    wrapped = value
    while wrapped > math.pi:
        wrapped -= 2 * math.pi
    while wrapped < -math.pi:
        wrapped += 2 * math.pi
    return wrapped


def _finite_number_field(raw, field, fallback):
    """``finiteNumber``: missing/empty keeps the fallback, non-finite errors."""
    if raw is None or raw == "":
        return fallback
    value = _number(raw)
    if math.isfinite(value):
        return value
    raise _error("mujocoObservations", f"{field} must be finite")


def _positive_finite_number(raw, field, fallback):
    value = _finite_number_field(raw, field, fallback)
    if value > 0:
        return value
    raise _error("mujocoObservations", f"{field} must be > 0")


def _non_negative_finite_number(raw, field, fallback):
    value = _finite_number_field(raw, field, fallback)
    if value >= 0:
        return value
    raise _error("mujocoObservations", f"{field} must be >= 0")


# ---------------------------------------------------------------------------
# keyboardCommands.ts commandAxisConfig mirror (axis indices/bounds)
# ---------------------------------------------------------------------------


def _axis_number_list(raw, field):
    """``finiteNumberList`` input decoding: string / list / numeric array."""
    if isinstance(raw, str):
        return [_number(part) for part in raw.replace(",", " ").split() if part]
    if isinstance(raw, (list, tuple, np.ndarray)):
        return [_number(item) for item in raw]
    raise _error("keyboardCommands", f"{field} must be a number list")


def _command_axis_indices(config, dim):
    raw = config.get("commandIndices")
    if raw is None or raw == "":
        values = list(_DEFAULT_COMMAND_AXIS_INDICES)
    else:
        values = _axis_number_list(raw, "commandIndices")
        if len(values) != 3:
            raise _error(
                "keyboardCommands", "commandIndices must contain exactly 3 numbers"
            )
    if not all(math.isfinite(value) for value in values):
        raise _error("keyboardCommands", "commandIndices contains a non-finite number")
    if any(not _is_integer(value) for value in values):
        raise _error("keyboardCommands", "commandIndices must contain integers")

    seen = set()
    for index in values:
        if index < 0 or index >= dim:
            raise _error(
                "keyboardCommands",
                f"command index {index:g} is outside dim {dim}",
            )
        if index in seen:
            raise _error("keyboardCommands", f"duplicate command index {index:g}")
        seen.add(index)
    # Validated integers, cast for use as array/list indices.
    return [int(value) for value in values]


def _command_axis_bounds(raw, field, dim, indices, fallback):
    if raw is None or raw == "":
        values = list(fallback)
    else:
        values = _axis_number_list(raw, field)
    if len(values) != 3 and len(values) != dim:
        raise _error("keyboardCommands", f"{field} must contain 3 or {dim} numbers")
    if not all(math.isfinite(value) for value in values):
        raise _error("keyboardCommands", f"{field} contains a non-finite number")
    return values if len(values) == 3 else [values[index] for index in indices]


def command_axis_config(config, dim):
    """``commandAxisConfig``: the 3 command axes' indices and bounds."""
    config = config or {}
    indices = _command_axis_indices(config, dim)
    minimum = _command_axis_bounds(
        config.get("cmdMin"), "cmdMin", dim, indices, _DEFAULT_COMMAND_AXIS_MIN
    )
    maximum = _command_axis_bounds(
        config.get("cmdMax"), "cmdMax", dim, indices, _DEFAULT_COMMAND_AXIS_MAX
    )
    for i in range(3):
        if minimum[i] > maximum[i]:
            raise _error("keyboardCommands", f"cmdMin[{i}] must be <= cmdMax[{i}]")
    return {"indices": indices, "min": minimum, "max": maximum}


def _parse_root_x_range(raw, label):
    values = parse_number_list(raw, label)
    if not values or len(values) != 2:
        raise _error("mujocoObservations", f"{label} must contain exactly 2 numbers")
    if values[0] > values[1]:
        raise _error("mujocoObservations", f"{label}[0] must be <= {label}[1]")
    return (values[0], values[1])


def _parse_root_x_ranges(raw, label):
    if raw is None or raw == "":
        return []
    if isinstance(raw, (list, tuple, np.ndarray)) and (
        not raw or not isinstance(raw[0], (list, tuple, np.ndarray))
    ):
        flat = parse_number_list(raw, label) or []
        if len(flat) == 2:
            return [(flat[0], flat[1])]
        if len(flat) % 2 != 0:
            raise _error(
                "mujocoObservations", f"{label} flat list must contain range pairs"
            )
        return [
            _parse_root_x_range([flat[i * 2], flat[i * 2 + 1]], f"{label}[{i}]")
            for i in range(len(flat) // 2)
        ]
    if isinstance(raw, (str, bool, int, float, np.integer, np.floating)):
        flat = parse_number_list(raw, label) or []
        if len(flat) == 2:
            return [(flat[0], flat[1])]
        if len(flat) % 2 != 0:
            raise _error(
                "mujocoObservations", f"{label} flat list must contain range pairs"
            )
        return [
            _parse_root_x_range([flat[i * 2], flat[i * 2 + 1]], f"{label}[{i}]")
            for i in range(len(flat) // 2)
        ]
    if not isinstance(raw, (list, tuple)):
        raise _error("mujocoObservations", f"{label} must be a range or range list")
    return [_parse_root_x_range(item, f"{label}[{i}]") for i, item in enumerate(raw)]


def _yaw_from_quaternion(qw, qx, qy, qz):
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def _root_pose_2d(context):
    """``rootPose2d``: the root's world (x, y, yaw) pose, read inside the
    observing robot's scope (``qposOffset`` / ``namePrefix`` of the context)."""
    model, data = context["model"], context["data"]
    if _has_root_free_joint(model, data, context):
        qpos = _flat(data.qpos, "data.qpos")[context.get("qposOffset", 0):]
        return (
            float(qpos[0]),
            float(qpos[1]),
            _yaw_from_quaternion(qpos[3], qpos[4], qpos[5], qpos[6]),
        )
    index = _base_body_index(model, context.get("namePrefix"))
    xpos = _flat(data.xpos, "data.xpos")
    xquat = _flat(data.xquat, "data.xquat")
    pos_start = index * 3
    quat_start = index * 4
    return (
        float(xpos[pos_start]),
        float(xpos[pos_start + 1]),
        _yaw_from_quaternion(
            xquat[quat_start],
            xquat[quat_start + 1],
            xquat[quat_start + 2],
            xquat[quat_start + 3],
        ),
    )


def _root_pose_x(context):
    """x coordinate of rootPose2d (mujocoObservationCommands.ts)."""
    return _root_pose_2d(context)[0]


def _write_command_mapping(output, mapping, label):
    values = mapping.get("values")
    if values is not None:
        output[:] = vector_from(values, len(output), f"{label}.values")
        return
    index = _number(mapping.get("index"))
    if not _is_integer(index) or index < 0 or index >= len(output):
        raise _error(
            "mujocoObservations",
            f"{label}.index must be an integer in [0, {len(output) - 1}]",
        )
    raw_value = mapping.get("value")
    value = 1.0 if raw_value is None or raw_value == "" else _number(raw_value)
    if not math.isfinite(value):
        raise _error("mujocoObservations", f"{label}.value must be finite")
    output.fill(0.0)
    output[int(index)] = value


def _command_key_list(raw, mapping, field):
    """``commandKeyList``: every mapping key normalizes like a binding key.

    ``raw`` is a declaration, so the normalized codes are remembered by what
    it says (``mapping`` / ``field`` name it in errors, see
    ``_command_key_codes``); an invalid key still fails the step that first
    reads it, with the same message."""
    if raw is None or raw == "":
        return ()
    if isinstance(raw, str):
        keys = raw
    elif isinstance(raw, (list, tuple)):
        keys = tuple(str(value).strip() for value in raw if str(value).strip())
    else:
        raise _error(
            "mujocoObservations",
            f"commandMappings[{mapping}].{field} must be a string or string array",
        )
    return _command_key_codes(keys, mapping, field)


@lru_cache(maxsize=1024)
def _command_key_codes(keys, mapping, field):
    """The mappings are read every control step and their key names do not
    change: ``keys`` is remembered as declared, a space / comma separated
    string or a tuple of names. ``mapping`` is the mapping's place in
    ``commandMappings`` and ``field`` the gate it declares (``keys`` /
    ``anyKeys``): together they name it in errors,
    ``commandMappings[<mapping>].<field>[<index>]``."""
    from .._command_input import normalize_command_key_code

    if isinstance(keys, str):
        keys = [part for part in re.split(r"[\s,]+", keys) if part]
    return tuple(
        normalize_command_key_code(key, f"commandMappings[{mapping}].{field}[{index}]")
        for index, key in enumerate(keys)
    )


def _local_command_mapping_active(mapping, index, pressed):
    """``commandMappingActive`` against the forwarded key / gamepad snapshot.

    ``index`` is the mapping's place in ``commandMappings`` (it names the
    mapping in errors) and ``pressed`` the pressed-key set, read once per
    mapped vector: nothing samples the page's input while its mappings are
    checked. A gamepad button trigger reads the pad snapshot itself."""
    all_keys = _command_key_list(_first_present(mapping, ("keys", "allKeys")), index, "keys")
    any_keys = _command_key_list(
        _first_present(mapping, ("key", "anyKey", "anyKeys")), index, "anyKeys"
    )
    if all_keys and not all(key in pressed for key in all_keys):
        return False
    if any_keys and not any(key in pressed for key in any_keys):
        return False
    # 手柄按钮触发器（gamepad.yaml 的 mappings）：与键盘和弦同一张映射表。
    button = mapping.get("button")
    if isinstance(button, str) and button:
        from .._command_input import gamepad_button_pressed

        if not gamepad_button_pressed(button):
            return False
    return True


def _mapped_command_vector(config, output, context, node_id=None):
    # CLI/AI 命令注入优先于实体按键/手柄映射（浏览器侧 runtimeIoCommands 的
    # 本地镜像）：注入向量整段覆盖，清回静息码由注入方负责。
    if node_id is not None:
        injected = _INJECTED_COMMANDS.get(node_id)
        if injected is not None:
            output[:] = vector_from(injected, len(output), "injected command values")
            return output
    raw_mappings = _first_present(config, ("commandMappings", "commandMap", "mappings"))
    if raw_mappings is None or raw_mappings == "":
        return output
    if not isinstance(raw_mappings, (list, tuple)):
        raise _error("mujocoObservations", "commandMappings must be an array")

    from .._command_input import pressed_keys

    pressed = pressed_keys()
    for i, mapping in enumerate(raw_mappings):
        if not isinstance(mapping, dict):
            raise _error("mujocoObservations", f"commandMappings[{i}] must be an object")
        if not _local_command_mapping_active(mapping, i, pressed):
            continue
        label = f"commandMappings[{i}]"
        ranges = [
            *_parse_root_x_ranges(
                _first_present(mapping, ("rootXRange", "rootRange")), f"{label}.rootXRange"
            ),
            *_parse_root_x_ranges(
                _first_present(mapping, ("rootXRanges", "rootRanges")), f"{label}.rootXRanges"
            ),
        ]
        if ranges:
            x = _root_pose_x(context)
            if not any(minimum <= x <= maximum for minimum, maximum in ranges):
                continue
        _write_command_mapping(output, mapping, label)
        return output
    return output


def _object_command_vector(raw, dim):
    def part(*keys):
        for key in keys:
            if key in raw and raw[key] is not None:
                return raw[key]
        return 0
    return vector_from(
        [
            part("grasp"),
            part("linX", "vx", "x"),
            part("linY", "vy", "y"),
            part("yaw", "wz"),
            part("pitch"),
        ],
        dim,
        "obs-commands",
    )


_pose_velocity_state_by_node = {}
#: The same state where the observation program keeps it (``botlab._runtime._observe``): node
#: id -> its three floats (centerY, targetX, wasForwardActive), which a reset zeroes.
_compiled_pose_states = {}

# Discrete command injection (node id -> values): the headless counterpart of
# the browser's CLI/AI command channel (``runtimeIoCommands``). Physical
# keyboard / gamepad / touch input lives in ``_command_input``, fed by the
# display session when a presentation page is attached.
_INJECTED_COMMANDS = {}


def set_injected_command(node_id, values):
    """Inject one mapped commands node's value from the next control step on.

    Mirrors the browser's ``runtimeIoCommands``: the injected vector covers the
    whole node output (overriding held key mappings) until
    :func:`clear_injected_commands` or the matching ``set_injected_command``
    call replaces it. ``HeadlessRun.set_command`` range-checks the values
    against the node's mapping codes before calling this.
    """
    _INJECTED_COMMANDS[str(node_id)] = tuple(float(value) for value in values)


def clear_injected_commands(node_id=None):
    """Drop one node's injection, or all of them (``reset`` semantics: the
    commands fall back to their resting codes)."""
    if node_id is None:
        _INJECTED_COMMANDS.clear()
    else:
        _INJECTED_COMMANDS.pop(str(node_id), None)


def clear_pose_velocity_states(node_id=None):
    """``resetPoseVelocityCommandState``: drop one node's state or all of it.

    The controller reset/dispose loop calls this per obs-commands node so a
    replayed run re-anchors centerY/targetX from the reset pose instead of
    the pre-reset trajectory.
    """
    if node_id is None:
        _pose_velocity_state_by_node.clear()
        for state in _compiled_pose_states.values():
            state[:] = 0.0
        return
    _pose_velocity_state_by_node.pop(node_id, None)
    state = _compiled_pose_states.get(node_id)
    if state is not None:
        state[:] = 0.0


def _pose_velocity_command_vector(config, node_id, output, context):
    """``poseVelocityCommandVector`` (mujocoObservationCommands.ts).

    Waypoint-tracking rewrite of the command vector against the root pose:
    while a forward command is active the robot steers toward a lookahead
    target on the line it was walking (centerY anchors the lateral target,
    targetX only ever advances). The browser version receives the vector
    after the interactive overrides; the local baseline is the
    parameter-injected vector, which is exactly the browser's no-input
    behavior. This is per-control-step scalar math, so it follows the TS
    line by line instead of vectorizing.
    """
    config = config or {}
    if config.get("poseVelocityCommand") not in (True, "true", 1, "1"):
        return output
    if context is None:
        raise _error(
            "mujocoObservations",
            "poseVelocityCommand requires MuJoCo model/data context",
        )
    if len(output) < 3:
        raise _error(
            "mujocoObservations", "poseVelocityCommand requires command dim >= 3"
        )
    if not node_id:
        raise _error(
            "mujocoObservations", "poseVelocityCommand obs-commands requires nodeId"
        )

    axes = command_axis_config(config, len(output))
    indices, minimum, maximum = axes["indices"], axes["min"], axes["max"]
    raw_vx = float(output[indices[0]])
    raw_yaw = float(output[indices[2]])
    yaw_min_forward_velocity = _non_negative_finite_number(
        config.get("yawMinForwardVelocity"), "yawMinForwardVelocity", 0
    )
    # Yaw-only commands still get a minimum forward velocity so the robot
    # keeps walking through turns.
    yaw_forward_assist_active = (
        yaw_min_forward_velocity > 0
        and raw_vx <= FORWARD_ACTIVE_EPSILON
        and abs(raw_yaw) > YAW_ACTIVE_EPSILON
    )
    if yaw_forward_assist_active:
        output[indices[0]] = _clamp(yaw_min_forward_velocity, minimum[0], maximum[0])
        return output

    commanded_vx = float(output[indices[0]])
    forward_active = commanded_vx > FORWARD_ACTIVE_EPSILON
    pose_x, pose_y, pose_yaw = _root_pose_2d(context)

    state = _pose_velocity_state_by_node.get(node_id)
    if state is None or not forward_active or not state["wasForwardActive"]:
        state = {
            "centerY": pose_y,
            "targetX": pose_x
            + _positive_finite_number(
                config.get("targetLookahead"),
                "targetLookahead",
                DEFAULT_POSE_VELOCITY_LOOKAHEAD,
            ),
            "wasForwardActive": forward_active,
        }
        _pose_velocity_state_by_node[node_id] = state

    if not forward_active:
        state["wasForwardActive"] = False
        return output

    lookahead = _positive_finite_number(
        config.get("targetLookahead"),
        "targetLookahead",
        DEFAULT_POSE_VELOCITY_LOOKAHEAD,
    )
    velocity_stiffness = _positive_finite_number(
        config.get("velocityControlStiffness"),
        "velocityControlStiffness",
        DEFAULT_POSE_VELOCITY_STIFFNESS,
    )
    heading_stiffness = _positive_finite_number(
        config.get("headingControlStiffness"),
        "headingControlStiffness",
        DEFAULT_HEADING_STIFFNESS,
    )
    target_distance_threshold = _non_negative_finite_number(
        config.get("targetDisThreshold"),
        "targetDisThreshold",
        DEFAULT_TARGET_DISTANCE_THRESHOLD,
    )

    state["wasForwardActive"] = True
    state["targetX"] = max(state["targetX"], pose_x + lookahead)

    dx = state["targetX"] - pose_x
    dy = state["centerY"] - pose_y
    target_distance = math.hypot(dx, dy)
    if target_distance <= target_distance_threshold:
        output[indices[0]] = 0
        output[indices[1]] = 0
        output[indices[2]] = raw_yaw
        return output

    cos_yaw = math.cos(pose_yaw)
    sin_yaw = math.sin(pose_yaw)
    body_x = cos_yaw * dx + sin_yaw * dy
    body_y = -sin_yaw * dx + cos_yaw * dy
    target_heading = math.atan2(dy, dx)
    heading_command = _wrap_pi(target_heading - pose_yaw) * heading_stiffness

    output[indices[0]] = _clamp(
        body_x * velocity_stiffness, minimum[0], min(maximum[0], commanded_vx)
    )
    output[indices[1]] = _clamp(body_y * velocity_stiffness, minimum[1], maximum[1])
    output[indices[2]] = _clamp(heading_command + raw_yaw, minimum[2], maximum[2])
    return output


def _command_vector(config, node_id, context):
    """``commandVector``: delegated to ``_command_input``, the TypeScript mirror
    of the browser's physical-input pipeline (keyboard / gamepad / touch /
    button modes) around this module's mapped and pose-velocity stages. With
    the neutral input snapshot (no presentation page attached) the vector is
    the parameter-injected baseline, exactly the browser's no-input behavior.
    """
    from .._command_input import command_vector

    return command_vector(config, node_id, context)


def _write_command_parameters(node_data, context):
    raw_names = node_data.get("parameterNames")
    if not isinstance(raw_names, (list, tuple)) or any(
        not isinstance(item, str) for item in raw_names
    ):
        raise _error("botlab", "obs-commands parameterNames must be a string list")
    names = list(raw_names)
    # 常量轴（空串占位）：值取 cmdMin 的恒等对，不查参数。
    cmd_min = None
    if any(name == "" for name in names):
        raw_min = node_data.get("cmdMin")
        if not isinstance(raw_min, (list, tuple)) or len(raw_min) != len(names):
            raise _error(
                "botlab",
                "obs-commands constant axes require a cmdMin vector matching dim",
            )
        cmd_min = [float(item) for item in raw_min]
    parameters = context.get("parameters")
    if not callable(parameters):
        raise _error(
            "botlab",
            "obs-commands requires a parameters callable (name -> float) in "
            "the observation context",
        )
    values = node_data.get("values")
    if not (
        isinstance(values, np.ndarray)
        and values.dtype == np.float32
        and len(values) == len(names)
    ):
        values = np.zeros(len(names), dtype=np.float32)
    for index, name in enumerate(names):
        values[index] = cmd_min[index] if name == "" else parameters(name)
    node_data["values"] = values
