"""Rate-limited camera gimbal (cameraGimbal.ts mirror).

The preset block ``gimbal: {pan?: {parameter, range: [min, max], maxRate},
tilt?: {...}, stabilize: boolean}`` puts a camera on a gimbal. Targets are the
values, in degrees, of the project parameters the stages name; the reported
angles are radians. Each stage moves towards its target at no more than
``maxRate`` per second of simulation time and is limited to its ``range``.

The mount orientation is computed in MuJoCo's z-up world frame here, while
the browser composes three.js quaternions in its y-up camera frame; the
result is the same rotation (see ``camera_gimbal_mount_matrix``).
"""

import math

import numpy as np

from ._camera_labels import UNDEFINED, js_number, js_shown, js_shown_value, js_string_array
from ._values import _error

TAG = "CameraGimbal"
DEG_TO_RAD = math.pi / 180

GIMBAL_KEYS = ("pan", "tilt", "stabilize")
AXIS_KEYS = ("parameter", "range", "maxRate")


def _mapping_record(value, field):
    if not isinstance(value, dict):
        raise _error(TAG, f"{field} must be a mapping")
    return value


def _assert_only_keys(record, allowed, field):
    unknown = [key for key in record if key not in allowed]
    if unknown:
        raise _error(TAG, f"{field} has unknown keys {js_string_array(unknown)}")


def _finite_number(value, field):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not math.isfinite(float(value))
    ):
        raise _error(TAG, f"{field} must be a finite number (got {js_shown_value(value)})")
    return float(value)


def _parse_range(value, field):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise _error(TAG, f"{field} must be [min, max]")
    low = _finite_number(value[0], f"{field}[0]")
    high = _finite_number(value[1], f"{field}[1]")
    if low >= high:
        raise _error(
            TAG, f"{field} must satisfy min < max (got [{js_number(low)}, {js_number(high)}])"
        )
    return [low, high]


def _parse_axis(value, axis):
    field = f"gimbal.{axis}"
    record = _mapping_record(value, field)
    _assert_only_keys(record, AXIS_KEYS, field)
    parameter = record.get("parameter")
    if not isinstance(parameter, str) or not parameter.strip():
        raise _error(TAG, f"{field}.parameter must be a non-empty string")
    axis_range = _parse_range(record.get("range", UNDEFINED), f"{field}.range")
    max_rate = _finite_number(record.get("maxRate", UNDEFINED), f"{field}.maxRate")
    if max_rate <= 0:
        raise _error(TAG, f"{field}.maxRate must be greater than 0")
    return {"parameter": parameter, "range": axis_range, "maxRate": max_rate}


def read_camera_gimbal_config(value):
    """``readCameraGimbalConfig``: strictly read the ``gimbal`` preset block.

    Everything present is validated; nothing is defaulted, aliased or
    coerced. A stage the preset does not declare reads ``None``.
    """
    record = _mapping_record(value, "gimbal")
    _assert_only_keys(record, GIMBAL_KEYS, "gimbal")
    pan = None if "pan" not in record else _parse_axis(record["pan"], "pan")
    tilt = None if "tilt" not in record else _parse_axis(record["tilt"], "tilt")
    if pan is None and tilt is None:
        raise _error(TAG, "gimbal needs pan or tilt")
    if pan is not None and tilt is not None and pan["parameter"] == tilt["parameter"]:
        raise _error(TAG, "gimbal.pan and gimbal.tilt must name distinct parameters")
    stabilize = record.get("stabilize")
    if not isinstance(stabilize, bool):
        raise _error(
            TAG, f"gimbal.stabilize must be a boolean (got {js_shown(record, 'stabilize')})"
        )
    return {"pan": pan, "tilt": tilt, "stabilize": stabilize}


def _axis_limits(axis):
    if axis is None:
        return None
    return {
        "min": axis["range"][0] * DEG_TO_RAD,
        "max": axis["range"][1] * DEG_TO_RAD,
        "maxRate": axis["maxRate"] * DEG_TO_RAD,
    }


def _clamp(value, limits):
    return min(max(value, limits["min"]), limits["max"])


def _slew(current, target, max_step):
    """Move ``current`` towards ``target`` by at most ``max_step``, never past it."""
    delta = target - current
    if abs(delta) <= max_step:
        return target
    return current + math.copysign(max_step, delta)


def _read_target(value, axis):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) \
            or not math.isfinite(float(value)):
        raise _error(
            TAG,
            f"{axis} target must be a finite number of degrees (got {js_shown_value(value)})",
        )
    return float(value) * DEG_TO_RAD


class CameraGimbalState:
    """Rate-limited pan/tilt state of one camera, advanced by simulation time.

    Targets are degrees, reported angles are radians. The first call only
    records the time, so the angles start at the reset position whatever the
    clock says.
    """

    def __init__(self, config):
        self.config = config
        self._pan_limits = _axis_limits(config["pan"])
        self._tilt_limits = _axis_limits(config["tilt"])
        self._pan = 0.0
        self._tilt = 0.0
        self._last_time = None
        self.reset()

    @property
    def angles(self):
        """Actual angles in radians."""
        return {"pan": self._pan, "tilt": self._tilt}

    def reset(self):
        """Back to the zero position (clamped into each range); the next ``update`` does not move."""
        self._pan = _clamp(0.0, self._pan_limits) if self._pan_limits else 0.0
        self._tilt = _clamp(0.0, self._tilt_limits) if self._tilt_limits else 0.0
        self._last_time = None

    def update(self, target, sim_time):
        """Advance to ``sim_time`` and return the actual angles in radians.

        The target of a stage the preset does not declare is ignored and that
        angle stays 0. Calling again with the same ``sim_time`` changes
        nothing. A ``sim_time`` earlier than the previous call means the
        simulation was reset: the stages go back to the zero position on that
        call.
        """
        if isinstance(sim_time, bool) or not isinstance(
            sim_time, (int, float, np.integer, np.floating)
        ) or not math.isfinite(float(sim_time)):
            raise _error(
                TAG, f"simTime must be a finite number (got {js_shown_value(sim_time)})"
            )
        sim_time = float(sim_time)
        # Validate before touching the state: a rejected call must not consume simulation time.
        pan_goal = (
            _clamp(_read_target(target.get("pan", UNDEFINED), "pan"), self._pan_limits)
            if self._pan_limits else 0.0
        )
        tilt_goal = (
            _clamp(_read_target(target.get("tilt", UNDEFINED), "tilt"), self._tilt_limits)
            if self._tilt_limits else 0.0
        )
        if self._last_time is not None and sim_time < self._last_time:
            self.reset()
        elapsed = 0.0 if self._last_time is None else sim_time - self._last_time
        self._last_time = sim_time
        if self._pan_limits:
            self._pan = _slew(self._pan, pan_goal, self._pan_limits["maxRate"] * elapsed)
        if self._tilt_limits:
            self._tilt = _slew(self._tilt, tilt_goal, self._tilt_limits["maxRate"] * elapsed)
        return self.angles


def yaw_only_matrix(rotation):
    """The world yaw of a z-up rotation matrix, the way three.js reads it.

    Mirrors ``Euler.setFromQuaternion(quaternion, 'YXZ').y`` of the same
    orientation expressed in the y-up camera frame: the turn about world up
    of the intrinsic yaw-pitch-roll split (the body's roll is undone first,
    so it is not in general the heading of the forward axis), and a second
    rule when the forward axis is within a hair of straight up or down.
    """
    if abs(float(rotation[2, 1])) < 0.9999999:
        yaw = math.atan2(-float(rotation[0, 1]), float(rotation[1, 1]))
    else:
        yaw = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
    cos, sin = math.cos(yaw), math.sin(yaw)
    return np.asarray([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def axis_angle_matrix(axis, angle):
    """Rodrigues' rotation about a unit ``axis`` (z-up world frame)."""
    axis = np.asarray(axis, dtype=np.float64)
    cos, sin = math.cos(angle), math.sin(angle)
    cross = np.asarray(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
    )
    return cos * np.eye(3) + (1.0 - cos) * np.outer(axis, axis) + sin * cross


def camera_gimbal_mount_matrix(angles, base_matrix, local_rotation, stabilize):
    """Orientation of a gimbal camera mount, in MuJoCo world coordinates.

    ``camera = mount * localRotation``, so the pose uses the result where the
    plain frame rotation would go. Signs: pan is a right-handed turn about the
    base's up axis, so **positive pan looks left**; tilt is a right-handed
    turn about the camera's own right axis, so **positive tilt looks up**.
    Pan is applied after tilt, so the tilt axis turns with the pan stage.

    ``base_matrix`` is the camera target's world rotation, ``local_rotation``
    the camera's rest rotation; it only supplies the right axis, which is why
    a preset such as the default ``cameraEulerDeg: [0, -90, 0]`` (looking
    along the target's +X) tilts instead of rolling. With ``stabilize`` the
    base is reduced to its world yaw first, exactly as ``rayAlignment: yaw``
    does.
    """
    right_axis = np.asarray(local_rotation, dtype=np.float64)[:, 0]
    if abs(float(right_axis[2])) > 1 - 1e-9:
        raise _error(
            TAG,
            "the camera's right axis must not be parallel to the up axis; check the camera roll",
        )
    mount = np.asarray(base_matrix, dtype=np.float64)
    if stabilize:
        mount = yaw_only_matrix(mount)
    return mount @ axis_angle_matrix((0.0, 0.0, 1.0), angles["pan"]) @ axis_angle_matrix(
        right_axis, angles["tilt"]
    )
