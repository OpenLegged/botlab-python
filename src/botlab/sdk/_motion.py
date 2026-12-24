"""Motion reference signals read in the engine hot path."""
from ._math import norm, normalize, sample_hold
from ._resources import _motion_source_data
from ._signal import Signal, _require_signal, concat, constant, split, where
from ._spatial import quaternion_heading, quaternion_inverse, quaternion_multiply, rotate
from ._vectors import _finite_number, _non_negative_integer, _positive_integer, require_vector


# Use the existing constant-space hold on both native and web runtimes. Stay
# below Pyodide's BigInt boundary for JSON plans (over 140,000 years at 1 kHz).
_HEADING_HOLD_STEPS = 2**52


def _fit_world_yaw(reference, target):
    """Minimize ||Rz @ R_reference - R_target||_F over rotations about world Z."""
    # The closest yaw maximizes the absolute quaternion dot product with
    # target * inverse(reference). Project that world rotation onto (w, z).
    delta = quaternion_multiply(target, quaternion_inverse(reference))
    projected = normalize(delta) * [1, 0, 0, 1]
    # Opposite gravity directions leave no unique yaw. Guard against float32
    # roundoff before converting the pure-Z projection to a unit quaternion.
    safe = where(norm(projected) > 1e-6, projected, constant([1, 0, 0, 0]))
    return quaternion_heading(safe)


class _HeadingAlignedMotion:
    """A shared transform over samples, with no second resource or reset pose."""

    def __init__(self, motion, to, root_body, start_time):
        self._motion = motion
        if not isinstance(to, Signal):
            if isinstance(to, (str, bytes)):
                raise TypeError("align_heading to must be a wxyz quaternion or Signal")
            to = require_vector(to, 4, "align_heading to")
            if not any(to):
                raise ValueError("align_heading to must be a nonzero quaternion")
        if not isinstance(start_time, Signal):
            start_time = constant(_finite_number(start_time, "align_heading start_time"), size=1)
        origin = motion.sample(start_time, channel="body_position", indices=[root_body])
        orientation = motion.sample(start_time, channel="body_quaternion", indices=[root_body])
        rotation = _fit_world_yaw(orientation, to)
        # One reset-scoped sample shared by every channel and lookahead time.
        anchor = sample_hold(concat([rotation, origin]), every=_HEADING_HOLD_STEPS)
        self._rotation, self._origin = split(anchor, [4, 3])

    def sample(self, time, *, channel, indices, interpolation="linear", loop=False, preview=False):
        """Sample in the aligned frame. Preview still selects the source Ghost's time."""
        value = self._motion.sample(
            time, channel=channel, indices=indices,
            interpolation=interpolation, loop=loop, preview=preview,
        )
        if channel == "body_quaternion":
            return quaternion_multiply(self._rotation, value)
        if channel == "body_position":
            # Vector arithmetic needs one pivot per selected body, including repeats.
            origin = concat([self._origin] * len(value._data["indices"]))
            return origin + rotate(value - origin, self._rotation)
        if channel in ("body_linear_velocity", "body_angular_velocity"):
            return rotate(value, self._rotation)
        return value


def motion_reference(
    motion,
    *,
    mode=None,
    command=None,
    command_codes=None,
    active_mode=None,
    start=0,
    end=None,
    pause=0,
    frame_interval=1,
    anchor_link=0,
    loop=False,
):
    """Read the current frame from a motion resource in the engine hot path."""
    if not isinstance(loop, bool):
        raise TypeError("motion_reference loop must be a boolean")
    if command is not None and mode is None:
        raise ValueError("motion_reference command requires mode")
    if command is None and command_codes is not None:
        raise ValueError("motion_reference command_codes requires command")
    inputs = []
    if mode is not None:
        inputs.append(_require_signal(mode, "motion_reference mode"))
    if command is not None:
        inputs.append(_require_signal(command, "motion_reference command"))
        required_codes = {"pauseConfigured", "pauseCurrent", "resume"}
        if not isinstance(command_codes, dict) or set(command_codes) != required_codes:
            raise ValueError(
                "motion_reference command_codes must contain exactly "
                '"pauseConfigured", "pauseCurrent", and "resume"'
            )
        normalized_codes = {}
        for name in ("pauseConfigured", "pauseCurrent", "resume"):
            value = command_codes[name]
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"motion_reference command_codes.{name} must be an integer")
            normalized_codes[name] = value
        if len(set(normalized_codes.values())) != len(normalized_codes):
            raise ValueError("motion_reference command_codes values must be distinct")
    data = _motion_source_data(motion)
    data.update({
        "startIndex": _non_negative_integer(start, "motion_reference start"),
        "pauseIndex": _non_negative_integer(pause, "motion_reference pause"),
        "frameInterval": _positive_integer(
            frame_interval,
            "motion_reference frame_interval",
        ),
        "anchorLinkIndex": _non_negative_integer(
            anchor_link,
            "motion_reference anchor_link",
        ),
        "loop": loop,
    })
    if end is not None:
        data["endIndex"] = _non_negative_integer(end, "motion_reference end")
    if active_mode is not None:
        if isinstance(active_mode, bool) or not isinstance(active_mode, int):
            raise ValueError("motion_reference active_mode must be an integer")
        data["activeMode"] = active_mode
    if command is not None:
        data["commandCodes"] = normalized_codes
    return Signal("proc-motion-reference", "motion-reference", data, inputs)
