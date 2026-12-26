"""The compiled observation program (see ``_observe``).

One Numba function interprets the rows of any set of observation bindings over one state: the
state's entry checks (``qpos`` / ``qvel`` finite, every declared quaternion unit), the rows'
arithmetic and the results' check, in one call. Values are read as float64 and rounded to
float32 where the readers round them, operation for operation as they compute, without
fast-math: the results are the same bits.

A failure stops the program and names its place: ``kind`` in the high bits (``ENTRY_QPOS`` ...
``COMMAND_MAPPING``), then the row and the index. The rows before the failing one are written,
as ``fill_observation`` wrote the bindings before a failing one; the caller stops the step.

A row writes its outputs into ``values`` and, where a plan's compiled loop reads them, again
into that loop's own block (``extra``, several places for one row), so the loop copies nothing.
"""

import math

import numba
import numpy as np

#: Row kinds, by the observation each reads. The first five take a slice of one buffer; the
#: next four derive from the root's quaternion and velocity; then an obs-commands node without
#: physical input (``commandMode`` static: parameters, key mappings, pose tracking), then an
#: obs-constant node, whose declared values every step writes again.
DOF_POS, DOF_VEL, BASE_HEIGHT, BASE_ANG_VEL_BODY, ACTIONS = range(5)
BASE_LIN_VEL, BASE_ANG_VEL, PROJECTED_GRAVITY, IMU = range(5, 9)
COMMAND, CONSTANT = 9, 10
#: Failure kinds, in the high bits of the result.
ENTRY_QPOS, ENTRY_QVEL, ENTRY_QUATERNION, SLICE_QPOS, SLICE_QVEL, SLICE_ACTION = range(1, 7)
OUTPUT, COMMAND_MAPPING = 7, 8

#: Columns of a row. ``START`` / ``VSTART`` index ``qpos`` / ``qvel``; ``GATHER`` points into
#: ``ints`` at ``[length, *indices]``, the indices of the raw vector each output takes;
#: ``COMMAND`` at the command table of an obs-commands row; ``EXTRA`` at ``[count, *offsets]``
#: of the row's copies in the compiled loop's block.
KIND, OUT, N, START, VSTART, FLAGS, GATHER, DEFAULTS, SCALE, COMMAND, EXTRA = range(11)
WIDTH = 11
SCALAR_DEFAULTS, SCALAR_SCALE = 1, 2
#: Raw values of a derived row are gathered in this many places at the end of ``values``.
SCRATCH = 7

#: ``Observations.validate`` of OMO: ``math.isclose(norm, 1.0, abs_tol=1e-4)``.
UNIT_TOLERANCE = 1e-4
#: ``_command_input.FORWARD_ACTIVE_EPSILON`` and ``_commands.YAW_ACTIVE_EPSILON``.
FORWARD_ACTIVE_EPSILON, YAW_ACTIVE_EPSILON = 1e-4, 1e-4
#: ``rowflags`` of a row the program leaves to ``fill_observation`` this step (a command node with
#: an injected vector, or one the page's touch buttons override).
SKIP = 1

#: A command table (in ``ints``, where a row's ``COMMAND`` points): ``n_axes``, then per axis
#: ``(is a parameter, slot)``; ``n_mappings`` and where the mappings' own places start; the
#: mapped keys' flags (each key once, wherever it is mapped); per mapping ``MAPPING`` ints; then
#: ``has_pose``, the pose state's offset, and the offsets of its three axes (``ints``) and
#: ``POSE_REALS`` settings (``reals``).
MAPPING = 10
POSE_REALS = 11

_inline = numba.njit(inline="always", error_model="numpy")


@_inline
def _greater(a, b):
    return b if b > a else a  # Python's max: the first argument when nothing is greater


@_inline
def _smaller(a, b):
    return b if b < a else a  # Python's min


@_inline
def _clamp(value, low, high):
    return _smaller(_greater(value, low), high)


@_inline
def _wrap_pi(value):
    wrapped = value
    while wrapped > math.pi:
        wrapped -= 2 * math.pi
    while wrapped < -math.pi:
        wrapped += 2 * math.pi
    return wrapped


@numba.njit("i8(i8[:,::1], i8[::1], f8[::1], f8[::1], f8[::1], f4[::1], f4[::1], i8[::1], i8, i8, "
            "f8[::1], i1[::1], f8[::1], i1[::1], f4[::1])",
            cache=True, error_model="numpy", nogil=True)
def run(code, ints, reals, qpos, qvel, action, values, quaternions, entry, action_length,
        params, flags, state, rowflags, extra):
    """Run every row over the state. 0, or the failure packed as ``(kind, row, index)``.

    ``entry`` is set for a simulation state: the whole ``qpos`` / ``qvel`` and every quaternion
    in ``quaternions`` are checked once, up front. A measured state (``entry`` 0) carries NaN
    outside the joints it sampled: then each row checks the slice it reads.

    ``params`` holds the parameters the command rows read this step, ``flags`` whether each of
    their mapped keys and buttons is pressed, ``state`` the pose-tracking state, ``rowflags``
    the per-row marks, and ``extra`` the compiled loop's block, where a row also writes.
    """
    if entry:
        for i in range(qpos.size):
            if not math.isfinite(qpos[i]):
                return (ENTRY_QPOS << 48) | i
        for i in range(qvel.size):
            if not math.isfinite(qvel[i]):
                return (ENTRY_QVEL << 48) | i
        for j in range(quaternions.size):
            w, x, y, z = (qpos[quaternions[j]], qpos[quaternions[j] + 1], qpos[quaternions[j] + 2],
                          qpos[quaternions[j] + 3])
            norm = math.sqrt(w * w + x * x + y * y + z * z)
            if not abs(norm - 1.0) <= UNIT_TOLERANCE:
                return (ENTRY_QUATERNION << 48) | j
    scratch = values.size - SCRATCH
    for row in range(code.shape[0]):
        if rowflags[row] & SKIP:
            continue
        kind, out, n = code[row, KIND], code[row, OUT], code[row, N]
        start, vstart, table_flags = code[row, START], code[row, VSTART], code[row, FLAGS]
        gather, defaults, scale = code[row, GATHER], code[row, DEFAULTS], code[row, SCALE]
        if kind == COMMAND:
            # obs-commands, step by step as _write_command_parameters, _mapped_command_vector
            # and _pose_velocity_command_vector do it: Python floats, rounded where they round.
            at = code[row, COMMAND]
            n_axes, n_mappings = ints[at], ints[at + 1 + 2 * ints[at]]
            m = at + 1 + 2 * n_axes
            for k in range(min(n_axes, n)):
                slot = ints[at + 2 + 2 * k]
                values[out + k] = np.float32(
                    params[slot] if ints[at + 1 + 2 * k] else reals[defaults + k])
            for k in range(min(n_axes, n), n):
                values[out + k] = np.float32(0.0)
            chosen = -1
            tuples = ints[m + 1]  # after the keys' flags, which every mapping shares
            for j in range(n_mappings):
                e = tuples + MAPPING * j
                if ints[e + 7] == 1:  # what the loop checks of a mapping before it is active
                    return (COMMAND_MAPPING << 48) | (row << 24) | j
                active = True
                for q in range(ints[e + 1]):
                    if not flags[ints[ints[e] + q]]:  # ints holds each key's flag: keys are shared
                        active = False
                if active and ints[e + 3]:
                    any_pressed = False
                    for q in range(ints[e + 3]):
                        if flags[ints[ints[e + 2] + q]]:
                            any_pressed = True
                    if not any_pressed:
                        active = False
                if active and ints[e + 7] == 4:  # its button, read once its keys are pressed
                    return (COMMAND_MAPPING << 48) | (row << 24) | j
                if active and ints[e + 4] >= 0 and not flags[ints[ints[e + 4]]]:
                    active = False
                if active and ints[e + 7] == 2:  # its ranges, read once it is active
                    return (COMMAND_MAPPING << 48) | (row << 24) | j
                if active and ints[e + 6]:
                    x = qpos[start]
                    inside = False
                    for r in range(ints[e + 6]):
                        if reals[ints[e + 5] + 2 * r] <= x <= reals[ints[e + 5] + 2 * r + 1]:
                            inside = True
                    if not inside:
                        active = False
                if active and ints[e + 7] == 3:  # what it writes, read once it applies
                    return (COMMAND_MAPPING << 48) | (row << 24) | j
                if active:
                    chosen = j
                    break
            if chosen >= 0:
                e = tuples + MAPPING * chosen
                if ints[e + 8] == 0:
                    for k in range(n):
                        values[out + k] = np.float32(reals[ints[e + 9] + k])
                else:
                    for k in range(n):
                        values[out + k] = np.float32(0.0)
                    values[out + int(reals[ints[e + 9]])] = np.float32(reals[ints[e + 9] + 1])
            p = tuples + MAPPING * n_mappings
            if ints[p]:  # poseVelocityCommand: waypoint tracking against the root's pose
                s_, ai, fr = ints[p + 1], ints[p + 2], ints[p + 3]
                i0, i1, i2 = ints[ai], ints[ai + 1], ints[ai + 2]
                low0, low1, low2 = reals[fr], reals[fr + 1], reals[fr + 2]
                high0, high1, high2 = reals[fr + 3], reals[fr + 4], reals[fr + 5]
                raw_vx = np.float64(values[out + i0])
                raw_yaw = np.float64(values[out + i2])
                if (reals[fr + 6] > 0 and raw_vx <= FORWARD_ACTIVE_EPSILON
                        and abs(raw_yaw) > YAW_ACTIVE_EPSILON):
                    values[out + i0] = np.float32(_clamp(reals[fr + 6], low0, high0))
                else:
                    commanded_vx = np.float64(values[out + i0])
                    forward_active = commanded_vx > FORWARD_ACTIVE_EPSILON
                    pose_x, pose_y = qpos[start], qpos[start + 1]
                    qw, qx, qy, qz = qpos[start + 3], qpos[start + 4], qpos[start + 5], qpos[start + 6]
                    pose_yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
                    if (not forward_active) or state[s_ + 2] == 0.0:
                        state[s_] = pose_y
                        state[s_ + 1] = pose_x + reals[fr + 7]
                        state[s_ + 2] = 1.0 if forward_active else 0.0
                    if not forward_active:
                        state[s_ + 2] = 0.0
                    else:
                        state[s_ + 2] = 1.0
                        state[s_ + 1] = _greater(state[s_ + 1], pose_x + reals[fr + 7])
                        dx = state[s_ + 1] - pose_x
                        dy = state[s_] - pose_y
                        if math.hypot(dx, dy) <= reals[fr + 10]:
                            values[out + i0] = np.float32(0)
                            values[out + i1] = np.float32(0)
                            values[out + i2] = np.float32(raw_yaw)
                        else:
                            cos_yaw = math.cos(pose_yaw)
                            sin_yaw = math.sin(pose_yaw)
                            body_x = cos_yaw * dx + sin_yaw * dy
                            body_y = -sin_yaw * dx + cos_yaw * dy
                            target_heading = math.atan2(dy, dx)
                            heading_command = _wrap_pi(target_heading - pose_yaw) * reals[fr + 9]
                            values[out + i0] = np.float32(_clamp(
                                body_x * reals[fr + 8], low0, _smaller(high0, commanded_vx)))
                            values[out + i1] = np.float32(_clamp(body_y * reals[fr + 8], low1, high1))
                            values[out + i2] = np.float32(_clamp(heading_command + raw_yaw, low2, high2))
            for k in range(n):
                if not math.isfinite(values[out + k]):
                    return (OUTPUT << 48) | (row << 24) | k
        elif kind == CONSTANT:
            for k in range(n):
                values[out + k] = np.float32(reals[defaults + k])
        else:
            length = ints[gather]
            if not entry and kind < ACTIONS:
                # The whole slice the reader takes, gathered or not, as _float32_slice checks it.
                if kind == DOF_VEL or kind == BASE_ANG_VEL_BODY:
                    source, begin, failure = qvel, vstart, SLICE_QVEL
                else:
                    source, begin, failure = qpos, start, SLICE_QPOS
                for i in range(begin, begin + length):
                    if not math.isfinite(source[i]):
                        return (failure << 48) | (row << 24) | i
            if kind > ACTIONS and not entry:
                # The quaternion, and the velocity a derived row rotates, as _float32_slice checks them.
                for i in range(start + 3, start + 7):
                    if not math.isfinite(qpos[i]):
                        return (SLICE_QPOS << 48) | (row << 24) | i
                first = vstart if kind == BASE_LIN_VEL else vstart + 3
                for i in range(first, first + 3):
                    if not math.isfinite(qvel[i]):
                        return (SLICE_QVEL << 48) | (row << 24) | i
            if kind == ACTIONS:
                slice_len = 0 if action_length == 0 else (vstart if vstart > 0 else action_length)
                for i in range(slice_len):
                    if not math.isfinite(action[start + i]):
                        return (SLICE_ACTION << 48) | (row << 24) | i
            if kind > ACTIONS:
                # SDK root observations read a float32 quaternion and a float32 velocity before
                # they compute in float64, each operation on its own, and round at the end.
                qw, qx, qy, qz = (np.float64(np.float32(qpos[start + 3])), np.float64(np.float32(qpos[start + 4])),
                                  np.float64(np.float32(qpos[start + 5])), np.float64(np.float32(qpos[start + 6])))
                if kind == PROJECTED_GRAVITY:
                    values[scratch] = np.float32(2.0 * (-qz * qx + qw * qy))
                    values[scratch + 1] = np.float32(-2.0 * (qz * qy + qw * qx))
                    values[scratch + 2] = np.float32(1.0 - 2.0 * (qw * qw + qz * qz))
                else:
                    xx, yy, zz = qx * qx, qy * qy, qz * qz
                    xy, xz, yz = qx * qy, qx * qz, qy * qz
                    wx, wy, wz = qw * qx, qw * qy, qw * qz
                    # R(q)^T applied to a float32 velocity, in float64, each operation on its own.
                    place = 0
                    if kind == IMU:
                        for k in range(4):
                            values[scratch + k] = np.float32(qpos[start + 3 + k])
                        place = 4
                    if kind == BASE_LIN_VEL:
                        first = vstart
                    else:  # the world-frame angular velocity, of obs-base-ang-vel and of obs-imu
                        first = vstart + 3
                    v0, v1, v2 = (np.float64(np.float32(qvel[first])), np.float64(np.float32(qvel[first + 1])),
                                  np.float64(np.float32(qvel[first + 2])))
                    values[scratch + place] = np.float32(
                        (1.0 - 2.0 * (yy + zz)) * v0 + 2.0 * (xy + wz) * v1 + 2.0 * (xz - wy) * v2)
                    values[scratch + place + 1] = np.float32(
                        2.0 * (xy - wz) * v0 + (1.0 - 2.0 * (xx + zz)) * v1 + 2.0 * (yz + wx) * v2)
                    values[scratch + place + 2] = np.float32(
                        2.0 * (xz + wy) * v0 + 2.0 * (yz - wx) * v1 + (1.0 - 2.0 * (xx + yy)) * v2)
            for k in range(n):
                index = ints[gather + 1 + k]
                if kind == DOF_POS or kind == BASE_HEIGHT:
                    x = np.float32(qpos[start + index])
                elif kind == DOF_VEL or kind == BASE_ANG_VEL_BODY:
                    x = np.float32(qvel[vstart + index])
                elif kind == ACTIONS:
                    x = action[start + index] if index < slice_len else np.float32(0.0)
                else:
                    x = values[scratch + index]
                if defaults >= 0:
                    x = x - np.float32(reals[defaults if table_flags & SCALAR_DEFAULTS else defaults + k])
                if scale >= 0:
                    x = x * np.float32(reals[scale if table_flags & SCALAR_SCALE else scale + k])
                if not math.isfinite(x):
                    return (OUTPUT << 48) | (row << 24) | k
                values[out + k] = x
        copies = code[row, EXTRA]
        if copies >= 0:  # the plan's compiled loop reads this row straight from its own block
            for d in range(ints[copies]):
                where = ints[copies + 1 + d]
                for k in range(n):
                    extra[where + k] = values[out + k]
    return 0
