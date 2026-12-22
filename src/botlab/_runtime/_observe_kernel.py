"""The compiled observation program (see ``_observe``).

One Numba function interprets the rows of any set of observation bindings over one state: the
state's entry checks (``qpos`` / ``qvel`` finite, every declared quaternion unit), the rows'
arithmetic and the results' check, in one call. Values are read as float64 and rounded to
float32 where the readers round them, operation for operation as they compute, without
fast-math: the results are the same bits.

A failure stops the program and names its place: ``kind`` in the high bits (``ENTRY_QPOS`` ...
``OUTPUT``), then the row and the index. The rows before the failing one are written, as
``fill_observation`` wrote the bindings before a failing one; the caller stops the step.
"""

import math

import numba
import numpy as np

#: Row kinds, by the observation each reads. The first five take a slice of one buffer; the
#: others derive from the root's quaternion and velocity.
DOF_POS, DOF_VEL, BASE_HEIGHT, BASE_ANG_VEL_BODY, ACTIONS = range(5)
BASE_LIN_VEL, BASE_ANG_VEL, PROJECTED_GRAVITY, IMU = range(5, 9)
#: Failure kinds, in the high bits of the result.
ENTRY_QPOS, ENTRY_QVEL, ENTRY_QUATERNION, SLICE_QPOS, SLICE_QVEL, SLICE_ACTION, OUTPUT = range(1, 8)

#: Columns of a row. ``START`` / ``VSTART`` index ``qpos`` / ``qvel``; ``GATHER`` points into
#: ``ints`` at ``[length, *indices]``, the indices of the raw vector each output takes.
KIND, OUT, N, START, VSTART, FLAGS, GATHER, DEFAULTS, SCALE = range(9)
WIDTH = 9
SCALAR_DEFAULTS, SCALAR_SCALE = 1, 2
#: Raw values of a derived row are gathered in this many places at the end of ``values``.
SCRATCH = 7

#: ``Observations.validate`` of OMO: ``math.isclose(norm, 1.0, abs_tol=1e-4)``.
UNIT_TOLERANCE = 1e-4


@numba.njit("i8(i8[:,::1], i8[::1], f8[::1], f8[::1], f8[::1], f4[::1], f4[::1], i8[::1], i8, i8)",
            cache=True, error_model="numpy", nogil=True)
def run(code, ints, reals, qpos, qvel, action, values, quaternions, entry, action_length):
    """Run every row over the state. 0, or the failure packed as ``(kind, row, index)``.

    ``entry`` is set for a simulation state: the whole ``qpos`` / ``qvel`` and every quaternion
    in ``quaternions`` are checked once, up front. A measured state (``entry`` 0) carries NaN
    outside the joints it sampled: then each row checks the slice it reads.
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
        kind, out, n = code[row, KIND], code[row, OUT], code[row, N]
        start, vstart, flags = code[row, START], code[row, VSTART], code[row, FLAGS]
        gather, defaults, scale = code[row, GATHER], code[row, DEFAULTS], code[row, SCALE]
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
            for i in range(action_length):
                if not math.isfinite(action[i]):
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
                x = action[index] if index < action_length else np.float32(0.0)
            else:
                x = values[scratch + index]
            if defaults >= 0:
                x = x - np.float32(reals[defaults if flags & SCALAR_DEFAULTS else defaults + k])
            if scale >= 0:
                x = x * np.float32(reals[scale if flags & SCALAR_SCALE else scale + k])
            if not math.isfinite(x):
                return (OUTPUT << 48) | (row << 24) | k
            values[out + k] = x
    return 0
