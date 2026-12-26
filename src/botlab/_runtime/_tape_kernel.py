"""The compiled loop that runs a control plan's arithmetic (see ``_tape``).

One Numba function interprets the instruction rows of any plan, so it is compiled once per
installation and cached on disk, never per project. Importing this module needs Numba.

Values are read as float64 and stored as float32, operation for operation as the processors
do, without fast-math: the results are the same bits. A row whose input its processor would
reject stops the loop *before* it changes any state, and the processor then raises its error.
"""

import math

import numba
import numpy as np

(
    COPY, GATHER, SCALAR, AFFINE, VECTOR, COMPARE, LOGIC, WHERE, SELECT, CLOCK, MOTION, SPATIAL,
    HISTORY, DELAY, CLAMP, PD, ONE_HOT, RESIZE, REDUCE, RULE,
) = range(20)
# Appended after the original instructions, so their numbers and ``run``'s signature stay stable.
# Numba's cache locator stamps the hash of this whole source file, so adding or changing any
# instruction, constant or inline helper here invalidates the cached machine code.
DECIDE, GUARD, EMIT, PHASE_CLOCK, EMA_FILTER, SAMPLE_HOLD = range(20, 26)

#: Columns of an instruction row. ``INTS``, ``REALS`` and ``STATE`` are offsets into the tables.
OP, MEMBER, OUT, A, B, C, N, INTS, REALS, STATE = range(10)
WIDTH = 10

ADD, SUBTRACT, MULTIPLY, DIVIDE = range(4)
GT, GTE, LT, LTE, EQ, NE = range(6)
ALL, ANY, NOT = range(3)
(
    QUAT_MULTIPLY, QUAT_INVERSE, QUAT_ROTATE, QUAT_ROTATE_INVERSE, QUAT_TO_MATRIX,
    QUAT_TO_ROTATION6D, QUAT_TO_TANGENT_NORMAL, RELATIVE_POSITION, RELATIVE_QUATERNION,
) = range(9)
ABS, SQRT, MIN, MAX, SUM, NORM, NORMALIZE, DOT, CROSS = range(9)
NEAREST, LINEAR, SLERP = range(3)
#: Conditions in postfix order: ``EQ`` and its peers compare one value, these combine the last ones.
EVERY, SOME = 6, 7

_inline = numba.njit(inline="always", error_model="numpy")


@_inline
def _finite(values, start, count):
    for k in range(start, start + count):
        if not math.isfinite(values[k]):
            return False
    return True


@_inline
def _quaternion(values, start):
    """The four components and the squared norm, which is 0 for a rejected quaternion."""
    w, x, y, z = (np.float64(values[start]), np.float64(values[start + 1]),
                  np.float64(values[start + 2]), np.float64(values[start + 3]))
    norm = w * w + x * x + y * y + z * z
    return w, x, y, z, (norm if math.isfinite(norm) else 0.0)


@_inline
def _product(aw, ax, ay, az, bw, bx, by, bz):
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


@_inline
def _rotate(w, x, y, z, norm, v0, v1, v2):
    t0 = 2.0 * (y * v2 - z * v1)
    t1 = 2.0 * (z * v0 - x * v2)
    t2 = 2.0 * (x * v1 - y * v0)
    return (
        v0 + (w * t0 + (y * t2 - z * t1)) / norm,
        v1 + (w * t1 + (z * t0 - x * t2)) / norm,
        v2 + (w * t2 + (x * t1 - y * t0)) / norm,
    )


@_inline
def _spatial(v, kind, out, a, b, c):
    """One quaternion operation. ``False`` when its processor would raise."""
    count = 4
    if kind == RELATIVE_POSITION:
        w, x, y, z, norm = _quaternion(v, c)
        if norm == 0.0 or not (_finite(v, a, 3) and _finite(v, b, 3)):
            return False
        v[out], v[out + 1], v[out + 2] = _rotate(
            w, -x, -y, -z, norm, np.float64(v[a]) - np.float64(v[b]),
            np.float64(v[a + 1]) - np.float64(v[b + 1]), np.float64(v[a + 2]) - np.float64(v[b + 2]))
        return _finite(v, out, 3)
    w, x, y, z, norm = _quaternion(v, a)
    if norm == 0.0:
        return False
    if kind == QUAT_MULTIPLY or kind == RELATIVE_QUATERNION:
        bw, bx, by, bz, other = _quaternion(v, b)
        if other == 0.0:
            return False
        if kind == QUAT_MULTIPLY:
            v[out], v[out + 1], v[out + 2], v[out + 3] = _product(w, x, y, z, bw, bx, by, bz)
        else:
            v[out], v[out + 1], v[out + 2], v[out + 3] = _product(
                bw * 1.0 / other, bx * -1.0 / other, by * -1.0 / other, bz * -1.0 / other, w, x, y, z)
    elif kind == QUAT_INVERSE:
        v[out], v[out + 1], v[out + 2], v[out + 3] = (
            w * 1.0 / norm, x * -1.0 / norm, y * -1.0 / norm, z * -1.0 / norm)
    elif kind == QUAT_ROTATE or kind == QUAT_ROTATE_INVERSE:
        count = 3
        if not _finite(v, b, 3):
            return False
        if kind == QUAT_ROTATE_INVERSE:
            x, y, z = -x, -y, -z
        v[out], v[out + 1], v[out + 2] = _rotate(
            w, x, y, z, norm, np.float64(v[b]), np.float64(v[b + 1]), np.float64(v[b + 2]))
    else:
        scale = 2.0 / norm
        xx, yy, zz = x * x * scale, y * y * scale, z * z * scale
        xy, xz, yz = x * y * scale, x * z * scale, y * z * scale
        wx, wy, wz = w * x * scale, w * y * scale, w * z * scale
        m00, m01, m02 = 1.0 - yy - zz, xy - wz, xz + wy
        m10, m11, m12 = xy + wz, 1.0 - xx - zz, yz - wx
        m20, m21, m22 = xz - wy, yz + wx, 1.0 - xx - yy
        if kind == QUAT_TO_MATRIX:
            count = 9
            v[out], v[out + 1], v[out + 2] = m00, m01, m02
            v[out + 3], v[out + 4], v[out + 5] = m10, m11, m12
            v[out + 6], v[out + 7], v[out + 8] = m20, m21, m22
        else:
            count = 6
            if kind == QUAT_TO_ROTATION6D:
                v[out], v[out + 1], v[out + 2] = m00, m01, m10
                v[out + 3], v[out + 4], v[out + 5] = m11, m20, m21
            else:
                v[out], v[out + 1], v[out + 2] = m00, m10, m20
                v[out + 3], v[out + 4], v[out + 5] = m02, m12, m22
    return _finite(v, out, count)


@_inline
def _compare(kind, x, y):
    if kind == GT:
        return x > y
    if kind == GTE:
        return x >= y
    if kind == LT:
        return x < y
    if kind == LTE:
        return x <= y
    if kind == EQ:
        return x == y
    return x != y


@numba.njit(error_model="numpy")
def _slerp(v, table, out, first, second, blend):
    """Shortest-path interpolation of one quaternion, each input normalized first."""
    aw, ax, ay, az, a_norm = _quaternion(table, first)
    bw, bx, by, bz, b_norm = _quaternion(table, second)
    a_norm, b_norm = math.sqrt(a_norm), math.sqrt(b_norm)
    aw, ax, ay, az = aw / a_norm, ax / a_norm, ay / a_norm, az / a_norm
    bw, bx, by, bz = bw / b_norm, bx / b_norm, by / b_norm, bz / b_norm
    dot = aw * bw + ax * bx + ay * by + az * bz
    if dot < 0:
        bw, bx, by, bz = -bw, -bx, -by, -bz
    dot = min(abs(dot), 1.0)
    if dot > 0.9995:
        weight_a, weight_b = 1.0 - blend, blend
    else:
        theta = math.acos(dot)
        sine = math.sqrt(max(1.0 - dot * dot, 0.0))
        weight_a, weight_b = math.sin((1.0 - blend) * theta) / sine, math.sin(blend * theta) / sine
    w, x, y, z = (weight_a * aw + weight_b * bw, weight_a * ax + weight_b * bx,
                  weight_a * ay + weight_b * by, weight_a * az + weight_b * bz)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    v[out], v[out + 1], v[out + 2], v[out + 3] = w / norm, x / norm, y / norm, z / norm


@_inline
def _motion(v, table, ints, at, fps, out, time_at, width):
    time = np.float64(v[time_at])
    if not math.isfinite(time):
        return False
    count, loop, method = ints[at], ints[at + 1], ints[at + 2]
    base, stride, first = ints[at + 3], ints[at + 4], ints[at + 5]
    if loop:
        period = count / fps
        coordinate = (((time % period) + period) % period) * fps
    else:
        coordinate = min(max(time * fps, 0.0), np.float64(count - 1))
    columns = at + 6
    if method == NEAREST:
        index = int(math.floor(coordinate + 0.5))
        index = index % count if loop else min(index, count - 1)
        row = base + index * stride
        if first >= 0:
            for k in range(width):
                v[out + k] = table[row + first + k]
        else:
            for k in range(width):
                v[out + k] = table[row + ints[columns + k]]
        return True
    index = int(math.floor(coordinate))
    # A wrapped time can round up to the whole period: the processor's indexing decides.
    if index >= count:
        return False
    blend = coordinate - index
    following = (index + 1) % count if loop else min(index + 1, count - 1)
    row, after = base + index * stride, base + following * stride
    if method == SLERP:
        for k in range(0, width, 4):
            column = first + k if first >= 0 else ints[columns + k]
            _slerp(v, table, out + k, row + column, after + column, blend)
        return True
    for k in range(width):
        column = first + k if first >= 0 else ints[columns + k]
        start = np.float64(table[row + column])
        v[out + k] = start + blend * (np.float64(table[after + column]) - start)
    return True


@_inline
def _history(v, ints, at, reals, fill, state, s, out, source, item):
    slots, decimation, has_fill, ring, size, whole = (
        ints[at], ints[at + 1], ints[at + 2], ints[at + 3], ints[at + 4], ints[at + 5])
    if state[s + 1] % decimation == 0:
        if state[s + 2]:
            start = ring + state[s] * item
            for k in range(item):
                v[start + k] = v[source + k]
        else:
            for slot in range(slots):
                for k in range(item):
                    v[ring + slot * item + k] = reals[fill + k] if has_fill else v[source + k]
            state[s + 2] = 1
        state[s] = (state[s] + 1) % slots
    state[s + 1] += 1
    if whole:
        split = (slots - state[s]) * item
        for k in range(split):
            v[out + k] = v[ring + state[s] * item + k]
        for k in range(size - split):
            v[out + split + k] = v[ring + k]
    else:
        deltas, within = at + 6, at + 6 + size
        for k in range(size):
            v[out + k] = v[ring + ((state[s] + ints[deltas + k]) % slots) * item + ints[within + k]]


@_inline
def _delay(v, ints, at, state, s, out, source, age_at, width):
    total, ring, prime = ints[at], ints[at + 1], ints[at + 2]
    age = 0
    if age_at >= 0:
        raw = np.float64(v[age_at])
        if not math.isfinite(raw) or raw != math.floor(raw) or raw < 0:
            return False
        age = int(min(raw, np.float64(total)))
    slots = total + 1
    if prime and not state[s + 1]:
        for slot in range(slots):
            for k in range(width):
                v[ring + slot * width + k] = v[source + k]
        state[s + 1] = 1
    for k in range(width):
        v[ring + state[s] * width + k] = v[source + k]
    state[s] = (state[s] + 1) % slots
    read = ring + ((state[s] - (total - age) - 1 + slots) % slots) * width
    for k in range(width):
        v[out + k] = v[read + k]
    return True


@_inline
def _resize(v, ints, at, reals, f, out, source):
    channels, chw, in_width, in_height, out_width, out_height = (
        ints[at], ints[at + 1], ints[at + 2], ints[at + 3], ints[at + 4], ints[at + 5])
    x0 = at + 6
    x1, y0, y1 = x0 + out_width, x0 + 2 * out_width, x0 + 2 * out_width + out_height
    # Strides between channels, rows and columns of the two images.
    in_channel, in_row, in_column = (in_width * in_height, in_width, 1) if chw else (1, in_width * channels, channels)
    out_channel, out_row, out_column = (out_width * out_height, out_width, 1) if chw else (1, out_width * channels, channels)
    for channel in range(channels):
        for row in range(out_height):
            weight_y = reals[f + out_width + row]
            inverse_y = 1.0 - weight_y
            top = source + channel * in_channel + ints[y0 + row] * in_row
            bottom = source + channel * in_channel + ints[y1 + row] * in_row
            target = out + channel * out_channel + row * out_row
            for column in range(out_width):
                weight_x = reals[f + column]
                left, right = ints[x0 + column] * in_column, ints[x1 + column] * in_column
                first = np.float64(v[top + left]) * inverse_y + np.float64(v[bottom + left]) * weight_y
                second = np.float64(v[top + right]) * inverse_y + np.float64(v[bottom + right]) * weight_y
                v[target + column * out_column] = first * (1.0 - weight_x) + second * weight_x


@_inline
def _reduce(v, kind, out, a, width, batches):
    count = batches * width
    if not _finite(v, a, count):
        return False
    if kind == ABS:
        for k in range(count):
            v[out + k] = abs(v[a + k])
    elif kind == SQRT:
        for k in range(count):
            if v[a + k] < 0:
                return False
        for k in range(count):
            v[out + k] = math.sqrt(np.float64(v[a + k]))
    elif kind == SUM or kind == NORM or kind == NORMALIZE:
        for batch in range(batches):
            start, total = a + batch * width, 0.0
            for k in range(start, start + width):
                x = np.float64(v[k])
                total += x if kind == SUM else x * x
            if kind == NORMALIZE:
                scale = 1.0 / math.sqrt(total) if total > 0 else 0.0
                for k in range(width):
                    v[out + batch * width + k] = np.float64(v[start + k]) * scale
            else:
                v[out + batch] = total if kind == SUM else math.sqrt(total)
                if not math.isfinite(v[out + batch]):
                    return False
    else:
        for batch in range(batches):
            best = v[a + batch * width]
            for k in range(1, width):
                value = v[a + batch * width + k]
                if (value < best) if kind == MIN else (value > best):
                    best = value
            v[out + batch] = best
    return True


@_inline
def _dot(v, out, a, b, width, batches, step_a, step_b):
    if not (_finite(v, a, width if step_a == 0 else width * batches)
            and _finite(v, b, width if step_b == 0 else width * batches)):
        return False
    for batch in range(batches):
        total = 0.0
        for k in range(width):
            total += np.float64(v[a + batch * step_a + k]) * np.float64(v[b + batch * step_b + k])
        v[out + batch] = total
    return _finite(v, out, batches)


@_inline
def _rule(v, ints, at, reals, f, a):
    """The offset in ``reals`` of the first matching rule's value (rules are values then constants)."""
    rules, token = ints[at], at + 1
    for rule in range(rules):
        end, stack = token + 1 + ints[token], 0  # The stack keeps one result per bit.
        token += 1
        while token < end:
            kind, operand = ints[token], ints[token + 1]
            if kind == EVERY or kind == SOME:
                mask = (1 << operand) - 1
                last = stack & mask
                stack = ((stack >> operand) << 1) | (last == mask if kind == EVERY else last != 0)
                token += 2
            else:
                stack = (stack << 1) | _compare(kind, np.float64(v[a + operand]), reals[f + ints[token + 2]])
                token += 3
        if stack:
            return f + rule
    return f + rules


@numba.njit("i8(f4[::1])", cache=True, error_model="numpy")
def nonfinite(values):
    """The index of the first float32 that is not finite, or -1: the check of every model input
    and output, once each, in one call instead of NumPy's two."""
    for k in range(values.size):
        if not math.isfinite(values[k]):
            return k
    return -1


@numba.njit("i8(f4[::1], f4[::1])", cache=True, error_model="numpy", nogil=True)
def first_greater(low, high):
    """The first place where ``low`` is above ``high``, or -1: the effort bounds of an action."""
    for k in range(low.size):
        if low[k] > high[k]:
            return k
    return -1


@numba.njit("i8(f8[::1], f8[::1])", cache=True, error_model="numpy", nogil=True)
def first_greater64(low, high):
    """The same over float64 columns."""
    for k in range(low.size):
        if low[k] > high[k]:
            return k
    return -1


@numba.njit("i8(f4[::1], f4[::1], f4[::1], f4[::1])", cache=True, error_model="numpy", nogil=True)
def model_feed(source, place, state, state_place):
    """Copy a model's input and its recurrent state into the session's buffers, refusing a value
    that is not finite before anything is written: 0, ``1 +`` the index in the input, or
    ``2 ** 32 +`` the index in the state."""
    for k in range(source.size):
        if not math.isfinite(source[k]):
            return 1 + k
    for k in range(state.size):
        if not math.isfinite(state[k]):
            return (1 << 32) + k
    for k in range(source.size):
        place[k] = source[k]
    for k in range(state.size):
        state_place[k] = state[k]
    return 0


@numba.njit("i8(f4[::1], f4[::1], f4[::1], f4[::1])", cache=True, error_model="numpy", nogil=True)
def model_drain(output, place, state_output, state):
    """Copy a model's output and its recurrent state out of the session's buffers, refusing a
    value that is not finite before anything is written: as ``model_feed`` answers."""
    for k in range(output.size):
        if not math.isfinite(output[k]):
            return 1 + k
    for k in range(state_output.size):
        if not math.isfinite(state_output[k]):
            return (1 << 32) + k
    for k in range(output.size):
        place[k] = output[k]
    for k in range(state_output.size):
        state[k] = state_output[k]
    return 0


@numba.njit("void(f4[::1], f4[::1], f4[::1], f4[::1], f4[::1], f8[:,::1])",
            cache=True, error_model="numpy", nogil=True)
def pd_frame(target, kps, kds, effort_min, effort_max, frame):
    """Copy a substep-PD view's five float32 columns into a fresh float64 frame, (5, n)."""
    for k in range(frame.shape[1]):
        frame[0, k] = target[k]
        frame[1, k] = kps[k]
        frame[2, k] = kds[k]
        frame[3, k] = effort_min[k]
        frame[4, k] = effort_max[k]


#: What :func:`pd_check` answers, in the high bits of its result.
PD_NONFINITE, PD_BOUNDS, PD_CTRL_INDEX, PD_QPOS_INDEX, PD_QVEL_INDEX, PD_DUPLICATE = range(1, 7)


@numba.njit("i8(f8[:,::1], i8[::1], i8[::1], i8[::1], i8, i8, i8)",
            cache=True, error_model="numpy", nogil=True)
def pd_check(frame, ctrl_indices, qpos_indices, qvel_indices, nu, nq, nv):
    """Check a substep-PD frame as ``check_output`` does, in one pass. 0, or ``(code, column,
    index)`` packed as ``code << 56 | column << 48 | index``: every value finite (including optional tauFf),
    effortMin never above effortMax (column 3), every index in range (a ctrl index below ``nu``,
    a qpos index below ``nq``, a qvel index below ``nv``: column 3, 4, 5 of the answer), and no
    actuator named twice. The index columns are as long as the frame."""
    count = frame.shape[1]
    for k in range(count):
        for c in range(frame.shape[0]):
            if not math.isfinite(frame[c, k]):
                return (PD_NONFINITE << 56) | (c << 48) | k
    for k in range(count):
        if frame[3, k] > frame[4, k]:
            return (PD_BOUNDS << 56) | k
    for k in range(count):
        index = ctrl_indices[k]
        if index < 0 or index >= nu:
            return (PD_CTRL_INDEX << 56) | k
    for k in range(count):
        index = qpos_indices[k]
        if index < 0 or index >= nq:
            return (PD_QPOS_INDEX << 56) | k
    for k in range(count):
        index = qvel_indices[k]
        if index < 0 or index >= nv:
            return (PD_QVEL_INDEX << 56) | k
    for a in range(count):
        for b in range(a + 1, count):
            if ctrl_indices[a] == ctrl_indices[b]:
                return (PD_DUPLICATE << 56) | b
    return 0


@numba.njit("i8(f8[::1])", cache=True, error_model="numpy")
def nonfinite64(values):
    """The same over float64: the state as it enters (``qpos`` / ``qvel``)."""
    for k in range(values.size):
        if not math.isfinite(values[k]):
            return k
    return -1


@numba.njit(
    "i8(i8[:,::1], i8, i8, i8[::1], f8[::1], f4[::1], f4[::1], i8[::1], f8, f8)",
    cache=True, error_model="numpy", nogil=True,
)
def run(code, begin, end, ints, reals, table, v, state, frame_time, frame_index):
    """Run rows ``begin`` to ``end`` over the values ``v``. The first rejected row, or -1."""
    row = begin
    while row < end:
        op, out, a, b, c, n = (code[row, OP], code[row, OUT], code[row, A], code[row, B],
                               code[row, C], code[row, N])
        i, f, s = code[row, INTS], code[row, REALS], code[row, STATE]
        if op == COPY:
            for k in range(n):
                v[out + k] = v[a + k]
        elif op == GATHER:
            for k in range(n):
                v[out + k] = v[ints[i + k]]
        elif op == SCALAR:
            scale, offset = reals[f], reals[f + 1]
            for k in range(n):
                v[out + k] = np.float64(v[a + k]) * scale + offset
        elif op == AFFINE:
            for k in range(n):
                v[out + k] = np.float64(v[a + k]) * reals[f + k] + reals[f + n + k]
        elif op == VECTOR:
            left, right = ints[i], ints[i + 1]
            for k in range(n):
                x, y = np.float64(v[a + k * left]), np.float64(v[b + k * right])
                if c == ADD:
                    v[out + k] = x + y
                elif c == SUBTRACT:
                    v[out + k] = x - y
                elif c == MULTIPLY:
                    v[out + k] = x * y
                else:
                    v[out + k] = x / y
        elif op == COMPARE:
            x = np.float64(v[a])
            y = np.float64(v[b]) if b >= 0 else reals[f]
            if not (math.isfinite(x) and math.isfinite(y)):
                return row
            v[out] = 1.0 if _compare(c, x, y) else 0.0
        elif op == LOGIC:
            true = 0
            for k in range(n):
                x = v[ints[i + k]]
                if not math.isfinite(x):
                    return row
                true += x != 0
            result = true == n if c == ALL else true > 0 if c == ANY else true == 0
            v[out] = 1.0 if result else 0.0
        elif op == WHERE:
            x = v[a]
            if not math.isfinite(x):
                return row
            source = b if x != 0 else c
            for k in range(n):
                v[out + k] = v[source + k]
        elif op == SELECT:
            mode = np.float64(v[a])
            if math.isfinite(mode):
                mode = np.trunc(mode)
            source = ints[i + 1]
            if mode == ints[i]:
                source = -1
            else:
                for k in range(ints[i + 2]):
                    if mode == ints[i + 3 + 2 * k]:
                        source = ints[i + 4 + 2 * k]
                        break
            for k in range(n):
                v[out + k] = v[source + k] if source >= 0 else 0.0
        elif op == DECIDE:
            mode = np.float64(v[a])
            if math.isfinite(mode):
                mode = np.trunc(mode)
            chosen = ints[i + 1]
            if mode == ints[i]:
                chosen = -1
            else:
                for k in range(ints[i + 2]):
                    if mode == ints[i + 3 + 2 * k]:
                        chosen = ints[i + 4 + 2 * k]
                        break
            state[s] = chosen
        elif op == GUARD:
            if state[s] != a:
                row = b
                continue
        elif op == EMIT:
            source = state[s]
            if source < 0:
                for k in range(n):
                    v[out + k] = 0.0
            else:
                for k in range(n):
                    v[out + k] = v[source + k]
        elif op == CLOCK:
            x = frame_time if c else frame_index
            if not math.isfinite(x) or x < 0:
                return row
            v[out] = x
        elif op == MOTION:
            if not _motion(v, table, ints, i, reals[f], out, a, n):
                return row
        elif op == SPATIAL:
            if not _spatial(v, n, out, a, b, c):
                return row
        elif op == HISTORY:
            if b >= 0:
                rv = np.float64(v[b])
                if not math.isfinite(rv):
                    return row
                if rv != 0.0:
                    state[s] = 0
                    state[s + 1] = 0
                    state[s + 2] = 0
            _history(v, ints, i, reals, f, state, s, out, a, n)
        elif op == DELAY:
            if not _delay(v, ints, i, state, s, out, a, b, n):
                return row
        elif op == CLAMP:
            if not _finite(v, a, n):
                return row
            if b >= 0:
                low_dim, high_dim = ints[i], ints[i + 1]
                for k in range(n):
                    low = np.float64(v[b + (0 if low_dim == 1 else k)])
                    high = np.float64(v[c + (0 if high_dim == 1 else k)])
                    if not (math.isfinite(low) and math.isfinite(high)) or low > high:
                        return row
                for k in range(n):
                    x = np.float64(v[a + k])
                    low = np.float64(v[b + (0 if low_dim == 1 else k)])
                    high = np.float64(v[c + (0 if high_dim == 1 else k)])
                    x = x if x > low else low
                    v[out + k] = x if x < high else high
            else:
                for k in range(n):
                    x = np.float64(v[a + k])
                    low, high = reals[f + k], reals[f + n + k]
                    x = x if x > low else low
                    v[out + k] = x if x < high else high
        elif op == PD:
            target, kp, kd = ints[i], ints[i + 1], ints[i + 2]
            tau_ff, feedforward_input = ints[i + 5], ints[i + 6]
            # Check all signal inputs before updating the live substep buffers.
            if feedforward_input >= 0 and not _finite(v, feedforward_input, n):
                return row
            for slot in (ints[i + 3], ints[i + 4]):
                if slot >= 0:
                    for k in range(slot, slot + n):
                        if not math.isfinite(v[k]) or v[k] < 0:
                            return row
            for slot, dest in ((ints[i + 3], kp), (ints[i + 4], kd), (feedforward_input, tau_ff)):
                if slot >= 0:
                    for k in range(n):
                        v[dest + k] = v[slot + k]
            for k in range(n):
                x = ((np.float64(v[a + k]) - np.float64(v[b + k])) * np.float64(v[kp + k])
                     - np.float64(v[c + k]) * np.float64(v[kd + k]))
                if tau_ff >= 0:
                    x += np.float64(v[tau_ff + k])
                if not math.isfinite(x):
                    return row
            for k in range(n):
                v[target + k] = v[a + k]
                x = ((np.float64(v[a + k]) - np.float64(v[b + k])) * np.float64(v[kp + k])
                     - np.float64(v[c + k]) * np.float64(v[kd + k]))
                if tau_ff >= 0:
                    x += np.float64(v[tau_ff + k])
                low, high = reals[f + k], reals[f + n + k]
                x = x if x > low else low
                v[out + k] = x if x < high else high
        elif op == ONE_HOT:
            x = np.float64(v[a])
            if not math.isfinite(x) or x != math.floor(x) or x < 0 or x >= n:
                return row
            for k in range(n):
                v[out + k] = 0.0
            v[out + int(x)] = 1.0
        elif op == RESIZE:
            _resize(v, ints, i, reals, f, out, a)
        elif op == RULE:
            if not _finite(v, a, n):
                return row
            v[out] = reals[_rule(v, ints, i, reals, f, a)]
        elif op == PHASE_CLOCK:
            step = np.float64(v[a])
            if not math.isfinite(step) or step < 0.0:
                return row
            angle = 2.0 * math.pi * step / reals[f]
            v[out] = math.cos(angle)
            v[out + 1] = math.sin(angle)
        elif op == EMA_FILTER:
            if not _finite(v, a, n):
                return row
            if state[s] == 0:
                for k in range(n):
                    v[out + k] = v[a + k]
                state[s] = 1
            else:
                alpha = reals[f]
                inv = 1.0 - alpha
                for k in range(n):
                    val = alpha * np.float64(v[a + k]) + inv * np.float64(v[out + k])
                    if not math.isfinite(val):
                        return row
                    v[out + k] = val
                if not _finite(v, out, n):
                    return row
        elif op == SAMPLE_HOLD:
            if not _finite(v, a, n):
                return row
            if state[s] == 0:
                for k in range(n):
                    v[out + k] = v[a + k]
            state[s] = (state[s] + 1) % ints[i]
        elif c == DOT:
            if not _dot(v, out, a, b, n, ints[i], ints[i + 1], ints[i + 2]):
                return row
        elif c == CROSS:
            if not (_finite(v, a, 3) and _finite(v, b, 3)):
                return row
            ax, ay, az = np.float64(v[a]), np.float64(v[a + 1]), np.float64(v[a + 2])
            bx, by, bz = np.float64(v[b]), np.float64(v[b + 1]), np.float64(v[b + 2])
            v[out], v[out + 1], v[out + 2] = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
            if not _finite(v, out, 3):
                return row
        elif not _reduce(v, c, out, a, n, ints[i]):
            return row
        row += 1
    return -1
