"""The finite checks of the hot path, each one call.

They live in the compiled loop (``_tape_kernel``) where Numba provides it and in NumPy otherwise.
Which one is settled once, when a model node binds or a program is built, never per step: a
plan keeps the function it was given.
"""

import numpy as np

from . import _tape

#: The codes ``pd_check`` answers with, in its high bits (``_tape_kernel`` names them the same).
PD_NONFINITE, PD_BOUNDS, PD_CTRL_INDEX, PD_QPOS_INDEX, PD_QVEL_INDEX, PD_DUPLICATE = range(1, 7)


def first_greater(dtype=np.float32):
    """A function ``(low, high) -> index of the first ``low > high``, or -1`` over contiguous
    columns of ``dtype`` (compiled)."""
    kernel = _tape.kernel()
    if kernel is not None:
        return kernel.first_greater if dtype == np.float32 else kernel.first_greater64

    def greater(low, high):
        bad = np.flatnonzero(low > high)
        return int(bad[0]) if bad.size else -1

    return greater


def model_io():
    """``(feed, drain)``: the compiled copies of a model's input into, and output out of, its
    session's buffers, each refusing what is not finite before anything is written (0, ``1 +``
    the index in the vector, or ``2 ** 32 +`` the index in the recurrent state)."""
    kernel = _tape.kernel()
    if kernel is not None:
        return kernel.model_feed, kernel.model_drain

    def copy(source, place, state, state_place):
        bad = numpy_nonfinite(source)
        if bad >= 0:
            return 1 + bad
        if state.size:
            bad = numpy_nonfinite(state)
            if bad >= 0:
                return (1 << 32) + bad
        place[:] = source
        if state.size:
            state_place[:] = state
        return 0

    return copy, copy


def pd_frame():
    """A function ``(target, kps, kds, effort_min, effort_max, frame)`` copying five float32
    columns into a float64 ``(5, n)`` frame (compiled, else NumPy)."""
    kernel = _tape.kernel()
    if kernel is not None:
        return kernel.pd_frame

    def frame(target, kps, kds, effort_min, effort_max, out):
        out[0], out[1], out[2], out[3], out[4] = target, kps, kds, effort_min, effort_max

    return frame


def pd_check():
    """A function ``(frame, ctrl_indices, qpos_indices, qvel_indices, nu, nq, nv) -> code`` over
    a float64 frame (five rows plus optional tauFf) and int64 index columns (compiled): 0, or what
    ``_tape_kernel.pd_check`` packs."""
    kernel = _tape.kernel()
    if kernel is not None:
        return kernel.pd_check

    def check(frame, ctrl, qpos, qvel, nu, nq, nv):
        bad = np.flatnonzero(~np.isfinite(frame).all(axis=0))
        if bad.size:
            column = int(np.flatnonzero(~np.isfinite(frame[:, bad[0]]))[0])
            return (PD_NONFINITE << 56) | (column << 48) | int(bad[0])
        bad = np.flatnonzero(frame[3] > frame[4])
        if bad.size:
            return (PD_BOUNDS << 56) | int(bad[0])
        for code, column, limit in ((PD_CTRL_INDEX, ctrl, nu), (PD_QPOS_INDEX, qpos, nq), (PD_QVEL_INDEX, qvel, nv)):
            bad = np.flatnonzero((column < 0) | (column >= limit))
            if bad.size:
                return (code << 56) | int(bad[0])
        _, duplicates = np.unique(ctrl, return_index=True)
        if duplicates.size != ctrl.size:  # the first index that repeats an earlier one
            seen = {}
            for k, index in enumerate(ctrl.tolist()):
                if index in seen:
                    return (PD_DUPLICATE << 56) | k
                seen[index] = k
        return 0

    return check


def numpy_nonfinite(values):
    """NumPy's check over an array of any dtype and layout: for what the compiled one does not read."""
    bad = np.flatnonzero(~np.isfinite(values))
    return int(bad[0]) if bad.size else -1


def checker(array):
    """The check for ``array``: the compiled one when it reads it (contiguous float32), NumPy's
    otherwise (an integer or float64 tensor, a strided view)."""
    if array.dtype == np.float32 and array.flags.c_contiguous:
        return nonfinite()
    return numpy_nonfinite


def nonfinite(dtype=np.float32):
    """A function ``values -> index of the first value that is not finite, or -1`` over a
    contiguous 1-D array of ``dtype`` (any layout for NumPy's)."""
    kernel = _tape.kernel()
    if kernel is not None:
        return kernel.nonfinite if dtype == np.float32 else kernel.nonfinite64

    def check(values):
        bad = np.flatnonzero(~np.isfinite(values))
        return int(bad[0]) if bad.size else -1

    return check
