"""The finite checks of the hot path, each one call.

They live in the compiled loop (``_tape_kernel``) where Numba provides it and in NumPy otherwise.
Which one is settled once, when a model node binds or a program is built, never per step: a
plan keeps the function it was given.
"""

import numpy as np

from . import _tape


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
