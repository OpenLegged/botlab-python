"""Standard-library compatibility for the SDK, bundled Agent and OMO."""
from __future__ import annotations

import sys

if sys.version_info >= (3, 10):
    from builtins import zip as zip

    SLOTS = {"slots": True}
else:
    import builtins

    SLOTS = {}

    def _mismatch(index, relation):
        previous = "argument 1" if index == 1 else f"arguments 1-{index}"
        return ValueError(f"zip() argument {index + 1} is {relation} than {previous}")

    def _strict_zip(iterators):
        # Preserve lazy iteration and stop at the first mismatching iterator,
        # including when arguments share an iterator.
        while True:
            row = []
            try:
                for iterator in iterators:
                    row.append(next(iterator))
            except StopIteration:
                if row:
                    raise _mismatch(len(row), "shorter") from None
                exhausted = object()
                for index, iterator in enumerate(iterators[1:], 1):
                    if next(iterator, exhausted) is not exhausted:
                        raise _mismatch(index, "longer") from None
                return
            yield tuple(row)

    def zip(*iterables, strict=False):
        if strict and iterables:
            return _strict_zip([iter(value) for value in iterables])
        return builtins.zip(*iterables)


if sys.version_info >= (3, 9):
    from functools import cache as cache
    from math import ulp as ulp
    from pathlib import PurePath

    is_relative_to = PurePath.is_relative_to
else:
    import math
    from functools import lru_cache

    cache = lru_cache(maxsize=None)

    def is_relative_to(path, root):
        try:
            path.relative_to(root)
        except ValueError:
            return False
        return True

    def ulp(value):
        """Spacing at abs(value), including zero, subnormal and maximal floats."""
        x = abs(float(value))
        if not math.isfinite(x):
            return x
        exponent = math.frexp(max(x, sys.float_info.min))[1]
        return math.ldexp(1.0, exponent - sys.float_info.mant_dig)
