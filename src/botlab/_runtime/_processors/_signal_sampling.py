"""Signal sampling processors: sample-and-hold and seeded dropout.

Python/numpy mirror of the TypeScript engine processors
``src/domain/runtime/engine/processors/SampleHoldProcessor.ts`` and
``SignalDropoutProcessor.ts``: same config keys, same error shapes
(``[<ProcessorName>] message``), float32 output buffers, and a compute that
never writes into its aliased inputs.

Both validate their config strictly — a number is a number, nothing is
coerced out of a string or a boolean — because the TS classes use
``typeof`` / ``Number.isInteger`` instead of the ``Number()`` coercion the
older processors apply.

``proc-signal-dropout`` draws from the same seeded generator as
``proc-signal-noise`` (``_math._lcg_uniforms``: the LCG
``state = (1664525 * state + 1013904223) mod 2^32``, ``uniform = state / 2^32``),
one draw per element per step whether or not that element is dropped, so a
plan mixing both processors replays the same sequence in both runtimes.
"""

import math

import numpy as np

from ._math import _error, _first_nonfinite_index, _lcg_uniforms, _require_input_dim
from ._temporal import _Counters, _counter

_SAMPLE_HOLD = "SampleHoldProcessor"
_DROPOUT = "SignalDropoutProcessor"
_UINT32_MAX = 0xFFFFFFFF


def _is_number(raw):
    """JS ``typeof value === 'number'``: strings and booleans are not numbers."""
    return isinstance(raw, (int, float, np.integer, np.floating)) and not isinstance(
        raw, bool
    )


def _is_integer(raw):
    """JS ``Number.isInteger`` on a raw config value (no coercion)."""
    if not _is_number(raw):
        return False
    value = float(raw)
    return math.isfinite(value) and value.is_integer()


def _dropout_fill(raw, dim):
    """``dropoutFill``: one finite number for every element, or exactly one per
    element; nothing is coerced."""
    if _is_number(raw):
        if not math.isfinite(raw):
            raise _error(_DROPOUT, "fill must be finite")
        return np.full(dim, float(raw), dtype=np.float64)
    if not isinstance(raw, (list, tuple, np.ndarray)):
        raise _error(_DROPOUT, f"fill must be a finite number or a {dim}-value array")
    values = [value for value in np.asarray(raw, dtype=object).reshape(-1)]
    if len(values) != dim or any(
        not _is_number(value) or not math.isfinite(value) for value in values
    ):
        raise _error(_DROPOUT, f"fill must contain exactly {dim} finite numbers")
    return np.asarray([float(value) for value in values], dtype=np.float64)


def _sole_input(inputs, input_dim, label):
    source = inputs[0] if inputs else None
    if len(inputs) != 1 or source is None or len(source) != input_dim:
        raise _error(label, "input dimensions changed after init")
    return np.asarray(source)


class SampleHoldProcessor:
    """``proc-sample-hold``: pass the source once every ``every`` control steps
    and hold that sample in between.

    Step 0 always samples; ``reset()`` restarts at step 0, so the hold cadence
    follows control steps, not simulation time.
    """

    _phase = _counter(0)

    def __init__(self):
        self.output_buffers = [np.zeros(0, dtype=np.float32)]
        self._input_dim = 0
        self._every = 1
        # Control steps since the last sample, kept in [0, every): shared with the loop.
        self._counters = _Counters(1)
        self._phase = 0

    def init(self, config, input_dims):
        self._input_dim = _require_input_dim(input_dims, _SAMPLE_HOLD)
        if len(input_dims) != 1:
            raise _error(_SAMPLE_HOLD, "requires exactly one input")
        every = config.get("every")
        if not _is_integer(every) or every <= 0:
            raise _error(_SAMPLE_HOLD, "every must be a positive integer")
        self._every = int(every)
        self.output_buffers = [np.zeros(self._input_dim, dtype=np.float32)]
        self._phase = 0

    def compute(self, inputs):
        source = _sole_input(inputs, self._input_dim, _SAMPLE_HOLD)
        # A held step does not read the source, but a non-finite source is
        # still an upstream failure and must surface instead of being masked.
        if not np.isfinite(source).all():
            raise _error(
                _SAMPLE_HOLD, f"input[{_first_nonfinite_index(source)}] must be finite"
            )
        if self._phase == 0:
            self.output_buffers[0][:] = source
        self._phase = (self._phase + 1) % self._every

    def reset(self):
        self.output_buffers[0].fill(0)
        self._phase = 0


class SignalDropoutProcessor:
    """``proc-signal-dropout``: each element is independently replaced by
    ``fill`` with ``probability``, using the same seeded stream as
    ``proc-signal-noise``.

    The stream advances one uniform per element per step. The TS class draws
    as it walks the elements, so a non-finite input at index ``k`` is reported
    after the draws of ``0..k-1`` were consumed and their outputs written; the
    same state is left behind here, bit for bit.
    """

    def __init__(self):
        self.output_buffers = [np.zeros(0, dtype=np.float32)]
        self._input_dim = 0
        self._probability = 0.0
        self._fill = np.zeros(0, dtype=np.float64)
        self._seed = 0
        self._state = 0

    def init(self, config, input_dims):
        self._input_dim = _require_input_dim(input_dims, _DROPOUT)
        if len(input_dims) != 1:
            raise _error(_DROPOUT, "requires exactly one input")
        probability = config.get("probability")
        if (
            not _is_number(probability)
            or not math.isfinite(probability)
            or probability < 0
            or probability > 1
        ):
            raise _error(_DROPOUT, "probability must be a finite number in [0, 1]")
        self._probability = float(probability)
        seed = config.get("seed")
        if not _is_integer(seed) or seed < 0 or seed > _UINT32_MAX:
            raise _error(_DROPOUT, "seed must be a uint32 integer")
        self._seed = int(seed)
        self._state = self._seed
        self._fill = _dropout_fill(config.get("fill"), self._input_dim)
        self.output_buffers = [np.zeros(self._input_dim, dtype=np.float32)]

    def compute(self, inputs):
        source = _sole_input(inputs, self._input_dim, _DROPOUT)
        non_finite = np.flatnonzero(~np.isfinite(source))
        count = int(non_finite[0]) if len(non_finite) else self._input_dim
        uniforms, self._state = _lcg_uniforms(self._state, count)
        if count:
            self.output_buffers[0][:count] = np.where(
                uniforms < self._probability, self._fill[:count], source[:count]
            )
        if len(non_finite):
            raise _error(_DROPOUT, f"input[{count}] must be finite")

    def reset(self):
        self._state = self._seed
        self.output_buffers[0].fill(0)


REGISTRY = {
    "proc-sample-hold": SampleHoldProcessor,
    "proc-signal-dropout": SignalDropoutProcessor,
}
