"""Real-time action chunk scheduling shared by native and browser controllers."""

import math
from collections import deque, namedtuple

from ._async_inference import ActionQueue
from ._vectors import _non_negative_integer, _positive_integer


class ActionPrefix(namedtuple("ActionPrefix", "start actions weights frozen_steps")):
    """Immutable snapshot for a policy adapter, in the queue's action coordinates.

    actions has only the contiguous overlap. weights spans the whole prediction.
    The adapter owns any change of coordinates, normalization and model guidance.
    """

    __slots__ = ()


def _weights(horizon, known, frozen):
    # RTC soft mask, eq. 5: https://www.pi.website/download/real_time_chunking.pdf
    decay = []
    for i in range(frozen, known):
        c = (known - i) / (known - frozen + 1)
        decay.append(c * math.expm1(c) / math.expm1(1.0))
    return (1.0,) * frozen + tuple(decay) + (0.0,) * (horizon - known)


class ActionChunker:
    """One in-flight prediction, indexed by action ticks rather than servo ticks.

    Call before popping the current action. The queue's capacity is the model
    horizon. Each accepted plan needs execution_steps plus lookahead usable rows.
    Only this scheduler should write the queue until reset.
    """

    def __init__(self, queue, *, execution_steps, initial_delay=0, delay_window=8, lookahead=0):
        if not isinstance(queue, ActionQueue):
            raise TypeError("ActionChunker requires an ActionQueue")
        self._queue = queue
        self._steps = _positive_integer(execution_steps, "execution_steps")
        self._minimum = self._steps + _non_negative_integer(lookahead, "lookahead")
        if self._minimum > queue.capacity:
            raise ValueError("execution_steps + lookahead exceeds the prediction horizon")
        self._limit = min(self._steps, queue.capacity - self._minimum)
        self._initial = _non_negative_integer(initial_delay, "initial_delay")
        if self._initial > self._limit:
            raise ValueError("initial_delay exceeds execution_steps or the available horizon")
        self._delays = deque(maxlen=_positive_integer(delay_window, "delay_window"))
        self._job = None
        self._restart()

    def _restart(self):
        self.cancel()
        self._episode = self._queue._episode
        self._delays.clear()
        self._delays.append(self._initial)
        self._swap = None
        self._last_delay = None
        self._skipped = 0

    @property
    def pending(self):
        """Whether the scheduler owns an unconsumed prediction."""
        return self._job is not None

    @property
    def delay(self):
        """Maximum measured action-tick delay in the recent window, before clipping."""
        return max(self._delays)

    @property
    def last_delay(self):
        """Action ticks elapsed at the last result, or None before any result."""
        return self._last_delay

    @property
    def skipped(self):
        """Rows discarded or protected on the last result, including a rejected chunk."""
        return self._skipped

    def _check(self, tick):
        if self._episode is not self._queue._episode:
            self._restart()
        self._queue._check_tick(tick)
        if tick <= self._queue._last_taken:
            raise ValueError("Call ActionChunker before popping the current action")
        self._queue._now = tick

    def due(self, tick):
        """True when a new observation is needed and no job is outstanding."""
        self._check(tick)
        # Even a zero-delay estimate needs one opportunity to poll next tick
        # when there is room. Never reserve rows required by the next plan.
        lead = min(self._limit, max(1, self.delay))
        return not self.pending and (self._swap is None or tick >= self._swap - lead)

    def submit(self, tick, predict, *, decode=None):
        """Invoke predict(prefix) once. It returns a job with poll/wait/cancel.

        decode(output), if given, must return a complete horizon of action rows.
        Otherwise the output is a flat, row-major vector.
        """
        if not self.due(tick):
            raise RuntimeError("ActionChunker prediction is pending or not yet due")
        if decode is not None and not callable(decode):
            raise TypeError("ActionChunker decode must be callable")
        q = self._queue
        actions = tuple(tuple(row) for row in q.peek(tick, q.capacity))
        until_swap = (
            min(self._limit, self.delay) if self._swap is None else max(0, self._swap - tick)
        )
        frozen = min(len(actions), until_swap)
        prefix = ActionPrefix(tick, actions, _weights(q.capacity, len(actions), frozen), frozen)
        job = predict(prefix)
        if not all(callable(getattr(job, name, None)) for name in ("poll", "wait", "cancel")):
            raise TypeError("predict(prefix) must return an InferenceJob or compatible job")
        self._job, self._prefix, self._decode = job, prefix, decode
        return prefix

    def _active(self, tick):
        self._check(tick)
        if not self.pending:
            raise RuntimeError("No pending ActionChunker prediction")
        if self._waiting:
            raise RuntimeError("ActionChunker prediction already has a waiter")
        return self._job

    def poll(self, tick):
        """Consume a ready result and return accepted rows, or None while pending."""
        job = self._active(tick)
        try:
            output = job.poll()
        except BaseException:
            self.cancel()
            raise
        if output is None:
            return None
        return self._finish(job, tick, output)

    async def wait(self, tick):
        """Wait for the same job with the action clock held at tick (strict control)."""
        job = self._active(tick)
        self._waiting = True
        try:
            output = await job.wait()
        except BaseException:
            if self._job is job:
                self.cancel()
            raise
        return self._finish(job, tick, output)

    def _finish(self, job, tick, output):
        if self._job is not job:
            raise RuntimeError("ActionChunker prediction cancelled")
        prefix, decode = self._prefix, self._decode
        self._clear()
        q = self._queue
        if self._episode is not q._episode:
            self._restart()
            raise RuntimeError("ActionChunker episode changed")
        self._check(tick)
        if decode is None:
            width = q.action_dim
            if len(output) != q.capacity * width:
                raise ValueError(f"ActionChunker expected {q.capacity * width} output values")
            rows = (output[i : i + width] for i in range(0, len(output), width))
        else:
            rows = decode(output)
        used = q._push(
            rows,
            start=prefix.start,
            now=tick,
            frozen=prefix.frozen_steps,
            expected=q.capacity,
            minimum=self._minimum,
        )
        self._last_delay = tick - prefix.start
        # The initial blocking wait has no old actions to overlap.
        if prefix.actions or self._last_delay:
            self._delays.append(self._last_delay)
        self._skipped = q.capacity - used
        # Too late for a complete execution window: keep the old queue intact
        # and request a fresh observation rather than shifting old actions.
        self._swap = prefix.start + self._skipped + self._steps if used else tick
        return used

    def _clear(self):
        self._job = self._prefix = self._decode = None
        self._waiting = False

    def cancel(self):
        """Drop an in-flight prediction without erasing already queued actions."""
        job = self._job
        self._clear()
        if job is not None:
            job.cancel()

    def reset(self):
        """Cancel old work and reset the action clock, queue and timing history."""
        self._queue.reset()
        self._restart()
