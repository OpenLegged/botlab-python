"""Background inference handles and tick-aligned action chunks for custom controllers."""

import botlab_host

from ._declaration import _host_list
from ._vectors import _non_negative_integer, _positive_integer, require_vector


def _submit_model(model_id, values):
    methods = ("submitModel", "pollPrediction", "waitPrediction", "cancelPrediction")
    if not all(callable(getattr(botlab_host, method, None)) for method in methods):
        raise RuntimeError("This BotLab host does not support Model.submit()")
    return InferenceJob(botlab_host.submitModel(model_id, values))


class InferenceJob:
    """Single-use result returned by Model.submit(). Reset invalidates outstanding jobs."""

    def __init__(self, job_id):
        self._id = _non_negative_integer(job_id, "inference job id")
        self._waiting = False

    def _check(self):
        if self._id is None:
            raise RuntimeError("Inference job already consumed or cancelled")
        if self._waiting:
            raise RuntimeError("Inference job already has a waiter")

    def poll(self):
        """Return None while pending, otherwise consume the output or propagate its error."""
        self._check()
        try:
            result = botlab_host.pollPrediction(self._id)
        except Exception:
            self.cancel()
            raise
        if result is None:
            return None
        self._id = None
        return _host_list(result)

    async def wait(self):
        """Await and consume the output, e.g. to avoid advancing an empty strict queue."""
        self._check()
        self._waiting = True
        try:
            result = await botlab_host.waitPrediction(self._id)
            if self._id is None:
                raise RuntimeError("Inference job cancelled")
            return _host_list(result)
        except BaseException:
            # Cancelling a Python waiter does not cancel a JavaScript Promise.
            # Explicitly release its slot even when the coroutine is interrupted.
            self.cancel()
            raise
        finally:
            self._id = None
            self._waiting = False

    def cancel(self):
        """Discard any pending result. Safe to call more than once."""
        if self._id is not None:
            botlab_host.cancelPrediction(self._id)
            self._id = None


class ActionQueue:
    """Bounded action rows indexed by integer ticks in the controller's chosen timebase.

    Advance now/tick monotonically, resetting between episodes. Each tick can yield
    at most one action. Missing ticks return None so the controller chooses its hold.
    """

    def __init__(self, action_dim, capacity, *, blend_steps=0):
        self.action_dim = _positive_integer(action_dim, "ActionQueue action_dim")
        self.capacity = _positive_integer(capacity, "ActionQueue capacity")
        self.blend_steps = _non_negative_integer(blend_steps, "ActionQueue blend_steps")
        if self.blend_steps > self.capacity:
            raise ValueError("ActionQueue blend_steps must not exceed capacity")
        self.reset()

    def reset(self):
        """Clear planned actions and allow the action clock to start over."""
        self._episode = object()
        self._rows = {}
        self._now = 0
        self._last_taken = -1

    def _check_tick(self, tick):
        _non_negative_integer(tick, "ActionQueue tick")
        if tick < self._now:
            raise ValueError("ActionQueue tick moved backwards; call reset() between episodes")

    def _contiguous(self, tick, limit):
        n = 0
        while n < limit and tick + n in self._rows:
            n += 1
        return n

    def push(self, rows, *, start, now):
        """Schedule rows from start and return the count still usable at now.

        Preserve earlier actions, replace the tail and optionally crossfade the
        first n overlapping ticks with new weights 1/(n+1) through n/(n+1).
        A fully stale chunk leaves the existing plan intact. Reject a horizon
        beyond now + capacity or a malformed chunk before changing the queue.
        """
        return self._push(rows, start=start, now=now)

    def _push(self, rows, *, start, now, frozen=0, expected=None, minimum=1):
        # Validate the full prediction, including frozen and expired rows,
        # before replacing the editable tail. The prefix stays unblended.
        self._check_tick(now)
        _non_negative_integer(start, "ActionQueue start")
        cutoff = max(now, self._last_taken + 1)
        first = max(start + frozen, cutoff)
        try:
            iterator = iter(rows)
        except TypeError as error:
            raise ValueError("ActionQueue rows must be a sequence of action vectors") from error
        fresh = []
        count = 0
        for tick, row in enumerate(iterator, start):
            if tick >= now + self.capacity:
                raise ValueError("ActionQueue chunk exceeds capacity from now")
            if isinstance(row, (str, bytes)):
                raise ValueError("ActionQueue row must be a numeric vector")
            action = require_vector(row, self.action_dim, "ActionQueue row")
            if tick >= first:
                fresh.append(action)
            count += 1
        if not count:
            raise ValueError("ActionQueue rows must not be empty")
        if expected is not None and count != expected:
            raise ValueError(f"ActionQueue expected {expected} rows, got {count}")
        self._now = now
        if len(fresh) < minimum:
            return 0
        overlap = self._contiguous(first, min(len(fresh), self.blend_steps))
        for i in range(overlap):
            weight = (i + 1) / (overlap + 1)
            fresh[i] = [
                (1 - weight) * old + weight * new
                for old, new in zip(self._rows[first + i], fresh[i])
            ]
        self._rows = {t: row for t, row in self._rows.items() if cutoff <= t < first}
        self._rows.update(enumerate(fresh, first))
        return len(fresh)

    def remaining(self, tick):
        """Count contiguous unconsumed rows starting at tick, stopping at the first gap."""
        self._check_tick(tick)
        self._now = tick
        return self._contiguous(tick, self.capacity)

    def peek(self, tick, count):
        """Copy up to count contiguous rows from tick for lookahead without consuming them."""
        self._check_tick(tick)
        _positive_integer(count, "ActionQueue peek count")
        self._now = tick
        size = self._contiguous(tick, count)
        return [self._rows[tick + i].copy() for i in range(size)]

    def pop(self, tick):
        """Take the action at this exact tick, or return None. Never replay a missed row."""
        self._check_tick(tick)
        self._now = tick
        row = self._rows.pop(tick, None)
        if row is not None:
            self._last_taken = tick
        return row
