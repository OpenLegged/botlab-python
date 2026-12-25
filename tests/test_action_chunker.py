"""Action-clock tests for the shared browser/native real-time chunk scheduler."""

import asyncio
import math

import pytest

from botlab import ActionChunker, ActionPrefix, ActionQueue, Model, sdk
from botlab.sdk import _async_inference


class Job:
    def __init__(self, output=tuple(range(8))):
        self.output = output
        self.ready = False
        self.cancelled = False

    def poll(self):
        return self.output if self.ready else None

    async def wait(self):
        return self.output

    def cancel(self):
        self.cancelled = True


def start(queue, **kw):
    chunker = ActionChunker(queue, execution_steps=4, initial_delay=2, **kw)
    prefix = chunker.submit(0, lambda p: Job())
    assert prefix == ActionPrefix(0, (), (0,) * 8, 0)
    assert chunker.pending and not chunker.due(0)
    assert chunker.poll(0) is None
    assert asyncio.run(chunker.wait(0)) == 8
    assert (chunker.delay, chunker.last_delay, chunker.skipped) == (2, 0, 0)
    return chunker


def test_real_model_handle_receives_prefix_and_replaces_only_uncommitted_rows(monkeypatch):
    from types import SimpleNamespace

    assert sdk.ActionChunker is ActionChunker and sdk.ActionPrefix is ActionPrefix
    inputs = []
    host = SimpleNamespace(
        submitModel=lambda name, values: inputs.append((name, values)) or 1,
        pollPrediction=lambda _: [10 + x for x in range(8)],
        waitPrediction=lambda _: pytest.fail("unnecessary wait"),
        cancelPrediction=lambda _: pytest.fail("unnecessary cancel"),
    )
    monkeypatch.setattr(_async_inference, "botlab_host", host)
    actor = Model._from_id("plan")
    queue = ActionQueue(1, 8, blend_steps=1)
    rtc = start(queue)
    assert not rtc.due(1)
    with pytest.raises(RuntimeError, match="due"):
        rtc.submit(1, lambda _: pytest.fail())
    assert rtc.due(2)
    prefix = rtc.submit(2, lambda p: actor.submit([x for (x,) in p.actions] + list(p.weights)))
    assert prefix.start == 2 and prefix.frozen_steps == 2
    assert prefix.actions == tuple((i,) for i in range(2, 8))
    soft = [c * math.expm1(c) / math.expm1(1) for c in (0.8, 0.6, 0.4, 0.2)]
    assert prefix.weights == pytest.approx([1, 1, *soft, 0, 0])
    assert inputs == [("plan", [2, 3, 4, 5, 6, 7, *prefix.weights])]
    with pytest.raises(TypeError):
        prefix.actions[0][0] = 42
    with pytest.raises(AttributeError):
        prefix.start = 100
    with pytest.raises(RuntimeError, match="pending"):
        rtc.submit(2, lambda _: pytest.fail())
    assert rtc.poll(2) == 6
    assert not rtc.pending and rtc.skipped == 2
    # First two actions remain fixed. Only the first editable row blends.
    assert queue.peek(2, 8) == [[2], [3], [8], [13], [14], [15], [16], [17]]
    assert not rtc.due(5)
    assert rtc.due(6)


def test_late_result_clock_alignment_and_conservative_window_decays():
    q = ActionQueue(1, 8)
    c = start(q, delay_window=2)
    job = Job(tuple(range(100, 108)))
    c.submit(2, lambda p: job)
    assert c.poll(3) is None and q.pop(3) == [3]
    job.ready = True
    assert c.poll(5) == 5
    assert (c.last_delay, c.delay, c.skipped) == (3, 3, 3)
    assert q.pop(5) == [103]
    assert c.due(6)
    p = c.submit(6, lambda _: Job())
    assert p.frozen_steps == 3
    assert asyncio.run(c.wait(7)) == 5
    assert c.delay == 3 and c.last_delay == 1
    assert not c.due(9) and c.due(10)
    c.submit(10, lambda _: Job())
    assert asyncio.run(c.wait(11)) == 5
    assert c.delay == 1
    assert not c.due(15) and c.due(16)


def test_full_servo_window_or_nothing_when_late():
    q = ActionQueue(1, 50)
    c = ActionChunker(q, execution_steps=30, lookahead=9, initial_delay=9)
    c.submit(0, lambda _: Job(list(range(50))))
    assert asyncio.run(c.wait(0)) == 50
    assert not c.due(20)
    p = c.submit(21, lambda _: Job(list(range(100, 150))))
    assert p.frozen_steps == 9 and len(p.actions) == 29
    assert asyncio.run(c.wait(32)) == 39
    assert q.peek(32, 39) == [[x] for x in range(111, 150)]
    assert c.due(51)
    c.submit(51, lambda _: Job(list(range(200, 250))))
    assert asyncio.run(c.wait(63)) == 0
    assert c.last_delay == 12 and c.skipped == 50
    assert q.peek(63, 2) == [[142], [143]]
    assert c.due(63)
    # Completely stale chunks are never shifted to the current tick either.
    retry = c.submit(63, lambda _: Job(list(range(50))))
    assert retry.frozen_steps == 0  # Old lookahead is not a new commitment.
    assert asyncio.run(c.wait(120)) == 0
    assert q.pop(120) is None and c.due(120)


def test_decode_handles_multiple_axes_and_prefix_stops_at_first_gap():
    q = ActionQueue(2, 4)
    q.push([[3, 4]], start=0, now=0)
    q.push([[5, 6]], start=2, now=0)
    c = ActionChunker(q, execution_steps=2, initial_delay=2)
    p = c.submit(0, lambda _: Job(), decode=lambda y: ([n, -n] for n in y[:4]))
    assert p.actions == ((3, 4),) and p.weights == (1, 0, 0, 0)
    assert asyncio.run(c.wait(0)) == 3
    assert q.peek(0, 4) == [[3, 4], [1, -1], [2, -2], [3, -3]]
    assert q.pop(0) == [3, 4]
    with pytest.raises(ValueError, match="before popping"):
        c.due(0)


def test_cancellation_reset_and_invalid_timing_do_not_leak_work():
    q = ActionQueue(1, 8)
    c = start(q)
    job = Job()
    c.submit(2, lambda _: job)
    with pytest.raises(ValueError, match="backwards"):
        c.poll(1)
    assert c.pending
    c.cancel()
    c.cancel()
    assert job.cancelled and not c.pending and q.remaining(2) == 6
    job = Job()
    c.submit(2, lambda _: job)
    c.reset()
    assert job.cancelled and not c.pending
    assert c.last_delay is None and c.delay == 2 and c.skipped == 0
    assert c.due(0) and q.remaining(0) == 0
    job = Job()
    c.submit(0, lambda _: job)
    q.reset()
    with pytest.raises(RuntimeError, match="No pending"):
        c.poll(0)
    assert job.cancelled and not c.pending


@pytest.mark.parametrize("queue_only", [False, True])
def test_old_waiter_cannot_publish_into_reset_or_clear_new_job(queue_only):
    async def check():
        q = ActionQueue(1, 8)
        c = ActionChunker(q, execution_steps=4)
        job = Job()
        gate = asyncio.Event()

        async def held():
            await gate.wait()
            return job.output

        job.wait = held
        c.submit(0, lambda _: job)
        waiter = asyncio.create_task(c.wait(0))
        await asyncio.sleep(0)
        with pytest.raises(RuntimeError, match="waiter"):
            c.poll(0)
        if queue_only:
            q.reset()
        else:
            c.reset()
            c.submit(0, lambda _: Job())
        gate.set()
        with pytest.raises(RuntimeError, match="cancelled|episode"):
            await waiter
        assert q.remaining(0) == 0
        assert c.pending is not queue_only

    asyncio.run(check())


@pytest.mark.parametrize("bad", [[1], [math.nan] + [1] * 7, [1] * 9])
def test_malformed_prediction_is_atomic_even_for_frozen_rows(bad):
    q = ActionQueue(1, 8)
    c = start(q)
    for decode in [None, lambda y: [[v] for v in y]]:
        c.submit(2, lambda _: Job(bad), decode=decode)
        with pytest.raises(ValueError):
            asyncio.run(c.wait(2))
        assert not c.pending and q.peek(2, 8) == [[i] for i in range(2, 8)]


def test_invalid_config_job_and_poll_failure():
    q = ActionQueue(1, 4)
    for options in [
        dict(execution_steps=True),
        dict(execution_steps=0),
        dict(execution_steps=4, lookahead=1),
        dict(execution_steps=3, initial_delay=2),
        dict(execution_steps=2, delay_window=0),
    ]:
        with pytest.raises(ValueError):
            ActionChunker(q, **options)
    c = ActionChunker(q, execution_steps=2)
    with pytest.raises(TypeError, match="job"):
        c.submit(0, lambda _: [1, 2])
    job = Job()

    def error():
        raise RuntimeError("backend error")

    job.poll = error
    c.submit(0, lambda _: job)
    with pytest.raises(RuntimeError, match="backend error"):
        c.poll(0)
    assert job.cancelled and not c.pending
    assert c.due(0)
