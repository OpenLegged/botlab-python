"""The flat SDK has identical queue and single-result semantics on both hosts."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from botlab import ActionQueue, InferenceJob, Model, sdk
from botlab.sdk import _async_inference


@pytest.fixture
def model(monkeypatch):
    async def wait(job_id):
        return [job_id, 2]

    bridge = SimpleNamespace(
        submitModel=lambda name, values: 17,
        pollPrediction=lambda job_id: None,
        waitPrediction=wait,
        cancelPrediction=lambda job_id: None,
    )
    monkeypatch.setattr(_async_inference, "botlab_host", bridge)
    return Model._from_id("actor"), bridge


def test_exports_and_pending_poll_then_typed_result(model):
    assert sdk.ActionQueue is ActionQueue
    assert sdk.InferenceJob is InferenceJob
    actor, host = model
    host.submitModel = lambda name, values: {"actor": values[0]}[name]
    job = actor.submit([10])
    assert isinstance(job, InferenceJob)
    assert job.poll() is None
    host.pollPrediction = lambda job_id: SimpleNamespace(
        to_py=lambda: memoryview(np.asarray([job_id, -0.5], dtype=np.float32))
    )
    assert job.poll() == [10.0, -0.5]
    job.cancel()
    with pytest.raises(RuntimeError, match="consumed"):
        asyncio.run(job.wait())


def test_wait_uses_existing_job(model):
    actor, _ = model
    job = actor.submit([1])
    assert job.poll() is None
    assert asyncio.run(job.wait()) == [17.0, 2.0]
    with pytest.raises(RuntimeError, match="consumed"):
        job.poll()


def test_cancel_interrupts_one_waiter_and_does_not_return_late_output(model):
    actor, host = model
    cancelled = []
    host.cancelPrediction = cancelled.append

    async def check():
        release = asyncio.Event()

        async def wait(job_id):
            await release.wait()
            return [job_id]

        host.waitPrediction = wait
        job = actor.submit([1])
        task = asyncio.create_task(job.wait())
        await asyncio.sleep(0)
        with pytest.raises(RuntimeError, match="waiter"):
            job.poll()
        with pytest.raises(RuntimeError, match="waiter"):
            await job.wait()
        job.cancel()
        job.cancel()
        release.set()
        with pytest.raises(RuntimeError, match="cancelled"):
            await task
        assert cancelled == [17]

    asyncio.run(check())


@pytest.mark.parametrize("blocking", [False, True])
def test_host_error_is_consumed_once(model, blocking):
    actor, host = model

    def fail(job_id):
        raise RuntimeError(f"stale job {job_id} after reset")

    host.waitPrediction = host.pollPrediction = fail
    job = actor.submit([1])
    with pytest.raises(RuntimeError, match="stale job 17"):
        if blocking:
            asyncio.run(job.wait())
        else:
            job.poll()
    with pytest.raises(RuntimeError, match="consumed"):
        job.poll()


def test_cancelled_waiter_cancels_the_underlying_host_job(model):
    actor, host = model
    cancelled = []
    host.cancelPrediction = cancelled.append

    async def check():
        host.waitPrediction = lambda _: asyncio.Event().wait()
        job = actor.submit([9])
        task = asyncio.create_task(job.wait())
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cancelled == [17]

    asyncio.run(check())


def test_unsupported_host_never_starts_a_job(model):
    actor, host = model
    del host.waitPrediction
    host.submitModel = lambda *_: pytest.fail("job started on incomplete host")
    with pytest.raises(RuntimeError, match="does not support Model.submit"):
        actor.submit([1])


def test_late_chunk_replaces_tail_and_preserves_earlier_rows():
    queue = ActionQueue(action_dim=2, capacity=6)
    source = np.arange(12).reshape(6, 2)
    assert queue.push(source, start=0, now=0) == 6
    source[:] = 0
    assert queue.pop(0) == [0.0, 1.0]
    assert queue.pop(0) is None
    assert queue.push([[20, 21], [22, 23]], start=3, now=1) == 2
    assert queue.remaining(1) == 4
    assert queue.pop(1) == [2, 3]
    assert queue.pop(3) == [20, 21]
    assert queue.push([[0, 0], [1, 1], [2, 2]], start=2, now=3) == 1
    assert queue.pop(3) is None
    assert queue.pop(4) == [2, 2]
    assert queue.pop(5) is None


def test_already_expired_chunk_cannot_clear_the_current_plan():
    queue = ActionQueue(1, 3)
    queue.push([[5], [6], [7]], start=5, now=5)
    assert queue.push([[0], [1]], start=0, now=6) == 0
    assert queue.remaining(6) == 2
    assert queue.pop(6) == [6]
    assert queue.pop(7) == [7]
    assert queue.pop(8) is None


def test_contiguous_count_stops_at_gaps_and_empty_pop_can_be_filled():
    queue = ActionQueue(1, 6)
    queue.push([[1]], start=0, now=0)
    queue.push([[4], [5]], start=3, now=0)
    assert queue.remaining(0) == 1
    assert queue.pop(1) is None
    assert queue.remaining(1) == 0
    assert queue.remaining(3) == 2
    assert queue.pop(5) is None
    assert queue.push([[8], [9]], start=4, now=5) == 1
    assert queue.pop(5) == [9]


def test_peek_copies_rows_without_consuming_or_crossing_gaps():
    queue = ActionQueue(1, 5)
    queue.push([[0], [1], [2]], start=0, now=0)
    queue.push([[4]], start=4, now=0)
    with pytest.raises(ValueError, match="positive integer"):
        queue.peek(1, 0)
    assert queue.peek(0, 2) == [[0], [1]]
    rows = queue.peek(1, 9)
    assert rows == [[1], [2]]
    rows[0][0] = -1
    assert queue.remaining(1) == 2
    assert queue.pop(1) == [1]
    assert queue.peek(1, 1) == []
    assert queue.peek(3, 2) == []
    assert queue.peek(4, 2) == [[4]]


def test_blend_only_with_consecutive_available_ticks():
    queue = ActionQueue(2, 6, blend_steps=3)
    queue.push([[0, 6], [0, 6], [0, 6]], start=0, now=0)
    queue.push([[12, 12]], start=4, now=0)
    assert queue.push([[9, 0]] * 5, start=0, now=1) == 4
    assert queue.pop(1) == pytest.approx([3, 4])
    assert queue.pop(2) == pytest.approx([6, 2])
    assert queue.pop(3) == [9, 0]
    assert queue.pop(4) == [9, 0]


def test_clock_reset_and_skip():
    queue = ActionQueue(1, 3)
    queue.push([[1], [2], [3]], start=4, now=4)
    assert queue.remaining(5) == 2
    for callback in (queue.pop, queue.remaining):
        with pytest.raises(ValueError, match="backwards"):
            callback(4)
    with pytest.raises(ValueError, match="backwards"):
        queue.push([[1]], start=4, now=4)
    queue.reset()
    assert queue.remaining(0) == 0
    assert queue.pop(5) is None


@pytest.mark.parametrize("rows", [None, [], [1, 2], [[1, 2]], ["1"], [[1], [np.nan]], [[np.inf]]])
def test_bad_rows_cannot_partially_replace_or_advance_plan(rows):
    queue = ActionQueue(1, 4)
    queue.push([[1], [2]], start=0, now=0)
    with pytest.raises(ValueError):
        queue.push(rows, start=1, now=1)
    assert queue.remaining(0) == 2
    assert queue.pop(1) == [2]


def test_invalid_horizon_and_tick_types():
    for dim, cap, blend in [(0, 4, 0), (1, False, 0), (1, 4, -1), (1, 4, 5)]:
        with pytest.raises(ValueError):
            ActionQueue(dim, cap, blend_steps=blend)
    queue = ActionQueue(1, 2)
    with pytest.raises(ValueError, match="capacity"):
        queue.push([[0], [1]], start=1, now=0)
    with pytest.raises(ValueError, match="capacity"):
        queue.push([[0], [1], [2]], start=0, now=0)
    with pytest.raises(ValueError, match="integer"):
        queue.pop(1.5)
    with pytest.raises(ValueError, match="integer"):
        queue.push([[0]], start=-1, now=0)
