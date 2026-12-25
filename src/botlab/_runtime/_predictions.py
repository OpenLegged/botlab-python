"""One custom controller's nonblocking inference slot.

The controller owns the handle and consumes results. A single worker serializes
native model calls. A cancelled, already executing kernel may continue running,
but only one replacement input can wait for it and no old result is published.
"""

import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import count
from threading import Lock

import numpy as np

_HANDLES = count(1)


class PredictionSlot:
    def __init__(self):
        self._key = self._result = None
        self._executor = None
        self._waiting = False
        self._lock = Lock()
        self._running = False
        self._queued = None

    def submit(self, predict, values):
        if self._key is not None:
            raise RuntimeError("[botlab] A background prediction is already pending or unconsumed")
        with np.errstate(over="ignore"):
            snapshot = np.array(values, dtype=np.float32, copy=True)
        if snapshot.ndim != 1 or not np.isfinite(snapshot).all():
            raise ValueError("[botlab] Model.submit requires a flat sequence of finite float32 values")

        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="botlab-model")
        result = Future()
        # Do not enqueue all submissions directly on the executor. Cancelling a
        # Future would otherwise leave its large input in the executor's queue.
        with self._lock:
            self._queued = (result, predict, snapshot)
            if not self._running:
                self._executor.submit(self._drain)
                self._running = True
        self._key = next(_HANDLES)
        self._result = result
        return self._key

    def _drain(self):
        while True:
            with self._lock:
                if self._queued is None:
                    self._running = False
                    return
                future, predict, snapshot = self._queued
                self._queued = None
            try:
                outcome = (predict(snapshot), None)
            except BaseException as error:
                outcome = (None, error)
            with self._lock:
                if not future.done():
                    future.set_result(outcome)

    def _check(self, key):
        if type(key) is not int or key != self._key:
            raise RuntimeError("[botlab] Unknown or expired prediction")
        if self._waiting:
            raise RuntimeError("[botlab] Prediction already has a waiter")

    def _take(self, future):
        if self._result is not future:
            raise RuntimeError("[botlab] Prediction cancelled")
        self._waiting = False
        self._key = self._result = None
        result, error = future.result()
        if error is not None:
            raise error
        return result

    def poll(self, key):
        self._check(key)
        return self._take(self._result) if self._result.done() else None

    async def wait(self, key):
        self._check(key)
        self._waiting = True
        future = self._result
        # Recheck ownership after yielding. A concurrent cancellation or second
        # consumer must never publish a stale prediction or deliver it twice.
        try:
            await asyncio.shield(asyncio.wrap_future(future))
        except asyncio.CancelledError:
            self.cancel(key)
            raise
        return self._take(future)

    def cancel(self, key):
        if type(key) is int and key == self._key:
            self.reset()

    def reset(self):
        if self._result is not None:
            with self._lock:
                self._queued = None
                # Wake a waiter even if the kernel cannot be interrupted.
                if not self._result.done():
                    self._result.set_result(None)
                self._waiting = False
                self._key = self._result = None

    def close(self):
        self.reset()
        if self._executor is not None:
            # The caller can release the underlying session pool immediately
            # after close, so a native kernel must finish before returning.
            self._executor.shutdown(wait=True)
            self._executor = None
