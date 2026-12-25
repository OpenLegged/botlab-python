"""Native custom controllers can keep stepping with a model run in flight."""

import asyncio
import threading

import numpy as np
import pytest

from botlab import Model
from botlab import _host as host
from botlab._runtime._host_runtime import LocalRuntimeSession
from tests.runtime.test_host_runtime import SpyPhysics


class BlockingModel:
    """Hold the first call until the test releases it. No timing-based assertions."""

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.inputs = []

    async def predict(self, model, values):
        assert model == "actor"
        if not self.started.is_set():
            self.started.set()
            assert self.release.wait(5)
        self.inputs.append(values.tolist())
        if values[0] < 0:
            raise ValueError("prediction failed")
        return (2 * values).tolist()


@pytest.fixture()
def runtime():
    host.project_state().reset("/project")
    host.declareResource("model", "actor", "actor.onnx", None, None, {})
    host.declareResource("motion", "walk", "walk.npz", None, None, {})
    models = BlockingModel()
    session = LocalRuntimeSession(SpyPhysics(), models=models)
    host.set_runtime_session(session)
    try:
        yield session, models
    finally:
        models.release.set()
        session.close()
        host.set_runtime_session(None)
        host.project_state().reset()


def apply(values=(0, 0, 0)):
    host.applyAction("robot", values)


def test_background_call_outlives_step_and_snapshots_input(runtime):
    session, model = runtime
    actor = Model._from_id("actor")
    view = np.array([np.nan, 1, 2, 3, np.inf])[1:-1]

    async def step(dt, time, index):
        if index == 0:
            step.job = actor.submit(view)
            view[:] = 9
            with pytest.raises(RuntimeError, match="already pending"):
                actor.submit(view)
            apply()
        elif index == 1:
            assert step.job.poll() is None
            apply([1, 1, 1])
        else:
            apply(await step.job.wait())

    session.registerStep(step, ["robot"])
    session.custom_step(0)
    assert model.started.wait(5)
    session.custom_step(1)
    assert session.last_output.control == [1, 1, 1]
    model.release.set()
    session.custom_step(2)
    assert session.last_output.control == [2, 4, 6]
    assert model.inputs == [[1, 2, 3]]


def test_reset_rejects_stale_results_and_repeated_cancel_drops_queued_work(runtime):
    session, model = runtime

    async def step(dt, time, index):
        if index == 0:
            step.key = host.submitModel("actor", [1])
        else:
            with pytest.raises(RuntimeError, match="expired"):
                host.pollPrediction(step.key)
            for value in (2, 3, 4):
                key = host.submitModel("actor", [value])
                host.cancelPrediction(key)
                host.cancelPrediction(key)
            fresh = host.submitModel("actor", [5])
            assert fresh != step.key
            host.cancelPrediction(step.key)
            model.release.set()
            assert await host.waitPrediction(fresh) == [10]
            with pytest.raises(RuntimeError, match="expired"):
                host.pollPrediction(fresh)
        apply()

    session.registerStep(step, ["robot"])
    session.custom_step(0)
    assert model.started.wait(5)
    session.reset_for_run()
    session.custom_step(1)
    assert model.inputs == [[1], [5]]


def test_validation_and_failure_consumption(runtime):
    session, model = runtime
    model.release.set()
    with pytest.raises(RuntimeError, match="active Controller.step"):
        host.submitModel("actor", [1])
    with pytest.raises(RuntimeError, match="active Controller.step"):
        host.pollPrediction(0)

    async def step(dt, time, index):
        for values in ([np.nan], [np.inf], [1e100], [[1.0]], 1.0):
            with pytest.raises(ValueError, match="finite float32"):
                host.submitModel("actor", values)
        for resource in ("walk", "missing"):
            with pytest.raises(host.BotLabError):
                host.submitModel(resource, [1.0])
        bad = host.submitModel("actor", [-1.0])
        with pytest.raises(ValueError, match="prediction failed"):
            await host.waitPrediction(bad)
        with pytest.raises(RuntimeError, match="expired"):
            host.pollPrediction(bad)
        key = host.submitModel("actor", [2.0])

        async def receive():
            while (value := host.pollPrediction(key)) is None:
                await asyncio.sleep(0)
            return value

        assert await asyncio.wait_for(receive(), timeout=5) == [4.0]
        apply()

    session.registerStep(step, ["robot"])
    session.custom_step(0)


def test_cancel_wakes_waiter_while_model_is_running(runtime):
    session, model = runtime

    async def step(dt, time, index):
        key = host.submitModel("actor", [1])
        waiter = asyncio.create_task(host.waitPrediction(key))
        await asyncio.sleep(0)
        assert model.started.wait(5)
        with pytest.raises(RuntimeError, match="already has a waiter"):
            host.pollPrediction(key)
        with pytest.raises(RuntimeError, match="already has a waiter"):
            await host.waitPrediction(key)
        host.cancelPrediction(key)
        with pytest.raises(RuntimeError, match="cancelled"):
            await asyncio.wait_for(waiter, 2)
        apply()

    session.registerStep(step, ["robot"])
    session.custom_step(0)


def test_onnx_job_delivers_telemetry_and_result_only_on_controller_thread(tmp_path):
    from botlab import open_headless
    from tests.runtime.test_session_observers import custom_project

    project = custom_project(tmp_path, '''
from botlab import Controller, ActionQueue

class Player(Controller):
    def reset(self):
        self.queue = ActionQueue(1, 2)
        self.queue.push([[0.1], [0.2]], start=0, now=0)

    async def step(self, observation, frame):
        if frame.index == 0:
            self.job = actor.submit([0.375])
        if self.queue.remaining(frame.index) == 0:
            self.queue.push([await self.job.wait()], start=frame.index, now=frame.index)
        return self.queue.pop(frame.index)

def create_controller(sim):
    return Player(robot)
''')
    with open_headless(project) as run:
        control_thread = threading.get_ident()
        observed = []

        def watch(node_id, resource, feeds, outputs, elapsed):
            assert threading.get_ident() == control_thread
            observed.append((resource, run.session.current_step))

        run.session.add_inference_observer(watch)
        run.steps(2)
        assert observed == []
        run.step()
        assert observed == [("assets/policy.onnx", 2)]
        assert run.last_output.control == [0.375]
        assert run.session._step_inference_calls == 1


@pytest.mark.parametrize("missing_action", [False, True])
def test_failed_step_cancels_its_job(runtime, missing_action):
    session, model = runtime

    async def step(dt, time, index):
        if index == 0:
            step.key = host.submitModel("actor", [1])
            assert model.started.wait(5)
            if missing_action:
                return
            raise ValueError("failed step")
        with pytest.raises(RuntimeError, match="expired"):
            host.pollPrediction(step.key)
        key = host.submitModel("actor", [2])
        model.release.set()
        assert await host.waitPrediction(key) == [4.0]
        apply()

    session.registerStep(step, ["robot"])
    with pytest.raises((RuntimeError, ValueError), match="failed step|exactly one action"):
        session.custom_step(0)
    session.custom_step(1)


def test_close_drains_running_kernel_and_discards_queued_input(runtime):
    session, model = runtime

    def step(dt, time, index):
        key = host.submitModel("actor", [1])
        assert model.started.wait(5)
        host.cancelPrediction(key)
        host.submitModel("actor", [2])
        apply()

    session.registerStep(step, ["robot"])
    session.custom_step(0)
    # Release the worker once close() has discarded the queued replacement.
    executor = session._predictions._executor
    shutdown = executor.shutdown

    def release_then_join(wait):
        model.release.set()
        shutdown(wait=wait)

    executor.shutdown = release_then_join
    session.close()
    assert model.inputs == [[1.0]]
    session.close()


def test_timeout_releases_slot_before_previous_kernel_finishes(runtime):
    session, model = runtime

    async def step(dt, time, index):
        key = host.submitModel("actor", [1])
        assert model.started.wait(5)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(host.waitPrediction(key), timeout=0.01)
        replacement = host.submitModel("actor", [3])
        model.release.set()
        assert await host.waitPrediction(replacement) == [6.0]
        apply()

    session.registerStep(step, ["robot"])
    session.custom_step(0)
