"""Inference observers (several per session, with timing) and scene event
receiving: the two places a local runtime session lets a driver watch what a
control step does."""

import unittest

import numpy as np
import pytest

from botlab import _host as botlab_host
from botlab import open_headless
from botlab._runtime import _host_runtime
from tests.runtime.test_host_runtime import FAKE_REGISTRY, SpyPhysics
from tests.test_headless import IDENTITY_ONNX, _pendulum_project

pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")


def custom_project(tmp_path, controller):
    project = _pendulum_project(tmp_path / "project", IDENTITY_ONNX)
    path = project / "controller.py"
    declarations = path.read_text().partition("def create_controller")[0]
    path.write_text(declarations + controller)
    return project


class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, node_id, resource_id, feeds, outputs, elapsed_ns):
        self.calls.append((node_id, resource_id, dict(feeds), dict(outputs), elapsed_ns))


class InferenceObserversTest(unittest.TestCase):
    def tearDown(self):
        botlab_host.set_runtime_session(None)

    def test_every_observer_sees_every_plan_inference_with_its_timing(self):
        project = custom_project(tmp_project(), '''
def create_controller(sim):
    return PolicyController(robot, control=actor(robot.commands("gain")).action())
''')
        with open_headless(project) as run:
            first, second = Recorder(), Recorder()
            run.session.add_inference_observer(first)
            run.session.add_inference_observer(second)
            run.reset()
            run.steps(3)
            for recorder in (first, second):
                self.assertEqual(len(recorder.calls), 3)
                for node_id, resource_id, feeds, outputs, elapsed in recorder.calls:
                    # The model node is named after its resource.
                    self.assertEqual((node_id, resource_id), ("assets/policy.onnx",) * 2)
                    (feed,) = feeds.values()
                    (output,) = outputs.values()
                    self.assertEqual(np.asarray(feed).shape, (1, 1))
                    self.assertEqual(np.asarray(output).shape, (1, 1))
                    self.assertIsInstance(elapsed, int)
                    self.assertGreaterEqual(elapsed, 0)
            # The same runs, the same order, on both observers.
            self.assertEqual(
                [float(np.asarray(next(iter(call[3].values())))[0, 0]) for call in first.calls],
                [float(np.asarray(next(iter(call[3].values())))[0, 0]) for call in second.calls],
            )
            # The session's own step telemetry is fed by the same hook.
            self.assertEqual(run.session._step_inference_calls, 1)

    def test_model_predict_is_observed_without_a_node_id(self):
        project = custom_project(tmp_project(), '''
from botlab import Controller

class Custom(Controller):
    def reset(self):
        pass

    async def step(self, observation, frame):
        return await actor.predict([1.0])

def create_controller(sim):
    return Custom(robot)
''')
        with open_headless(project) as run:
            recorder = Recorder()
            run.session.add_inference_observer(recorder)
            run.reset()
            run.steps(2)
            self.assertEqual([call[0] for call in recorder.calls], [None, None])
            self.assertEqual(recorder.calls[0][1], "assets/policy.onnx")

    def test_an_observer_that_raises_fails_the_step(self):
        project = custom_project(tmp_project(), '''
def create_controller(sim):
    return PolicyController(robot, control=actor(robot.commands("gain")).action())
''')
        with open_headless(project) as run:
            def broken(*_):
                raise RuntimeError("observer failed")

            run.session.add_inference_observer(broken)
            # The node's compute wraps it, naming the node that was inferring.
            with self.assertRaisesRegex(ValueError, "model-onnx.*compute failed: observer failed"):
                run.step()

    def test_non_callable_observers_are_refused(self):
        session = _host_runtime.LocalRuntimeSession(SpyPhysics(), registry=FAKE_REGISTRY)
        self.addCleanup(session.close)
        with self.assertRaisesRegex(TypeError, "inference observer must be callable"):
            session.add_inference_observer(None)

    def test_the_single_observer_attribute_still_works(self):
        from botlab._runtime._processors._model import InferenceObservable

        target = InferenceObservable()
        target.inference_observers = []
        self.assertIsNone(target.inference_observer)
        first = lambda *args: None  # noqa: E731
        second = lambda *args: None  # noqa: E731
        target.add_inference_observer(first)
        target.add_inference_observer(second)
        self.assertIs(target.inference_observer, first)
        seen = []
        target.add_inference_observer(lambda *args: seen.append(args))
        target._notify_inference("n", "r", {"x": 1}, {"y": 2}, 7)
        self.assertEqual(seen, [("n", "r", {"x": 1}, {"y": 2}, 7)])
        target.inference_observer = None  # the single-observer form replaces the list
        self.assertEqual(target.inference_observers, [])
        target.inference_observer = first
        self.assertEqual(target.inference_observers, [first])


def tmp_project():
    import tempfile
    from pathlib import Path

    return Path(tempfile.mkdtemp(prefix="botlab-observers-"))


class SceneEventReceiverTest(unittest.TestCase):
    def tearDown(self):
        botlab_host.set_runtime_session(None)
        botlab_host.project_state().reset()

    def session(self, **kwargs):
        session = _host_runtime.LocalRuntimeSession(
            SpyPhysics(stop_after=kwargs.pop("stop_after", 2)),
            registry=kwargs.pop("registry", FAKE_REGISTRY), **kwargs,
        )
        self.addCleanup(session.close)
        return session

    def test_without_a_receiver_scene_events_stay_errors(self):
        session = self.session()
        with self.assertRaisesRegex(RuntimeError, "scene module"):
            session.emitScene({"kind": "ball"})
        with self.assertRaisesRegex(RuntimeError, "scene module"):
            session.sceneEvents()

    def test_events_of_a_modifier_reach_the_receiver_and_the_step(self):
        from botlab._runtime._processors._output import ActionHookProcessor

        session = self.session(
            stop_after=1, registry={**FAKE_REGISTRY, "proc-action-hook": ActionHookProcessor}
        )
        received = []
        session.register_scene_event_receiver(received.append)
        plan = {
            "nodes": [
                {"id": "c", "type": "obs-constant", "data": {"values": [3.0]}},
                {"id": "hook", "type": "proc-action-hook", "data": {}},
                {"id": "sink", "type": "out-scope", "data": {}},
            ],
            "edges": [{"id": "e1", "source": "c", "target": "hook"},
                      {"id": "e2", "source": "hook", "target": "sink"}],
            "output": {"policyActionNodeId": "hook", "kind": "raw",
                       "controlNodeId": "hook", "controlOutputSlot": 0},
        }
        event = {"kind": "ball", "position": [1, 2, 3]}

        def modifier(action, frame):
            session.emitScene(event)
            event["position"][0] = 99  # mutating the source afterwards changes nothing
            self.assertEqual(session.sceneEvents(), [{"kind": "ball", "position": [1, 2, 3]}])
            return action

        session.registerPolicyController(plan, modifier=modifier)
        session.run()
        self.assertEqual(received, [{"kind": "ball", "position": [1, 2, 3]}])
        # The receiver got its own copy: editing it does not touch the record.
        received[0]["kind"] = "edited"
        self.assertEqual(session.sceneEvents(), [{"kind": "ball", "position": [1, 2, 3]}])

    def test_scene_events_need_a_controller_step_and_an_event_object(self):
        session = self.session()
        session.register_scene_event_receiver(lambda event: None)
        with self.assertRaisesRegex(RuntimeError, "require a controller step"):
            session.emitScene({"kind": "ball"})
        session._in_plan_step = True
        with self.assertRaisesRegex(RuntimeError, "event object"):
            session.emitScene(["not", "a", "dict"])
        with self.assertRaisesRegex(TypeError, "receiver must be callable"):
            session.register_scene_event_receiver("page")

    def test_a_receiver_that_raises_fails_the_step(self):
        from botlab._runtime._processors._output import ActionHookProcessor

        session = self.session(
            registry={**FAKE_REGISTRY, "proc-action-hook": ActionHookProcessor}
        )
        session.register_scene_event_receiver(lambda event: (_ for _ in ()).throw(RuntimeError("page gone")))
        plan = {
            "nodes": [
                {"id": "c", "type": "obs-constant", "data": {"values": [3.0]}},
                {"id": "hook", "type": "proc-action-hook", "data": {}},
                {"id": "sink", "type": "out-scope", "data": {}},
            ],
            "edges": [{"id": "e1", "source": "c", "target": "hook"},
                      {"id": "e2", "source": "hook", "target": "sink"}],
            "output": {"policyActionNodeId": "hook", "kind": "raw",
                       "controlNodeId": "hook", "controlOutputSlot": 0},
        }

        def modifier(action, frame):
            session.emitScene({"kind": "ball"})
            return action

        session.registerPolicyController(plan, modifier=modifier)
        with self.assertRaisesRegex(ValueError, "compute failed: page gone"):
            session.run()


if __name__ == "__main__":
    unittest.main()
