"""``proc-python`` on the native side: PythonComputationProcessor, its
registry and the session's ``registerComputation`` (mirrors of
PythonComputationProcessor.ts and botlab.compute()'s host call)."""

import asyncio
import unittest

import numpy as np

from botlab import _host as botlab_host
from botlab._runtime import _host_runtime
from botlab._runtime._executor import PlanExecutor
from botlab._runtime._processors import _python as py
from botlab._runtime._processors import build_registry


class Frame:
    def __init__(self, index):
        self.dt = 0.02
        self.time = index * 0.02
        self.index = index


class RegistryTest(unittest.TestCase):
    def tearDown(self):
        py.clear_graph_computations()

    def test_one_registration_per_name_and_dispose_on_clear(self):
        disposed = []
        py.register_graph_computation("sense", lambda inputs, frame: [], reset=lambda: None,
                                      dispose=lambda: disposed.append("sense"))
        with self.assertRaisesRegex(ValueError, "Invalid or duplicate computation sense"):
            py.register_graph_computation("sense", lambda inputs, frame: [])
        with self.assertRaisesRegex(ValueError, "Invalid or duplicate computation"):
            py.register_graph_computation("", lambda inputs, frame: [])
        py.clear_graph_computations()
        self.assertEqual(disposed, ["sense"])
        # Cleared: the name is free again.
        py.register_graph_computation("sense", lambda inputs, frame: [])

    def test_registry_maps_the_node_type(self):
        self.assertIs(build_registry()["proc-python"], py.PythonComputationProcessor)


class ProcessorTest(unittest.TestCase):
    def setUp(self):
        py.clear_graph_computations()
        self.addCleanup(py.clear_graph_computations)
        self.runs = []
        self.resets = []

    def register(self, name="sense", run=None, reset=None):
        def default_run(inputs, frame):
            self.runs.append((frame.index, [list(vector) for vector in inputs]))
            return [np.asarray(inputs[0]) * 2.0, np.array([frame.index], dtype=np.float32)]

        py.register_graph_computation(
            name, run or default_run, reset=(lambda: self.resets.append(name)) if reset is None else reset
        )

    def processor(self, **data):
        config = {
            "nodeId": "sense", "nodeType": "proc-python",
            "computation": "sense", "inputNames": ["tip"], "outputNames": ["state", "step"],
            "outputDims": [2, 1],
        }
        config.update(data)
        processor = py.PythonComputationProcessor()
        processor.init(config, [2])
        return processor

    def test_wiring_is_validated_like_the_engine(self):
        for data in (
            {"computation": None}, {"inputNames": ["a", "b"]}, {"inputNames": [""]},
            {"inputNames": "tip"}, {"outputNames": ["state"]}, {"outputDims": [2, 0]},
            {"outputDims": [2, 1.5]}, {"outputDims": [2]},
        ):
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, "Invalid computation wiring"):
                self.processor(**data)
        with self.assertRaisesRegex(ValueError, "Missing project computation missing"):
            self.processor(computation="missing")

    def test_runs_once_per_control_step_and_shares_the_sample(self):
        self.register()
        processor = self.processor()
        tip = np.array([1.0, 2.0], dtype=np.float32)
        processor.compute([tip], Frame(3))
        processor.compute([tip * 100.0], Frame(3))
        self.assertEqual(self.runs, [(3, [[1.0, 2.0]])])
        np.testing.assert_allclose(processor.output_buffers[0], [2.0, 4.0])
        np.testing.assert_allclose(processor.output_buffers[1], [3.0])
        # The next control step runs again, with that step's inputs.
        processor.compute([tip * 0.5], Frame(4))
        self.assertEqual(self.runs, [(3, [[1.0, 2.0]]), (4, [[0.5, 1.0]])])
        np.testing.assert_allclose(processor.output_buffers[1], [4.0])
        with self.assertRaisesRegex(ValueError, "requires a strict control step"):
            py.PythonComputationProcessor.compute(processor, [tip])

    def test_outputs_are_checked_and_copied_into_owned_buffers(self):
        self.register()
        processor = self.processor()
        processor.compute([np.array([1.0, 2.0], dtype=np.float32)], Frame(0))
        buffers = list(processor.output_buffers)
        processor.compute([np.array([5.0, 6.0], dtype=np.float32)], Frame(1))
        self.assertEqual(processor.output_buffers, buffers)
        self.assertEqual([buffer.dtype for buffer in buffers], [np.float32, np.float32])

        py.clear_graph_computations()
        py.register_graph_computation(
            "sense", lambda inputs, frame: [inputs[0]], reset=lambda: None
        )
        with self.assertRaisesRegex(ValueError, "Wrong computation output count"):
            self.processor().compute([np.array([1.0, 2.0], dtype=np.float32)], Frame(0))
        py.clear_graph_computations()
        for outputs in (
            [np.array([1.0], dtype=np.float32), np.array([0.0], dtype=np.float32)],
            [np.array([1.0, np.nan], dtype=np.float32), np.array([0.0], dtype=np.float32)],
            [[1.0, "x"], [0.0]],
        ):
            py.register_graph_computation("sense", lambda inputs, frame, o=outputs: o, reset=lambda: None)
            with self.assertRaisesRegex(ValueError, "Invalid computation output slot"):
                self.processor().compute([np.array([1.0, 2.0], dtype=np.float32)], Frame(0))
            py.clear_graph_computations()

    def test_reset_reaches_the_project_like_the_engine(self):
        self.register()
        processor = self.processor()
        processor.compute([np.array([1.0, 2.0], dtype=np.float32)], Frame(0))
        processor.output_buffers[0][:] = 9.0
        # The first reset always reaches the project.
        processor.reset()
        self.assertEqual(self.resets, ["sense"])
        np.testing.assert_array_equal(processor.output_buffers[0], [0.0, 0.0])
        # No step since: a second reset leaves the untouched state alone.
        processor.reset()
        self.assertEqual(self.resets, ["sense"])
        processor.compute([np.array([1.0, 2.0], dtype=np.float32)], Frame(1))
        processor.reset()
        self.assertEqual(self.resets, ["sense", "sense"])


def _plan():
    """obs-constant -> proc-python -> two out-scope sinks (two consumers)."""
    return {
        "robot": "robot-1",
        "nodes": [
            {"id": "c", "type": "obs-constant", "data": {"values": [1.0, 2.0]}},
            {"id": "sense", "type": "proc-python", "data": {
                "computation": "sense", "inputNames": ["tip"],
                "outputNames": ["state"], "outputDims": [2],
            }},
            {"id": "sink", "type": "out-scope", "data": {}},
            {"id": "sink-2", "type": "out-scope", "data": {}},
        ],
        "edges": [
            {"id": "e1", "source": "c", "target": "sense", "sourcePort": "out-0", "targetPort": "in-0"},
            {"id": "e2", "source": "sense", "target": "sink", "sourcePort": "out-0", "targetPort": "in-0"},
            {"id": "e3", "source": "sense", "target": "sink-2", "sourcePort": "out-0", "targetPort": "in-0"},
        ],
        "output": {"policyActionNodeId": "sense", "kind": "raw",
                   "controlNodeId": "sense", "controlOutputSlot": 0},
    }


class SessionComputationTest(unittest.TestCase):
    """LocalRuntimeSession.registerComputation: the SDK's execute callback is
    the graph computation; an async project run completes on the session loop."""

    def tearDown(self):
        botlab_host.set_runtime_session(None)
        py.clear_graph_computations()

    def test_session_registration_runs_once_a_step_through_the_plan_loop(self):
        runs = []

        async def execute(vectors, dt, time, index):
            runs.append((index, [vector.tolist() for vector in vectors]))
            await asyncio.sleep(0)
            return [[value * 3.0 for value in vectors[0]]]

        session = _host_runtime.LocalRuntimeSession(_StoppingPhysics(), registry=build_registry())
        self.addCleanup(session.close)
        session.registerComputation("sense", execute, lambda: None)
        session.registerPolicyController(_plan())
        self.assertEqual(session.run(), 2)
        # One run per control step for both consumers, the executor's frame passed through.
        self.assertEqual(runs, [(0, [[1.0, 2.0]]), (1, [[1.0, 2.0]])])
        executor = session._executor
        state = executor.get_processor("sense").output_buffers[0]
        np.testing.assert_allclose(state, [3.0, 6.0])
        # Both consumers read the same sample: their input is the one buffer.
        for sink_id in ("sink", "sink-2"):
            inputs = next(step[4] for step in executor._steps if step[0] == sink_id)
            self.assertIs(inputs[0], state)
        # Closing the session releases the graph's computations.
        session.close()
        self.assertEqual(py._computations, {})

    def test_duplicate_registration_is_explicit_and_keeps_the_first(self):
        session = _host_runtime.LocalRuntimeSession(_StoppingPhysics())
        self.addCleanup(session.close)
        session.registerComputation("sense", lambda v, dt, t, i: [v[0]], lambda: None)
        with self.assertRaisesRegex(ValueError, "Invalid or duplicate computation sense"):
            session.registerComputation("sense", lambda v, dt, t, i: [v[0]], lambda: None)

    def test_an_async_project_error_names_the_node(self):
        async def execute(vectors, dt, time, index):
            raise RuntimeError("sensor dropped")

        session = _host_runtime.LocalRuntimeSession(_StoppingPhysics(), registry=build_registry())
        self.addCleanup(session.close)
        session.registerComputation("sense", execute, lambda: None)
        session.registerPolicyController(_plan())
        with self.assertRaisesRegex(ValueError, r"Node sense \(proc-python\) compute failed: sensor dropped"):
            session.run()


class _StoppingPhysics:
    """The physics surface the plan loop needs; it stops after two steps and
    answers the constant observation nodes off their declared values."""

    def __init__(self):
        self.steps = 0

    def robot_scope(self, robot_id):
        return {"qpos_start": 0, "qvel_start": 0, "name_prefix": ""}

    def fill_observations(self, executor, last_action=None, parameters=None):
        import numpy as np

        for binding in executor.observation_bindings:
            if binding["type"] == "obs-constant":
                binding["processor"].set_data(np.asarray(binding["data"]["values"], dtype=np.float32))

    def step_substeps(self, steps, ctrl=None, substep_pd=None, observer=None):
        self.steps += 1

    def after_control_step(self):
        pass

    def should_stop(self):
        return self.steps >= 2

    def reset(self, placement="initial"):
        pass

    def qpos(self):
        return [0.0]

    def qvel(self):
        return [0.0]

    def actuator_force(self):
        return [0.0]


class ExecutorCompileTest(unittest.TestCase):
    def tearDown(self):
        py.clear_graph_computations()

    def test_executor_compiles_the_node_with_the_registry(self):
        py.register_graph_computation("sense", lambda inputs, frame: [inputs[0]], reset=lambda: None)
        executor = PlanExecutor(build_registry())
        self.addCleanup(executor.dispose)
        plan = _plan()
        executor.compile(plan["nodes"], plan["edges"])
        processor = executor.get_processor("sense")
        self.assertIsInstance(processor, py.PythonComputationProcessor)
        self.assertTrue(processor.uses_frame)


if __name__ == "__main__":
    unittest.main()
