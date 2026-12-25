"""The versioned plan description and the plan-kernel injection point.

A kernel executes a compiled plan without reading the processors' private
attributes: it reads the description. These tests lock the description of
every built-in processor (a change is a change of the contract) and pin the
injection: a kernel that takes a plan runs it, one that declines leaves it
to Python *and says so*, and nothing falls back silently.
"""

import json
import unittest
from types import SimpleNamespace

import numpy as np
import pytest

from botlab._runtime import _executor
from botlab._runtime._executor import (
    PlanExecutor,
    PlanKernelUnsupported,
    register_plan_kernel,
    registered_plan_kernel,
)
from botlab._runtime._plan_description import (
    PLAN_DESCRIPTION_VERSION,
    AffineOp,
    ClampOp,
    ClockOp,
    HistoryOp,
    MotionSampleOp,
    MuxOp,
    ObservationOp,
    PassthroughOp,
    PlanStep,
    PositionPdOp,
    ReorderOp,
    ScalarOp,
    VectorMathOp,
)
from botlab._runtime._processors import build_registry
from botlab.sdk._runtime_types import Frame

pytest.importorskip("numpy")

PD_FIXED = {"kps": [20.0, 20.0], "kds": [1.0, 1.0], "effortLimit": [10.0, 10.0]}


def node(node_id, node_type, **data):
    return {"id": node_id, "type": node_type, "data": data}


def edge(edge_id, source, target, source_port=None, target_port=None):
    return {"id": edge_id, "source": source, "target": target,
            "sourcePort": source_port, "targetPort": target_port}


def compile_plan(nodes, edges, observed=(), registry=None):
    executor = PlanExecutor(registry or build_registry())
    executor.compile(nodes, edges, observed_node_ids=observed)
    return executor


def steps_by_id(executor):
    return {step.node_id: step for step in executor.description.steps}


def sorted_ids(executor):
    # Independent roots execute in set order; only the wiring is a contract.
    return sorted(step.node_id for step in executor.description.steps)


def motion(dofs=2, frames=3):
    rng = np.random.default_rng(5)
    return {
        "frame_count": frames, "body_count": 1, "dof_count": dofs, "fps": 2.0,
        "joint_position": rng.normal(size=frames * dofs).astype(np.float32),
        "joint_velocity": rng.normal(size=frames * dofs).astype(np.float32),
        "body_position": rng.normal(size=frames * 3).astype(np.float32),
        "body_quaternion": np.tile(np.array([1, 0, 0, 0], np.float32), frames),
        "body_linear_velocity": rng.normal(size=frames * 3).astype(np.float32),
        "body_angular_velocity": rng.normal(size=frames * 3).astype(np.float32),
    }


def with_gains(nodes, edges, pd_data):
    """A gain input at slot 3 when the PD reads its kps from an input."""
    if "kpsInputSlot" not in pd_data:
        return nodes, edges
    return [*nodes, node("g", "obs-constant", values=[5.0, 5.0], dim=2)], [
        *edges, edge("gain", "g", "pd", target_port="in-3"),
    ]


def every_builtin_plan(**pd_data):
    """One plan holding every describable built-in, wired into one graph."""
    pd_data = {**PD_FIXED, **pd_data}
    nodes = [
        node("k", "obs-constant", values=[1.0, 2.0], dim=2),
        node("clock", "proc-clock", unit="steps"),
        node("math", "proc-math", operation="affine", scale=[2.0, 3.0], offset=[1.0, 1.0]),
        node("vec", "proc-vector-math", operation="add"),
        node("clamp", "proc-clamp", min=-1.0, max=[1.0, 4.0]),
        node("reorder", "proc-reorder", indices=[1, 0]),
        node("mux", "proc-mux", channels=2),
        node("hist", "proc-history", stackSize=2, order="oldest-first", stackMode="isaacgym"),
        node("sample", "proc-motion-sample", motionPath="clip.npz", motionData=motion(),
             channel="joint_position", indices=[0, 1], interpolation="nearest"),
        node("pd", "proc-pd", **pd_data),
        node("hook", "proc-action-hook"),
        node("merge", "out-mujoco"),
        node("sink", "out-scope"),
    ]
    edges = [
        edge("e1", "k", "math"), edge("e2", "math", "vec"),
        edge("e3", "math", "vec", target_port="in-1"), edge("e4", "vec", "clamp"),
        edge("e5", "clamp", "reorder"), edge("e6", "reorder", "mux"),
        edge("e7", "clock", "mux", target_port="in-1"), edge("e8", "mux", "hist"),
        edge("e9", "clock", "sample"), edge("e10", "sample", "pd"),
        edge("e11", "k", "pd", target_port="in-1"), edge("e12", "math", "pd", target_port="in-2"),
        edge("e13", "pd", "hook"), edge("e14", "hist", "merge"), edge("e15", "hook", "sink"),
    ]
    return compile_plan(*with_gains(nodes, edges, pd_data))


def pd_plan(**pd_data):
    """A position PD over target, qpos and qvel (two joints)."""
    pd_data = {**PD_FIXED, **pd_data}
    nodes = [
        node("k", "obs-constant", values=[1.0, 2.0], dim=2),
        node("q", "obs-constant", values=[0.5, 0.5], dim=2),
        node("v", "obs-constant", values=[0.0, 0.0], dim=2),
        node("pd", "proc-pd", **pd_data),
        node("sink", "out-scope"),
    ]
    edges = [
        edge("e1", "k", "pd"), edge("e2", "q", "pd", target_port="in-1"),
        edge("e3", "v", "pd", target_port="in-2"), edge("e4", "pd", "sink"),
    ]
    return compile_plan(*with_gains(nodes, edges, pd_data))


def sample_plan(**data):
    return compile_plan(
        [node("clock", "proc-clock", unit="steps"),
         node("sample", "proc-motion-sample", motionPath="clip.npz", motionData=motion(),
              channel="joint_position", **data),
         node("sink", "out-scope")],
        [edge("e1", "clock", "sample"), edge("e2", "sample", "sink")],
    )


class DescribeBuiltinsTest(unittest.TestCase):
    """Every built-in processor describes to a known operation."""

    def test_every_builtin_describes(self):
        executor = every_builtin_plan()
        steps = steps_by_id(executor)
        expected = {
            "k": ObservationOp, "clock": ClockOp, "math": AffineOp, "vec": VectorMathOp,
            "clamp": ClampOp, "reorder": ReorderOp, "mux": MuxOp, "hist": HistoryOp,
            "sample": MotionSampleOp, "pd": PositionPdOp, "hook": PassthroughOp,
            "merge": PassthroughOp,
        }
        self.assertEqual(set(steps), set(expected) | {"sink"})
        for node_id, operation_type in expected.items():
            with self.subTest(node_id):
                step = steps[node_id]
                self.assertIsNone(step.unsupported)
                self.assertIsInstance(step.operation, operation_type)
                self.assertTrue(step.still_described())
        self.assertEqual(steps["clock"].operation.unit, "steps")
        self.assertIs(steps["clock"].operation.frame_type, Frame)
        self.assertEqual(steps["math"].operation.scale.tolist(), [2.0, 3.0])
        self.assertEqual(steps["math"].operation.offset.tolist(), [1.0, 1.0])
        self.assertEqual(steps["vec"].operation, VectorMathOp("add", 2, 2))
        self.assertEqual(steps["clamp"].operation.minimum.tolist(), [-1.0, -1.0])
        self.assertEqual(steps["clamp"].operation.maximum.tolist(), [1.0, 4.0])
        self.assertEqual(steps["reorder"].operation.indices.tolist(), [1, 0])
        self.assertEqual(steps["reorder"].operation.input_dim, 2)
        self.assertEqual(steps["mux"].operation.offsets, (0, 2))
        self.assertEqual(steps["hist"].operation.item_size, 3)
        self.assertEqual(steps["hist"].operation.source_buffer_size, 2)
        self.assertEqual(steps["sample"].operation, MotionSampleOp(
            steps["sample"].operation.frames, 3, 2.0, 0, 2,
        ))
        self.assertEqual(steps["pd"].operation.dof_count, 2)
        self.assertEqual(steps["pd"].operation.kps.tolist(), [20.0, 20.0])
        self.assertEqual(steps["pd"].operation.effort_min.tolist(), [-10.0, -10.0])
        self.assertEqual(steps["hook"].operation, PassthroughOp(2, ()))
        self.assertEqual(steps["merge"].operation, PassthroughOp(6, (6,)))
        # A sink is not a built-in the kernel takes over: it stays Python's.
        self.assertEqual(steps["sink"].unsupported, "not a built-in node type")
        # Links name the step they read from, holding the live processor.
        self.assertEqual(
            [(link.source.node_id, link.source_slot, link.target_slot) for link in steps["mux"].links],
            [("reorder", 0, 0), ("clock", 0, 1)],
        )
        self.assertIs(steps["mux"].links[0].source.processor, executor.get_processor("reorder"))
        self.assertEqual(sorted(step.index for step in executor.description.steps),
                         list(range(len(steps))))
        self.assertEqual(executor.description.unsupported(),
                         {"sink": "not a built-in node type"})

    def test_snapshot_is_a_json_lock(self):
        executor = every_builtin_plan()
        snapshot = executor.description.snapshot()
        self.assertEqual(snapshot["version"], PLAN_DESCRIPTION_VERSION)
        json.dumps(snapshot)
        entries = {entry["id"]: entry for entry in snapshot["steps"]}
        self.assertEqual(
            {entry_id: entry["operation"] for entry_id, entry in entries.items()},
            {"k": "observation", "clock": "clock", "math": "affine", "vec": "vector",
             "clamp": "clamp", "reorder": "reorder", "mux": "mux", "hist": "history",
             "sample": "motion", "pd": "pd", "hook": "copy", "merge": "copy",
             "sink": None},
        )
        self.assertEqual(entries["sink"]["unsupported"], "not a built-in node type")
        self.assertEqual(entries["merge"]["params"], {"length": 6, "input_dims": [6]})
        self.assertEqual(entries["hook"]["params"], {"length": 2, "input_dims": []})
        self.assertEqual(entries["math"]["params"]["scale"]["values"], [2.0, 3.0])
        self.assertEqual(entries["math"]["params"]["scale"]["dtype"], "float64")
        self.assertEqual(entries["math"]["guards"], 2)
        self.assertEqual(entries["clock"]["params"], {"unit": "steps", "frame_type": "Frame"})
        self.assertEqual(entries["mux"]["links"], [[entries["reorder"]["index"], 0, 0],
                                                   [entries["clock"]["index"], 0, 1]])
        # The big buffers are locked by shape, not by value.
        self.assertEqual(entries["hist"]["params"]["buffer"]["shape"], [6])
        self.assertEqual(entries["sample"]["params"]["buffer"]["shape"], [3, 2])

    def test_scalar_math_and_clock_seconds(self):
        executor = compile_plan(
            [node("k", "obs-constant", values=[1.0], dim=1),
             node("math", "proc-math", operation="multiply", value=0.5),
             node("clock", "proc-clock", unit="seconds"), node("sink", "out-scope")],
            [edge("e1", "k", "math"), edge("e2", "math", "sink"),
             edge("e3", "clock", "sink", target_port="in-1")],
        )
        steps = steps_by_id(executor)
        self.assertEqual(steps["math"].operation, ScalarOp(0.5, 0.0))
        self.assertIsNone(steps["sink"].operation)
        self.assertEqual(steps["sink"].unsupported, "not a built-in node type")
        self.assertEqual(steps["clock"].operation.unit, "seconds")
        self.assertTrue(steps["clock"].uses_frame)
        self.assertEqual(steps["clock"].guards[0].attribute, "_unit")

    def test_model_node_is_counted_not_taken_over(self):
        from botlab._runtime._plan_description import ModelOp
        from botlab._runtime._processors._model import ModelProcessor

        # A real model node needs an ONNX file; the description reads the class.
        processor = ModelProcessor.__new__(ModelProcessor)
        step = _executor.describe_step(0, "m", "model-onnx", processor, (), 0)
        self.assertIsInstance(step.operation, ModelOp)
        self.assertTrue(step.still_described())

    def test_position_pd_with_fixed_gains(self):
        step = steps_by_id(pd_plan())["pd"]
        self.assertIsInstance(step.operation, PositionPdOp)
        self.assertEqual(step.operation.dof_count, 2)
        self.assertEqual(step.operation.kps.tolist(), [20.0, 20.0])
        self.assertEqual(step.operation.effort_min.tolist(), [-10.0, -10.0])
        self.assertTrue(step.still_described())
        # The controller's gains are guarded: a live update invalidates it.
        controller = step.processor._controller
        saved = controller._kps64
        controller._kps64 = np.array([1.0, 1.0])
        self.assertFalse(step.still_described())
        controller._kps64 = saved
        self.assertTrue(step.still_described())

    def test_configurations_a_kernel_cannot_take_over_say_why(self):
        cases = {
            "dynamic gains": (pd_plan(kpsInputSlot=3), "pd", "dynamic gains"),
            "feedforward": (
                pd_plan(pdType="position-feedforward", tauFf=[1.0, -2.0]), "pd", "feedforward",
            ),
            "gathered motion columns": (
                sample_plan(indices=[1, 0], interpolation="nearest"), "sample", "gathered",
            ),
            "interpolating motion": (sample_plan(indices=[0]), "sample", "interpolates"),
        }
        for label, (executor, node_id, reason) in cases.items():
            with self.subTest(label):
                step = steps_by_id(executor)[node_id]
                self.assertIsNone(step.operation)
                self.assertIn(reason, step.unsupported)
                self.assertEqual(executor.description.unsupported(),
                                 {node_id: step.unsupported, "sink": "not a built-in node type"})

    def test_a_foreign_class_for_a_builtin_is_not_described(self):
        from botlab._runtime._processors._math import MathProcessor

        class Foreign(MathProcessor):
            pass

        executor = compile_plan(
            [node("k", "obs-constant", values=[1.0], dim=1),
             node("math", "proc-math", operation="add", value=1.0), node("sink", "out-scope")],
            [edge("e1", "k", "math"), edge("e2", "math", "sink")],
            registry={**build_registry(), "proc-math": Foreign},
        )
        step = steps_by_id(executor)["math"]
        self.assertIsNone(step.operation)
        self.assertIn("not the built-in processor", step.unsupported)

    def test_an_instance_override_of_compute_stops_the_description(self):
        executor = compile_plan(
            [node("k", "obs-constant", values=[1.0], dim=1),
             node("math", "proc-math", operation="add", value=1.0), node("sink", "out-scope")],
            [edge("e1", "k", "math"), edge("e2", "math", "sink")],
        )
        step = steps_by_id(executor)["math"]
        processor = executor.get_processor("math")
        self.assertTrue(step.still_described())
        original = processor.compute
        processor.compute = lambda inputs: original(inputs)
        self.assertFalse(step.still_described())
        del processor.compute
        self.assertTrue(step.still_described())

    def test_guards_follow_the_live_processor(self):
        executor = compile_plan(
            [node("k", "obs-constant", values=[1.0, 2.0], dim=2),
             node("math", "proc-math", operation="affine", scale=[2.0, 3.0], offset=[1.0, 1.0]),
             node("sink", "out-scope")],
            [edge("e1", "k", "math"), edge("e2", "math", "sink")],
        )
        step = steps_by_id(executor)["math"]
        processor = executor.get_processor("math")
        self.assertEqual([guard.attribute for guard in step.guards], ["_scale", "_offset"])
        self.assertTrue(step.still_described())
        saved = processor._scale
        processor._scale = np.array([9.0, 9.0])
        self.assertFalse(step.still_described())
        self.assertEqual([guard.holds() for guard in step.guards], [False, True])
        processor._scale = saved
        self.assertTrue(step.still_described())

    def test_inputs_read_the_current_buffers_and_run_wraps_errors(self):
        executor = compile_plan(
            [node("k", "obs-constant", values=[1.0, 2.0], dim=2),
             node("math", "proc-math", operation="affine", scale=[2.0, 3.0], offset=[1.0, 1.0]),
             node("clamp", "proc-clamp", min=-1.0, max=[1.0, 4.0]),
             node("sink", "out-scope")],
            [edge("e1", "k", "math"), edge("e2", "math", "clamp"), edge("e3", "clamp", "sink")],
        )
        steps = steps_by_id(executor)
        constant = executor.get_processor("k")
        constant.set_data(np.array([5.0, 6.0], dtype=np.float32))
        np.testing.assert_allclose(steps["math"].inputs()[0], [5.0, 6.0])
        steps["math"].run(steps["math"].inputs())
        np.testing.assert_allclose(executor.get_processor("math").output_buffers[0], [11.0, 19.0])
        steps["clamp"].run(steps["clamp"].inputs())
        np.testing.assert_allclose(executor.get_processor("clamp").output_buffers[0], [1.0, 4.0])
        np.testing.assert_allclose(steps["sink"].inputs()[0], [1.0, 4.0])
        # The source's buffer list may be replaced: the link reads it live.
        constant.output_buffers = [np.array([0.0, 0.0], dtype=np.float32)]
        np.testing.assert_allclose(steps["math"].inputs()[0], [0.0, 0.0])
        executor.get_processor("math").output_buffers[0][:] = np.nan
        with self.assertRaises(ValueError) as ctx:
            steps["clamp"].run(steps["clamp"].inputs())
        self.assertIn("Node clamp (proc-clamp) compute failed", str(ctx.exception))


class TransparentKernel:
    """A kernel whose runner executes each described step through its Python
    fallback: what a real kernel does for the steps it does not take over."""

    name = "transparent"

    def __init__(self, take=lambda description: True, version=PLAN_DESCRIPTION_VERSION):
        self.take = take
        self.version = version
        self.compiled = []
        self.runners = []

    def compile(self, description):
        self.compiled.append(description)
        if description.version != self.version:
            raise PlanKernelUnsupported(
                f"description version {description.version} unsupported (knows {self.version})"
            )
        if not self.take(description):
            return None
        runner = Runner(description)
        self.runners.append(runner)
        return runner


class Runner:
    def __init__(self, description):
        self.description = description
        self.runs = 0
        self.disposed = False

    def run(self, frame, execution_data):
        self.runs += 1
        for step in self.description.steps:
            inputs = step.inputs()
            for link in step.links:
                buffer = link.source.processor.output_buffers[link.source_slot]
                if execution_data is not None:
                    execution_data[f"{step.node_id}_in-{link.target_slot}"] = buffer
                    if link.target_slot == 0:
                        execution_data[f"{step.node_id}_in"] = buffer
            if not step.still_described():
                raise AssertionError(f"{step.node_id} changed under the kernel")
            step.run(inputs, frame)
            if execution_data is not None:
                for slot, output in enumerate(step.processor.output_buffers):
                    key = step.node_id if slot == 0 else f"{step.node_id}_out-{slot}"
                    execution_data[key] = output

    def dispose(self):
        self.disposed = True


class KernelInjectionTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(register_plan_kernel, None)

    @staticmethod
    def plan():
        # k -> math -> hook -> sink is the control path; g -> m is a
        # metric-only branch (observed): the one available_metrics can drop.
        return compile_plan(
            [node("k", "obs-constant", values=[1.0, 2.0], dim=2),
             node("g", "obs-constant", values=[0.0, 0.0, -1.0], dim=3),
             node("math", "proc-math", operation="affine", scale=[2.0, 3.0], offset=[1.0, 1.0]),
             node("m", "proc-math", operation="add", value=0.5),
             node("hook", "proc-action-hook"), node("sink", "out-scope")],
            [edge("e1", "k", "math"), edge("e2", "math", "hook"), edge("e3", "hook", "sink"),
             edge("e4", "g", "m")],
            observed=["m"],
        )

    def test_without_a_kernel_the_reason_is_explicit(self):
        executor = self.plan()
        binding = executor.kernel
        self.assertFalse(binding.accelerated)
        self.assertEqual(binding.reason, "no plan kernel registered")
        self.assertIsNone(binding.description)
        self.assertIsNone(registered_plan_kernel())

    def test_a_kernel_that_takes_the_plan_runs_it(self):
        kernel = TransparentKernel()
        register_plan_kernel(kernel)
        executor = self.plan()
        binding = executor.kernel
        self.assertTrue(binding.accelerated)
        self.assertIsNone(binding.reason)
        self.assertEqual(binding.kernel, "transparent")
        self.assertEqual(binding.description, kernel.compiled[0])
        self.assertEqual(binding.description.version, PLAN_DESCRIPTION_VERSION)
        executor.step()
        executor.step()
        self.assertEqual(kernel.runners[0].runs, 2)
        # The observation node is never filled here: zeros through the affine
        # step leave its offset.
        np.testing.assert_allclose(executor.get_processor("hook").output_buffers[0], [1.0, 1.0])
        self.assertEqual(sorted_ids(executor), ["g", "hook", "k", "m", "math", "sink"])

    def test_the_runner_matches_the_python_executor_exactly(self):
        kernel = TransparentKernel()
        register_plan_kernel(kernel)
        accelerated = self.plan()
        register_plan_kernel(None)
        python = self.plan()
        frame = Frame(0.02, 0.0, 0)
        for _ in range(3):
            left, right = {}, {}
            accelerated.step(left, frame)
            python.step(right, frame)
            self.assertEqual(list(left), list(right))
            for key in left:
                np.testing.assert_array_equal(left[key], right[key])
        for node_id in ("math", "hook", "m"):
            np.testing.assert_array_equal(
                accelerated.get_processor(node_id).output_buffers[0],
                python.get_processor(node_id).output_buffers[0],
            )
        # reset() still reaches the processors the runner works through.
        accelerated.reset()
        python.reset()

    def test_a_kernel_that_declines_is_reported(self):
        kernel = TransparentKernel(take=lambda description: False)
        register_plan_kernel(kernel)
        executor = self.plan()
        self.assertFalse(executor.kernel.accelerated)
        self.assertEqual(executor.kernel.reason, "transparent declined the plan")
        self.assertEqual(executor.kernel.description, kernel.compiled[0])
        executor.step()  # Python runs it, as before
        # The observation node is never filled here: zeros through the affine
        # step leave its offset.
        np.testing.assert_allclose(executor.get_processor("hook").output_buffers[0], [1.0, 1.0])

    def test_an_unsupported_version_is_reported_with_the_reason(self):
        kernel = TransparentKernel(version=PLAN_DESCRIPTION_VERSION + 1)
        register_plan_kernel(kernel)
        executor = self.plan()
        self.assertFalse(executor.kernel.accelerated)
        self.assertEqual(
            executor.kernel.reason,
            f"transparent: description version {PLAN_DESCRIPTION_VERSION} unsupported "
            f"(knows {PLAN_DESCRIPTION_VERSION + 1})",
        )

    def test_registration_is_validated(self):
        for bad in (object(), SimpleNamespace(name="k"),
                    SimpleNamespace(name="", compile=lambda d: None),
                    SimpleNamespace(name=7, compile=lambda d: None)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                register_plan_kernel(bad)
        self.assertIsNone(registered_plan_kernel())

    def test_a_runner_without_run_fails_the_compile(self):
        register_plan_kernel(SimpleNamespace(name="broken", compile=lambda description: object()))
        with self.assertRaisesRegex(TypeError, "runner without a callable run"):
            self.plan()

    def test_the_reduced_schedule_of_available_metrics_is_described_and_restored(self):
        kernel = TransparentKernel()
        register_plan_kernel(kernel)
        executor = self.plan()
        whole = executor.kernel
        math_step = steps_by_id(executor)["math"]
        metric = executor.get_processor("m")
        with executor.available_metrics({"g"}, [metric]) as needed:
            # The metric over the missing source goes with that source; the
            # control path stays whole and keeps its kernel runner.
            self.assertNotIn(id(metric), needed)
            self.assertNotIn(id(executor.get_processor("g")), needed)
            reduced = executor.kernel
            self.assertTrue(reduced.accelerated)
            self.assertEqual(sorted_ids(executor), ["hook", "k", "math", "sink"])
            self.assertEqual(len(kernel.runners), 2)
            executor.step()
        self.assertIs(executor.kernel, whole)
        self.assertEqual(sorted_ids(executor), ["g", "hook", "k", "m", "math", "sink"])
        self.assertTrue(math_step.still_described())

    def test_an_error_inside_the_context_restores_the_kernel_plan(self):
        kernel = TransparentKernel()
        register_plan_kernel(kernel)
        executor = self.plan()
        whole = executor.kernel
        with self.assertRaises(RuntimeError):
            with executor.available_metrics({"g"}, [executor.get_processor("m")]):
                raise RuntimeError("sample rejected")
        self.assertIs(executor.kernel, whole)

    def test_dispose_disposes_the_runner(self):
        kernel = TransparentKernel()
        register_plan_kernel(kernel)
        executor = self.plan()
        (runner,) = kernel.runners
        executor.dispose()
        self.assertTrue(runner.disposed)
        self.assertFalse(executor.kernel.accelerated)
        self.assertEqual(executor.kernel.reason, "plan disposed")

    def test_a_kernel_registered_later_applies_to_new_plans_only(self):
        before = self.plan()
        self.assertEqual(before.kernel.reason, "no plan kernel registered")
        kernel = TransparentKernel()
        register_plan_kernel(kernel)
        after = self.plan()
        self.assertTrue(after.kernel.accelerated)
        self.assertFalse(before.kernel.accelerated)

    def test_plan_step_is_immutable(self):
        step = _executor.describe_step(0, "n", "proc-add-one", SimpleNamespace(), (), 0)
        self.assertIsInstance(step, PlanStep)
        with self.assertRaises(AttributeError):
            step.node_id = "other"


if __name__ == "__main__":
    unittest.main()


def test_array_operations_compare_by_value() -> None:
    # Python 3.13 no longer short-circuits tuple equality on identity, so a
    # dataclass-generated __eq__ over ndarray fields raised on arrays.
    from botlab._runtime._plan_description import ClampOp

    low = np.array([-1.0, -2.0], dtype=np.float32)
    high = np.array([1.0, 2.0], dtype=np.float32)
    assert ClampOp(low, high) == ClampOp(low.copy(), high.copy())
    assert ClampOp(low, high) != ClampOp(low, high * 2)
    assert ClampOp(low, high) != ClampOp(low.astype(np.float64), high)
    assert ClampOp(low, high) != ClampOp(low[:1], high[:1])
