"""Output/action processor tests (numpy mirror of the TS output processors).

Covers the normal path, reset behaviour, and the explicit error shapes of the
processors registered for out-action / proc-action-hook / out-mujoco /
scene-robot / scene-terrain / out-scope / out-logger / proc-pd /
proc-motion-reference / proc-motion-sample.
"""

import math
import unittest

import numpy as np  # noqa: E402

from botlab._runtime._processors import (
    _motion_reference,  # noqa: E402
    _output,  # noqa: E402
)

TOLERANCE = {"rtol": 1e-6, "atol": 1e-6}


def f32(values):
    return np.array(values, dtype=np.float32)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def reference_motion_data(frame_count=3, dof_count=29):
    """Legacy 29-DOF reference fixture with hand-checkable frames.

    Joint channels are linear in frame and joint index; the anchor body moves
    to (1, 2, 3) and rotates to the (0.5, 0.5, 0.5, 0.5) wxyz quaternion on
    the last frame while frames 0/1 sit at the identity pose.
    """
    frames = np.arange(frame_count, dtype=np.float32)
    joint_pos = (
        frames[:, None] * 100.0
        + np.arange(dof_count, dtype=np.float32)[None, :]
    )
    joint_vel = (
        frames[:, None] * 10.0 + np.arange(dof_count, dtype=np.float32)[None, :]
    )
    body_pos = np.zeros((frame_count, 1, 3), dtype=np.float32)
    body_pos[-1, 0] = (1.0, 2.0, 3.0)
    body_quat = np.zeros((frame_count, 1, 4), dtype=np.float32)
    body_quat[:, 0] = (1.0, 0.0, 0.0, 0.0)
    body_quat[-1, 0] = (0.5, 0.5, 0.5, 0.5)
    return {
        "frame_count": frame_count,
        "body_count": 1,
        "dof_count": dof_count,
        "fps": 2.0,
        "joint_position": joint_pos.reshape(-1),
        "joint_velocity": joint_vel.reshape(-1),
        "body_position": body_pos.reshape(-1),
        "body_quaternion": body_quat.reshape(-1),
        "body_linear_velocity": np.zeros(frame_count * 3, dtype=np.float32),
        "body_angular_velocity": np.zeros(frame_count * 3, dtype=np.float32),
    }


def sample_motion_data(with_names=False):
    """Two-DOF motion fixture mirroring the TS MotionSampleProcessor tests."""
    data = {
        "frame_count": 3,
        "body_count": 2,
        "dof_count": 2,
        "fps": 2.0,
        "joint_position": f32([0, 10, 20, 30, 40, 50]),
        "joint_velocity": f32([1, 2, 3, 4, 5, 6]),
        "body_position": f32([1, 2, 3, 9, 9, 9, 3, 4, 5, 8, 8, 8, 5, 6, 7, 7, 7, 7]),
        "body_quaternion": f32(
            [1, 0, 0, 0, 1, 0, 0, 0, -1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0]
        ),
        "body_linear_velocity": f32(
            [1, 2, 3, 4, 5, 6, 3, 4, 5, 6, 7, 8, 5, 6, 7, 8, 9, 10]
        ),
        "body_angular_velocity": f32(
            [10, 20, 30, 40, 50, 60, 30, 40, 50, 60, 70, 80, 50, 60, 70, 80, 90, 100]
        ),
    }
    if with_names:
        data["joint_names"] = ["hip", "knee"]
        data["body_names"] = ["pelvis", "foot"]
    return data


# ---------------------------------------------------------------------------
# ActionProcessor
# ---------------------------------------------------------------------------


class ActionProcessorTest(unittest.TestCase):
    def test_copies_input_to_owned_buffer(self):
        processor = _output.ActionProcessor()
        processor.init({"nodeId": "action", "nodeType": "out-action"}, [3])
        source = f32([1, -2, 3])
        buffer = processor.output_buffers[0]

        processor.compute([source])

        self.assertIsNot(processor.output_buffers[0], source)
        self.assertIs(processor.output_buffers[0], buffer)
        np.testing.assert_allclose(processor.output_buffers[0], [1, -2, 3], **TOLERANCE)
        source[:] = 9
        np.testing.assert_allclose(processor.output_buffers[0], [1, -2, 3], **TOLERANCE)

    def test_reallocates_when_input_length_changes(self):
        processor = _output.ActionProcessor()
        processor.init({}, [3])
        processor.compute([f32([1, 2, 3])])
        processor.compute([f32([7, 8])])
        self.assertEqual(len(processor.output_buffers[0]), 2)
        np.testing.assert_allclose(processor.output_buffers[0], [7, 8], **TOLERANCE)

    def test_compute_without_input_is_a_noop(self):
        processor = _output.ActionProcessor()
        processor.init({}, [2])
        processor.output_buffers[0][:] = 5
        processor.compute([])
        self.assertEqual(len(processor.output_buffers[0]), 2)
        np.testing.assert_allclose(processor.output_buffers[0], [5, 5], **TOLERANCE)

    def test_init_without_dims_creates_empty_buffer(self):
        processor = _output.ActionProcessor()
        processor.init({}, [])
        self.assertEqual(len(processor.output_buffers[0]), 0)


# ---------------------------------------------------------------------------
# ActionHookProcessor
# ---------------------------------------------------------------------------


class ActionHookProcessorTest(unittest.TestCase):
    def test_passthrough_without_hook(self):
        processor = _output.ActionHookProcessor()
        processor.init({}, [3])
        source = f32([1, -2, 3])

        processor.compute([source])

        self.assertIsNot(processor.output_buffers[0], source)
        np.testing.assert_allclose(processor.output_buffers[0], [1, -2, 3], **TOLERANCE)
        source[:] = 4
        np.testing.assert_allclose(processor.output_buffers[0], [1, -2, 3], **TOLERANCE)

    def test_hook_result_is_copied_to_output(self):
        processor = _output.ActionHookProcessor()
        processor.init({"run": lambda action: np.asarray(action) * 2.0}, [2])

        processor.compute([f32([1, 2])])

        np.testing.assert_allclose(processor.output_buffers[0], [2, 4], **TOLERANCE)

    def test_hook_may_be_injected_as_attribute(self):
        processor = _output.ActionHookProcessor()
        processor.init({}, [2])
        processor.run = lambda action: [action[0] + 1, action[1] - 1]

        processor.compute([f32([10, 20])])

        np.testing.assert_allclose(processor.output_buffers[0], [11, 19], **TOLERANCE)

    def test_hook_result_length_must_match_without_fallback(self):
        processor = _output.ActionHookProcessor()
        processor.init({"run": lambda action: [1]}, [2])

        with self.assertRaises(ValueError) as ctx:
            processor.compute([f32([3, 4])])

        self.assertIn(
            "run result length 1 does not match input length 2", str(ctx.exception)
        )
        # The invalid return is rejected before any write; no passthrough fallback.
        np.testing.assert_allclose(processor.output_buffers[0], [0, 0], **TOLERANCE)

    def test_hook_result_must_be_finite(self):
        processor = _output.ActionHookProcessor()
        processor.init(
            {"run": lambda action: f32([1, float("nan")])}, [2]
        )
        with self.assertRaises(ValueError) as ctx:
            processor.compute([f32([0, 0])])
        self.assertIn("run result[1] must be finite", str(ctx.exception))

    def test_hook_must_return_array_like(self):
        processor = _output.ActionHookProcessor()
        processor.init({"run": lambda action: None}, [2])
        with self.assertRaises(ValueError) as ctx:
            processor.compute([f32([0, 0])])
        self.assertIn("run must return an array-like value", str(ctx.exception))

        processor.init({"run": lambda action: 42}, [2])
        with self.assertRaises(ValueError):
            processor.compute([f32([0, 0])])

    def test_hook_exception_terminates_the_step(self):
        def boom(_action):
            raise RuntimeError("boom")

        processor = _output.ActionHookProcessor()
        processor.init({"run": boom}, [2])
        with self.assertRaises(RuntimeError):
            processor.compute([f32([1, 2])])
        # The step died inside the hook; the output keeps its previous content.
        np.testing.assert_allclose(processor.output_buffers[0], [0, 0], **TOLERANCE)

    def test_init_rejects_non_callable_run(self):
        processor = _output.ActionHookProcessor()
        with self.assertRaises(ValueError) as ctx:
            processor.init({"run": "not-a-function"}, [2])
        self.assertIn("run must be a function when provided", str(ctx.exception))

    def test_input_presence_and_length_are_validated(self):
        processor = _output.ActionHookProcessor()
        processor.init({}, [2])
        with self.assertRaises(ValueError) as ctx:
            processor.compute([])
        self.assertIn("Missing input", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            processor.compute([f32([1, 2, 3])])
        self.assertIn("input length changed from 2 to 3", str(ctx.exception))

    def test_init_requires_positive_first_dim(self):
        processor = _output.ActionHookProcessor()
        with self.assertRaises(ValueError) as ctx:
            processor.init({}, [])
        self.assertIn("inputDims[0] is required", str(ctx.exception))


# ---------------------------------------------------------------------------
# ControlMergeProcessor
# ---------------------------------------------------------------------------


class ControlMergeProcessorTest(unittest.TestCase):
    def test_concatenates_inputs_in_slot_order(self):
        processor = _output.ControlMergeProcessor()
        processor.init(
            {"nodeId": "merge", "nodeType": "out-mujoco"},
            [2, 1],
        )
        processor.compute([f32([10, 20]), f32([30])])
        np.testing.assert_allclose(
            processor.output_buffers[0], [10, 20, 30], **TOLERANCE
        )

    def test_skips_unconnected_zero_dim_slots(self):
        processor = _output.ControlMergeProcessor()
        processor.init({"nodeId": "merge", "nodeType": "out-mujoco"}, [2, 0, 1])
        processor.compute([f32([10, 20]), None, f32([30])])
        np.testing.assert_allclose(
            processor.output_buffers[0], [10, 20, 30], **TOLERANCE
        )

    def test_missing_connected_slot_raises(self):
        processor = _output.ControlMergeProcessor()
        processor.init({"nodeId": "merge", "nodeType": "out-mujoco"}, [2, 1])
        with self.assertRaises(ValueError) as ctx:
            processor.compute([f32([10, 20]), None])
        self.assertIn("Missing input at slot 1", str(ctx.exception))

    def test_length_mismatch_raises(self):
        processor = _output.ControlMergeProcessor()
        processor.init({"nodeId": "merge", "nodeType": "out-mujoco"}, [2, 1])
        with self.assertRaises(ValueError) as ctx:
            processor.compute([f32([10, 20]), f32([1, 2])])
        self.assertIn("Slot 1 produced 2 values, expected 1", str(ctx.exception))

    def test_scene_robot_maps_joint_order_into_motor_order(self):
        processor = _output.ControlMergeProcessor()
        processor.init(
            {
                "nodeId": "$robot",
                "nodeType": "scene-robot",
                "joint2motorIdx": [2, 0, 1],
            },
            [2, 1],
        )
        processor.compute([f32([10, 20]), f32([30])])
        np.testing.assert_allclose(
            processor.output_buffers[0], [20, 30, 10], **TOLERANCE
        )

    def test_scene_robot_rejects_non_finite_input(self):
        processor = _output.ControlMergeProcessor()
        processor.init(
            {
                "nodeId": "$robot",
                "nodeType": "scene-robot",
                "joint2motorIdx": [0, 1],
            },
            [2],
        )
        with self.assertRaises(ValueError) as ctx:
            processor.compute([f32([float("nan"), 1])])
        self.assertIn("$robot (scene-robot) input[0] is not finite", str(ctx.exception))

    def test_invalid_permutation_raises(self):
        processor = _output.ControlMergeProcessor()
        with self.assertRaises(ValueError) as ctx:
            processor.init(
                {
                    "nodeId": "$robot",
                    "nodeType": "scene-robot",
                    "joint2motorIdx": [0, 0, 1],
                },
                [3],
            )
        self.assertIn("must be a zero-based permutation", str(ctx.exception))

    def test_permutation_length_must_match_total_dim(self):
        processor = _output.ControlMergeProcessor()
        with self.assertRaises(ValueError) as ctx:
            processor.init(
                {
                    "nodeId": "$robot",
                    "nodeType": "scene-robot",
                    "joint2motorIdx": [0],
                },
                [2, 1],
            )
        self.assertIn("must contain exactly 3 values", str(ctx.exception))

    def test_control_node_types_ignore_joint2motor_idx(self):
        processor = _output.ControlMergeProcessor()
        processor.init(
            {
                "nodeId": "terrain",
                "nodeType": "scene-terrain",
                "joint2motorIdx": [1, 0],
            },
            [2],
        )
        processor.compute([f32([10, 20])])
        np.testing.assert_allclose(
            processor.output_buffers[0], [10, 20], **TOLERANCE
        )


# ---------------------------------------------------------------------------
# ScopeProcessor
# ---------------------------------------------------------------------------


class ScopeProcessorTest(unittest.TestCase):
    def setUp(self):
        _output.clear_scope_trace("scope")

    def test_init_requires_node_id(self):
        processor = _output.ScopeProcessor()
        with self.assertRaises(ValueError) as ctx:
            processor.init({}, [1])
        self.assertIn("nodeId is required", str(ctx.exception))

    def test_labels_follow_input_dims(self):
        processor = _output.ScopeProcessor()
        processor.init({"nodeId": "scope"}, [1, 2])
        self.assertEqual(
            _output.scope_trace_snapshot("scope"),
            {"times": [], "series": [], "labels": [], "sample_count": 0},
        )
        processor.compute([f32([1]), f32([2, 3])])
        self.assertEqual(
            _output.scope_trace_snapshot("scope")["labels"],
            ["IN1", "IN2[0]", "IN2[1]"],
        )

        skipped = _output.ScopeProcessor()
        skipped.init({"nodeId": "scope"}, [0, 1])
        skipped.compute([None, f32([5])])
        self.assertEqual(
            _output.scope_trace_snapshot("scope")["labels"], ["IN2"]
        )

    def test_compute_appends_connected_channels(self):
        processor = _output.ScopeProcessor()
        processor.init({"nodeId": "scope"}, [1, 2])
        processor.compute([f32([1]), f32([2, 3])])
        processor.compute([f32([4]), f32([5, 6])])
        snapshot = _output.scope_trace_snapshot("scope")
        self.assertEqual(snapshot["sample_count"], 2)
        self.assertEqual(len(snapshot["times"]), 2)
        self.assertEqual(snapshot["series"][0], [1.0, 4.0])
        self.assertEqual(snapshot["series"][1], [2.0, 5.0])
        self.assertEqual(snapshot["series"][2], [3.0, 6.0])

    def test_compute_without_connected_inputs_is_a_noop(self):
        processor = _output.ScopeProcessor()
        processor.init({"nodeId": "scope"}, [1])
        processor.compute([None])
        self.assertEqual(_output.scope_trace_snapshot("scope")["sample_count"], 0)

    def test_non_finite_input_raises(self):
        processor = _output.ScopeProcessor()
        processor.init({"nodeId": "scope"}, [2])
        with self.assertRaises(ValueError) as ctx:
            processor.compute([f32([1, float("inf")])])
        self.assertIn(
            '[scopeTraceStore] Scope node "scope" received a non-finite value '
            "on channel 2",
            str(ctx.exception),
        )

    def test_rolling_window_keeps_last_samples(self):
        processor = _output.ScopeProcessor()
        processor.init({"nodeId": "scope"}, [1])
        for index in range(_output.MAX_SCOPE_SAMPLES + 5):
            processor.compute([f32([index])])
        snapshot = _output.scope_trace_snapshot("scope")
        self.assertEqual(len(snapshot["times"]), _output.MAX_SCOPE_SAMPLES)
        self.assertEqual(snapshot["sample_count"], _output.MAX_SCOPE_SAMPLES + 5)
        self.assertEqual(snapshot["series"][0][0], 5.0)
        self.assertEqual(snapshot["series"][0][-1], float(_output.MAX_SCOPE_SAMPLES + 4))

    def test_dimension_change_resets_the_trace(self):
        first = _output.ScopeProcessor()
        first.init({"nodeId": "scope"}, [2])
        first.compute([f32([1, 2])])

        second = _output.ScopeProcessor()
        second.init({"nodeId": "scope"}, [1])
        second.compute([f32([7])])

        snapshot = _output.scope_trace_snapshot("scope")
        self.assertEqual(len(snapshot["series"]), 1)
        self.assertEqual(snapshot["series"][0], [7.0])
        self.assertEqual(snapshot["sample_count"], 1)

    def test_clear_scope_trace_removes_the_buffer(self):
        processor = _output.ScopeProcessor()
        processor.init({"nodeId": "scope"}, [1])
        processor.compute([f32([1])])
        _output.clear_scope_trace("scope")
        self.assertEqual(
            _output.scope_trace_snapshot("scope"),
            {"times": [], "series": [], "labels": [], "sample_count": 0},
        )


# ---------------------------------------------------------------------------
# PDProcessor
# ---------------------------------------------------------------------------


class PDProcessorPositionTest(unittest.TestCase):
    def config(self, **overrides):
        config = {
            "nodeId": "pd",
            "nodeType": "proc-pd",
            "pdType": "position",
            "kps": [10],
            "kds": [0],
            "effortLimit": [100],
        }
        config.update(overrides)
        return config

    def test_blends_targets_from_current_qpos_over_configured_steps(self):
        processor = _output.PDProcessor()
        processor.init(self.config(targetBlendSteps=3), [1, 1, 1])
        target = f32([10])
        qpos = f32([2])
        qvel = f32([0])

        processor.compute([target, qpos, qvel])
        np.testing.assert_allclose(processor.output_buffers[0], [0], **TOLERANCE)
        np.testing.assert_allclose(
            processor.get_substep_pd()["target"], [2], **TOLERANCE
        )

        processor.compute([target, qpos, qvel])
        np.testing.assert_allclose(processor.output_buffers[0], [40], **TOLERANCE)
        np.testing.assert_allclose(
            processor.get_substep_pd()["target"], [6], **TOLERANCE
        )

        processor.compute([target, qpos, qvel])
        np.testing.assert_allclose(processor.output_buffers[0], [80], **TOLERANCE)
        np.testing.assert_allclose(
            processor.get_substep_pd()["target"], [10], **TOLERANCE
        )

    def test_reset_restarts_target_blending(self):
        processor = _output.PDProcessor()
        processor.init(self.config(targetBlendSteps=2), [1, 1, 1])
        inputs = [f32([10]), f32([2]), f32([0])]
        processor.compute(inputs)
        processor.compute(inputs)
        np.testing.assert_allclose(
            processor.get_substep_pd()["target"], [10], **TOLERANCE
        )

        processor.reset()
        processor.compute(inputs)
        np.testing.assert_allclose(
            processor.get_substep_pd()["target"], [2], **TOLERANCE
        )
        np.testing.assert_allclose(processor.output_buffers[0], [0], **TOLERANCE)

    def test_position_pd_matches_the_torque_formula(self):
        processor = _output.PDProcessor()
        processor.init(
            self.config(kps=[60.5, 40.0], kds=[2.0, 1.5], effortLimit=[100, 100]),
            [2, 2, 2],
        )
        processor.compute(
            [f32([1.2, -0.7]), f32([0.3, 0.1]), f32([-0.2, 0.4])]
        )
        expected = [
            (1.2 - 0.3) * 60.5 - (-0.2) * 2.0,
            (-0.7 - 0.1) * 40.0 - 0.4 * 1.5,
        ]
        np.testing.assert_allclose(processor.output_buffers[0], expected, **TOLERANCE)

    def test_position_pd_clips_to_effort_limit(self):
        processor = _output.PDProcessor()
        processor.init(
            self.config(kps=[1000], kds=[0], effortLimit=[50]), [1, 1, 1]
        )
        processor.compute([f32([10]), f32([0]), f32([0])])
        np.testing.assert_allclose(processor.output_buffers[0], [50], **TOLERANCE)

    def test_substep_pd_view_is_live_and_snake_cased(self):
        processor = _output.PDProcessor()
        processor.init(
            self.config(
                kps=[10, 10],
                kds=[1, 1],
                effortLimit=[20, 20],
                qposIndices=[1, 0],
            ),
            [2, 2, 2],
        )
        view = processor.get_substep_pd()
        self.assertEqual(
            sorted(view),
            ["effort_max", "effort_min", "kds", "kps", "qpos_indices", "qvel_indices", "target"],
        )
        np.testing.assert_allclose(view["qpos_indices"], [1, 0])
        np.testing.assert_allclose(view["qvel_indices"], [1, 0])  # defaults to qpos
        self.assertNotIn("ctrl_indices", view)

        processor.compute([f32([5, 6]), f32([0, 0]), f32([0, 0])])
        np.testing.assert_allclose(view["target"], [5, 6], **TOLERANCE)
        np.testing.assert_allclose(view["kps"], [10, 10], **TOLERANCE)
        np.testing.assert_allclose(view["effort_min"], [-20, -20], **TOLERANCE)
        np.testing.assert_allclose(view["effort_max"], [20, 20], **TOLERANCE)

    def test_explicit_effort_bounds(self):
        processor = _output.PDProcessor()
        processor.init(
            self.config(
                kps=[1000],
                kds=[0],
                effortLimitMin=[-5],
                effortLimitMax=[5],
            ),
            [1, 1, 1],
        )
        processor.compute([f32([10]), f32([0]), f32([0])])
        np.testing.assert_allclose(processor.output_buffers[0], [5], **TOLERANCE)

    def test_missing_inputs_at_compute_raises(self):
        processor = _output.PDProcessor()
        processor.init(self.config(), [1, 1, 1])
        with self.assertRaises(ValueError) as ctx:
            processor.compute([])
        self.assertIn("Missing required inputs for position PD", str(ctx.exception))


class DynamicPdProcessorTest(unittest.TestCase):
    """``kpsInputSlot`` / ``kdsInputSlot``: gains that arrive as inputs each step
    (PolicyController(robot, kp=Signal, kd=Signal)), ported from BotLab's
    runtime_tests/test_dynamic_pd.py."""

    def setUp(self):
        self.config = dict(pdType="position", kps=[10, 20], kds=[1, 2],
                           effortLimit=[100, 100], kpsInputSlot=3, kdsInputSlot=4)
        self.processor = _output.PDProcessor()
        self.processor.init(self.config, [2, 2, 2, 2, 2])
        self.inputs = [f32([1, 2]), f32([0, 0]), f32([1, 1]), f32([30, 40]), f32([3, 4])]

    def test_updates_native_torque_and_owned_substep_gain_views(self):
        before = self.processor.get_substep_pd()
        self.processor.compute(self.inputs)
        np.testing.assert_array_equal(self.processor.output_buffers[0], [27, 76])
        first = self.processor.get_substep_pd()
        self.assertIs(before["kps"], first["kps"])
        self.assertIs(before["kds"], first["kds"])
        self.assertIsNot(first["kps"], self.inputs[3])
        self.inputs[3][:] = 0
        self.inputs[4][:] = 1
        np.testing.assert_array_equal(first["kps"], [30, 40])
        self.processor.compute(self.inputs)
        np.testing.assert_array_equal(self.processor.output_buffers[0], [-1, -1])
        self.assertIs(first["kps"], self.processor.get_substep_pd()["kps"])
        np.testing.assert_array_equal(first["kps"], [0, 0])

    def test_invalid_gain_is_rejected_before_either_gain_changes(self):
        for bad in [-1, np.nan, np.inf]:
            with self.subTest(bad=bad):
                self.inputs[4][1] = bad
                with self.assertRaisesRegex(ValueError, r"kds input\[1\] must be finite and >= 0"):
                    self.processor.compute(self.inputs)
                np.testing.assert_array_equal(self.processor.get_substep_pd()["kps"], [10, 20])
                np.testing.assert_array_equal(self.processor.get_substep_pd()["kds"], [1, 2])

    def test_rejects_disconnected_or_wrong_dimension_gain_inputs(self):
        for slot in [None, 0, 2, 3.5, "3", 6]:
            with self.subTest(slot=slot):
                with self.assertRaisesRegex(ValueError, "kpsInputSlot"):
                    _output.PDProcessor().init(
                        dict(self.config, kpsInputSlot=slot), [2, 2, 2, 2, 2]
                    )
        with self.assertRaisesRegex(ValueError, "exactly 2"):
            _output.PDProcessor().init(self.config, [2, 2, 2, 1, 2])
        with self.assertRaisesRegex(ValueError, "Missing kds input"):
            self.processor.compute(self.inputs[:4])
        self.inputs[3] = f32([1])
        with self.assertRaisesRegex(ValueError, "kps input must contain exactly 2"):
            self.processor.compute(self.inputs)
        with self.assertRaisesRegex(ValueError, "must be distinct"):
            _output.PDProcessor().init(
                dict(self.config, kdsInputSlot=3), [2, 2, 2, 2, 2]
            )


class PDProcessorValidationTest(unittest.TestCase):
    def dims(self):
        return [1, 1, 1]

    def test_unsupported_pd_type_raises(self):
        processor = _output.PDProcessor()
        with self.assertRaises(ValueError) as ctx:
            processor.init({"pdType": "torque"}, self.dims())
        self.assertIn('unsupported pdType "torque"', str(ctx.exception))

    def test_blank_pd_type_defaults_to_position(self):
        processor = _output.PDProcessor()
        processor.init({"pdType": "", "kps": [1], "kds": [1], "effortLimit": [1]}, self.dims())
        processor.compute([f32([1]), f32([0]), f32([0])])
        self.assertEqual(len(processor.output_buffers[0]), 1)

    def test_position_requires_three_matching_inputs(self):
        processor = _output.PDProcessor()
        with self.assertRaises(ValueError) as ctx:
            processor.init({"kps": [1], "kds": [1], "effortLimit": [1]}, [1, 0, 1])
        self.assertIn(
            "position type requires target, qpos, and qvel inputs", str(ctx.exception)
        )

        with self.assertRaises(ValueError) as ctx:
            processor.init({"kps": [1, 1], "kds": [1, 1], "effortLimit": [1, 1]}, [2, 2, 3])
        self.assertIn(
            "input dimensions must match; got target=2, qpos=2, qvel=3",
            str(ctx.exception),
        )

    def test_gain_vectors_must_match_dof_count(self):
        processor = _output.PDProcessor()
        with self.assertRaises(ValueError) as ctx:
            processor.init({"kps": [1, 2], "kds": [1], "effortLimit": [1]}, [1, 1, 1])
        self.assertIn("kps must contain exactly 1 finite numbers", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            processor.init({"kps": 10, "kds": [1], "effortLimit": [1]}, [1, 1, 1])
        self.assertIn("kps must be an array with 1 numbers", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            processor.init({"kps": [1, -1], "kds": [1, 1], "effortLimit": [1, 1]}, [2, 2, 2])
        self.assertIn("kps[1] must be >= 0", str(ctx.exception))

    def test_effort_bounds_must_be_set_together(self):
        processor = _output.PDProcessor()
        with self.assertRaises(ValueError) as ctx:
            processor.init(
                {"kps": [1], "kds": [1], "effortLimitMin": [-1]}, [1, 1, 1]
            )
        self.assertIn(
            "effortLimitMin and effortLimitMax must be set together", str(ctx.exception)
        )

    def test_target_blend_steps_must_be_non_negative_integer(self):
        processor = _output.PDProcessor()
        with self.assertRaises(ValueError) as ctx:
            processor.init(
                {"kps": [1], "kds": [1], "effortLimit": [1], "targetBlendSteps": -1},
                [1, 1, 1],
            )
        self.assertIn(
            "targetBlendSteps must be a non-negative integer", str(ctx.exception)
        )

    def test_optional_index_lists_must_match_dof_count(self):
        processor = _output.PDProcessor()
        with self.assertRaises(ValueError) as ctx:
            processor.init(
                {
                    "kps": [1, 1],
                    "kds": [1, 1],
                    "effortLimit": [1, 1],
                    "qposIndices": [0, -1],
                },
                [2, 2, 2],
            )
        self.assertIn(
            "qposIndices[1] must be a non-negative integer", str(ctx.exception)
        )


class PDProcessorVelocityEffortTest(unittest.TestCase):
    def test_velocity_pd_clips_torque(self):
        processor = _output.PDProcessor()
        processor.init(
            {"pdType": "velocity", "kps": [5, 5], "effortLimit": 10}, [2, 2]
        )
        processor.compute([f32([1, -2]), f32([0.5, -1])])
        np.testing.assert_allclose(processor.output_buffers[0], [2.5, -5], **TOLERANCE)

        processor.compute([f32([5, -5]), f32([0, 0])])
        np.testing.assert_allclose(processor.output_buffers[0], [10, -10], **TOLERANCE)

    def test_velocity_pd_requires_matching_inputs(self):
        processor = _output.PDProcessor()
        with self.assertRaises(ValueError) as ctx:
            processor.init({"pdType": "velocity", "kps": [1], "effortLimit": [1]}, [1, 0])
        self.assertIn(
            "velocity type requires vel_target and qvel inputs", str(ctx.exception)
        )
        with self.assertRaises(ValueError) as ctx:
            processor.init(
                {"pdType": "velocity", "kps": [1, 1], "effortLimit": [1, 1]}, [2, 1]
            )
        self.assertIn(
            "vel_target and qvel dimensions must match; got 2 vs 1",
            str(ctx.exception),
        )

    def test_velocity_missing_input_at_compute_raises(self):
        processor = _output.PDProcessor()
        processor.init({"pdType": "velocity", "kps": [1], "effortLimit": [1]}, [1, 1])
        with self.assertRaises(ValueError) as ctx:
            processor.compute([f32([1])])
        self.assertIn(
            "Missing vel_target or qvel input for velocity PD", str(ctx.exception)
        )

    def test_effort_pd_clips_target_tau(self):
        processor = _output.PDProcessor()
        processor.init(
            {"pdType": "effort", "effortLimit": [10, 20, 30]}, [3]
        )
        processor.compute([f32([50, -50, 3])])
        np.testing.assert_allclose(
            processor.output_buffers[0], [10, -20, 3], **TOLERANCE
        )

    def test_effort_pd_requires_target_tau(self):
        processor = _output.PDProcessor()
        with self.assertRaises(ValueError) as ctx:
            processor.init({"pdType": "effort", "effortLimit": [1]}, [])
        self.assertIn("effort type requires target_tau input", str(ctx.exception))
        processor.init({"pdType": "effort", "effortLimit": [1]}, [1])
        with self.assertRaises(ValueError) as ctx:
            processor.compute([])
        self.assertIn(
            "Missing target_tau input for effort control", str(ctx.exception)
        )

    def test_substep_pd_is_none_for_velocity_and_effort(self):
        velocity = _output.PDProcessor()
        velocity.init({"pdType": "velocity", "kps": [1], "effortLimit": [1]}, [1, 1])
        self.assertIsNone(velocity.get_substep_pd())

        effort = _output.PDProcessor()
        effort.init({"pdType": "effort", "effortLimit": [1]}, [1])
        self.assertIsNone(effort.get_substep_pd())


# ---------------------------------------------------------------------------
# MotionReferenceProcessor
# ---------------------------------------------------------------------------


class MotionReferenceProcessorTest(unittest.TestCase):
    def processor(self, input_dims=None, **config_overrides):
        config = {
            "nodeId": "motion",
            "nodeType": "proc-motion-reference",
            "motionPath": "motions/legacy",
            "motionData": reference_motion_data(),
            "startIndex": 0,
            "frameInterval": 1,
        }
        config.update(config_overrides)
        processor = _output.MotionReferenceProcessor()
        processor.init(config, input_dims or [])
        return processor

    def test_writes_legacy_reference_increments_over_two_steps(self):
        processor = self.processor()

        processor.compute([])
        output = processor.output_buffers[0]
        self.assertEqual(len(output), _motion_reference.MOTION_REFERENCE_DIM)
        np.testing.assert_allclose(
            output[0:29], 100.0 + np.arange(29), **TOLERANCE
        )
        np.testing.assert_allclose(
            output[29:58], 10.0 + np.arange(29), **TOLERANCE
        )
        np.testing.assert_allclose(output[58:61], [0, 0, 0], **TOLERANCE)
        np.testing.assert_allclose(output[61:67], [1, 0, 0, 1, 0, 0], **TOLERANCE)

        processor.compute([])
        output = processor.output_buffers[0]
        np.testing.assert_allclose(
            output[0:29], 200.0 + np.arange(29), **TOLERANCE
        )
        np.testing.assert_allclose(
            output[29:58], 20.0 + np.arange(29), **TOLERANCE
        )
        np.testing.assert_allclose(output[58:61], [1, 2, 3], **TOLERANCE)
        # Rotation of (w,x,y,z)=(0.5,0.5,0.5,0.5): [[0,0,1],[1,0,0],[0,1,0]].
        np.testing.assert_allclose(output[61:67], [0, 0, 1, 0, 0, 1], **TOLERANCE)

    def test_command_pause_current_freezes_and_zeroes_velocity(self):
        processor = self.processor(
            input_dims=[1, 1],
            commandCodes={"pauseConfigured": 101, "pauseCurrent": 102, "resume": 103},
        )
        processor.compute([f32([0]), f32([0])])

        processor.compute([f32([0]), f32([102])])
        output = processor.output_buffers[0]
        np.testing.assert_allclose(
            output[0:29], 100.0 + np.arange(29), **TOLERANCE
        )
        np.testing.assert_allclose(output[29:58], np.zeros(29), **TOLERANCE)

        processor.compute([f32([0]), f32([103])])
        np.testing.assert_allclose(
            processor.output_buffers[0][29:58], 20.0 + np.arange(29), **TOLERANCE
        )

    def test_pause_configured_holds_the_configured_index(self):
        processor = self.processor(
            input_dims=[1, 1],
            pauseIndex=1,
            commandCodes={"pauseConfigured": 101, "pauseCurrent": 102, "resume": 103},
        )
        processor.compute([f32([0]), f32([101])])
        output = processor.output_buffers[0]
        np.testing.assert_allclose(
            output[0:29], 100.0 + np.arange(29), **TOLERANCE
        )
        np.testing.assert_allclose(output[29:58], np.zeros(29), **TOLERANCE)

    def test_inactive_mode_pauses_at_start_index(self):
        processor = self.processor(activeMode=0)
        processor.compute([f32([1])])
        output = processor.output_buffers[0]
        np.testing.assert_allclose(
            output[0:29], 100.0 + np.arange(29), **TOLERANCE
        )
        np.testing.assert_allclose(output[29:58], np.zeros(29), **TOLERANCE)

        processor.compute([f32([0])])
        np.testing.assert_allclose(
            processor.output_buffers[0][29:58], 20.0 + np.arange(29), **TOLERANCE
        )

    def test_command_codes_validation(self):
        with self.assertRaises(ValueError) as ctx:
            self.processor(input_dims=[1, 1])
        self.assertIn(
            "commandCodes is required when the command input is connected",
            str(ctx.exception),
        )
        with self.assertRaises(ValueError) as ctx:
            self.processor(
                input_dims=[1, 1],
                commandCodes={
                    "pauseConfigured": 10,
                    "pauseCurrent": 10,
                    "resume": 12,
                },
            )
        self.assertIn("commandCodes values must be distinct", str(ctx.exception))

    def test_requires_motion_source_and_injected_data(self):
        processor = _output.MotionReferenceProcessor()
        with self.assertRaises(ValueError) as ctx:
            processor.init({"motionData": reference_motion_data()}, [])
        self.assertIn("motionPath or motionSource is required", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            processor.init({"motionPath": "motions/legacy"}, [])
        self.assertIn("motionData is required", str(ctx.exception))

    def test_non_29_dof_motion_fails_the_legacy_contract(self):
        processor = self.processor(motionData=reference_motion_data(dof_count=30))
        with self.assertRaises(ValueError) as ctx:
            processor.compute([])
        self.assertIn(
            "legacy motion reference requires 29 DOFs, got 30", str(ctx.exception)
        )

    def test_mode_input_must_be_scalar(self):
        processor = self.processor()
        with self.assertRaises(ValueError) as ctx:
            processor.compute([f32([0, 1])])
        self.assertIn("mode input must have dimension 1, got 2", str(ctx.exception))

    def test_frame_interval_and_anchor_validation(self):
        with self.assertRaises(ValueError) as ctx:
            self.processor(frameInterval=0)
        self.assertIn("frameInterval must be positive", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            self.processor(anchorLinkIndex=-1)
        self.assertIn("anchorLinkIndex must be non-negative", str(ctx.exception))


# ---------------------------------------------------------------------------
# MotionSampleProcessor
# ---------------------------------------------------------------------------


class MotionSampleProcessorTest(unittest.TestCase):
    def processor(self, input_dims=None, **config_overrides):
        config = {
            "nodeId": "sampler",
            "nodeType": "proc-motion-sample",
            "motionPath": "motions/two-dof",
            "motionData": sample_motion_data(),
            "channel": "joint_position",
            "indices": [0],
        }
        config.update(config_overrides)
        processor = _output.MotionSampleProcessor()
        processor.init(config, input_dims or [1])
        return processor

    def test_linear_interpolation_of_joint_and_body_channels(self):
        joints = self.processor(channel="joint_position", indices=[1, 0])
        body = self.processor(channel="body_position", indices=[0])

        joints.compute([f32([0.25])])
        body.compute([f32([0.25])])

        np.testing.assert_allclose(joints.output_buffers[0], [20, 10], **TOLERANCE)
        np.testing.assert_allclose(body.output_buffers[0], [2, 3, 4], **TOLERANCE)

    def test_slerp_uses_shortest_path_for_antipodal_quaternions(self):
        processor = self.processor(channel="body_quaternion", indices=[0])
        processor.compute([f32([0.25])])
        value = processor.output_buffers[0]
        self.assertAlmostEqual(abs(float(value[0])), 1.0, places=6)
        self.assertAlmostEqual(
            float(np.linalg.norm(value)), 1.0, places=6
        )
        self.assertAlmostEqual(float(value[1]), 0.0, places=6)

    def test_nearest_interpolation_picks_the_closest_frame(self):
        processor = self.processor(interpolation="nearest")
        processor.compute([f32([0.49])])
        np.testing.assert_allclose(processor.output_buffers[0], [20], **TOLERANCE)

    def test_nearest_quaternion_sampling_normalizes(self):
        processor = self.processor(channel="body_quaternion", indices=[0],
                                   interpolation="nearest")
        processor.compute([f32([0.49])])
        value = processor.output_buffers[0]
        np.testing.assert_allclose(value, [-1, 0, 0, 0], **TOLERANCE)
        self.assertAlmostEqual(float(np.linalg.norm(value)), 1.0, places=6)

    def test_non_loop_clamps_and_loop_wraps_the_frame_period(self):
        clamp = self.processor()
        clamp.compute([f32([100])])
        np.testing.assert_allclose(clamp.output_buffers[0], [40], **TOLERANCE)

        loop = self.processor(loop=True)
        loop.compute([f32([1.25])])
        np.testing.assert_allclose(loop.output_buffers[0], [20], **TOLERANCE)
        loop.compute([f32([1.5])])
        np.testing.assert_allclose(loop.output_buffers[0], [0], **TOLERANCE)

    def test_named_indices_resolve_against_motion_metadata(self):
        processor = self.processor(
            motionData=sample_motion_data(with_names=True),
            indices=["knee", "hip"],
        )
        processor.compute([f32([0])])
        np.testing.assert_allclose(processor.output_buffers[0], [10, 0], **TOLERANCE)

    def test_out_of_range_indices_raise(self):
        with self.assertRaises(ValueError) as ctx:
            self.processor(indices=[2])
        self.assertIn(
            "indices are outside the joint_position channel count 2",
            str(ctx.exception),
        )

    def test_named_selection_requires_name_metadata(self):
        with self.assertRaises(ValueError) as ctx:
            self.processor(channel="body_position", indices=["pelvis"])
        self.assertIn(
            "named body_position selection requires explicit motion name "
            "metadata",
            str(ctx.exception),
        )

        with self.assertRaises(ValueError) as ctx:
            self.processor(
                motionData=sample_motion_data(with_names=True),
                indices=["tail"],
            )
        self.assertIn(
            'joint_position name "tail" is not present in motion metadata',
            str(ctx.exception),
        )

    def test_time_input_validation(self):
        with self.assertRaises(ValueError) as ctx:
            self.processor(input_dims=[2])
        self.assertIn("time input must have dimension 1", str(ctx.exception))

        processor = self.processor()
        with self.assertRaises(ValueError) as ctx:
            processor.compute([f32([float("nan")])])
        self.assertIn("time input must be finite", str(ctx.exception))

    def test_config_validation(self):
        with self.assertRaises(ValueError) as ctx:
            self.processor(channel="tail_position")
        self.assertIn(
            "channel is required and must be a supported motion channel",
            str(ctx.exception),
        )
        with self.assertRaises(ValueError) as ctx:
            self.processor(indices=[])
        self.assertIn(
            "indices must be a non-empty array of integers or names",
            str(ctx.exception),
        )
        with self.assertRaises(ValueError) as ctx:
            self.processor(indices=[0, "hip"])
        self.assertIn(
            "indices must contain only integers or only names", str(ctx.exception)
        )
        with self.assertRaises(ValueError) as ctx:
            self.processor(interpolation="cubic")
        self.assertIn("interpolation must be linear or nearest", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            self.processor(loop="yes")
        self.assertIn("loop must be a boolean", str(ctx.exception))

    def test_zero_norm_quaternion_is_rejected_at_init(self):
        data = sample_motion_data()
        data["body_quaternion"] = np.zeros(24, dtype=np.float32)
        with self.assertRaises(ValueError) as ctx:
            self.processor(channel="body_quaternion", indices=[0], motionData=data)
        self.assertIn(
            "body quaternion 0 must have a non-zero finite norm", str(ctx.exception)
        )

    @staticmethod
    def _frames_at(data, loop, time_value):
        """``(first, second, blend, nearest)`` frame indexes for one sample."""
        fps, frames = data["fps"], data["frame_count"]
        if loop:
            period = frames / fps
            coordinate = ((time_value % period) + period) % period * fps
        else:
            coordinate = min(max(time_value * fps, 0.0), frames - 1)
        first = math.floor(coordinate)
        nearest = math.floor(coordinate + 0.5)
        return (
            first,
            (first + 1) % frames if loop else min(first + 1, frames - 1),
            coordinate - first,
            nearest % frames if loop else min(nearest, frames - 1),
        )

    @classmethod
    def _rows(cls, data, channel, indices, frame):
        """One frame's selected rows, indexed the way the processor used to."""
        width = 4 if channel == "body_quaternion" else 1 if channel.startswith("joint_") else 3
        count = data["dof_count"] if channel.startswith("joint_") else data["body_count"]
        flat = data[channel]
        offsets = frame * count * width + np.asarray(indices, dtype=np.int64) * width
        return flat[offsets[:, None] + np.arange(width)]

    @staticmethod
    def _slerp(a, b, blend):
        a, b = a.astype(np.float64), b.astype(np.float64)
        a = a / np.linalg.norm(a, axis=1, keepdims=True)
        b = b / np.linalg.norm(b, axis=1, keepdims=True)
        dot = np.minimum(np.abs(np.sum(a * b, axis=1)), 1.0)
        b = np.where((np.sum(a * b, axis=1) < 0)[:, None], -b, b)
        theta = np.arccos(dot)
        sin_theta = np.sqrt(np.maximum(1.0 - dot * dot, 0.0))
        parallel = dot > 0.9995
        safe = np.where(parallel, 1.0, sin_theta)
        weight_a = np.where(parallel, 1.0 - blend, np.sin((1.0 - blend) * theta) / safe)
        weight_b = np.where(parallel, blend, np.sin(blend * theta) / safe)
        result = weight_a[:, None] * a + weight_b[:, None] * b
        return (result / np.linalg.norm(result, axis=1, keepdims=True)).reshape(-1)

    def test_one_quaternion_matches_the_array_path(self):
        rng = np.random.default_rng(12)
        one, many = np.zeros(4, np.float32), np.zeros(8, np.float32)
        for index in range(2000):
            a = rng.normal(size=4).astype(np.float32)
            # Cover arbitrary, nearly parallel, antipodal and identical rows.
            b = [rng.normal(size=4), a + 1e-3 * rng.normal(size=4), -a, a][index % 4].astype(np.float32)
            blend = 0.0 if index % 3 == 0 else float(rng.random())
            _motion_reference._slerp_quaternions(one, a, b, blend)
            _motion_reference._slerp_quaternions(many, np.tile(a, 2), np.tile(b, 2), blend)
            np.testing.assert_allclose(np.tile(one, 2), many, rtol=0, atol=1e-7)

    def test_frame_view_matches_the_per_tick_indexing_it_replaced(self):
        rng = np.random.default_rng(11)
        frames, dofs, bodies = 5, 3, 2
        quaternions = rng.normal(size=(frames * bodies, 4))
        quaternions /= np.linalg.norm(quaternions, axis=1, keepdims=True)
        data = {
            "frame_count": frames, "body_count": bodies, "dof_count": dofs, "fps": 4.0,
            "joint_position": rng.normal(size=frames * dofs).astype(np.float32),
            "joint_velocity": rng.normal(size=frames * dofs).astype(np.float32),
            "body_position": rng.normal(size=frames * bodies * 3).astype(np.float32),
            "body_quaternion": quaternions.reshape(-1).astype(np.float32),
            "body_linear_velocity": rng.normal(size=frames * bodies * 3).astype(np.float32),
            "body_angular_velocity": rng.normal(size=frames * bodies * 3).astype(np.float32),
        }
        # Contiguous, reordered and repeated selections (a slice or a gather),
        # every channel, both interpolations, clamped and looping clocks.
        selections = {
            "joint_position": [0, 1, 2], "body_position": [1, 0, 1], "body_quaternion": [1, 0],
        }
        for channel, indices in selections.items():
            width = 4 if channel == "body_quaternion" else 1 if channel.startswith("joint_") else 3
            for interpolation in ("linear", "nearest"):
                for loop in (False, True):
                    processor = self.processor(
                        motionData=data, channel=channel, indices=indices,
                        interpolation=interpolation, loop=loop,
                    )
                    # Contiguous selections keep a slice; the rest gather.
                    selected = processor._columns
                    self.assertEqual(
                        selected.stop - selected.start if isinstance(selected, slice)
                        else len(selected),
                        len(indices) * width,
                    )
                    # Only a strictly ascending run is one memory span.
                    self.assertEqual(
                        isinstance(selected, slice),
                        indices == list(range(indices[0], indices[0] + len(indices))),
                    )
                    for time_value in (0.0, 0.1, 0.3, 0.5, 1.1, 2.3, 9.0):
                        # The processor reads the float32 time the graph carries.
                        first, second, blend, nearest = self._frames_at(
                            data, loop, float(np.float32(time_value))
                        )
                        if interpolation == "nearest" and channel != "body_quaternion":
                            expected = self._rows(data, channel, indices, nearest).reshape(-1)
                        elif channel == "body_quaternion":
                            # Nearest still normalizes: slerp of one row with itself.
                            if interpolation == "nearest":
                                first = second = nearest
                                blend = 0.0
                            expected = self._slerp(
                                self._rows(data, channel, indices, first),
                                self._rows(data, channel, indices, second), blend,
                            )
                        else:
                            a = self._rows(data, channel, indices, first).astype(np.float64)
                            b = self._rows(data, channel, indices, second).astype(np.float64)
                            expected = (a + blend * (b - a)).reshape(-1)
                        processor.compute([f32([time_value])])
                        np.testing.assert_array_equal(
                            processor.output_buffers[0], np.asarray(expected, dtype=np.float32)
                        )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class RegistryTest(unittest.TestCase):
    def test_registry_maps_output_node_types(self):
        registry = _output.REGISTRY
        self.assertIs(registry["out-action"], _output.ActionProcessor)
        self.assertIs(registry["proc-action-hook"], _output.ActionHookProcessor)
        self.assertIs(registry["out-mujoco"], _output.ControlMergeProcessor)
        self.assertIs(registry["scene-robot"], _output.ControlMergeProcessor)
        self.assertIs(registry["scene-terrain"], _output.ControlMergeProcessor)
        self.assertIs(registry["out-scope"], _output.ScopeProcessor)
        self.assertIs(registry["out-logger"], _output.ScopeProcessor)
        self.assertIs(registry["proc-pd"], _output.PDProcessor)
        self.assertIs(registry["proc-motion-reference"], _output.MotionReferenceProcessor)
        self.assertIs(registry["proc-motion-sample"], _output.MotionSampleProcessor)


if __name__ == "__main__":
    unittest.main()


class ActionHookFastPathsTest(unittest.TestCase):
    """What the hook hands back is read the shortest way that gives the same bits: the action
    itself when it was left alone (checked once, as it is), a float32 array as it is, anything
    else converted to float32 at once; NaN, +inf and -inf are refused on each of them."""

    def _processor(self, hook):
        processor = _output.ActionHookProcessor()
        processor.init({}, [3])
        processor.run = hook
        return processor

    def test_an_untouched_action_is_checked_once_and_copied(self):
        source = np.array([0.25, -0.5, 1.0], np.float32)

        def watch(action):
            return action  # watched, not changed

        processor = self._processor(watch)
        processor.compute([source])
        np.testing.assert_array_equal(processor.output_buffers[0], source)
        output = processor.output_buffers[0]
        source[:] = 7.0
        np.testing.assert_array_equal(output, [0.25, -0.5, 1.0])  # the output is the node's own
        for value in (float("nan"), float("inf"), float("-inf")):
            bad = np.array([0.0, value, 0.0], np.float32)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, r"input\[1\] must be finite"):
                self._processor(watch).compute([bad])
        # A source that is not a float32 array is checked the same way.
        processor = self._processor(lambda action: action)
        processor.compute([[0.5, 0.25, 1.0]])
        np.testing.assert_array_equal(processor.output_buffers[0], [0.5, 0.25, 1.0])

    def test_a_float32_result_is_read_as_it_is(self):
        result = np.array([1.5, -2.0, 3.0], np.float32)
        processor = self._processor(lambda action: result)
        processor.compute([np.zeros(3, np.float32)])
        np.testing.assert_array_equal(processor.output_buffers[0], result)
        self.assertIs(processor.output_buffers[0].dtype, np.dtype(np.float32))

    def test_every_other_result_rounds_to_the_same_float32_as_before(self):
        rng = np.random.default_rng(11)
        doubles = rng.uniform(-1e3, 1e3, 3)
        for result in (doubles, doubles.tolist(), doubles.astype(np.float64), [1, 2, 3]):
            with self.subTest(kind=type(result).__name__):
                processor = self._processor(lambda action, result=result: result)
                processor.compute([np.zeros(3, np.float32)])
                np.testing.assert_array_equal(
                    processor.output_buffers[0].view(np.uint32),
                    np.asarray(np.asarray(result, dtype=np.float64), dtype=np.float32).view(np.uint32))

    def test_a_non_finite_result_is_refused_by_its_place(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            for result in (np.array([0.0, value, 0.0], np.float32), [0.0, value, 0.0],
                           np.array([0.0, value, 0.0]), np.array([0.0, value, 0.0], np.float64),
                           np.array([0.0, 9.0, value, 9.0, 0.0, 9.0], np.float32)[::2]):
                with self.subTest(value=value, kind=type(result).__name__), \
                        self.assertRaisesRegex(ValueError, r"run result\[1\] must be finite"):
                    self._processor(lambda action, result=result: result).compute([np.zeros(3, np.float32)])
