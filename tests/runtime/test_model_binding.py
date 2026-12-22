"""Model nodes run on the buffers a session binds once: written in, run, read out, each array
checked for NaN / inf exactly once, and nothing else on the path."""

import unittest

import numpy as np

from botlab._runtime import _checks, _tape
from tests.runtime.test_processors_model import TestModelProcessorFakes, _FakeNodeArg, _FakeSession

NONFINITE = [float("nan"), float("inf"), float("-inf")]


def _roll(names, feeds):
    obs, state = feeds["obs"].ravel(), feeds["state"].ravel()
    return [obs + state, obs + state]


def _memory_session(output_fn=_roll):
    return _FakeSession(
        inputs=[_FakeNodeArg("obs", [1, 2]), _FakeNodeArg("state", [2])],
        outputs=[_FakeNodeArg("out", [1, 2]), _FakeNodeArg("next_state", [2])],
        output_fn=output_fn,
    )


class BoundInferenceTest(TestModelProcessorFakes):
    def test_binds_once_and_writes_the_input_into_the_resident_buffer(self):
        session = _FakeSession(
            inputs=[_FakeNodeArg("obs", [1, 3]), _FakeNodeArg("scale", [1])],
            outputs=[_FakeNodeArg("out", [1, 3])],
            output_fn=lambda names, feeds: [feeds["obs"] * feeds["scale"]],
        )
        processor = self.init_processor(session, [3], constants=[{"name": "scale", "values": [2.0]}])
        bound = []
        original = session.bind

        def bind(shapes):
            bound.append(dict(shapes))
            return original(shapes)

        session.bind = bind
        for step in range(5):
            processor.compute([np.full(3, step, np.float32)])
        self.assertEqual(len(bound), 1)  # once, however many steps
        self.assertEqual(bound[0], {"obs": (1, 3), "scale": (1,)})
        np.testing.assert_array_equal(processor.output_buffers[0], [8.0, 8.0, 8.0])
        self.assertEqual(len(session.runs), 5)
        self.assertEqual(session.runs[0][0], ["out"])

    def test_rebinding_after_reset_and_when_the_input_length_changes(self):
        session = _FakeSession(
            inputs=[_FakeNodeArg("obs", ["batch", 2])],
            outputs=[_FakeNodeArg("out", ["batch", 2])],
            output_fn=lambda names, feeds: [feeds["obs"] * 2.0],
        )
        processor = self.init_processor(session, [4])
        processor.compute([np.ones(4, np.float32)])
        binding = processor._binding
        processor.compute([np.ones(4, np.float32)])
        self.assertIs(processor._binding, binding)
        processor.reset()
        self.assertIsNone(processor._binding)
        processor.compute([np.ones(6, np.float32)])
        self.assertIsNot(processor._binding, binding)
        self.assertEqual(processor._binding.input_size, 6)
        np.testing.assert_array_equal(processor.output_buffers[0], np.full(6, 2.0))
        with self.assertRaises(ValueError) as ctx:
            processor.compute([np.ones(5, np.float32)])
        self.assertIn("cannot fit 5 input values", str(ctx.exception))

    def test_a_non_finite_input_is_refused_before_the_model_runs(self):
        for value in NONFINITE:
            with self.subTest(value=value):
                session = _memory_session()
                processor = self.init_processor(session, [2])
                obs = np.array([1.0, value], np.float32)
                with self.assertRaises(ValueError) as ctx:
                    processor.compute([obs])
                message = str(ctx.exception)
                self.assertIn('input "obs" is not finite at index 1', message)
                self.assertIn("model resource-", message)
                self.assertEqual(session.runs, [])
                np.testing.assert_array_equal(processor.output_buffers[0], [0.0, 0.0])

    def test_a_non_finite_recurrent_state_is_refused_before_the_model_runs(self):
        for value in NONFINITE:
            with self.subTest(value=value):
                session = _memory_session()
                processor = self.init_processor(session, [2])
                processor._recurrent_states[0].buffer[1] = value
                with self.assertRaises(ValueError) as ctx:
                    processor.compute([np.ones(2, np.float32)])
                self.assertIn('input "state" is not finite at index 1', str(ctx.exception))
                self.assertEqual(session.runs, [])
                np.testing.assert_array_equal(processor.output_buffers[0], [0.0, 0.0])

    def test_a_non_finite_output_is_refused_and_leaves_the_state_clean(self):
        for value in NONFINITE:
            with self.subTest(value=value):
                self._output_poisoned(value)

    def _output_poisoned(self, value):
        def bad(names, feeds):
            return [np.array([value, 1.0], np.float32), np.array([value, 0.0], np.float32)]

        session = _memory_session(bad)
        processor = self.init_processor(session, [2])
        with self.assertRaises(ValueError) as ctx:
            processor.compute([np.ones(2, np.float32)])
        self.assertIn('output "out" is not finite at index 0', str(ctx.exception))
        np.testing.assert_array_equal(processor.output_buffers[0], [0.0, 0.0])
        np.testing.assert_array_equal(processor._recurrent_states[0].buffer, [0.0, 0.0])
        # After the reset the state is zero and the next clean step rolls from there.
        processor.reset()
        self.assertIsNone(processor._binding)
        session._output_fn = _roll
        processor.compute([np.ones(2, np.float32)])
        np.testing.assert_array_equal(processor._recurrent_states[0].buffer, [1.0, 1.0])

    def test_a_session_without_bind_is_refused_by_name(self):
        class Plain:
            def get_inputs(self):
                return [_FakeNodeArg("obs", [1, 2])]

            def get_outputs(self):
                return [_FakeNodeArg("out", [1, 2])]

            def run(self, names, feeds):
                return [feeds["obs"]]

        processor = self.init_processor(Plain(), [2])
        with self.assertRaises(TypeError) as ctx:
            processor.compute([np.ones(2, np.float32)])
        self.assertIn("has no bind()", str(ctx.exception))

    def test_strided_buffers_are_copied_through_and_checked(self):
        class Strided(_FakeSession):
            def bind(self, shapes):
                bound = super().bind(shapes)
                transposed = np.zeros((2, 2), np.float32).T  # (2, 2), not contiguous
                bound.inputs["obs"], bound.outputs["out"] = transposed, np.zeros((2, 2), np.float32).T
                return bound

        def twice(names, feeds):
            return [feeds["obs"] * 2.0]

        session = Strided(
            inputs=[_FakeNodeArg("obs", [2, 2])], outputs=[_FakeNodeArg("out", [2, 2])],
            output_fn=twice,
        )
        processor = self.init_processor(session, [4])
        processor.compute([np.arange(4, dtype=np.float32)])
        self.assertIsNone(processor._binding.input)
        self.assertIsNone(processor._binding.output)
        np.testing.assert_array_equal(processor.output_buffers[0], [0.0, 2.0, 4.0, 6.0])
        session._output_fn = lambda names, feeds: [np.array([[1.0, np.nan], [np.inf, -np.inf]], np.float32)]
        with self.assertRaises(ValueError) as ctx:
            processor.compute([np.ones(4, np.float32)])
        self.assertIn('output "out" is not finite at index 1', str(ctx.exception))


class CompiledCheckTest(unittest.TestCase):
    def test_first_non_finite_index_with_the_compiled_loop(self):
        kernel = _tape.kernel()
        if kernel is None:
            self.skipTest("Numba is not installed")
        values = np.array([1.0, -0.0, np.inf, 2.0], np.float32)
        self.assertEqual(kernel.nonfinite(values), 2)
        self.assertEqual(kernel.nonfinite(np.array([-0.0, 5.0, 3e38], np.float32)), -1)
        self.assertEqual(kernel.nonfinite64(np.array([1.0, np.nan])), 1)
        self.assertEqual(kernel.nonfinite64(np.array([-0.0, 1.0])), -1)
        self.assertIs(_checks.nonfinite(), kernel.nonfinite)

    def test_first_non_finite_index_with_numpy(self):
        original = _tape.kernel
        _tape.kernel = lambda: None
        try:
            check, check64 = _checks.nonfinite(), _checks.nonfinite(np.float64)
        finally:
            _tape.kernel = original
        self.assertEqual(check(np.array([1.0, -0.0, -np.inf], np.float32)), 2)
        self.assertEqual(check(np.array([-0.0, 0.0, 3e38], np.float32)), -1)
        self.assertEqual(check64(np.array([np.nan])), 0)
        self.assertEqual(check64(np.array([np.zeros((2, 1)).T * 0]).ravel()), -1)


if __name__ == "__main__":
    unittest.main()


class ModelCopiesTest(unittest.TestCase):
    """The compiled copies in and out of a session's buffers refuse what is not finite before
    writing anything, and the NumPy ones answer the same."""

    def _copies(self):
        kernel = _tape.kernel()
        if kernel is None:
            self.skipTest("Numba is not installed")
        compiled = _checks.model_io()
        original = _tape.kernel
        _tape.kernel = lambda: None
        try:
            return compiled, _checks.model_io()
        finally:
            _tape.kernel = original

    def test_feed_and_drain_refuse_nan_and_infinities_before_writing(self):
        (feed, drain), (numpy_feed, numpy_drain) = self._copies()
        untouched = np.full(3, 7.0, np.float32), np.full(2, 7.0, np.float32)
        for value in NONFINITE:
            for bad_input, expected in ((np.array([1.0, value, -0.0], np.float32), 2),
                                        (np.array([value, 0.0, 1.0], np.float32), 1)):
                for copy in (feed, numpy_feed, drain, numpy_drain):
                    with self.subTest(value=value, copy=copy):
                        place, state_place = untouched[0].copy(), untouched[1].copy()
                        self.assertEqual(copy(bad_input, place, np.zeros(2, np.float32), state_place), expected)
                        np.testing.assert_array_equal(place, untouched[0])  # nothing was written
                        np.testing.assert_array_equal(state_place, untouched[1])
            for bad_state in (np.array([value, 0.0], np.float32), np.array([0.0, value], np.float32)):
                for copy in (feed, numpy_feed, drain, numpy_drain):
                    with self.subTest(value=value, state=bad_state, copy=copy):
                        place, state_place = untouched[0].copy(), untouched[1].copy()
                        self.assertEqual(copy(np.ones(3, np.float32), place, bad_state, state_place),
                                         (1 << 32) + int(np.flatnonzero(~np.isfinite(bad_state))[0]))
                        np.testing.assert_array_equal(place, untouched[0])
                        np.testing.assert_array_equal(state_place, untouched[1])

    def test_feed_and_drain_copy_the_bits(self):
        (feed, drain), (numpy_feed, numpy_drain) = self._copies()
        source = np.array([1.0, -0.0, 3e38, -1e-40], np.float32)
        state = np.array([-0.0, 2.5], np.float32)
        for copy in (feed, numpy_feed, drain, numpy_drain):
            place, state_place = np.zeros(4, np.float32), np.zeros(2, np.float32)
            self.assertEqual(copy(source, place, state, state_place), 0)
            np.testing.assert_array_equal(place.view(np.uint32), source.view(np.uint32))
            np.testing.assert_array_equal(state_place.view(np.uint32), state.view(np.uint32))


