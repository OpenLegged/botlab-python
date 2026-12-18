"""Signal sampling processors (proc-sample-hold, proc-signal-dropout) — numpy tier.

Mirrors the TS cases of SignalSamplingProcessors.test.ts plus the contract
that matters for plans mixing the noise family: ``proc-signal-dropout`` draws
from the very generator ``proc-signal-noise`` uses, one uniform per element
per step, so the same seed walks the same stream in both runtimes. Expected
values are computed from a spelled-out LCG, never copied from a run.
"""

import unittest

import numpy as np

from botlab._runtime import _executor  # noqa: E402
from botlab._runtime._processors import _math, _signal_sampling, build_registry  # noqa: E402


def f32(*values):
    return np.array(values, dtype=np.float32)


def init_processor(cls, config, input_dims):
    processor = cls()
    processor.init(config, input_dims)
    return processor


def run(processor, steps):
    outputs = []
    for values in steps:
        processor.compute([f32(*values)])
        outputs.append([float(value) for value in processor.output_buffers[0]])
    return outputs


def reference_uniforms(seed, count):
    """The noise-family stream, spelled out so a reordered or skipped draw shows up."""
    state = seed
    values = []
    for _ in range(count):
        state = (1664525 * state + 1013904223) % 2**32
        values.append(state / 2**32)
    return values


class SampleHoldProcessorTest(unittest.TestCase):
    def test_samples_on_step_0_and_every_steps_holding_in_between(self):
        processor = init_processor(_signal_sampling.SampleHoldProcessor, {"every": 3}, [2])
        # Seven steps at every=3 end on a hold: a divisible length would not show it.
        self.assertEqual(
            run(processor, [
                [1, -1], [2, -2], [3, -3], [4, -4], [5, -5], [6, -6], [7, -7],
            ]),
            [
                [1, -1], [1, -1], [1, -1],
                [4, -4], [4, -4], [4, -4],
                [7, -7],
            ],
        )
        self.assertEqual(processor.output_buffers[0].dtype, np.float32)

    def test_passes_through_on_every_step_when_every_is_one(self):
        processor = init_processor(_signal_sampling.SampleHoldProcessor, {"every": 1}, [1])
        self.assertEqual(run(processor, [[3], [4], [5]]), [[3], [4], [5]])

    def test_restart_at_step_0_after_reset(self):
        processor = init_processor(_signal_sampling.SampleHoldProcessor, {"every": 4}, [1])
        self.assertEqual(run(processor, [[10], [20], [30]]), [[10], [10], [10]])
        processor.reset()
        np.testing.assert_array_equal(processor.output_buffers[0], [0])
        self.assertEqual(run(processor, [[40], [50]]), [[40], [40]])

    def test_rejects_anything_but_a_positive_integer_every_and_exactly_one_input(self):
        for every in (None, 0, -1, 2.5, "3", True):
            with self.subTest(every=every):
                with self.assertRaises(ValueError) as ctx:
                    _signal_sampling.SampleHoldProcessor().init({"every": every}, [1])
                self.assertIn("[SampleHoldProcessor] every must be a positive integer", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            _signal_sampling.SampleHoldProcessor().init({"every": 2}, [1, 1])
        self.assertIn("requires exactly one input", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            _signal_sampling.SampleHoldProcessor().init({"every": 2}, [])
        self.assertIn("inputDims[0] is required", str(ctx.exception))

    def test_hold_does_not_mask_a_non_finite_source_or_a_resized_input(self):
        processor = init_processor(_signal_sampling.SampleHoldProcessor, {"every": 5}, [2])
        processor.compute([f32(1, 2)])
        self.assertEqual(list(processor.output_buffers[0]), [1, 2])
        # Step 1 is a hold, so the source is not copied — it is still validated.
        with self.assertRaises(ValueError) as ctx:
            processor.compute([f32(float("nan"), 2)])
        self.assertIn("[SampleHoldProcessor] input[0] must be finite", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            processor.compute([f32(1)])
        self.assertIn("input dimensions changed after init", str(ctx.exception))
        # A rejected compute advances nothing: the next one is still the hold.
        self.assertEqual(list(processor.output_buffers[0]), [1, 2])
        processor.compute([f32(7, 8)])
        self.assertEqual(list(processor.output_buffers[0]), [1, 2])

    def test_compute_never_writes_into_the_input(self):
        processor = init_processor(_signal_sampling.SampleHoldProcessor, {"every": 1}, [2])
        source = f32(1.25, -2.5)
        processor.compute([source])
        processor.output_buffers[0][:] = 0
        np.testing.assert_array_equal(source, [1.25, -2.5])


class SignalDropoutProcessorTest(unittest.TestCase):
    def test_draws_its_drop_decisions_from_the_noise_stream_and_substitutes_fill(self):
        seed, probability = 9, 0.3
        processor = init_processor(
            _signal_sampling.SignalDropoutProcessor,
            {"probability": probability, "fill": -1, "seed": seed}, [6],
        )
        # The same seed through the uniform noise processor: its sample is u * 2 - 1.
        noise = init_processor(
            _math.SignalNoiseProcessor,
            {"distribution": "uniform", "scale": 1, "bias": 0, "seed": seed}, [6],
        )
        seen = []
        for step in range(8):
            values = [value + step * 10 for value in (1, 2, 3, 4, 5, 6)]
            processor.compute([f32(*values)])
            noise.compute([np.zeros(6, dtype=np.float32)])
            dropped = [
                (float(sample) + 1) / 2 < probability
                for sample in noise.output_buffers[0]
            ]
            seen.append([float(value) for value in processor.output_buffers[0]])
            self.assertEqual(seen[step], [-1 if drop else value for value, drop in zip(values, dropped, strict=True)])
        # The trace must contain both outcomes, otherwise it pins nothing.
        flat = [value for row in seen for value in row]
        self.assertGreater(flat.count(-1), 0)
        self.assertGreater(len(flat) - flat.count(-1), 0)

    def test_matches_the_spelled_out_generator_with_a_per_element_fill_vector(self):
        fill = [0, 100]
        processor = init_processor(
            _signal_sampling.SignalDropoutProcessor,
            {"probability": 0.5, "fill": fill, "seed": 1}, [2],
        )
        source = [[1, 2], [3, 4], [5, 6], [7, 8]]
        uniforms = reference_uniforms(1, 8)
        expected = [
            [fill[index] if uniforms[step * 2 + index] < 0.5 else value
             for index, value in enumerate(values)]
            for step, values in enumerate(source)
        ]
        actual = run(processor, source)
        self.assertEqual(actual, expected)
        flat = [value for row in actual for value in row]
        self.assertGreater(flat.count(0), 0)
        self.assertGreater(flat.count(100), 0)
        self.assertGreater(len([value for value in flat if value not in (0, 100)]), 0)

    def test_never_drops_at_probability_0_and_always_fills_at_probability_1(self):
        none = init_processor(
            _signal_sampling.SignalDropoutProcessor,
            {"probability": 0, "fill": -1, "seed": 5}, [3],
        )
        self.assertEqual(run(none, [[1, 2, 3], [4, 5, 6]]), [[1, 2, 3], [4, 5, 6]])
        every = init_processor(
            _signal_sampling.SignalDropoutProcessor,
            {"probability": 1, "fill": -1, "seed": 5}, [3],
        )
        self.assertEqual(run(every, [[1, 2, 3], [4, 5, 6]]), [[-1, -1, -1], [-1, -1, -1]])

    def test_replays_the_same_drop_pattern_after_reset(self):
        processor = init_processor(
            _signal_sampling.SignalDropoutProcessor,
            {"probability": 0.4, "fill": 0, "seed": 23}, [5],
        )
        steps = [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]]
        first = run(processor, steps)
        self.assertNotEqual(first[1], [6, 7, 8, 9, 10])
        processor.reset()
        np.testing.assert_array_equal(processor.output_buffers[0], [0, 0, 0, 0, 0])
        self.assertEqual(run(processor, steps), first)

    def test_rejects_malformed_config_without_coercing_it(self):
        valid = {"probability": 0.2, "fill": 0, "seed": 3}
        for probability in (None, -0.1, 1.5, float("nan"), "0.2", True):
            with self.subTest(probability=probability):
                with self.assertRaises(ValueError) as ctx:
                    _signal_sampling.SignalDropoutProcessor().init(
                        {**valid, "probability": probability}, [1]
                    )
                self.assertIn(
                    "[SignalDropoutProcessor] probability must be a finite number in [0, 1]",
                    str(ctx.exception),
                )
        for seed in (None, -1, 1.5, 2**32, "3", True):
            with self.subTest(seed=seed):
                with self.assertRaises(ValueError) as ctx:
                    _signal_sampling.SignalDropoutProcessor().init({**valid, "seed": seed}, [1])
                self.assertIn("[SignalDropoutProcessor] seed must be a uint32 integer", str(ctx.exception))
        for seed in (0, 0xFFFFFFFF):
            init_processor(_signal_sampling.SignalDropoutProcessor, {**valid, "seed": seed}, [1])
        for fill in (None, float("nan"), "0", [0], [0, float("nan")], [0, [1]], [0, 1, 2], [0, True]):
            with self.subTest(fill=fill):
                with self.assertRaises(ValueError) as ctx:
                    _signal_sampling.SignalDropoutProcessor().init(
                        {"probability": 0.2, "seed": 3, "fill": fill}, [2]
                    )
                self.assertIn("[SignalDropoutProcessor] fill must", str(ctx.exception))
        # Which of the three fill errors: a non-number, a bad number, a bad array.
        for fill, message in (
            ("0", "fill must be a finite number or a 2-value array"),
            (float("nan"), "fill must be finite"),
            ([0], "fill must contain exactly 2 finite numbers"),
        ):
            with self.assertRaises(ValueError) as ctx:
                _signal_sampling.SignalDropoutProcessor().init(
                    {"probability": 0.2, "seed": 3, "fill": fill}, [2]
                )
            self.assertIn(message, str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            _signal_sampling.SignalDropoutProcessor().init(valid, [1, 1])
        self.assertIn("requires exactly one input", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            _signal_sampling.SignalDropoutProcessor().init(valid, [])
        self.assertIn("inputDims[0] is required", str(ctx.exception))

    def test_validates_its_input_every_step_and_leaves_the_stream_where_ts_does(self):
        processor = init_processor(
            _signal_sampling.SignalDropoutProcessor,
            {"probability": 0.5, "fill": -1, "seed": 1}, [2],
        )
        uniforms = reference_uniforms(1, 3)
        with self.assertRaises(ValueError) as ctx:
            processor.compute([f32(1, float("inf"))])
        self.assertIn("[SignalDropoutProcessor] input[1] must be finite", str(ctx.exception))
        # The TS class draws as it walks the elements: the element before the
        # bad one has consumed its draw and had its output written; the bad
        # one and those after it are untouched.
        self.assertEqual(
            [float(value) for value in processor.output_buffers[0]],
            [-1 if uniforms[0] < 0.5 else 1, 0],
        )
        with self.assertRaises(ValueError) as ctx:
            processor.compute([f32(1)])
        self.assertIn("input dimensions changed after init", str(ctx.exception))
        # The next compute carries on at the second draw of the stream.
        processor.compute([f32(3, 4)])
        self.assertEqual(
            [float(value) for value in processor.output_buffers[0]],
            [-1 if uniforms[1] < 0.5 else 3, -1 if uniforms[2] < 0.5 else 4],
        )

    def test_fill_is_narrowed_to_float32_like_a_float32array_store(self):
        processor = init_processor(
            _signal_sampling.SignalDropoutProcessor,
            {"probability": 1, "fill": 0.1, "seed": 3}, [1],
        )
        processor.compute([f32(5)])
        self.assertEqual(processor.output_buffers[0].dtype, np.float32)
        self.assertEqual(float(processor.output_buffers[0][0]), float(np.float32(0.1)))
        # The kept values are the float32 inputs themselves, exactly.
        kept = init_processor(
            _signal_sampling.SignalDropoutProcessor,
            {"probability": 0, "fill": 0.1, "seed": 3}, [2],
        )
        source = f32(1.1, -2.2)
        kept.compute([source])
        np.testing.assert_array_equal(kept.output_buffers[0].view(np.uint32), source.view(np.uint32))


class RegistryTest(unittest.TestCase):
    def test_registry_covers_the_sampling_node_types(self):
        registry = build_registry()
        self.assertIs(registry["proc-sample-hold"], _signal_sampling.SampleHoldProcessor)
        self.assertIs(registry["proc-signal-dropout"], _signal_sampling.SignalDropoutProcessor)
        self.assertEqual(_signal_sampling.REGISTRY, {
            "proc-sample-hold": _signal_sampling.SampleHoldProcessor,
            "proc-signal-dropout": _signal_sampling.SignalDropoutProcessor,
        })


class SteppingSource:
    """A plan source whose value is the number of computes so far plus one."""

    def __init__(self):
        self.output_buffers = []
        self.steps = 0

    def init(self, config, input_dims):
        self.output_buffers = [f32(0)]
        self.steps = 0

    def reset(self):
        self.steps = 0

    def compute(self, inputs):
        self.steps += 1
        self.output_buffers[0] = f32(self.steps)


class Sink:
    def __init__(self):
        self.output_buffers = []
        self.received = None

    def init(self, config, input_dims):
        pass

    def compute(self, inputs):
        self.received = [np.array(values) for values in inputs]


def sampling_executor():
    registry = dict(_signal_sampling.REGISTRY)
    registry["obs-constant"] = SteppingSource
    registry["out-scope"] = Sink
    executor = _executor.PlanExecutor(registry)
    executor.compile(
        [
            {"id": "source", "type": "obs-constant", "data": {}},
            {"id": "hold", "type": "proc-sample-hold", "data": {"every": 3}},
            {
                "id": "drop", "type": "proc-signal-dropout",
                "data": {"probability": 0.5, "fill": -1, "seed": 1},
            },
            {"id": "sink", "type": "out-scope", "data": {}},
        ],
        [
            {"id": "e1", "source": "source", "target": "hold"},
            {"id": "e2", "source": "hold", "target": "drop"},
            {"id": "e3", "source": "drop", "target": "sink"},
        ],
    )
    return executor


class ExecutorIntegrationTest(unittest.TestCase):
    def test_sampling_processors_run_inside_plan_executor(self):
        executor = sampling_executor()
        self.addCleanup(executor.dispose)
        sink = executor.get_processor("sink")
        hold = executor.get_processor("hold")
        drop = executor.get_processor("drop")
        self.assertIsInstance(hold, _signal_sampling.SampleHoldProcessor)
        self.assertIsInstance(drop, _signal_sampling.SignalDropoutProcessor)
        uniforms = reference_uniforms(1, 7)

        def expected(step):
            held = 3 * (step // 3) + 1
            return [-1 if uniforms[step] < 0.5 else held]

        for step in range(7):
            executor.step()
            self.assertEqual(list(hold.output_buffers[0]), [3 * (step // 3) + 1])
            self.assertEqual([float(value) for value in sink.received[0]], expected(step))

    def test_executor_reset_restarts_the_cadence_and_the_stream(self):
        executor = sampling_executor()
        self.addCleanup(executor.dispose)
        sink = executor.get_processor("sink")
        first = []
        for _ in range(4):
            executor.step()
            first.append(float(sink.received[0][0]))
        executor.reset()
        np.testing.assert_array_equal(executor.get_processor("hold").output_buffers[0], [0])
        np.testing.assert_array_equal(executor.get_processor("drop").output_buffers[0], [0])
        replay = []
        for _ in range(4):
            executor.step()
            replay.append(float(sink.received[0][0]))
        self.assertEqual(replay, first)


if __name__ == "__main__":
    unittest.main()
