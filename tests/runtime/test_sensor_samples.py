"""Physics-step sensor samples (``obs-sensor-samples``) — numpy + MuJoCo tier.

Mirrors the TS cases of ``sensorSamplesObservation.test.ts`` (the request),
``mujocoWorkerSensorSamples.test.ts`` (the recorder) and
``mujocoWorkerSensorSamples.wasm.test.ts`` (what MuJoCo puts into
``sensordata`` around ``mj_step``). One fact decides what every row means:
``sensordata`` is computed before a step integrates, so after ``mj_step``
returns it still describes the state the step started from. Expected values
are the closed-form trajectory of each scene, never copied from a run.
"""

import unittest
from types import SimpleNamespace

import mujoco
import numpy as np

from botlab._runtime._observations import _sensor_samples as ss
from botlab._runtime._physics import MujocoPhysics

DT = 0.005
GRAVITY = 9.81

# A probe falling freely at 1 m/s from 1 m, with one position, one velocity and one
# acceleration sensor.
FREE_FALL_XML = f"""<mujoco model="sensor-samples-wasm">
  <option timestep="{DT}" gravity="0 0 -{GRAVITY}"/>
  <worldbody>
    <body name="probe" pos="0 0 1">
      <freejoint/>
      <geom type="sphere" size="0.05" mass="1"/>
      <site name="imu" pos="0 0 0"/>
    </body>
  </worldbody>
  <sensor>
    <framepos name="pos" objtype="site" objname="imu"/>
    <velocimeter name="vel" site="imu"/>
    <accelerometer name="acc" site="imu"/>
  </sensor>
</mujoco>"""

# A link spinning at 1 rad/s on a damped hinge, without gravity. Its acceleration is not
# constant: it follows the angular velocity of whichever state produced it.
DAMPED_HINGE_XML = f"""<mujoco model="sensor-samples-wasm-hinge">
  <option timestep="{DT}" gravity="0 0 0"/>
  <worldbody>
    <body name="link" pos="0 0 1">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="2"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.05" mass="1"/>
      <site name="tip" pos="0.5 0 0"/>
    </body>
  </worldbody>
  <sensor>
    <accelerometer name="acc" site="tip"/>
    <jointvel name="jvel" joint="hinge"/>
  </sensor>
</mujoco>"""

# "gyro\0r1_gyro\0touch\0" as MuJoCo's name table: two three-axis sensors and a one-axis one,
# the second gyro belonging to a robot composed under the ``r1_`` namespace.
NAMES_XML = """<mujoco>
  <worldbody>
    <body name="probe"><freejoint/><geom type="sphere" size="0.05"/><site name="imu"/></body>
    <body name="r1_probe" pos="1 0 0"><freejoint/><geom type="sphere" size="0.05"/><site name="r1_imu"/></body>
  </worldbody>
  <sensor>
    <gyro name="gyro" site="imu"/>
    <gyro name="r1_gyro" site="r1_imu"/>
    <touch name="touch" site="imu"/>
  </sensor>
</mujoco>"""


def compile_scene(xml):
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def request(model, name):
    sensor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    address = int(model.sensor_adr[sensor])
    dimension = int(model.sensor_dim[sensor])
    if sensor < 0 or address < 0 or dimension < 1:
        raise AssertionError(f'sensor "{name}" is not in the scene')
    return {"id": name, "address": address, "dimension": dimension}


def close_to(test, actual, expected, digits):
    test.assertEqual(len(actual), len(expected))
    for index, (value, target) in enumerate(zip(actual, expected, strict=True)):
        test.assertAlmostEqual(float(value), target, places=digits, msg=f"value {index}")


def sampling_physics(xml, requests, substeps=4):
    """A physics adapter over ``xml`` with the sensor sample requests declared the way
    a plan registration declares them."""
    model, data = compile_scene(xml)
    physics = MujocoPhysics(model, data, mujoco)
    nodes = [
        {
            "id": key, "type": "obs-sensor-samples",
            "data": {"target": target, "size": size, "substeps": substeps, "dim": substeps * size},
        }
        for key, target, size in requests
    ]
    physics.declare_scans([("", "probe", nodes)], substeps)
    return physics


class SensorSampleRequestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _data = compile_scene(NAMES_XML)

    def sample(self, data, name_prefix=""):
        return ss.sensor_sample_request("rows", data, self.model, name_prefix)

    def test_turns_a_sampling_node_into_the_slice_of_sensordata_the_worker_records(self):
        self.assertEqual(
            self.sample({"target": "gyro", "size": 3, "substeps": 4, "dim": 12}),
            {"id": "rows", "address": 0, "dimension": 3},
        )
        self.assertEqual(ss.SENSOR_SAMPLES_NODE_TYPE, "obs-sensor-samples")

    def test_resolves_the_sensor_name_the_way_sensor_data_does(self):
        # Inside a robot's namespace the plain name is that robot's own sensor...
        self.assertEqual(self.sample({"target": "gyro", "size": 3}, "r1_"), {"id": "rows", "address": 3, "dimension": 3})
        # ...and the scene-wide name still reaches the same sensor from anywhere.
        self.assertEqual(self.sample({"target": "r1_gyro", "size": 3}), {"id": "rows", "address": 3, "dimension": 3})
        self.assertEqual(self.sample({"target": "r1_gyro", "size": 3}, "r1_"), {"id": "rows", "address": 3, "dimension": 3})
        # Digits are an index.
        self.assertEqual(self.sample({"target": "2", "size": 1}), {"id": "rows", "address": 6, "dimension": 1})

    def test_names_the_sensor_it_could_not_find_and_never_reads_a_made_up_slice(self):
        with self.assertRaisesRegex(ValueError, 'sensor "accel" was not found \\(robot namespace "r1_"\\)'):
            self.sample({"target": "accel", "size": 3}, "r1_")
        with self.assertRaisesRegex(ValueError, "sensor index 9 is out of bounds \\(count 3\\)"):
            self.sample({"target": "9", "size": 1})

    def test_refuses_a_row_width_other_than_the_sensors_own_instead_of_truncating_or_padding(self):
        with self.assertRaisesRegex(
            ValueError, 'node "rows" declares size 4, but MJCF sensor "gyro" has 3 values'
        ):
            self.sample({"target": "gyro", "size": 4})
        with self.assertRaisesRegex(
            ValueError, 'node "rows" declares size 3, but MJCF sensor "touch" has 1 values'
        ):
            self.sample({"target": "touch", "size": 3})

    def test_refuses_an_incomplete_node(self):
        for data, message in (
            ({"size": 3}, 'node "rows" needs the name of the MJCF sensor it samples'),
            ({"target": "  ", "size": 3}, 'node "rows" needs the name of the MJCF sensor it samples'),
            ({"target": "gyro"}, 'node "rows" size must be a positive integer'),
            ({"target": "gyro", "size": 0}, 'node "rows" size must be a positive integer'),
            ({"target": "gyro", "size": 1.5}, 'node "rows" size must be a positive integer'),
            ({"target": "gyro", "size": "3"}, 'node "rows" size must be a positive integer'),
        ):
            with self.subTest(data=data):
                with self.assertRaises(ValueError) as ctx:
                    self.sample(data)
                self.assertEqual(str(ctx.exception), f"[sensorSamples] {message}")

    def test_refuses_a_sensor_whose_address_does_not_exist(self):
        model, _data = compile_scene(NAMES_XML)
        model.sensor_adr[0] = -1
        with self.assertRaisesRegex(ValueError, 'node "rows" sensor "gyro" has no valid data address'):
            ss.sensor_sample_request("rows", {"target": "gyro", "size": 3}, model)


class CountedData:
    """A data handle that counts how often ``sensordata`` is read."""

    def __init__(self, sensordata):
        self._sensordata = np.asarray(sensordata, dtype=np.float64)
        self.reads = 0

    @property
    def sensordata(self):
        self.reads += 1
        return self._sensordata


class PrepareSamplerTest(unittest.TestCase):
    def test_records_nothing_and_does_not_read_the_sensor_data_when_nothing_is_requested(self):
        data = CountedData([9, 9, 9])
        self.assertIsNone(ss.prepare_sensor_sampler(data, None, 4, 0, DT))
        self.assertIsNone(ss.prepare_sensor_sampler(data, [], 4, 0, DT))
        self.assertEqual(data.reads, 0)

    def test_takes_one_view_of_the_sensor_data_for_the_whole_tick(self):
        data = CountedData([1, 2, 3, 4])
        sampler = ss.prepare_sensor_sampler(
            data, [{"id": "gyro", "address": 1, "dimension": 3}, {"id": "touch", "address": 0, "dimension": 1}],
            6, 0, DT,
        )
        for step in range(6):
            sampler.record(step)
        sampler.finish()
        self.assertEqual(data.reads, 1)

    def test_stamps_each_row_with_the_time_of_the_state_it_describes_a_timestep_behind_data_time(self):
        sampler = ss.prepare_sensor_sampler(
            SimpleNamespace(sensordata=np.zeros(4)), [{"id": "gyro", "address": 1, "dimension": 3}], 4, 2, DT
        )
        times = sampler.finish()["gyro"]["times"]
        # Row k is what mj_step number k computed from the state at the tick's start plus k steps.
        np.testing.assert_array_equal(times, [2, 2 + DT, 2 + 2 * DT, 2 + 3 * DT])
        # Never the clock as it stood after that step returned.
        self.assertNotAlmostEqual(float(times[3]), 2 + 4 * DT, places=12)

    def test_records_one_row_per_physics_substep_and_per_request_the_oldest_row_first(self):
        # sensordata as it stands after each mj_step: the substep index in slots 0..2 and -1 in
        # slot 3. `gyro` reads slots 1..3, `touch` slot 0.
        readings = [
            np.array([0.25, 0.5, 0.75, -1.0]), np.array([1.25, 1.75, 2.75, -1.0]),
            np.array([2.25, 3.75, 4.75, -1.0]), np.array([3.25, 5.75, 6.75, -1.0]),
        ]
        data = SimpleNamespace(sensordata=readings[0].copy())
        sampler = ss.prepare_sensor_sampler(
            data, [{"id": "gyro", "address": 1, "dimension": 3}, {"id": "touch", "address": 0, "dimension": 1}],
            4, 0, DT,
        )
        for step in range(4):
            data.sensordata[:] = readings[step]
            sampler.record(step)
        samples = sampler.finish()
        self.assertEqual(samples["gyro"]["values"].tolist(), [0.5, 0.75, -1.0, 1.75, 2.75, -1.0, 3.75, 4.75, -1.0, 5.75, 6.75, -1.0])
        self.assertEqual(samples["touch"]["values"].tolist(), [0.25, 1.25, 2.25, 3.25])
        self.assertEqual(samples["gyro"]["values"].dtype, np.float32)
        self.assertEqual(samples["gyro"]["times"].dtype, np.float64)
        # Each request owns its arrays: one buffer cannot stand for two requests.
        self.assertIsNot(samples["touch"]["times"], samples["gyro"]["times"])
        self.assertFalse(np.shares_memory(samples["touch"]["times"], samples["gyro"]["times"]))
        np.testing.assert_array_equal(samples["gyro"]["times"], [0, DT, 2 * DT, 3 * DT])

    def test_narrows_the_double_readings_to_float32_with_the_nearest_rounding(self):
        sampler = ss.prepare_sensor_sampler(
            SimpleNamespace(sensordata=np.array([0.1, 0.3])), [{"id": "probe", "address": 0, "dimension": 2}],
            1, 0, DT,
        )
        # Only the clock moves in this scene: the readings are the ones it started with.
        sampler.record(0)
        probe = sampler.finish()["probe"]["values"]
        np.testing.assert_array_equal(probe, np.array([0.1, 0.3], dtype=np.float32))
        self.assertNotEqual(float(probe[0]), 0.1)

    def test_rejects_a_bad_request_before_any_physics_runs(self):
        gyro = {"id": "gyro", "address": 1, "dimension": 3}
        cases = [
            ([dict(gyro), dict(gyro)], 'duplicate sensor sample id "gyro"'),
            ([{"id": "", "address": 0, "dimension": 1}], "sensor sample request needs an id"),
            ([{"id": "far", "address": 3, "dimension": 2}], 'sensor sample "far" reads sensordata\\[3:5\\], which exceeds its length 4'),
            ([{"id": "none", "address": 0, "dimension": 0}], 'sensor sample "none" dimension 0 is not a positive integer'),
            ([{"id": "back", "address": -1, "dimension": 1}], 'sensor sample "back" address -1 is not a non-negative integer'),
            ([{"id": "half", "address": 1.5, "dimension": 1}], 'sensor sample "half" address 1.5 is not a non-negative integer'),
            ([{"id": "wide", "address": 0, "dimension": "3"}], 'sensor sample "wide" dimension 3 is not a positive integer'),
            ([{"id": "bool", "address": True, "dimension": 1}], 'sensor sample "bool" address True is not a non-negative integer'),
        ]
        for requests, message in cases:
            with self.subTest(requests=requests):
                data = SimpleNamespace(sensordata=np.array([1.0, 2.0, 3.0, 4.0]))
                with self.assertRaisesRegex(ValueError, message):
                    ss.prepare_sensor_sampler(data, requests, 2, 0, DT)


class FreeFallSamplesTest(unittest.TestCase):
    """A probe in free fall through the physics adapter."""

    Z0 = 1
    V0 = -1

    @classmethod
    def velocity_at(cls, k):
        # Semi-implicit Euler: v_(k+1) = v_k - g dt, then z_(k+1) = z_k + v_(k+1) dt.
        return cls.V0 - GRAVITY * k * DT

    @classmethod
    def height_at(cls, k):
        return cls.Z0 + DT * (k * cls.V0 - (GRAVITY * DT * k * (k + 1)) / 2)

    def setUp(self):
        self.physics = sampling_physics(
            FREE_FALL_XML, [("pos", "pos", 3), ("vel", "vel", 3), ("acc", "acc", 3)], substeps=4
        )
        self.data = self.physics.data
        # Every case starts from the same drop: the cases before it moved the probe.
        self.physics.reset()
        self.data.qvel[2] = self.V0
        mujoco.mj_forward(self.physics.model, self.data)
        self.physics._scans.reset(self.physics.model, self.data)

    def rows(self, key):
        return self.physics.sensor_samples(key)

    def tick(self, steps=4):
        self.physics.step_substeps(steps)

    def test_reset_primes_every_row_with_the_reading_of_the_current_state(self):
        # Before any physics step of this episode there is no row to read: every row holds
        # the reading of the state the reset's mj_forward left in the snapshot.
        np.testing.assert_array_equal(
            self.rows("vel"), np.tile(self.data.sensordata[3:6].astype(np.float32), 4)
        )
        np.testing.assert_array_equal(
            self.rows("pos"), np.tile(self.data.sensordata[0:3].astype(np.float32), 4)
        )
        self.assertEqual(self.rows("vel").dtype, np.float32)
        self.assertEqual(self.rows("vel").shape, (12,))

    def test_stamps_nothing_it_cannot_know_and_reads_what_the_step_started_from(self):
        self.tick()
        heights = [float(self.rows("pos")[row * 3 + 2]) for row in range(4)]

        # The trajectory of the states the four steps started from.
        close_to(self, heights, [self.height_at(k) for k in range(4)], 6)
        # Read after integrating instead, every row would sit one step further along.
        self.assertGreater(abs(heights[0] - self.height_at(1)), 4e-3)
        self.assertNotAlmostEqual(heights[3], self.height_at(4), places=4)
        # The rows run oldest first: the last one is the reading just before the tick ended.
        self.assertLess(heights[3], heights[0])

    def test_reads_the_velocity_sensor_the_same_way_so_every_row_is_one_consistent_state(self):
        self.tick()
        close_to(
            self,
            [float(self.rows("vel")[row * 3 + 2]) for row in range(4)],
            [self.velocity_at(k) for k in range(4)],
            6,
        )

    def test_reads_an_acceleration_sensor_too_a_falling_body_measures_no_specific_force(self):
        self.tick(2)
        close_to(self, self.rows("acc"), [0, 0, 0, 0, 0, 0], 6)

    def test_ends_on_the_reading_the_snapshot_of_the_same_step_still_carries(self):
        self.tick()
        last = 3
        # `sensor_data` reads the snapshot. The last sampled row is that same reading, not a
        # newer one.
        np.testing.assert_array_equal(
            self.rows("pos")[last * 3 : last * 3 + 3], self.data.sensordata[0:3].astype(np.float32)
        )
        np.testing.assert_array_equal(
            self.rows("vel")[last * 3 : last * 3 + 3], self.data.sensordata[3:6].astype(np.float32)
        )

    def test_picks_the_next_tick_up_exactly_where_the_previous_one_stopped(self):
        self.tick()
        first = self.rows("pos").copy()
        self.tick()
        second = self.rows("pos")

        # No gap and no repeat: tick 1 covers steps 0..3, tick 2 covers steps 4..7.
        self.assertAlmostEqual(float(first[3 * 3 + 2]), self.height_at(3), places=6)
        self.assertAlmostEqual(float(second[0 * 3 + 2]), self.height_at(4), places=6)

    def test_a_tick_that_stepped_another_number_of_physics_steps_reports_that_many_rows(self):
        # The rows are what the tick produced; a width the plan did not declare is caught
        # where the plan reads it, never padded or truncated here.
        self.tick(2)
        rows = self.rows("vel")
        self.assertEqual(rows.shape, (6,))
        close_to(self, rows, [value for k in range(2) for value in (0, 0, self.velocity_at(k))], 6)


class DampedHingeSamplesTest(unittest.TestCase):
    def setUp(self):
        self.physics = sampling_physics(DAMPED_HINGE_XML, [("acc", "acc", 3), ("jvel", "jvel", 1)])
        self.data = self.physics.data
        self.physics.reset()
        self.data.qvel[0] = 1
        mujoco.mj_forward(self.physics.model, self.data)
        self.physics._scans.reset(self.physics.model, self.data)

    def test_reads_the_acceleration_that_the_angular_velocity_of_the_same_row_produces(self):
        self.physics.step_substeps(4)
        velocity = self.physics.sensor_samples("jvel")
        # The z axis of the accelerometer at the link's tip is the tangential part: lever
        # arm times angular acceleration.
        tangential = self.physics.sensor_samples("acc").reshape(4, 3)[:, 2]

        # The link is slowing down, so the states behind the rows really differ.
        for row in range(1, 4):
            self.assertLess(float(velocity[row]), float(velocity[row - 1]))

        # Angular acceleration is proportional to the angular velocity of its own state, so
        # tangential acceleration over angular velocity is one number for every row.
        ratio = float(tangential[0]) / float(velocity[0])
        for row in range(4):
            self.assertAlmostEqual(float(tangential[row]) / float(velocity[row]) / ratio, 1, places=5)
        # Against the velocity of the next row it is not: the link loses a tenth of its speed
        # per step.
        for row in range(3):
            self.assertGreater(abs(float(tangential[row]) / float(velocity[row + 1]) / ratio - 1), 0.05)


class PrimingFailureTest(unittest.TestCase):
    def test_a_non_finite_current_reading_cannot_start_the_rows(self):
        physics = sampling_physics(FREE_FALL_XML, [("vel", "vel", 3)])
        physics.reset()
        physics.data.sensordata[3:6] = np.nan
        with self.assertRaisesRegex(
            ValueError,
            'Sensor samples for node "vel" cannot start: the current sensor reading is not finite',
        ):
            physics._scans.reset(physics.model, physics.data)


if __name__ == "__main__":
    unittest.main()
