"""Ray scans and sensor samples through the local runtime session — MuJoCo tier.

What the browser split between its bridge, its worker and its controller step
the native runtime does in ``LocalRuntimeSession.registerPolicyController``,
``MujocoPhysics`` and ``fill_observation``. These tests drive the real
session on real MuJoCo models and pin the contract the TS side documents:
the width written into ``obs-sensor-samples`` at registration, the
registration-time refusals, the first control step reading the reset state,
one row per physics substep a timestep behind the clock, a sweep's segments
and their times, the restart on reset and on resume, and the per-controller
namespace of a robot group. Expected values are worked out from the scene
coordinates and the closed-form free fall, never copied from a run.
"""

import re
import tempfile
import threading
import time
import unittest
from pathlib import Path

import mujoco
import numpy as np

from botlab._runtime import _compose, _host_runtime
from botlab._runtime import _observations as obs
from botlab._runtime._physics import MujocoPhysics
from tests.conftest import write_motion_npz
from tests.runtime.test_host_runtime import FakeDisplay

DT = 0.005
GRAVITY = 9.81

# A free probe with a vertical hinge: the motor's torque turns the arm about z and
# leaves the fall untouched, so the velocimeter reads the closed-form vertical velocity.
PROBE_XML = f"""<mujoco>
  <option timestep="{DT}" gravity="0 0 -{GRAVITY}"/>
  <worldbody>
    <geom name="floor" type="plane" size="10 10 0.1"/>
    <geom name="wall" type="box" pos="2.5 0 0.5" size="0.5 3 0.5"/>
    <body name="probe" pos="0 0 1">
      <freejoint name="root"/>
      <geom name="shell" type="sphere" size="0.05" mass="1"/>
      <site name="imu"/>
      <body name="arm">
        <joint name="hinge" type="hinge" axis="0 0 1"/>
        <geom name="arm_geom" type="capsule" fromto="0.1 0 0 0.3 0 0" size="0.02" mass="0.1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="hinge_motor" joint="hinge"/>
  </actuator>
  <sensor>
    <velocimeter name="vel" site="imu"/>
  </sensor>
</mujoco>"""

# A fixed mount with a wall face 2 m ahead, an arm link on the +x ray's path and the floor
# 1 m below. The mount sits at the origin 1 m up: from a mount offset 0.1 m ahead, the arm's
# capsule surface is at x = 0.18 and the wall face at x = 2.
MOUNT_XML = f"""<mujoco>
  <option timestep="{DT}"/>
  <worldbody>
    <geom name="floor" type="plane" size="10 10 0.1"/>
    <geom name="wall_px" type="box" pos="2.5 0 0.5" size="0.5 3 0.5"/>
    <body name="mount" pos="0 0 1">
      <geom name="shell" type="sphere" size="0.05"/>
      <body name="arm" pos="0.2 0 0">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <geom name="arm_geom" type="capsule" fromto="0 0 0 0.2 0 0" size="0.02" mass="0.1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="hinge_motor" joint="hinge"/>
  </actuator>
</mujoco>"""

FLOATING_ROBOT = {"id": "probe", "kind": "robot", "config": {"actionDimension": 1, "jointQposOffset": 7, "jointQvelOffset": 6}}
FIXED_ROBOT = {"id": "mount", "kind": "robot", "config": {"actionDimension": 1, "jointQposOffset": 0, "jointQvelOffset": 0}}

# +x, straight down, straight up from the mount offset.
RAYS = [(1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 0.0, 1.0)]
WALL_RANGE = 1.9
ARM_RANGE = 0.08
FLOOR_RANGE = 1.0
MAX_DISTANCE = 5.0

RAW_OUTPUT = {
    "policyActionNodeId": "action", "kind": "raw", "controlNodeId": "pick", "controlOutputSlot": 0,
}
ZERO_OUTPUT = {**RAW_OUTPUT, "controlNodeId": "zero"}


def physics_over(xml, robot):
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return MujocoPhysics(model, data, mujoco, resources=[dict(robot)])


def scan_plan(
    robot_id, *, rays=RAYS, sweep_steps=1, exclude_tree="mount", node_id="scan",
    body="mount", offset=(0.1, 0.0, 0.0), max_distance=MAX_DISTANCE, with_rows=None,
):
    """A plan that reads the first range and commands zero torque with it: the control is
    one wide, like the motor, and the scene stays where the rays expect it."""
    node_data = {
        "dim": len(rays),
        "directions": [component for ray in rays for component in ray],
        "body": body, "offset": list(offset), "maxDistance": max_distance, "sweepSteps": sweep_steps,
    }
    if exclude_tree is not None:
        node_data["excludeTree"] = exclude_tree
    nodes = [
        {"id": node_id, "type": "obs-ray-scan", "data": node_data},
        {"id": "pick", "type": "proc-reorder", "data": {"indices": [0]}},
        {"id": "zero", "type": "proc-math", "data": {"operation": "affine", "scale": 0.0, "offset": 0.0}},
        {"id": "action", "type": "proc-action-hook", "data": {}},
        {"id": "sink", "type": "out-scope", "data": {}},
    ]
    edges = [
        {"id": "e1", "source": node_id, "target": "pick"},
        {"id": "e2", "source": "pick", "target": "zero"},
        {"id": "e3", "source": "zero", "target": "action"},
        {"id": "e4", "source": "action", "target": "sink"},
    ]
    if with_rows is not None:
        # A sampling node the sink reads on its second input, so it is compiled too.
        nodes.insert(0, {"id": "rows", "type": "obs-sensor-samples", "data": dict(with_rows)})
        edges.append({"id": "e5", "source": "rows", "target": "sink", "targetPort": "in-1"})
    return {"robot": robot_id, "nodes": nodes, "edges": edges, "output": dict(ZERO_OUTPUT)}


def rows_plan(target="vel", size=3, scale=0.01, **data):
    """A plan whose control is the last row's vertical velocity: one wide, like the motor.
    The hinge is vertical, so the torque turns the arm about z and leaves the fall alone."""
    return {
        "robot": "probe",
        "nodes": [
            {"id": "rows", "type": "obs-sensor-samples", "data": {"target": target, "size": size, **data}},
            {"id": "pick", "type": "proc-reorder", "data": {"indices": [4 * size - 1]}},
            {"id": "torque", "type": "proc-math", "data": {"operation": "affine", "scale": scale, "offset": 0.0}},
            {"id": "action", "type": "proc-action-hook", "data": {}},
            {"id": "sink", "type": "out-scope", "data": {}},
        ],
        "edges": [
            {"id": "e1", "source": "rows", "target": "pick"},
            {"id": "e2", "source": "pick", "target": "torque"},
            {"id": "e3", "source": "torque", "target": "action"},
            {"id": "e4", "source": "action", "target": "sink"},
        ],
        "output": {**RAW_OUTPUT, "controlNodeId": "torque"},
    }


def free_fall_velocity(step):
    """Vertical velocity of the probe at the start of physics step ``step`` (semi-implicit
    Euler from rest: v_k = -g k dt)."""
    return -GRAVITY * step * DT


def output_of(executor, node_id):
    return executor.get_processor(node_id).output_buffers[0]


def assert_times(test, actual, expected):
    """MuJoCo accumulates its clock one timestep at a time; compare to a nanosecond."""
    test.assertEqual(len(actual), len(expected))
    for value, target in zip(actual, expected, strict=True):
        test.assertAlmostEqual(value, target, places=9)


def sampling_node(session):
    return next(node for node in session._plan_nodes if node["type"] == "obs-sensor-samples")


class ScanSessionTest(unittest.TestCase):
    def make_session(self, physics, **rates):
        session = _host_runtime.LocalRuntimeSession(physics, **rates)
        self.addCleanup(session.close)
        return session


class RegistrationTest(ScanSessionTest):
    def test_registration_sizes_the_sampling_nodes_and_leaves_the_callers_plan_alone(self):
        physics = physics_over(PROBE_XML, FLOATING_ROBOT)
        session = self.make_session(physics)
        plan = rows_plan()

        session.registerPolicyController(plan)

        node = sampling_node(session)
        self.assertEqual(
            {key: node["data"][key] for key in ("target", "size", "substeps", "dim")},
            {"target": "vel", "size": 3, "substeps": 4, "dim": 12},
        )
        # The caller's plan is the SDK's own object; the count is written into the copy the
        # executor compiles, like every other injection.
        self.assertEqual(plan["nodes"][0]["data"], {"target": "vel", "size": 3})
        self.assertEqual(session._sample_substeps, 4)
        self.assertTrue(session._has_scans)
        self.assertEqual(physics._scans.sample_request_keys, ["rows"])

    def test_substeps_is_the_project_rate_and_a_node_declaring_another_count_is_refused(self):
        physics = physics_over(PROBE_XML, FLOATING_ROBOT)
        session = self.make_session(physics, control_hz=50, physics_hz=500)
        session.registerPolicyController(rows_plan())
        node = sampling_node(session)
        self.assertEqual((node["data"]["substeps"], node["data"]["dim"]), (10, 30))

        refused = rows_plan(substeps=8, dim=24)
        with self.assertRaisesRegex(
            RuntimeError,
            'node "rows" declares 8 physics substeps per control step, but this project runs 10',
        ):
            session.registerPolicyController(refused)
        # Left as it was: nothing was rewritten to make the plan fit.
        self.assertEqual(
            refused["nodes"][0]["data"], {"target": "vel", "size": 3, "substeps": 8, "dim": 24}
        )

    def test_the_rate_is_only_asked_for_when_a_plan_samples(self):
        # 1000 physics steps per control step is more than a control tick may hold; the
        # project rate only matters to a plan that samples between the steps.
        physics = physics_over(PROBE_XML, FLOATING_ROBOT)
        session = self.make_session(physics, control_hz=1, physics_hz=1000)
        session.registerPolicyController(
            scan_plan("probe", rays=[(1.0, 0.0, 0.0)], exclude_tree=None, body="probe")
        )
        self.assertIsNone(session._sample_substeps)
        with self.assertRaisesRegex(
            RuntimeError, "Python project control period physics steps must be between 1 and 250"
        ):
            session.registerPolicyController(rows_plan())

    def test_an_invalid_sampling_node_fails_the_registration(self):
        physics = physics_over(PROBE_XML, FLOATING_ROBOT)
        session = self.make_session(physics)
        for data, message in (
            ({"target": "nope", "size": 3}, '[mujocoAccessRegistry] sensor "nope" was not found'),
            ({"target": "vel", "size": 4}, 'node "rows" declares size 4, but MJCF sensor "vel" has 3 values'),
            ({"target": "vel", "size": 0}, 'node "rows" size must be a positive integer'),
            ({"target": " ", "size": 3}, 'node "rows" needs the name of the MJCF sensor it samples'),
            ({"target": "vel", "size": 3, "substeps": 2}, 'node "rows" declares 2 physics substeps per control step, but this project runs 4'),
        ):
            with self.subTest(data=data):
                with self.assertRaisesRegex((ValueError, RuntimeError), re.escape(message)):
                    session.registerPolicyController(rows_plan(**data))

    def test_every_ray_scan_node_of_the_plan_is_resolved_at_registration_compiled_or_not(self):
        physics = physics_over(MOUNT_XML, FIXED_ROBOT)
        session = self.make_session(physics)
        plan = scan_plan("mount", sweep_steps=2)
        # A node nothing reads is still a declared scan: the bridge resolves every node of
        # the plan, and so does the native registration.
        plan["nodes"].append({
            "id": "loose", "type": "obs-ray-scan",
            "data": {"dim": 1, "directions": [0.0, 1.0, 0.0], "body": "mount", "offset": [0, 0, 0],
                     "maxDistance": 3.0, "sweepSteps": 1},
        })

        session.registerPolicyController(plan)

        self.assertEqual(physics._scans.ray_request_keys, ["scan", "loose"])
        # Nothing is cast before the run resets: a declared node has no reading yet.
        self.assertIsNone(physics.ray_scan("scan"))
        self.assertIsNone(physics.ray_scan("loose"))

    def test_a_ray_scan_node_the_model_cannot_satisfy_fails_the_registration(self):
        physics = physics_over(MOUNT_XML, FIXED_ROBOT)
        session = self.make_session(physics)
        for plan, message in (
            (scan_plan("mount", body="torso"), '[botlab] MuJoCo body "torso" was not found'),
            (scan_plan("mount", body="world"), 'node "scan" body "world" is the world body: a scan mounted on it excludes the whole static scene'),
            (scan_plan("mount", exclude_tree="world"), 'node "scan" excludeTree "world" is the world body: its tree is every geom of the scene'),
            (scan_plan("mount", sweep_steps=4), 'node "scan" has 3 rays, fewer than its sweepSteps 4'),
            (scan_plan("mount", max_distance=0), 'node "scan" maxDistance must be a positive number'),
            (scan_plan("mount", rays=[(2.0, 0.0, 0.0)]), 'node "scan" direction 0 must be a unit vector'),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex((ValueError, RuntimeError), re.escape(message)):
                    session.registerPolicyController(plan)

    def test_a_registration_without_scans_clears_what_the_one_before_declared(self):
        physics = physics_over(PROBE_XML, FLOATING_ROBOT)
        session = self.make_session(physics)
        session.registerPolicyController(rows_plan())
        self.assertTrue(physics._scans.declared)

        plain = {
            "robot": "probe",
            "nodes": [
                {"id": "c", "type": "obs-constant", "data": {"dim": 1, "values": [1.0]}},
                {"id": "action", "type": "proc-action-hook", "data": {}},
                {"id": "sink", "type": "out-scope", "data": {}},
            ],
            "edges": [
                {"id": "e1", "source": "c", "target": "action"},
                {"id": "e2", "source": "action", "target": "sink"},
            ],
            "output": {
                "policyActionNodeId": "action", "kind": "raw", "controlNodeId": "action",
                "controlOutputSlot": 0,
            },
        }
        session.registerPolicyController(plain)

        self.assertFalse(physics._scans.declared)
        self.assertFalse(session._has_scans)
        self.assertIsNone(physics.sensor_samples("rows"))


class PlanLoopTest(ScanSessionTest):
    def test_first_step_reads_the_reset_reading_and_later_steps_the_previous_ticks_rows(self):
        physics = physics_over(PROBE_XML, FLOATING_ROBOT)
        session = self.make_session(physics)
        session.registerPolicyController(rows_plan())
        session.reset_for_run()  # the preamble every rollout performs before its first step
        actions = [session.plan_step(index, None)[1] for index in range(6)]

        # The first control step runs before any physics step of this episode: every row
        # is the reading of the reset state, which is at rest.
        self.assertEqual(float(actions[0][0]), 0.0)
        # Step k reads the rows of tick k - 1: its last row is the velocity at the start of
        # that tick's last physics step, one timestep behind the clock (the control is that
        # row scaled by 0.01).
        for step in range(1, 6):
            self.assertAlmostEqual(
                float(actions[step][0]), 0.01 * free_fall_velocity(4 * step - 1), places=6
            )
            self.assertNotAlmostEqual(
                float(actions[step][0]), 0.01 * free_fall_velocity(4 * step), places=5
            )

    def test_the_rows_are_one_vector_per_physics_substep_oldest_first(self):
        physics = physics_over(PROBE_XML, FLOATING_ROBOT)
        session = self.make_session(physics)
        session.registerPolicyController(rows_plan())
        session.reset_for_run()
        session.plan_step(0, None)

        # What step 1 reads: the rows of tick 0, one per physics substep of that tick,
        # oldest first, each the velocity at the start of its step.
        physics.fill_observations(session._executor)
        rows = output_of(session._executor, "rows")
        self.assertEqual(rows.dtype, np.float32)
        self.assertEqual(rows.shape, (12,))
        np.testing.assert_allclose(
            rows.reshape(4, 3)[:, 2],
            [free_fall_velocity(step) for step in range(4)],
            rtol=0, atol=1e-6,
        )
        # And the last row is what sensor_data reads on the same step.
        np.testing.assert_array_equal(rows[-3:], physics.data.sensordata[0:3].astype(np.float32))

    def test_reset_primes_the_rows_with_the_reading_of_the_reset_state(self):
        physics = physics_over(PROBE_XML, FLOATING_ROBOT)
        session = self.make_session(physics)
        session.registerPolicyController(rows_plan())
        session.run(max_control_steps=3)
        self.assertNotEqual(float(physics.sensor_samples("rows")[-1]), 0.0)

        session.reset_for_run()

        np.testing.assert_array_equal(physics.sensor_samples("rows"), np.zeros(12, dtype=np.float32))
        self.assertEqual(float(session.plan_step(0, None)[1][0]), 0.0)

    def test_a_sweep_casts_the_whole_pattern_first_then_one_segment_per_tick(self):
        physics = physics_over(MOUNT_XML, FIXED_ROBOT)
        session = self.make_session(physics)
        session.registerPolicyController(scan_plan("mount", sweep_steps=3))
        session.reset_for_run()

        # A complete cast at the reset state: every segment carries the time of that cast.
        np.testing.assert_allclose(physics.ray_scan("scan"), [WALL_RANGE, FLOOR_RANGE, MAX_DISTANCE])
        assert_times(self, physics.ray_scan_segment_times("scan"), [0.0, 0.0, 0.0])

        # Three rays over three steps: one ray per call, in their order, the others held.
        session.plan_step(0, None)
        np.testing.assert_allclose(
            output_of(session._executor, "scan"), [WALL_RANGE, FLOOR_RANGE, MAX_DISTANCE]
        )
        assert_times(self, physics.ray_scan_segment_times("scan"), [0.0, 0.02, 0.0])
        session.plan_step(1, None)
        assert_times(self, physics.ray_scan_segment_times("scan"), [0.0, 0.02, 0.04])
        session.plan_step(2, None)
        # Then it wraps round to the first segment.
        assert_times(self, physics.ray_scan_segment_times("scan"), [0.06, 0.02, 0.04])
        session.plan_step(3, None)
        assert_times(self, physics.ray_scan_segment_times("scan"), [0.06, 0.08, 0.04])
        # The scene is static, so the assembled sweep reads the same throughout.
        np.testing.assert_allclose(
            output_of(session._executor, "scan"), [WALL_RANGE, FLOOR_RANGE, MAX_DISTANCE]
        )

    def test_without_an_excluded_tree_the_scan_reads_the_mounts_own_child_link(self):
        physics = physics_over(MOUNT_XML, FIXED_ROBOT)
        session = self.make_session(physics)
        session.registerPolicyController(scan_plan("mount", exclude_tree=None))
        session.reset_for_run()
        physics.fill_observations(session._executor)

        # The exclusion is by body: the arm is a child of the mount, so its capsule is the
        # first thing the +x ray meets.
        np.testing.assert_allclose(
            output_of(session._executor, "scan"), [ARM_RANGE, FLOOR_RANGE, MAX_DISTANCE]
        )

    def test_a_scan_is_cast_after_the_ticks_physics_for_the_next_step_to_read(self):
        physics = physics_over(MOUNT_XML, FIXED_ROBOT)
        session = self.make_session(physics)
        session.registerPolicyController(scan_plan("mount"))
        session.reset_for_run()
        assert_times(self, physics.ray_scan_segment_times("scan"), [0.0])

        session.plan_step(0, None)

        # The reading step 1 will observe was cast when the clock already read 0.02.
        assert_times(self, physics.ray_scan_segment_times("scan"), [0.02])
        self.assertEqual(physics.data.time, 0.02)


class FillObservationUnitTest(unittest.TestCase):
    """``fill_observation`` for the two worker-fed nodes, on a hand-built context the way
    ``test_observations.py`` does it for the height scan."""

    def context(self, **readers):
        return {"model": None, "data": None, **readers}

    def target(self, node_type, data, processor=None, **extra):
        processor = obs.ObservationProcessor() if processor is None else processor
        return {
            "nodeId": "node", "type": node_type, "data": data, "processor": processor,
            "qposOffset": 0, "qvelOffset": 0, "namePrefix": "", **extra,
        }

    def test_a_ray_scan_binding_receives_the_ranges_the_physics_sampled(self):
        processor = obs.ObservationProcessor()
        processor.init({"dim": 2}, [])
        target = self.target("obs-ray-scan", {"dim": 2}, processor, scanKey="lidar")
        seen = []

        def ray_scan(binding):
            seen.append(binding["scanKey"])
            return np.array([0.25, 1.9], dtype=np.float64)

        obs.fill_observation(target, self.context(ray_scan=ray_scan))

        self.assertEqual(seen, ["lidar"])  # filed under the registration's key, not the node id
        self.assertEqual(processor.output_buffers[0].dtype, np.float32)
        # The float64 ranges land in the plan as float32, rounded once.
        np.testing.assert_array_equal(processor.output_buffers[0], np.array([0.25, 1.9], dtype=np.float32))

    def test_a_sampling_binding_receives_the_rows_oldest_first(self):
        processor = obs.ObservationProcessor()
        processor.init({"dim": 4}, [])
        target = self.target("obs-sensor-samples", {"dim": 4}, processor)
        rows = np.array([1, 2, 3, 4], dtype=np.float32)
        obs.fill_observation(target, self.context(sensor_samples=lambda binding: rows))
        np.testing.assert_array_equal(processor.output_buffers[0], [1, 2, 3, 4])
        self.assertIsNot(processor.output_buffers[0], rows)  # a copy, never the recorder's buffer

    def test_a_binding_without_its_reader_is_an_error(self):
        for node_type, reader, label in (
            ("obs-ray-scan", "ray_scan", "Ray scan"),
            ("obs-sensor-samples", "sensor_samples", "Sensor samples"),
        ):
            with self.subTest(node_type=node_type):
                with self.assertRaisesRegex(
                    ValueError,
                    f'{label} node "node" requires a {reader} callable in the observation context',
                ):
                    obs.fill_observation(self.target(node_type, {"dim": 1}), self.context())

    def test_the_vector_is_the_observation_no_index_map_and_no_scale(self):
        # mujocoPolicyController.ts hands a scan's vector straight to setData; the
        # index map and the scale of the generic readers are not applied to it.
        for node_type, reader, values in (
            ("obs-ray-scan", "ray_scan", np.array([0.5, 2.0])),
            ("obs-sensor-samples", "sensor_samples", np.array([0.5, 2.0], dtype=np.float32)),
        ):
            with self.subTest(node_type=node_type):
                processor = obs.ObservationProcessor()
                processor.init({"dim": 2}, [])
                data = {"dim": 2, "scale": 0.5, "indices": [1, 0]}
                obs.fill_observation(
                    self.target(node_type, data, processor),
                    self.context(**{reader: lambda binding, vector=values: vector}),
                )
                np.testing.assert_array_equal(processor.output_buffers[0], [0.5, 2.0])

    def test_the_generic_readers_do_not_know_these_node_types(self):
        for node_type in ("obs-ray-scan", "obs-sensor-samples"):
            with self.subTest(node_type=node_type):
                with self.assertRaises(ValueError) as ctx:
                    obs.get_mujoco_observation(node_type, {"model": None, "data": None})
                self.assertIn('unsupported observation type', str(ctx.exception))


class ReadingErrorsTest(ScanSessionTest):
    def test_a_declared_node_without_a_reading_fails_when_it_is_read_never_zeros(self):
        # Registered but never reset or stepped: there is no ray scan and no row yet.
        physics = physics_over(MOUNT_XML, FIXED_ROBOT)
        session = self.make_session(physics)
        session.registerPolicyController(scan_plan("mount"))
        with self.assertRaisesRegex(ValueError, 'No ray scan for node "scan"'):
            physics.fill_observations(session._executor)

        physics = physics_over(PROBE_XML, FLOATING_ROBOT)
        session = self.make_session(physics)
        session.registerPolicyController(rows_plan())
        with self.assertRaisesRegex(ValueError, 'No sensor samples for node "rows"'):
            physics.fill_observations(session._executor)

    def test_the_width_and_finiteness_are_checked_where_the_plan_reads_the_vector(self):
        physics = physics_over(PROBE_XML, FLOATING_ROBOT)
        session = self.make_session(physics)
        session.registerPolicyController(rows_plan())
        session.reset_for_run()
        physics.step_substeps(2)  # a tick of two physics steps: six values, not twelve

        with self.assertRaisesRegex(
            ValueError, 'Sensor samples "rows" returned 6 samples, expected 12'
        ):
            physics.fill_observations(session._executor)

        physics._scans._latest_samples["rows"] = np.full(12, np.nan, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "rows.rows\\[0\\] must be finite"):
            physics.fill_observations(session._executor)
        physics._scans._latest_samples["rows"] = np.array([0.0] * 11 + [np.inf], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "rows.rows\\[11\\] must be finite"):
            physics.fill_observations(session._executor)

    def test_a_ray_scan_reading_is_held_to_the_declared_width_and_finiteness_the_same_way(self):
        physics = physics_over(MOUNT_XML, FIXED_ROBOT)
        session = self.make_session(physics)
        session.registerPolicyController(scan_plan("mount"))
        session.reset_for_run()
        physics._scans._latest_rays["scan"] = np.array([1.0, 2.0])
        with self.assertRaisesRegex(
            ValueError, 'Ray scan "scan" returned 2 samples, expected 3'
        ):
            physics.fill_observations(session._executor)
        physics._scans._latest_rays["scan"] = np.array([1.0, np.nan, 2.0])
        with self.assertRaisesRegex(ValueError, "scan.ranges\\[1\\] must be finite"):
            physics.fill_observations(session._executor)


class MotionResetTest(ScanSessionTest):
    def test_a_motion_frame_reset_restarts_the_sweeps_and_reprimes_the_rows(self):
        physics = physics_over(PROBE_XML, FLOATING_ROBOT)
        with tempfile.TemporaryDirectory() as directory:
            motion_path = Path(directory) / "walk.npz"
            write_motion_npz(motion_path, frames=2, bodies=1, dofs=1)
            physics._resources["walk"] = {"id": "walk", "kind": "motion", "source": str(motion_path)}
            session = self.make_session(physics)
            session.registerPolicyController(
                scan_plan(
                    "probe", sweep_steps=3, exclude_tree="probe", body="probe", offset=(0.0, 0.0, 0.0),
                    with_rows={"target": "vel", "size": 3},
                )
            )
            session.reset_for_run()
            session.plan_step(0, None)
            assert_times(self, physics.ray_scan_segment_times("scan"), [0.0, 0.02, 0.0])

            start_time = physics.request_reset(
                "motion", {"motionId": "walk", "robotId": "probe", "frame": 1, "rootBody": 0}
            )

            # The motion frame's time is what the control clock resumes at.
            self.assertEqual(start_time, 1 / 50)
            # The sweep starts over: a complete cast at the state the reset left. (The
            # native physics clock itself restarts at zero on a motion-frame reset, as it
            # did before ray scans existed; segment times follow the physics clock.)
            assert_times(
                self, physics.ray_scan_segment_times("scan"), [physics.data.time] * 3
            )
            # The first control step after the reset reads the reading of that state.
            np.testing.assert_array_equal(
                physics.sensor_samples("rows"),
                np.tile(physics.data.sensordata[0:3].astype(np.float32), 4),
            )


class InteractiveResumeTest(ScanSessionTest):
    def _wait_until(self, condition, timeout=10):
        deadline = time.monotonic() + timeout
        while not condition():
            if time.monotonic() > deadline:
                self.fail("condition was not met in time")
            time.sleep(0.002)

    def test_a_run_that_resumes_casts_the_whole_pattern_again_and_keeps_the_rows(self):
        physics = physics_over(MOUNT_XML, FIXED_ROBOT)
        session = self.make_session(physics)
        session.registerPolicyController(scan_plan("mount", sweep_steps=3))
        ticks = []
        real_step = physics.step_substeps

        def counting(*args, **kwargs):
            real_step(*args, **kwargs)
            ticks.append(physics.data.time)

        physics.step_substeps = counting
        stop = {"armed": False, "after": 0}
        physics.should_stop = lambda: stop["armed"] and len(ticks) >= stop["after"]
        display = FakeDisplay()
        session._display = display
        display.send({"type": "play", "playing": True})
        result = []
        worker = threading.Thread(target=lambda: result.append(session.run()), daemon=True)
        worker.start()
        try:
            self._wait_until(lambda: len(ticks) >= 2)
            display.send({"type": "play", "id": "p1", "playing": False})
            self._wait_until(lambda: display.states()[-1]["playing"] is False)
            paused_time = physics.data.time
            paused_ticks = len(ticks)
            time.sleep(0.08)
            self.assertEqual(len(ticks), paused_ticks)  # held: no step while paused
            # Mid-sweep at the pause: one segment cast on each of the two ticks before.
            assert_times(self, physics.ray_scan_segment_times("scan"), [0.0, 0.02, 0.04])

            # Resume: the first sample after the pause is a complete cast from the paused
            # state; the next tick then carries one segment again.
            stop["armed"] = True
            stop["after"] = paused_ticks + 1
            display.send({"type": "play", "playing": True})
            worker.join(timeout=10)
            self.assertFalse(worker.is_alive())

            times = physics.ray_scan_segment_times("scan")
            self.assertAlmostEqual(times[0], paused_time, places=9)
            self.assertAlmostEqual(times[1], paused_time + 0.02, places=9)
            self.assertAlmostEqual(times[2], paused_time, places=9)
            self.assertEqual(result, [paused_ticks + 1])
        finally:
            display.clients = 1
            display.send({"type": "play", "playing": True})
            stop["armed"] = True
            stop["after"] = 0
            worker.join(timeout=5)

    def test_a_clock_that_never_held_does_not_cast_again_on_its_first_step(self):
        physics = physics_over(MOUNT_XML, FIXED_ROBOT)
        session = self.make_session(physics)
        session.registerPolicyController(scan_plan("mount", sweep_steps=3))
        resumes = []
        real_resume = physics.resume_scans
        physics.resume_scans = lambda: (resumes.append(1), real_resume())
        ticks = []
        real_step = physics.step_substeps
        physics.step_substeps = lambda *a, **k: (real_step(*a, **k), ticks.append(1))
        physics.should_stop = lambda: len(ticks) >= 3
        display = FakeDisplay()
        session._display = display
        display.send({"type": "play", "playing": True})

        self.assertEqual(session.run(), 3)

        # Playing from the first loop on: the reset's complete cast is the first sample.
        self.assertEqual(resumes, [])
        assert_times(self, physics.ray_scan_segment_times("scan"), [0.06, 0.02, 0.04])


# A pendulum: a free base with a hinged pole. The scene adds a floor and a wall whose face
# is at x = 3; the second robot of a group spawns 1 m ahead of and 1.5 m beside the first
# one's base, off the +x ray's path.
PENDULUM_BODY_XML = f"""<mujoco>
  <option timestep="{DT}"/>
  <worldbody>
    <body name="base" pos="0 0 2">
      <freejoint/>
      <geom name="base_geom" type="sphere" size="0.05" mass="0.1"/>
      <body name="pole">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <geom name="pole_geom" type="capsule" fromto="0 0 0 0 0 -1" size="0.05" mass="1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="hinge_motor" joint="hinge" ctrlrange="-10 10"/>
  </actuator>
  <sensor>
    <jointvel name="hinge_vel" joint="hinge"/>
  </sensor>
</mujoco>"""

PENDULUM_SCENE_XML = PENDULUM_BODY_XML.replace(
    "  <worldbody>\n",
    '  <worldbody>\n    <geom name="floor" type="plane" size="10 10 0.1"/>\n'
    '    <geom name="wall" type="box" pos="3.5 0 2" size="0.5 3 2"/>\n',
    1,
)

PENDULUM_CONFIG = {
    "actionDimension": 1, "jointQposOffset": 7, "jointQvelOffset": 6,
    "initialQpos": [0, 0, 2, 1, 0, 0, 0, 0.0], "initialQvel": [0] * 7,
}


def two_pendulum_physics():
    worldbody, assets, roots = _compose.load_extra_robot_text(PENDULUM_BODY_XML, "r1_")
    composed = _compose.compose_entry_xml(PENDULUM_SCENE_XML, [(worldbody, assets, roots)])
    model = mujoco.MjModel.from_xml_string(composed)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return MujocoPhysics(
        model, data, mujoco,
        resources=[
            {"id": "first", "kind": "robot", "config": dict(PENDULUM_CONFIG)},
            {"id": "second", "kind": "robot", "config": dict(PENDULUM_CONFIG)},
        ],
        robot_states=[
            {**PENDULUM_CONFIG, "robotId": "first", "namespace": ""},
            {**PENDULUM_CONFIG, "robotId": "second", "namespace": "r1_", "spawnPosition": [1.0, 1.5, 2.0]},
        ],
    )


def pendulum_scan_plan(robot_id):
    """The same node id in both controllers, and the mount named the way the robot itself
    names it: the composed scene only knows the second one as ``r1_base``."""
    return scan_plan(
        robot_id, rays=[(1.0, 0.0, 0.0)], node_id="scan", body="base", offset=(0.0, 0.0, 0.0),
        max_distance=10.0, exclude_tree="base",
    )


def pendulum_rows_plan(robot_id):
    plan = rows_plan("hinge_vel", 1)
    plan["robot"] = robot_id
    # Two rows of one value at this project's rate: the control is the last row.
    plan["nodes"][1]["data"] = {"indices": [1]}
    return plan


def declare_two_pendulums():
    """The group registration reads the declared robots off the host's project state."""
    from botlab import _host as botlab_host

    directory = tempfile.mkdtemp(prefix="botlab-group-scans-")
    botlab_host.project_state().reset(directory)
    for robot_id in ("first", "second"):
        botlab_host.declareResource(
            "robot", robot_id, f"{robot_id}.xml", None, None,
            {"actionDimension": 1, "jointQposOffset": 7, "jointQvelOffset": 6},
        )


class GroupScansTest(ScanSessionTest):
    def make_session(self, physics, **rates):
        declare_two_pendulums()
        return super().make_session(physics, **rates)

    def tearDown(self):
        from botlab import _host as botlab_host

        botlab_host.set_runtime_session(None)
        botlab_host.project_state().reset()

    def test_each_controllers_scans_are_filed_apart_and_resolve_bodies_in_its_own_robot(self):
        physics = two_pendulum_physics()
        session = self.make_session(physics)
        session.registerPolicyController(
            {"version": 1, "controllers": [pendulum_scan_plan("first"), pendulum_scan_plan("second")]}
        )
        self.assertEqual(session.run(max_control_steps=2), 2)

        # The wall face is at x = 3: 3 m from the first base, 2 m from the second.
        first, second = session._groups
        self.assertEqual(output_of(first["executor"], "scan").tolist(), [3.0])
        self.assertEqual(output_of(second["executor"], "scan").tolist(), [2.0])
        self.assertEqual(physics.ray_scan("controller-1:scan").tolist(), [3.0])
        self.assertEqual(physics.ray_scan("controller-2:scan").tolist(), [2.0])
        self.assertEqual(first["executor"].observation_bindings[0]["scanKey"], "controller-1:scan")
        self.assertEqual(second["executor"].observation_bindings[0]["scanKey"], "controller-2:scan")

    def test_two_sweeps_under_one_node_id_never_share_a_segment(self):
        physics = two_pendulum_physics()
        session = self.make_session(physics)
        plans = [pendulum_scan_plan("first"), pendulum_scan_plan("second")]
        for plan in plans:
            plan["nodes"][0]["data"].update(
                sweepSteps=3, directions=[1.0, 0.0, 0.0] * 3, dim=3
            )
        session.registerPolicyController({"version": 1, "controllers": plans})

        session.run(max_control_steps=2)

        # Each controller's scan sweeps on its own: three rays over three steps, the whole
        # pattern at the reset and then the second and the third segment on the two ticks.
        first, second = session._groups
        self.assertEqual(output_of(first["executor"], "scan").tolist(), [3.0, 3.0, 3.0])
        self.assertEqual(output_of(second["executor"], "scan").tolist(), [2.0, 2.0, 2.0])
        self.assertEqual(
            set(physics._scans._sweeps.sweeps), {"controller-1:scan", "controller-2:scan"}
        )
        for key in ("controller-1:scan", "controller-2:scan"):
            assert_times(self, physics.ray_scan_segment_times(key), [0.0, 0.02, 0.04])

    def test_a_group_sampling_node_is_sized_per_controller_and_resolves_its_own_sensor(self):
        physics = two_pendulum_physics()
        session = self.make_session(physics, control_hz=50, physics_hz=100)
        session.registerPolicyController(
            {"version": 1, "controllers": [pendulum_rows_plan("first"), pendulum_rows_plan("second")]}
        )
        for entry in session._groups:
            node = next(node for node in entry["nodes"] if node["type"] == "obs-sensor-samples")
            self.assertEqual((node["data"]["substeps"], node["data"]["dim"]), (2, 2))
        # Both controllers name their sensor ``hinge_vel``: the second one's resolves inside
        # its own namespace, never to the first robot's sensor of that name.
        model = physics.model
        first_sensor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "hinge_vel")
        second_sensor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "r1_hinge_vel")
        self.assertEqual(physics._scans._sample_requests["controller-1:rows"]["address"], int(model.sensor_adr[first_sensor]))
        self.assertEqual(physics._scans._sample_requests["controller-2:rows"]["address"], int(model.sensor_adr[second_sensor]))

        session.run(max_control_steps=1)

        self.assertEqual(physics._scans.sample_request_keys, ["controller-1:rows", "controller-2:rows"])
        for key in ("controller-1:rows", "controller-2:rows"):
            self.assertEqual(physics.sensor_samples(key).shape, (2,))
            np.testing.assert_array_equal(
                physics.sensor_samples(key), np.zeros(2, dtype=np.float32)
            )

    def test_a_group_checks_its_sampling_nodes_before_its_other_controller_rules(self):
        # The bridge declares the sampling width before its reset_on_change rule; a group
        # that is wrong in both ways reports the sampling node first, and the raw plans
        # it only looked at stay untouched.
        physics = two_pendulum_physics()
        session = self.make_session(physics)
        plans = [pendulum_rows_plan("first"), pendulum_rows_plan("second")]
        plans[0]["nodes"][0]["data"]["size"] = 0
        plans[0]["nodes"].append({
            "id": "switch", "type": "proc-action-hook",
            "data": {"resetOnChange": {"parameter": "mode", "motions": {}}},
        })
        with self.assertRaisesRegex(
            (ValueError, RuntimeError), 'node "rows" size must be a positive integer'
        ):
            session.registerPolicyController({"version": 1, "controllers": plans})
        self.assertEqual(plans[1]["nodes"][0]["data"], {"target": "hinge_vel", "size": 1})

        plans = [pendulum_rows_plan("first"), pendulum_rows_plan("second")]
        plans[0]["nodes"].append({
            "id": "switch", "type": "proc-action-hook",
            "data": {"resetOnChange": {"parameter": "mode", "motions": {}}},
        })
        with self.assertRaisesRegex(
            (ValueError, RuntimeError), "reset_on_change requires a single controller"
        ):
            session.registerPolicyController({"version": 1, "controllers": plans})

    def test_a_group_node_the_model_cannot_satisfy_fails_the_registration(self):
        physics = two_pendulum_physics()
        session = self.make_session(physics)
        broken = pendulum_rows_plan("second")
        broken["nodes"][0]["data"]["target"] = "vel"
        with self.assertRaisesRegex(
            (ValueError, RuntimeError), 'sensor "vel" was not found \\(robot namespace "r1_"\\)'
        ):
            session.registerPolicyController(
                {"version": 1, "controllers": [pendulum_rows_plan("first"), broken]}
            )


if __name__ == "__main__":
    unittest.main()
