"""Base and IMU observations inside a composed (multi-robot) scene.

``obs-base-height`` / ``obs-base-lin-vel`` / ``obs-base-ang-vel`` /
``obs-projected-gravity`` / ``obs-imu`` and the pose-velocity command read
the robot's base. A composed scene holds every robot in one model, so the
base is only reachable through the observing robot's scope (``qposOffset`` /
``qvelOffset`` / ``namePrefix``); reading joint 0 or body 1 hands back
whichever robot the composer put first. These tests pin each reader to the
robot that asked.
"""

import math
import tempfile
import unittest

import mujoco
import numpy as np

from botlab import _host as botlab_host
from botlab._runtime import _command_input, _compose, _host_runtime, _physics
from botlab._runtime._observations import (
    _pose_velocity_state_by_node,
    get_mujoco_observation,
)
from botlab._runtime._observations._kinematics import (
    _base_body_index,
    _body_index_by_target,
    _has_root_free_joint,
)

DUCK_XML = """
<mujoco>
  <worldbody>
    <body name="duck" pos="0 0 {height}">
      {root}
      <site name="imu_site" pos="0 0 0"/>
      <geom name="body_geom" type="sphere" size="0.05" mass="0.5"/>
      <body name="leg" pos="0 0 -0.1">
        <joint name="knee" type="hinge" axis="0 1 0"/>
        <geom name="leg_geom" type="capsule" fromto="0 0 0 0 0 -0.15" size="0.015" mass="0.1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="knee_motor" joint="knee" gear="1"/>
  </actuator>
  <sensor>
    <framequat name="imu_quat" objtype="site" objname="imu_site"/>
    <gyro name="imu_gyro" site="imu_site"/>
  </sensor>
</mujoco>
"""
FREE_ROOT = '<freejoint name="root"/>'
FIXED_ROOT = ""

ROBOT_CONFIG = {
    "actionDimension": 1,
    "jointQposOffset": 7,
    "jointQvelOffset": 6,
    "initialQpos": [0, 0, 0.3, 1, 0, 0, 0, 0.1],
    "initialQvel": [0] * 7,
}
# The second duck stands beside the first, a little higher and knee bent.
SECOND_SPAWN = [1.5, -0.5, 0.45]
SECOND_CONFIG = {**ROBOT_CONFIG, "initialQpos": [*SECOND_SPAWN, 1, 0, 0, 0, 0.4]}

FIXED_CONFIG = {"actionDimension": 1, "initialQpos": [0.1], "initialQvel": [0.0]}
FIXED_SECOND_CONFIG = {"actionDimension": 1, "initialQpos": [0.4], "initialQvel": [0.0]}


def _composed(entry_xml, extra_xml, configs):
    """``entry_xml`` as the primary robot and ``extra_xml`` under ``r1_``."""
    worldbody, assets, roots = _compose.load_extra_robot_text(extra_xml, "r1_")
    composed = _compose.compose_entry_xml(entry_xml, [(worldbody, assets, roots)])
    model = mujoco.MjModel.from_xml_string(composed)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    resources = [
        {"id": "first", "kind": "robot", "config": dict(configs[0])},
        {"id": "second", "kind": "robot", "config": dict(configs[1])},
    ]
    robot_states = [
        {**configs[0], "robotId": "first", "namespace": ""},
        {**configs[1], "robotId": "second", "namespace": "r1_"},
    ]
    return _physics.MujocoPhysics(
        model, data, mujoco, resources=resources, robot_states=robot_states
    )


def _two_ducks():
    return _composed(
        DUCK_XML.format(height=0.3, root=FREE_ROOT),
        DUCK_XML.format(height=0.3, root=FREE_ROOT),
        (ROBOT_CONFIG, SECOND_CONFIG),
    )


def _observation(physics, robot_id, node_type, data=None, **extra):
    """One observation the way ``fill_observation`` issues it for ``robot_id``."""
    scope = physics.robot_scope(robot_id)
    context = {
        "nodeId": f"{robot_id}:{node_type}",
        "model": physics.model,
        "data": physics.data,
        "nodeData": data,
        "qposOffset": scope["qpos_start"],
        "qvelOffset": scope["qvel_start"],
        "namePrefix": scope["name_prefix"],
        **extra,
    }
    return np.asarray(get_mujoco_observation(node_type, context), dtype=np.float64)


def _tilt(physics, robot_id, angle, axis):
    """Rotate one robot's floating base in place (axis-angle, radians)."""
    scope = physics.robot_scope(robot_id)
    half = angle / 2
    quaternion = [math.cos(half), *(math.sin(half) * value for value in axis)]
    physics.data.qpos[scope["qpos_start"] + 3 : scope["qpos_start"] + 7] = quaternion
    mujoco.mj_forward(physics.model, physics.data)


class ScopedBaseReadersTest(unittest.TestCase):
    def test_every_base_reader_reads_the_asking_robot(self):
        physics = _two_ducks()
        second = physics.robot_scope("second")
        self.assertEqual((second["qpos_start"], second["qvel_start"]), (8, 7))
        # The second duck: leaning a quarter turn about x, moving and turning.
        _tilt(physics, "second", math.pi / 2, (1, 0, 0))
        qvel = physics.data.qvel
        qvel[second["qvel_start"] : second["qvel_start"] + 3] = [0.5, -0.25, 0.1]
        qvel[second["qvel_start"] + 3 : second["qvel_start"] + 6] = [0.2, 0.3, -0.4]
        physics.data.qpos[second["qpos_start"] + 7] = 0.4
        mujoco.mj_forward(physics.model, physics.data)

        np.testing.assert_allclose(
            _observation(physics, "second", "obs-base-height", {"dim": 1}),
            [SECOND_SPAWN[2]],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            _observation(physics, "first", "obs-base-height", {"dim": 1}), [0.3], atol=1e-6
        )
        # A quarter turn about x maps the body frame onto the world's y/z axes:
        # the world velocity comes back rotated, the world gravity tilts.
        np.testing.assert_allclose(
            _observation(physics, "second", "obs-base-lin-vel", {"dim": 3}),
            [0.5, 0.1, 0.25],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            _observation(physics, "second", "obs-base-ang-vel", {"dim": 3}),
            [0.2, -0.4, -0.3],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            _observation(physics, "second", "obs-projected-gravity", {"dim": 3}),
            [0, -1, 0],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            _observation(physics, "first", "obs-projected-gravity", {"dim": 3}),
            [0, 0, -1],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            _observation(physics, "second", "obs-imu", {"dim": 7}),
            [math.sqrt(0.5), math.sqrt(0.5), 0, 0, 0.2, -0.4, -0.3],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            _observation(physics, "second", "obs-dof-pos", {"dim": 1}), [0.4], atol=1e-6
        )
        np.testing.assert_allclose(
            _observation(physics, "first", "obs-dof-pos", {"dim": 1}), [0.1], atol=1e-6
        )

    def test_body_frame_angular_velocity_stays_in_the_robot_scope(self):
        physics = _two_ducks()
        second = physics.robot_scope("second")
        physics.data.qvel[second["qvel_start"] + 3 : second["qvel_start"] + 6] = [0.2, 0.3, -0.4]
        physics.data.qvel[3:6] = [7.0, 7.0, 7.0]
        np.testing.assert_allclose(
            _observation(
                physics, "second", "obs-base-ang-vel",
                {"dim": 3, "rootAngularVelocityFrame": "body"},
            ),
            [0.2, 0.3, -0.4],
            atol=1e-6,
        )

    def test_imu_sensors_come_from_the_robot_namespace(self):
        physics = _two_ducks()
        _tilt(physics, "second", math.pi / 2, (0, 0, 1))
        physics.data.qvel[physics.robot_scope("second")["qvel_start"] + 5] = 1.5
        mujoco.mj_forward(physics.model, physics.data)
        sensor = mujoco.mjtObj.mjOBJ_SENSOR
        self.assertEqual(mujoco.mj_id2name(physics.model, sensor, 0), "imu_quat")
        self.assertEqual(mujoco.mj_id2name(physics.model, sensor, 2), "r1_imu_quat")
        # The unprefixed sensor is the first duck's, and it reads differently.
        self.assertTrue(
            np.allclose(physics.data.sensordata[0:4], [1, 0, 0, 0], atol=1e-6)
        )
        np.testing.assert_allclose(
            _observation(physics, "second", "obs-imu", {"dim": 7, "imuSensors": True}),
            [math.sqrt(0.5), 0, 0, math.sqrt(0.5), 0, 0, 1.5],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            _observation(physics, "first", "obs-imu", {"dim": 7, "imuSensors": True}),
            [1, 0, 0, 0, 0, 0, 0],
            atol=1e-6,
        )

    def test_fixed_base_robot_reads_its_namespaced_root_body(self):
        physics = _composed(
            DUCK_XML.format(height=0.3, root=FIXED_ROOT),
            DUCK_XML.format(height=0.9, root=FIXED_ROOT),
            (FIXED_CONFIG, FIXED_SECOND_CONFIG),
        )
        model = physics.model
        # A fixed-base robot owns no qpos for its root: its scope starts at its hinge.
        self.assertEqual(physics.robot_scope("second")["qpos_start"], 1)
        self.assertEqual(_base_body_index(model, "r1_"), _body_index_by_target(model, "r1_duck"))
        self.assertEqual(_base_body_index(model), _body_index_by_target(model, "duck"))
        np.testing.assert_allclose(
            _observation(physics, "second", "obs-base-height", {"dim": 1}), [0.9], atol=1e-6
        )
        np.testing.assert_allclose(
            _observation(physics, "first", "obs-base-height", {"dim": 1}), [0.3], atol=1e-6
        )
        np.testing.assert_allclose(
            _observation(physics, "second", "obs-projected-gravity", {"dim": 3}),
            [0, 0, -1],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            _observation(physics, "second", "obs-imu", {"dim": 7}),
            [1, 0, 0, 0, 0, 0, 0],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            _observation(physics, "second", "obs-dof-pos", {"dim": 1}), [0.4], atol=1e-6
        )

    def test_body_target_resolves_inside_the_namespace_first(self):
        physics = _two_ducks()
        model = physics.model
        # Both robots have a "leg"; a scoped reader must pick its own.
        self.assertEqual(_body_index_by_target(model, "leg", "r1_"), _body_index_by_target(model, "r1_leg"))
        self.assertNotEqual(_body_index_by_target(model, "leg"), _body_index_by_target(model, "r1_leg"))
        with self.assertRaisesRegex(ValueError, 'robot namespace "r9_" has no body'):
            _base_body_index(model, "r9_")

    def test_bound_observation_fields_read_the_robot_scope(self):
        physics = _two_ducks()
        observation = physics.robot_observation("second", {
            "height": {"type": "obs-base-height", "data": {"dim": 1}},
            "knee": {"type": "obs-dof-pos", "data": {"dim": 1}},
        })
        np.testing.assert_allclose(observation["height"], [SECOND_SPAWN[2]], atol=1e-6)
        np.testing.assert_allclose(observation["knee"], [0.4], atol=1e-6)

    def test_pose_velocity_command_tracks_the_scoped_root(self):
        physics = _two_ducks()
        second = physics.robot_scope("second")
        config = {
            "dim": 3,
            "parameterNames": ["forward", "lateral", "yaw"],
            "values": [0.8, 0.0, 0.0],
            "cmdMin": [-1, -1, -1],
            "cmdMax": [1, 1, 1],
            "poseVelocityCommand": True,
            "targetLookahead": 1.0,
        }
        try:
            vector = _command_input.command_vector(
                config, "second:cmd",
                {
                    "model": physics.model,
                    "data": physics.data,
                    "qposOffset": second["qpos_start"],
                    "qvelOffset": second["qvel_start"],
                    "namePrefix": second["name_prefix"],
                },
                now_seconds=0.0,
            )
            self.assertEqual(len(vector), 3)
            state = _pose_velocity_state_by_node["second:cmd"]
            self.assertAlmostEqual(state["centerY"], SECOND_SPAWN[1], places=6)
            self.assertAlmostEqual(state["targetX"], SECOND_SPAWN[0] + 1.0, places=6)
        finally:
            _pose_velocity_state_by_node.clear()


class ControllerGroupScopeTest(unittest.TestCase):
    """A controller group's base observations are filled per robot scope,
    end to end through the local runtime session."""

    def tearDown(self):
        botlab_host.set_runtime_session(None)
        botlab_host.project_state().reset()

    def test_group_base_observations_read_their_own_robot(self):
        botlab_host.project_state().reset(tempfile.mkdtemp(prefix="botlab-scope-test-"))
        for rid in ("first", "second"):
            botlab_host.declareResource(
                "robot", rid, f"{rid}.xml", None, None,
                {"actionDimension": 1, "jointQposOffset": 7, "jointQvelOffset": 6},
            )
        session = _host_runtime.LocalRuntimeSession(_two_ducks())
        self.addCleanup(session.close)

        def plan(robot_id):
            return {
                "robot": robot_id,
                "nodes": [
                    {"id": "base", "type": "obs-base-height", "data": {"dim": 1}},
                    {"id": "knee", "type": "obs-dof-pos", "data": {"dim": 1}},
                    {"id": "act", "type": "obs-constant", "data": {"values": [0.0]}},
                    {"id": "sink", "type": "out-scope", "data": {}},
                ],
                "edges": [{"id": "e", "source": "act", "target": "sink"}],
                # The metrics wiring keeps both observations in the compiled plan.
                "metrics": {
                    f"{robot_id}.height": {"nodeId": "base", "outputSlot": 0},
                    f"{robot_id}.knee": {"nodeId": "knee", "outputSlot": 0},
                },
                "output": {
                    "policyActionNodeId": "act", "kind": "raw", "controlNodeId": "act",
                },
            }

        session.registerPolicyController({
            "version": 1, "controllers": [plan("first"), plan("second")],
        })
        self.assertEqual(session.run(max_control_steps=1), 1)
        for index, (height, knee) in enumerate([(0.3, 0.1), (SECOND_SPAWN[2], 0.4)]):
            executor = session._groups[index]["executor"]
            np.testing.assert_allclose(
                executor.get_processor("base").output_buffers[0], [height], atol=1e-6
            )
            np.testing.assert_allclose(
                executor.get_processor("knee").output_buffers[0], [knee], atol=1e-6
            )


class RootFreeJointScopeTest(unittest.TestCase):
    """The root free joint is the one at the robot's own qpos address."""

    MODEL = """
    <mujoco>
      <worldbody>
        <body name="ball" pos="5 5 0.1">
          <freejoint name="ball_root"/>
          <geom type="sphere" size="0.1" mass="0.2"/>
        </body>
        <body name="duck" pos="0 0 0.3">
          <freejoint name="root"/>
          <geom type="sphere" size="0.05" mass="0.5"/>
          <body name="leg" pos="0 0 -0.1">
            <joint name="knee" type="hinge" axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 0 0 -0.15" size="0.015" mass="0.1"/>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """

    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string(self.MODEL)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

    def test_scope_after_a_free_scene_object_finds_its_own_root(self):
        model, data = self.model, self.data
        # ball 0..7, duck 7..15: the duck does not start at joint 0.
        self.assertEqual(int(model.jnt_qposadr[1]), 7)
        self.assertTrue(_has_root_free_joint(model, data, {"qposOffset": 7, "qvelOffset": 6}))
        self.assertTrue(_has_root_free_joint(model, data, {"qposOffset": 0, "qvelOffset": 0}))
        self.assertFalse(_has_root_free_joint(model, data, {"qposOffset": 14, "qvelOffset": 12}))
        self.assertFalse(_has_root_free_joint(model, data, {"qposOffset": 10, "qvelOffset": 6}))
        self.assertFalse(_has_root_free_joint(model, data, {"qposOffset": 7, "qvelOffset": 0}))
        # No scope at all keeps reading the model's first joint.
        self.assertTrue(_has_root_free_joint(model, data))
        self.assertTrue(_has_root_free_joint(model, data, None))

    def test_base_readers_use_the_scope_address(self):
        model, data = self.model, self.data
        data.qpos[7 + 2] = 0.77
        data.qvel[6 + 0] = 1.25

        def read(node_type, dim, **scope):
            return get_mujoco_observation(node_type, {
                "model": model, "data": data, "nodeData": {"dim": dim}, **scope,
            })

        # The unscoped read is the ball's (0.1); the duck's scope reads the duck.
        np.testing.assert_allclose(read("obs-base-height", 1), [0.1], atol=1e-6)
        np.testing.assert_allclose(
            read("obs-base-height", 1, qposOffset=7, qvelOffset=6), [0.77], atol=1e-6
        )
        np.testing.assert_allclose(
            read("obs-base-lin-vel", 3, qposOffset=7, qvelOffset=6), [1.25, 0, 0], atol=1e-6
        )
        np.testing.assert_allclose(
            read("obs-dof-pos", 1, qposOffset=7, qvelOffset=6), [0.0], atol=1e-6
        )


if __name__ == "__main__":
    unittest.main()
