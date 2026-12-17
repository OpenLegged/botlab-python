"""The pure control-payload and observation builders of ``_physics_ctrl``.

``MujocoPhysics`` delegates to these; a caller that owns another physics
(a device, a replay, a remote simulator) uses them directly. They must agree
with the adapter byte for byte and accept a passive robot (dimension 0).
"""

import unittest

import mujoco
import numpy as np
import pytest

from botlab._runtime import _compose, _physics, _physics_ctrl

pytest.importorskip("mujoco")

DUCK_XML = """
<mujoco>
  <worldbody>
    <body name="duck" pos="0 0 0.3">
      <freejoint name="root"/>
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
</mujoco>
"""

CONFIG = {
    "actionDimension": 1, "jointQposOffset": 7, "jointQvelOffset": 6,
    "initialQpos": [0, 0, 0.3, 1, 0, 0, 0, 0.1], "initialQvel": [0] * 7,
}
# A passive robot: observed in the scene, owns no actuator slot.
PASSIVE_CONFIG = {"actionDimension": 0, "jointQposOffset": 7, "jointQvelOffset": 6}


def physics(config=None):
    model = mujoco.MjModel.from_xml_string(DUCK_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return _physics.MujocoPhysics(
        model, data, mujoco,
        resources=[{"id": "duck", "kind": "robot", "config": dict(config or CONFIG)}],
    )


def two_ducks(second_config):
    """The duck and a namespaced copy; the second robot is declared as given."""
    worldbody, assets, roots = _compose.load_extra_robot_text(DUCK_XML, "r1_")
    composed = _compose.compose_entry_xml(DUCK_XML, [(worldbody, assets, roots)])
    model = mujoco.MjModel.from_xml_string(composed)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return _physics.MujocoPhysics(
        model, data, mujoco,
        resources=[
            {"id": "first", "kind": "robot", "config": dict(CONFIG)},
            {"id": "second", "kind": "robot", "config": dict(second_config)},
        ],
    )


class PureBuildersMatchTheAdapterTest(unittest.TestCase):
    def setUp(self):
        self.physics = physics()
        self.physics.data.qvel[0] = 0.4
        self.physics.data.qpos[7] = 0.25
        self.physics.data.actuator_force[0] = 1.5

    def test_robot_observation_matches_the_adapter_and_keeps_full_vectors(self):
        layout = self.physics.robot_layout("duck")
        direct = _physics_ctrl.robot_observation(layout, self.physics.data)
        self.assertEqual(direct, self.physics.robot_observation("duck"))
        self.assertEqual(direct["joint_position"], [0.25])
        self.assertEqual(direct["joint_torque"], [1.5])
        # C7: the complete model vectors, never a robot-scoped truncation.
        self.assertEqual(direct["qpos"], self.physics.data.qpos.tolist())
        self.assertEqual(direct["qvel"], self.physics.data.qvel.tolist())
        # It needs nothing but a layout and a state.
        state = type("State", (), {"qpos": [0.0] * 8, "qvel": [0.0] * 7, "actuator_force": [2.0]})()
        bare = _physics_ctrl.robot_observation(layout, state)
        self.assertEqual(bare["joint_torque"], [2.0])
        self.assertEqual(bare["base_quaternion"], [0.0] * 4)

    def test_sensor_snapshot_matches_the_adapter(self):
        frames = [np.zeros(6, dtype=np.float32), np.full(2, 0.5, dtype=np.float32)]
        spec = {"nodeId": "sensor:cam", "outputMode": "rgbd", "width": 2, "height": 1}
        snapshot = _physics_ctrl.sensor_snapshot(spec, frames, 7)
        self.assertEqual(list(snapshot), ["rgb", "depth"])
        self.assertEqual(
            snapshot["depth"],
            {"data": [0.5, 0.5], "shape": [1, 2], "sequence": 7, "age_steps": 0},
        )
        self.assertEqual(snapshot["rgb"]["shape"], [1, 2, 3])

    def test_controller_action_validates_like_the_adapter(self):
        layout = self.physics.robot_layout("duck")
        kind, payload = _physics_ctrl.controller_action("duck", layout, [0.75])
        self.assertEqual((kind, payload.tolist()), ("ctrl", [0.75]))
        self.physics.apply_action("duck", [0.75])
        self.assertEqual(self.physics._pending["duck"][0], kind)
        np.testing.assert_array_equal(self.physics._pending["duck"][1], payload)
        for bad in ([0.1, 0.2], 0.5, [float("nan")], {"kind": "position-pd", "target": [0.4], "kp": [10.0], "kd": [1.0], "effort_limit": [0.0]}):
            with self.assertRaises(ValueError):
                _physics_ctrl.controller_action("duck", layout, bad)
        kind, view = _physics_ctrl.controller_action("duck", layout, {
            "kind": "position-pd", "target": [0.4], "kp": [10.0], "kd": [1.0], "effort_limit": [5.0],
        })
        self.assertEqual(kind, "pd")
        self.assertEqual(view["effort_min"].tolist(), [-5.0])
        self.assertEqual(view["ctrl_indices"].tolist(), [0])

    def test_actuator_joint_order_is_robot_local(self):
        ordered = physics({**CONFIG, "actuatorJointOrder": [0]})
        layout = ordered.robot_layout("duck")
        self.assertEqual(layout["ctrl_order"], [0])
        _kind, view = _physics_ctrl.controller_action("duck", layout, {
            "kind": "position-pd", "target": [0.0], "kp": [1.0], "kd": [1.0], "effort_limit": [1.0],
        })
        self.assertEqual(view["ctrl_indices"].tolist(), [0])
        with self.assertRaisesRegex(ValueError, "actuatorJointOrder must contain 1 robot-local"):
            _physics_ctrl.controller_action("duck", {**layout, "ctrl_order": [1]}, {
                "kind": "position-pd", "target": [0.0], "kp": [1.0], "kd": [1.0], "effort_limit": [1.0],
            })


class PassiveRobotTest(unittest.TestCase):
    """C8: ``actionDimension=0`` is a passive robot; the range checks stay."""

    def test_single_passive_robot(self):
        instance = physics(PASSIVE_CONFIG)
        layout = instance.robot_layout("duck")
        self.assertEqual(layout["dimension"], 0)
        instance.apply_action("duck", [])
        ctrl, pd = instance.compose_payloads(instance._pending)
        self.assertIsNone(pd)
        np.testing.assert_allclose(ctrl, [0.0])  # its motor is simply never written
        instance.step_substeps(1)
        self.assertEqual(instance.data.ctrl.tolist(), [0.0])
        # A passive robot owns no slot: any value is one too many.
        with self.assertRaisesRegex(ValueError, "ctrl action must contain 0 values"):
            instance.apply_action("duck", [0.1])
        observation = instance.robot_observation("duck")
        self.assertEqual(observation["joint_position"], [])
        self.assertEqual(observation["joint_torque"], [])
        self.assertEqual(len(observation["qpos"]), instance.model.nq)

    def test_passive_robot_in_a_composed_scene_keeps_its_slot_unwritten(self):
        instance = two_ducks(PASSIVE_CONFIG)
        instance.apply_action("first", [0.2])
        instance.apply_action("second", [])
        ctrl, _pd = instance.compose_payloads(instance._pending)
        np.testing.assert_allclose(ctrl, [0.2, 0.0])
        instance.step_substeps(1)
        np.testing.assert_allclose(instance.data.ctrl, [0.2, 0.0], atol=1e-12)
        self.assertEqual(instance.robot_observation("second")["joint_position"], [])

    def test_range_checks_are_kept_for_a_passive_robot(self):
        model = mujoco.MjModel.from_xml_string(DUCK_XML)
        data = mujoco.MjData(model)
        # The joint offsets still have to land inside the robot's own state
        # (the layout is resolved on first use, not at construction).
        for config, message in (
            ({"jointQposOffset": 999}, "joint qpos range is outside MuJoCo qpos"),
            ({"jointQvelOffset": 999}, "joint qvel range is outside MuJoCo qvel"),
        ):
            instance = _physics.MujocoPhysics(model, data, mujoco, resources=[
                {"id": "duck", "kind": "robot", "config": {**PASSIVE_CONFIG, **config}},
            ])
            with self.assertRaisesRegex(ValueError, message):
                instance.robot_layout("duck")
        for dimension in (-1, True, 1.5):
            instance = _physics.MujocoPhysics(model, data, mujoco, resources=[
                {"id": "duck", "kind": "robot",
                 "config": {"actionDimension": dimension, "jointQposOffset": 0, "jointQvelOffset": 0}},
            ])
            with self.assertRaisesRegex(ValueError, "actionDimension must be a non-negative integer"):
                instance.robot_layout("duck")


class FillBindingsTest(unittest.TestCase):
    def test_fill_bindings_fills_a_caller_supplied_list_in_order(self):
        from botlab._runtime._observations import ObservationProcessor

        instance = physics()
        seen = []

        class Probe(ObservationProcessor):
            def set_data(self, data):
                seen.append(self.label)
                ObservationProcessor.set_data(self, data)

        def bind(node_id, node_type, data):
            processor = Probe()
            processor.init(dict(data, nodeType=node_type, nodeId=node_id), [])
            processor.label = node_id
            return {"nodeId": node_id, "type": node_type, "data": data, "processor": processor,
                    "qposOffset": 0, "qvelOffset": 0, "namePrefix": ""}

        height = bind("h", "obs-base-height", {"dim": 1})
        joints = bind("j", "obs-dof-pos", {"dim": 1})
        instance.fill_bindings([joints, height])
        self.assertEqual(seen, ["j", "h"])
        np.testing.assert_allclose(height["processor"].output_buffers[0], [0.3], atol=1e-6)
        np.testing.assert_allclose(joints["processor"].output_buffers[0], [0.0], atol=1e-6)

    def test_fill_observations_is_fill_bindings_of_the_executor(self):
        instance = physics()
        seen = []

        class Probe:
            def set_data(self, data):
                seen.append(list(data))

        class Executor:
            observation_bindings = [
                {"nodeId": "h", "type": "obs-base-height", "data": {"dim": 1}, "processor": Probe(),
                 "qposOffset": 0, "qvelOffset": 0, "namePrefix": ""},
            ]

        instance.fill_observations(Executor())
        np.testing.assert_allclose(seen, [[0.3]], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
