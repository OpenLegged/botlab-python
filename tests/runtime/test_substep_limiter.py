"""The executor limiter hook of the physics adapter (Q2).

A limiter bounds what reaches the actuators right before every physics
substep — a torque-speed envelope, a saturation curve — without subclassing
``MujocoPhysics``. It sees the request and the state, edits ``data.ctrl`` in
place, and the request itself is never lost to its own edits.
"""

import unittest

import mujoco
import numpy as np
import pytest

from botlab._runtime import _physics, _physics_ctrl
from botlab._runtime._host_runtime import LocalRuntimeSession

pytest.importorskip("mujoco")

PENDULUM = """<mujoco>
  <option timestep="0.005"/>
  <worldbody>
    <body name="pole" pos="0 0 1">
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0 0 -1" size="0.05" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="motor" joint="hinge" gear="1" ctrlrange="-10 10"/>
  </actuator>
</mujoco>
"""

CONFIG = {"actionDimension": 1, "jointQposOffset": 0, "jointQvelOffset": 0,
          "initialQpos": [0.0], "initialQvel": [0.0]}


def physics():
    model = mujoco.MjModel.from_xml_string(PENDULUM)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return _physics.MujocoPhysics(
        model, data, mujoco, resources=[{"id": "pendulum", "kind": "robot", "config": dict(CONFIG)}]
    )


REQUEST = [3.0]


def payload(instance, action):
    """(ctrl, substep_pd) of one action, composed without queueing it."""
    layout = instance.robot_layout("pendulum")
    kind, view = _physics_ctrl.controller_action("pendulum", layout, action)
    return _physics_ctrl.compose_scoped_actions(
        {"pendulum": layout}, {"pendulum": (kind, view)}, instance.data.ctrl
    )


def applied_ctrl(instance):
    """ctrl at each ``mj_step`` (as the substep observer sees it right after)
    for a control step requesting ``REQUEST``."""
    seen = []
    instance.step_substeps(4, ctrl=REQUEST,
                           observer=lambda frame: seen.append(float(instance.data.ctrl[0])))
    return seen


class SubstepLimiterTest(unittest.TestCase):
    def test_without_a_limiter_the_command_is_applied_as_is(self):
        instance = physics()
        self.assertEqual(applied_ctrl(instance), [3.0] * 4)

    def test_the_limiter_bounds_every_substep_before_the_step(self):
        instance = physics()
        seen = []

        def limit(command):
            seen.append((command.substep, command.command.copy(), command.data.ctrl.copy()))
            # A saturation curve: the request is capped while the joint is slow.
            command.data.ctrl[:] = np.clip(command.data.ctrl, -1.5, 1.5)

        instance.set_substep_limiter(limit)
        self.assertEqual(applied_ctrl(instance), [1.5] * 4)
        self.assertEqual([entry[0] for entry in seen], [0, 1, 2, 3])
        for _substep, request, ctrl in seen:
            np.testing.assert_array_equal(request, [3.0])  # the request survives every edit
            np.testing.assert_array_equal(ctrl, [3.0])    # what the step was about to apply

    def test_the_limiter_reads_the_live_state_and_the_pd_bounds(self):
        instance = physics()
        instance.data.qvel[0] = 4.0
        seen = []

        def limit(command):
            seen.append((float(command.qvel[0]), None if command.substep_pd is None
                         else command.substep_pd.effort_max.tolist(), command.model is instance.model))

        instance.set_substep_limiter(limit)
        instance.step_substeps(1, ctrl=[0.5])
        self.assertEqual(seen, [(4.0, None, True)])
        seen.clear()
        ctrl, pd = payload(instance, {"kind": "position-pd", "target": [0.3], "kp": [50.0],
                                      "kd": [1.0], "effort_limit": [2.0]})
        instance.step_substeps(1, ctrl=ctrl, substep_pd=pd)
        self.assertEqual(seen[0][1], [2.0])  # the limiter may intersect with the PD effort bound

    def test_with_substep_pd_the_request_stays_apart_from_the_pd_slots(self):
        instance = physics()
        seen = []

        def limit(command):
            seen.append((command.command.copy(), command.data.ctrl.copy()))
            # Hold the non-PD request, replace the PD slot by a fixed torque.
            command.data.ctrl[:] = command.command
            command.data.ctrl[command.substep_pd.ctrl_indices] = 0.25

        instance.set_substep_limiter(limit)
        ctrl, pd = payload(instance, {"kind": "position-pd", "target": [0.5], "kp": [100.0],
                                      "kd": [0.5], "effort_limit": [5.0]})
        applied = []
        instance.step_substeps(3, ctrl=ctrl, substep_pd=pd,
                               observer=lambda frame: applied.append(float(instance.data.ctrl[0])))
        # Every substep starts from the request with the fresh PD torque in its
        # slot (not from the 0.25 the limiter left there), the limiter's word
        # is what the step applies, and the request it read is the PD torque.
        self.assertTrue(all(float(c[0]) != 0.25 for _request, c in seen))
        for request, _ctrl in seen:
            self.assertEqual(request[0], seen[0][1][0])  # PD: same state, same tau
        self.assertEqual(applied, [0.25] * 3)

    def test_a_failing_limiter_fails_the_control_step_naming_the_physics_step(self):
        instance = physics()
        instance.step_substeps(1)  # physics step 1 done

        def limit(command):
            raise ValueError("curve table missing")

        instance.set_substep_limiter(limit)
        with self.assertRaisesRegex(RuntimeError, "substep limiter failed at physics step 2: curve table"):
            instance.step_substeps(4)
        self.assertEqual(instance._physics_step_index, 1)  # nothing stepped past the failure

    def test_removing_and_validating_the_limiter(self):
        instance = physics()
        instance.set_substep_limiter(lambda command: command.data.ctrl.fill(0.0))
        self.assertEqual(applied_ctrl(instance), [0.0] * 4)
        instance.set_substep_limiter(None)
        self.assertEqual(applied_ctrl(instance), [3.0] * 4)
        with self.assertRaisesRegex(TypeError, "substep limiter must be callable"):
            instance.set_substep_limiter("clip")

    def test_session_delegates_and_refuses_adapters_without_the_hook(self):
        class Bare:
            def step_substeps(self, *args, **kwargs):
                pass

        session = LocalRuntimeSession(Bare())
        self.addCleanup(session.close)
        with self.assertRaisesRegex(RuntimeError, "Bare has no substep limiter hook|no substep limiter hook \\(Bare\\)"):
            session.set_substep_limiter(lambda command: None)

        instance = physics()
        session = LocalRuntimeSession(instance)
        self.addCleanup(session.close)
        session.set_substep_limiter(lambda command: command.data.ctrl.fill(1.0))
        self.assertEqual(applied_ctrl(instance), [1.0] * 4)
        session.set_substep_limiter(None)
        self.assertEqual(applied_ctrl(instance), [3.0] * 4)


def applied_ctrl_with(instance, ctrl):
    seen = []
    instance.step_substeps(4, ctrl=ctrl, observer=lambda frame: seen.append(float(instance.data.ctrl[0])))
    return seen
