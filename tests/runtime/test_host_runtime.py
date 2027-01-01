"""Local runtime session + botlab_host three-state tests (tier A: stdlib only)."""

import asyncio
import os
import threading
import time
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

import numpy as np

from botlab import _host as botlab_host
from botlab._runtime import _command_input as command_input  # noqa: E402
from botlab._runtime import _host_runtime  # noqa: E402
from botlab._runtime import run as runtime_run  # noqa: E402
from botlab._runtime._observations import set_injected_command  # noqa: E402


class ConstantSource:
    def __init__(self):
        self.output_buffers = []

    def init(self, config, input_dims):
        self.output_buffers = [list(config["values"])]

    def compute(self, inputs):
        pass


class Sink:
    def __init__(self):
        self.output_buffers = []
        self.received = []

    def init(self, config, input_dims):
        pass

    def compute(self, inputs):
        self.received.append([list(values) for values in inputs])


class CommandSource(ConstantSource):
    is_observation = True

    def init(self, config, input_dims):
        self.output_buffers = [list(config.get("values", [0.0] * config["dim"]))]


FAKE_REGISTRY = {"obs-constant": ConstantSource, "out-scope": Sink}


class SpyPhysics:
    """Records the control-loop call sequence; no MuJoCo involved."""

    def __init__(self, stop_after=3):
        self.calls = []
        self.resets = []
        self.applied = []
        self.observations = {"robot-1": {"joint_position": [1.0, 2.0, 3.0]}}
        # (robot id, bindings) of every robot_observation call; ``bound`` is what
        # the spy answers for a bound field.
        self.observation_requests = []
        self.bound = [7.0, 8.0, 9.0]
        self.stop_after = stop_after
        self.control_steps = 0
        self.fill_requests = []
        self.layouts = {}
        # The raw state a custom controller's step freezes: the fields of
        # Robot.observe() are read off it (complete qpos/qvel vectors).
        self.data = SimpleNamespace(
            qpos=[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0],
            qvel=[0.0] * 6 + [1.0, 2.0, 3.0],
            ctrl=[0.0, 0.0, 0.0],
            actuator_force=[0.5, 0.25, 0.0],
            time=0.0,
        )

    LAYOUT = {
        "dimension": 3, "qpos_offset": 7, "qvel_offset": 6, "actuator_start": 0,
        "qpos_start": 0, "qvel_start": 0, "name_prefix": "", "ctrl_order": None,
    }

    def robot_layout(self, robot_id):
        return self.layouts.get(robot_id, dict(self.LAYOUT))

    def robot_scope(self, robot_id):
        layout = self.robot_layout(robot_id)
        return {
            "qpos_start": layout.get("qpos_start", 0),
            "qvel_start": layout.get("qvel_start", 0),
            "name_prefix": layout.get("name_prefix", ""),
        }

    def fill_bindings(self, bindings, last_action=None, parameters=None):
        self.calls.append("fill_bindings")
        self.fill_requests.append(list(bindings))
        for binding in bindings:
            binding["processor"].set_data(list(self.bound))

    def fill_observations(self, executor, last_action=None, parameters=None):
        self.calls.append("fill")

    def step_substeps(self, steps, ctrl=None, substep_pd=None, observer=None):
        self.calls.append(("step", steps, ctrl, substep_pd))
        self.control_steps += 1

    def after_control_step(self):
        self.calls.append("after")

    def qpos(self):
        return [0.0, 0.0, 1.0]

    def qvel(self):
        return [0.0]

    def actuator_force(self):
        return [0.0]

    def should_stop(self):
        return self.control_steps >= self.stop_after

    def reset(self, placement="initial"):
        self.calls.append("reset")
        self.resets.append(placement)

    def set_drag(self, body_id, force, point):
        self.calls.append(("drag", body_id, list(force), list(point)))

    def place_body(self, body_id, offset):
        self.calls.append(("place", body_id, list(offset)))

    def robot_observation(self, robot_id, bindings=None):
        self.calls.append(("observe", robot_id))
        self.observation_requests.append((robot_id, bindings))
        observation = self.observations[robot_id]
        if bindings:
            return {**observation, **{name: list(self.bound) for name in bindings}}
        return observation

    def apply_action(self, robot_id, action):
        self.calls.append(("apply", robot_id, list(action)))
        self.applied.append(list(action))

    def request_reset(self, reason, spec=None):
        self.calls.append(("request_reset", reason))

    def read_mujoco(self, robot_id, query, target=None, start=None, length=None):
        self.calls.append(("read_mujoco", robot_id, query, target, start, length))
        return [4.0]

    def sensor_observation(self, sensor_id, channel=None):
        raise AssertionError("not exercised here")

    def load_motion(self, motion_id):
        self.calls.append(("load_motion", motion_id))
        return {"marker": motion_id}

    def update_heightfield(self, terrain_id, heights):
        raise AssertionError("not exercised here")


class FakeDisplay:
    """The display surface the session talks to, including the interactive
    clock's half: queued browser commands, attached clients, JSON messages."""

    def __init__(self):
        self.frames = []
        self.forces = []
        self.metrics = []
        self.overlays = []
        self.controls_hud = []
        self.intro = []
        self.messages = []
        self.commands = []
        self.replies = []
        self.clients = 1

    def broadcast(self, time_seconds, qpos, qvel, actuator_force=None):
        self.frames.append((time_seconds, list(qpos), list(qvel)))
        self.forces.append(None if actuator_force is None else list(actuator_force))

    def update_metrics(self, metrics):
        self.metrics.append(metrics)

    def update_diagnostics(self, diagnostics):
        pass

    def update_overlay(self, overlay):
        self.overlays.append(overlay)

    def update_controls_hud(self, items):
        self.controls_hud.append(items)

    def poll_commands(self):
        commands, self.commands = self.commands, []
        return commands

    @property
    def client_count(self):
        return self.clients

    def send_json(self, message):
        self.messages.append(message)

    def publish_intro(self, message):
        self.intro.append(message)

    def reply(self, request_id, ok, error=None):
        self.replies.append((request_id, ok, None if error is None else str(error)))

    def send(self, command):
        # Queued exactly the way the display server queues a browser frame:
        # through the wire parser (every command gets an id, reset gets its
        # placement, keys are sorted).
        import json

        from botlab._runtime import _display

        self.commands.append(_display._parse_command(json.dumps(command)))

    def states(self):
        return [message for message in self.messages if message["type"] == "state"]


def simple_plan(output=None):
    return {
        "nodes": [
            {"id": "c", "type": "obs-constant", "data": {"values": [1.0, 2.0]}},
            {"id": "sink", "type": "out-scope", "data": {}},
        ],
        "edges": [
            {"id": "e1", "source": "c", "target": "sink",
             "sourcePort": "out-0", "targetPort": "in-0"},
        ],
        "output": output or {
            "policyActionNodeId": "c",
            "kind": "raw",
            "controlNodeId": "c",
            "controlOutputSlot": 0,
        },
    }


class HostThreeStateTest(unittest.TestCase):
    def tearDown(self):
        botlab_host.set_runtime_session(None)

    def test_offline_state_keeps_explicit_error(self):
        with self.assertRaises(botlab_host.BotLabError) as ctx:
            botlab_host.observe("robot-1")
        self.assertIn("offline packager never steps", str(ctx.exception))

    def test_offline_substep_observer_keeps_explicit_error(self):
        with self.assertRaises(botlab_host.BotLabError) as ctx:
            botlab_host.registerSubstepObserver(lambda frame: None)
        self.assertIn("on_substep", str(ctx.exception))

    def test_session_state_dispatches_runtime_calls(self):
        session = _host_runtime.LocalRuntimeSession(SpyPhysics())
        self.addCleanup(session.close)
        botlab_host.set_runtime_session(session)
        self.assertEqual(botlab_host.observe("robot-1"), {"joint_position": [1.0, 2.0, 3.0]})
        botlab_host.applyAction("robot-1", [9.0])
        self.assertEqual(session._physics.applied, [[9.0]])
        self.assertEqual(
            botlab_host.readMujoco("robot-1", "qpos", None, 0, 1), [4.0]
        )

    def test_offline_registration_behavior_is_unchanged(self):
        plan = simple_plan()
        botlab_host.registerPolicyController(plan)
        self.assertEqual(botlab_host.ACTIVE.policy_controller_plan["nodes"], plan["nodes"])
        botlab_host.registerPolicyController(plan, modifier=lambda action: action)
        self.assertTrue(botlab_host.ACTIVE.plan_has_modifier)


class SessionPlanLoopTest(unittest.TestCase):
    def tearDown(self):
        botlab_host.set_runtime_session(None)

    def make_session(self, **kwargs):
        physics = SpyPhysics(**kwargs.pop("physics_kwargs", {}))
        session = _host_runtime.LocalRuntimeSession(
            physics, registry=FAKE_REGISTRY,
            control_hz=kwargs.pop("control_hz", 50),
            physics_hz=kwargs.pop("physics_hz", 200),
            **kwargs
        )
        self.addCleanup(session.close)
        return session, physics

    def test_plan_loop_fill_step_payload_substeps_broadcast(self):
        display = FakeDisplay()
        display.send({"type": "play", "playing": True})
        session, physics = self.make_session(display=display, physics_kwargs={"stop_after": 3})
        session.registerPolicyController(simple_plan())
        steps = session.run()
        self.assertEqual(steps, 3)
        # per control step: fill -> executor step -> step(4 substeps, raw ctrl) -> after
        first_cycle = physics.calls[physics.calls.index("fill"):physics.calls.index("after") + 1]
        self.assertEqual(
            first_cycle,
            ["fill", ("step", 4, [1.0, 2.0], None), "after"],
        )
        self.assertEqual(len(display.frames), 3)
        self.assertEqual(display.frames[0], (0.0, [0.0, 0.0, 1.0], [0.0]))
        # The runner's own actuator forces ride along every frame (the page's torque tiles).
        self.assertEqual(display.forces, [[0.0], [0.0], [0.0]])

    def test_position_pd_output_routes_substep_view(self):
        class PdStub:
            def __init__(self):
                self.output_buffers = [[0.0]]

            def init(self, config, input_dims):
                pass

            def compute(self, inputs):
                pass

            def get_substep_pd(self):
                return {
                    "target": [0.5], "kps": [40.0], "kds": [4.0],
                    "effort_min": [-10.0], "effort_max": [10.0],
                }

        physics = SpyPhysics(stop_after=1)
        # One joint, floating base: the PD view's robot-local indices land
        # after the base in the composed model.
        physics.layouts["robot-1"] = {**SpyPhysics.LAYOUT, "dimension": 1, "qpos_offset": 7, "qvel_offset": 6}
        session = _host_runtime.LocalRuntimeSession(
            physics,
            registry={**FAKE_REGISTRY, "proc-pd": PdStub},
        )
        self.addCleanup(session.close)
        session.registerPolicyController({
            "robot": "robot-1",
            "nodes": [
                {"id": "c", "type": "obs-constant", "data": {"values": [1.0, 2.0]}},
                {"id": "pd", "type": "proc-pd", "data": {}},
                {"id": "sink", "type": "out-scope", "data": {}},
            ],
            "edges": [
                {"id": "e1", "source": "c", "target": "pd"},
                {"id": "e2", "source": "pd", "target": "sink"},
            ],
            "output": {"policyActionNodeId": "c", "pdNodeId": "pd"},
        })
        session.run()
        pd_calls = [c for c in physics.calls if isinstance(c, tuple) and c[0] == "step"]
        self.assertEqual(len(pd_calls), 1)
        _label, _steps, ctrl, substep_pd = pd_calls[0]
        self.assertIsNone(ctrl)
        self.assertEqual(substep_pd["target"].tolist(), [0.5])
        self.assertEqual(substep_pd["kps"].tolist(), [40.0])
        self.assertEqual(substep_pd["effort_min"].tolist(), [-10.0])
        # The processor's robot-local indices, shifted into the model by the
        # robot's layout; a single PD owner composes no ctrl buffer.
        self.assertEqual(substep_pd["ctrl_indices"].tolist(), [0])
        self.assertEqual(substep_pd["qpos_indices"].tolist(), [7])
        self.assertEqual(substep_pd["qvel_indices"].tolist(), [6])

    def test_plan_metrics_publish_scalar_node_outputs_every_step(self):
        display = FakeDisplay()
        session, _physics = self.make_session(display=display)
        output = simple_plan()["output"]

        def plan(metrics):
            return {
                "robot": "robot-1",
                "nodes": [
                    {"id": "c", "type": "obs-constant", "data": {"values": [1.0, 2.0]}},
                    {"id": "speed", "type": "obs-constant", "data": {"values": [7.5]}},
                    {"id": "sink", "type": "out-scope", "data": {}},
                ],
                "edges": [{"id": "e1", "source": "c", "target": "sink"}],
                "output": output,
                "metrics": metrics,
            }

        session.registerPolicyController(plan({"speed": {"nodeId": "speed", "outputSlot": 0}}))
        session.run(max_control_steps=2)
        self.assertEqual(display.metrics, [{"speed": 7.5}, {"speed": 7.5}])

        # The browser's metric bindings only accept scalar node outputs.
        for metrics, message in [
            ({"c0": {"nodeId": "c", "outputSlot": 0}}, "must reference a scalar output"),
            ({"ghost": {"nodeId": "ghost", "outputSlot": 0}}, 'Observed node "ghost" does not exist'),
            ({"slot": {"nodeId": "speed", "outputSlot": 1}}, "must reference a scalar output"),
            ({"bool": {"nodeId": "speed", "outputSlot": True}}, "must reference a scalar output"),
            ({"extra": {"nodeId": "speed", "outputSlot": 0, "label": "x"}},
             "only accepts nodeId and outputSlot"),
        ]:
            with self.subTest(metrics=metrics):
                with self.assertRaises(ValueError) as ctx:
                    session.registerPolicyController(plan(metrics))
                self.assertIn(message, str(ctx.exception))

    def test_missing_policy_output_is_explicit(self):
        class NoOutputSource(ConstantSource):
            def init(self, config, input_dims):
                ConstantSource.init(self, config, input_dims)

        session, _physics = self.make_session()
        plan = simple_plan(output={"policyActionNodeId": "ghost"})
        session.registerPolicyController(plan)
        with self.assertRaises(RuntimeError) as ctx:
            session.run()
        self.assertIn("policy action output is unavailable", str(ctx.exception))

    def test_modifier_without_hook_node_is_explicit(self):
        session, _physics = self.make_session()
        with self.assertRaises(RuntimeError) as ctx:
            session.registerPolicyController(simple_plan(), modifier=lambda action: action)
        self.assertIn("no proc-action-hook node", str(ctx.exception))

    def test_run_without_controller_is_explicit(self):
        session, _physics = self.make_session()
        with self.assertRaises(RuntimeError) as ctx:
            session.run()
        self.assertIn("no controller", str(ctx.exception))

    def test_bad_frequency_ratio_is_explicit(self):
        session, _physics = self.make_session(control_hz=30, physics_hz=200)
        session.registerPolicyController(simple_plan())
        with self.assertRaises(RuntimeError) as ctx:
            session.run()
        self.assertIn("multiple of control_hz", str(ctx.exception))

    def test_motion_data_is_injected_before_compile(self):
        session, physics = self.make_session()
        plan = {
            "nodes": [
                {
                    "id": "m",
                    "type": "proc-motion-sample",
                    "data": {"motionSource": "walk.npz"},
                },
                {"id": "sink", "type": "out-scope", "data": {}},
            ],
            "edges": [
                {"id": "e1", "source": "m", "target": "sink",
                 "sourcePort": "out-0", "targetPort": "in-0"},
            ],
        }
        # The fake registry skips real motion validation; assert the injection
        # channel (config["motionData"]) that the real processor consumes.
        captured = {}

        class MotionProbe:
            def __init__(self):
                self.output_buffers = [[0.0]]

            def init(self, config, input_dims):
                captured.update(config)

            def compute(self, inputs):
                pass

        session._registry = {**FAKE_REGISTRY, "proc-motion-sample": MotionProbe}
        session.registerPolicyController(plan)
        self.assertIn(("load_motion", "walk.npz"), physics.calls)
        self.assertEqual(captured["motionData"], {"marker": "walk.npz"})
        # The plan dict itself stays untouched apart from the injected copy.
        self.assertNotIn("motionData", plan["nodes"][0]["data"])


class SessionCustomLoopTest(unittest.TestCase):
    def tearDown(self):
        botlab_host.set_runtime_session(None)

    def test_custom_controller_observe_apply_substeps_each_step(self):
        physics = SpyPhysics(stop_after=2)
        session = _host_runtime.LocalRuntimeSession(physics, registry=FAKE_REGISTRY)
        self.addCleanup(session.close)
        seen = []

        def step_callback(dt, time, index):
            observation = session.observe("robot-1")
            seen.append((observation, dt, time, index))
            session.applyAction("robot-1", [float(index)] * 3)

        session.registerStep(step_callback, ["robot-1"])
        steps = session.run()
        self.assertEqual(steps, 2)
        # The frozen frame: the Robot.observe() fields read off the physics
        # state in the robot's layout (complete qpos/qvel vectors).
        first, dt, time, index = seen[0]
        self.assertEqual((dt, time, index), (0.02, 0.0, 0))
        self.assertEqual(first["joint_position"], [1.0, 2.0, 3.0])
        self.assertEqual(first["joint_velocity"], [1.0, 2.0, 3.0])
        self.assertEqual(first["qpos"], physics.data.qpos)
        self.assertEqual(first["qvel"], physics.data.qvel)
        self.assertEqual(first["joint_torque"], [0.5, 0.25, 0.0])
        self.assertEqual(first["base_position"], [0.0, 0.0, 1.0])
        self.assertEqual(first["base_quaternion"], [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(first["base_velocity"], physics.data.qvel[:6])
        # The step never queues into the adapter: the actions of the step are
        # composed into one payload that the physics owner applies.
        self.assertEqual(physics.applied, [])
        # No plan and no bound field: nothing is filled, the frame is read
        # off the state and each step is one payload application.
        self.assertEqual(
            physics.calls,
            ["reset", ("step", 4, [0.0, 0.0, 0.0], None), "after",
             ("step", 4, [1.0, 1.0, 1.0], None), "after"],
        )


class SessionObservationBindingTest(unittest.TestCase):
    """Robot.bind_observations() on the native session: bound before the run,
    sampled with the base state, and frozen for the step's controllers."""

    QUERY = {"type": "obs-mujoco-query", "data": {"query": "site.xpos", "target": "tool", "dim": 3}}
    BASE = {"joint_position": [1.0, 2.0, 3.0]}
    WITH_TOOL = {"joint_position": [1.0, 2.0, 3.0], "tool": [7.0, 8.0, 9.0]}

    def tearDown(self):
        botlab_host.set_runtime_session(None)
        botlab_host.project_state().reset()

    def make_session(self, **kwargs):
        physics = SpyPhysics(stop_after=2)
        session = _host_runtime.LocalRuntimeSession(physics, registry=FAKE_REGISTRY, **kwargs)
        self.addCleanup(session.close)
        return session, physics

    def test_bindings_are_validated_and_bound_before_the_controller(self):
        session, _physics = self.make_session()
        session.registerObservations("robot-1", {"tool": self.QUERY})
        session.registerObservations("robot-1", {"load": self.QUERY})
        self.assertEqual(sorted(session._observation_bindings["robot-1"]), ["load", "tool"])
        # A stored copy: a later edit of the caller's dict never reaches a step.
        self.assertIsNot(session._observation_bindings["robot-1"]["tool"], self.QUERY)
        with self.assertRaisesRegex(ValueError, "invalid or duplicate observation 'tool'"):
            session.registerObservations("robot-1", {"tool": self.QUERY})
        with self.assertRaisesRegex(ValueError, "invalid or duplicate observation 'qpos'"):
            session.registerObservations("robot-1", {"qpos": self.QUERY})
        with self.assertRaisesRegex(ValueError, "requires a direct MuJoCo query Signal"):
            session.registerObservations("robot-1", {"bad": {"type": "obs-dof-pos", "data": {"dim": 1}}})
        with self.assertRaisesRegex(ValueError, "requires named signals"):
            session.registerObservations("robot-1", {})
        _declare_robot()
        session.registerStep(lambda dt, time, index: session.applyAction("robot-1", [0.0]), ["robot-1"])
        with self.assertRaisesRegex(RuntimeError, "before Simulation.run"):
            session.registerObservations("robot-1", {"late": self.QUERY})
        # Nor once a native plan registered.
        session, _physics = self.make_session()
        session.registerPolicyController(simple_plan())
        with self.assertRaisesRegex(RuntimeError, "before Simulation.run"):
            session.registerObservations("robot-1", {"late": self.QUERY})
        self.assertNotIn("robot-1", session._observation_bindings)

    def test_bindings_for_a_robot_without_controller_are_explicit(self):
        session, _physics = self.make_session()
        session.registerObservations("ghost", {"tool": self.QUERY})
        _declare_robot()
        with self.assertRaisesRegex(RuntimeError, "observations for unknown robots: \\['ghost'\\]"):
            session.registerStep(lambda dt, time, index: None, ["robot-1"])

    def test_step_reads_one_frozen_frame_with_the_bound_fields(self):
        session, physics = self.make_session()
        session.registerObservations("robot-1", {"tool": self.QUERY})
        _declare_robot()
        seen = []

        def step_callback(dt, time, index):
            first = session.observe("robot-1")
            first["tool"].append(99.0)
            first["joint_position"][0] = -1.0
            seen.append(session.observe("robot-1"))
            session.applyAction("robot-1", [0.0] * 3)

        session.registerStep(step_callback, ["robot-1"])
        self.assertEqual(session.run(), 2)
        # Every read of a step returns the frame frozen before the callback,
        # bound fields included, each read its own copy.
        picked = [
            {name: entry[name] for name in ("joint_position", "tool")} for entry in seen
        ]
        self.assertEqual(picked, [self.WITH_TOOL, self.WITH_TOOL])
        # The bound field is an observation binding of its robot's scope that
        # the step's snapshot filled; the live read is not used inside a step.
        self.assertEqual(physics.observation_requests, [])
        self.assertEqual(len(physics.fill_requests), 2)
        for request in physics.fill_requests:
            (binding,) = request
            self.assertEqual(
                (binding["type"], binding["field"], binding["owner"], binding["nodeId"]),
                ("obs-mujoco-query", "tool", "robot-1", "robot-1:field:tool"),
            )
            self.assertEqual(binding["data"], self.QUERY["data"])
            self.assertEqual((binding["qposOffset"], binding["qvelOffset"]), (0, 0))

    def test_observe_outside_a_step_reads_the_live_state(self):
        session, physics = self.make_session()
        session.registerObservations("robot-1", {"tool": self.QUERY})
        _declare_robot()
        # No step is running: the public live read keeps its behaviour, bound
        # fields sampled off the same state.
        self.assertEqual(session.observe("robot-1"), self.WITH_TOOL)
        physics.bound = [4.0, 5.0, 6.0]
        self.assertEqual(session.observe("robot-1")["tool"], [4.0, 5.0, 6.0])
        self.assertEqual(physics.observation_requests[-1], ("robot-1", {"tool": self.QUERY}))

    def test_observe_without_bindings_reads_the_base_state_live(self):
        session, physics = self.make_session()
        self.assertEqual(session.observe("robot-1"), self.BASE)
        self.assertEqual(physics.observation_requests, [("robot-1", None)])

    def test_scene_events_need_a_simulator_side_scene(self):
        session, _physics = self.make_session()
        with self.assertRaisesRegex(RuntimeError, "emit_scene.*scene module"):
            session.emitScene({"kind": "ball"})
        with self.assertRaisesRegex(RuntimeError, "scene_events.*scene module"):
            session.sceneEvents()


class SessionDelegationTest(unittest.TestCase):
    def tearDown(self):
        botlab_host.set_runtime_session(None)

    def test_request_reset_and_metrics_route_through_session(self):
        physics = SpyPhysics()
        display = FakeDisplay()
        session = _host_runtime.LocalRuntimeSession(physics, display=display, registry=FAKE_REGISTRY)
        self.addCleanup(session.close)
        botlab_host.set_runtime_session(session)
        botlab_host.requestReset("test reset")
        botlab_host.updateMetrics({"speed": 1.5})
        self.assertIn(("request_reset", "test reset"), physics.calls)
        self.assertEqual(display.metrics, [{"speed": 1.5}])

    def test_overlay_and_controls_hud_route_through_session(self):
        physics = SpyPhysics()
        display = FakeDisplay()
        session = _host_runtime.LocalRuntimeSession(physics, display=display, registry=FAKE_REGISTRY)
        self.addCleanup(session.close)
        botlab_host.set_runtime_session(session)
        overlay = {"tag": {"kind": "label", "body": "pelvis", "text": "P1"}}
        items = [{"input": "W", "action": "Move"}]
        botlab_host.updateOverlay(overlay)
        botlab_host.updateControlsHud(items)
        self.assertEqual(display.overlays, [overlay])
        self.assertEqual(display.controls_hud, [items])

    def test_overlay_and_controls_hud_reject_bad_payloads_headless(self):
        # Presentation channels validate even when there is nothing to render:
        # a malformed update must not disappear silently.
        session = _host_runtime.LocalRuntimeSession(SpyPhysics(), registry=FAKE_REGISTRY)
        self.addCleanup(session.close)
        with self.assertRaisesRegex(TypeError, "overlay.update\\(\\) expects a mapping"):
            session.updateOverlay([("tag", {})])
        with self.assertRaisesRegex(TypeError, "controls_hud.update\\(\\) expects a list"):
            session.updateControlsHud({"input": "W"})
        # Valid values are accepted and dropped without a display.
        session.updateOverlay({})
        session.updateControlsHud([])

    def test_apply_external_force_reports_local_runtime_gap(self):
        session = _host_runtime.LocalRuntimeSession(SpyPhysics(), registry=FAKE_REGISTRY)
        self.addCleanup(session.close)
        botlab_host.set_runtime_session(session)
        with self.assertRaisesRegex(RuntimeError, "not supported by the local runtime"):
            botlab_host.applyExternalForce("robot-1", "pelvis", [1.0, 0.0, 0.0])


class RunnerConfigurationTest(unittest.TestCase):
    def test_display_port_accepts_only_explicit_tcp_port_range(self):
        self.assertIsNone(runtime_run._display_port({}))
        self.assertIsNone(runtime_run._display_port({"BOTLAB_DISPLAY_PORT": "  "}))
        self.assertEqual(
            runtime_run._display_port({"BOTLAB_DISPLAY_PORT": " 8765 "}), 8765
        )
        for value in ("0", "65536", "1.5", "abc", "-1", "+5"):
            with self.subTest(value=value), self.assertRaises(RuntimeError) as ctx:
                runtime_run._display_port({"BOTLAB_DISPLAY_PORT": value})
            self.assertIn("integer from 1 to 65535", str(ctx.exception))

    def test_runner_preserves_primary_error_and_releases_session_and_display(self):
        manifest = {
            "name": "broken",
            "control_hz": 50,
            "physics_hz": 200,
            "resources": [{
                "id": "robot", "kind": "robot", "source": "robot.xml", "config": {},
            }],
        }
        state = mock.Mock()
        state.manifest.return_value = manifest
        physics = SimpleNamespace(
            model=object(),
            _mujoco=object(),
            data=SimpleNamespace(
                qpos=SimpleNamespace(shape=(1,)),
                qvel=SimpleNamespace(shape=(1,)),
            ),
        )
        session = mock.Mock()
        session.close.side_effect = RuntimeError("close failed")
        display = mock.Mock(port=8765)
        original_directory = os.getcwd()
        primary_error = RuntimeError("main failed")

        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(runtime_run, "_parse_args", return_value=("/project", None)))
            stack.enter_context(mock.patch.object(runtime_run, "_require_runtime"))
            stack.enter_context(mock.patch.object(runtime_run, "_declare_project", return_value=state))
            stack.enter_context(mock.patch.object(runtime_run, "_build_physics", return_value=physics))
            stack.enter_context(mock.patch.object(runtime_run.runpy, "run_path", side_effect=primary_error))
            stack.enter_context(mock.patch(
                "botlab._runtime._host_runtime.LocalRuntimeSession",
                return_value=session,
            ))
            stack.enter_context(mock.patch("botlab._runtime._host_runtime.PooledModelRuntime"))
            stack.enter_context(mock.patch("botlab._runtime._display.DisplayServer", return_value=display))
            stack.enter_context(mock.patch.dict(os.environ, {"BOTLAB_DISPLAY": "1"}, clear=False))
            with self.assertRaisesRegex(RuntimeError, "main failed") as raised:
                runtime_run.main(["botlab.run", "/project"])

        self.assertIs(raised.exception, primary_error)
        if hasattr(primary_error, "__notes__"):
            self.assertIn("cleanup failed: close failed", primary_error.__notes__[0])
        self.assertIsNone(botlab_host._runtime_session)
        session.close.assert_called_once_with()
        display.stop.assert_called_once_with()
        self.assertEqual(os.getcwd(), original_directory)


class PacerTest(unittest.TestCase):
    @staticmethod
    def _busy(seconds):
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            pass

    def test_pacer_keeps_the_control_period_on_short_waits(self):
        # macOS time.sleep overshoots a 20 ms wait by ~5-7 ms; the spin tail
        # keeps 50 Hz at 50 Hz (allow 1 ms of slack per step for the scheduler).
        pacer = _host_runtime._Pacer(50)
        started = time.perf_counter()
        for _ in range(20):
            pacer.wait()
        elapsed = time.perf_counter() - started
        self.assertGreaterEqual(elapsed, 20 * 0.020)
        self.assertLess(elapsed, 20 * 0.020 + 0.020)

    def test_step_work_counts_toward_its_period(self):
        # 2 ms of work between waits still make a 20 ms step, not 22 ms.
        pacer = _host_runtime._Pacer(50)
        started = time.perf_counter()
        for _ in range(20):
            self._busy(0.002)
            pacer.wait()
        elapsed = time.perf_counter() - started
        self.assertGreaterEqual(elapsed, 20 * 0.020)
        self.assertLess(elapsed, 20 * 0.020 + 0.020)

    def test_a_stall_re_anchors_instead_of_catching_up(self):
        pacer = _host_runtime._Pacer(50)
        pacer.wait()
        self._busy(0.100)
        started = time.perf_counter()
        pacer.wait()
        # No burst after the stall: a full period, not the overdue one.
        self.assertGreaterEqual(time.perf_counter() - started, 0.020 - 0.001)


class InteractiveDisplayClockTest(unittest.TestCase):
    """``botlab run --native`` with a browser attached: the loop waits for the
    page, paces itself to control_hz and applies browser commands between
    steps. A step cap marks a batch run that never enters this mode."""

    def tearDown(self):
        botlab_host.set_runtime_session(None)
        botlab_host.project_state().reset()

    def _wait_until(self, predicate, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.005)
        self.fail("condition not reached in time")

    def test_clock_waits_for_the_page_and_applies_commands_between_steps(self):
        botlab_host.project_state().reset("/project")
        botlab_host.declareProject(
            "p", 50, 200, {"gain": {"default": 1.0, "range": [0.0, 5.0]}}
        )
        display = FakeDisplay()
        display.clients = 0
        physics = SpyPhysics(stop_after=6)
        session = _host_runtime.LocalRuntimeSession(
            physics, display=display, registry=FAKE_REGISTRY
        )
        self.addCleanup(session.close)
        botlab_host.set_runtime_session(session)
        session.registerPolicyController(simple_plan())
        result = []
        worker = threading.Thread(target=lambda: result.append(session.run()), daemon=True)
        worker.start()
        try:
            # No page yet: the clock holds and nothing steps.
            time.sleep(0.1)
            self.assertEqual(physics.control_steps, 0)
            self.assertEqual(display.frames, [])

            # The page attaches but has not sent play yet: still held.
            display.clients = 1
            time.sleep(0.1)
            self.assertEqual(physics.control_steps, 0)
            self.assertEqual(display.frames, [])

            # First play: the clock starts and says so.
            display.send({"type": "play", "id": "start", "playing": True})
            self._wait_until(lambda: ("start", True, None) in display.replies)
            self._wait_until(lambda: physics.control_steps >= 1)
            self.assertEqual(
                display.states()[0], {"type": "state", "playing": True, "step": 0, "time": 0.0}
            )

            # Pause: steps stop, the ack arrives, the state flips.
            display.send({"type": "play", "id": "p1", "playing": False})
            self._wait_until(lambda: ("p1", True, None) in display.replies)
            paused_at = physics.control_steps
            time.sleep(0.1)
            self.assertEqual(physics.control_steps, paused_at)
            self.assertEqual(display.states()[-1]["playing"], False)

            # Parameter edits land without a step; range checks still apply.
            display.send({"type": "parameter", "id": "pa1", "name": "gain", "value": 2.5})
            self._wait_until(lambda: ("pa1", True, None) in display.replies)
            self.assertEqual(botlab_host.parameter("gain"), 2.5)
            display.send({"type": "parameter", "id": "pa2", "name": "gain", "value": 9.0})
            self._wait_until(lambda: any(reply[0] == "pa2" for reply in display.replies))
            rejected = [reply for reply in display.replies if reply[0] == "pa2"]
            self.assertEqual(len(rejected), 1)
            self.assertFalse(rejected[0][1])
            self.assertIn("outside its range", rejected[0][2])
            self.assertEqual(botlab_host.parameter("gain"), 2.5)

            # Forwarded keys reach the custom-controller input surface.
            display.send({"type": "keys", "pressed": ["KeyW", "Space"]})
            self._wait_until(lambda: session.key_pressed("KeyW"))
            self.assertTrue(botlab_host.keyPressed("KeyW"))
            self.assertTrue(botlab_host.keyPressed("Space"))
            self.assertFalse(botlab_host.keyPressed("KeyA"))

            # Reset while paused: the reset pose goes out at once, no step.
            resets_before = physics.calls.count("reset")
            frames_before = len(display.frames)
            display.send({"type": "reset", "id": "r1"})
            self._wait_until(lambda: ("r1", True, None) in display.replies)
            self._wait_until(
                lambda: physics.calls.count("reset") > resets_before
                and len(display.frames) > frames_before
            )
            self.assertEqual(display.frames[-1][0], 0.0)
            self.assertEqual(physics.control_steps, paused_at)
            self.assertEqual(display.states()[-1], {"type": "state", "playing": False, "step": 0, "time": 0.0})

            # Resume: the run continues from the reset and ends at the cap.
            display.send({"type": "play", "playing": True})
            worker.join(timeout=10)
            self.assertFalse(worker.is_alive())
            self.assertEqual(result[0] + paused_at, 6)
            self.assertEqual(display.states()[-1]["playing"], True)
            stats = [message for message in display.messages if message["type"] == "stats"]
            self.assertGreater(len(stats), 0)
            self.assertEqual(set(stats[-1]), {"type", "step", "fps", "realTimeFactor"})
        finally:
            display.clients = 1
            display.send({"type": "play", "playing": True})
            worker.join(timeout=5)

    def test_clock_holds_again_when_the_viewer_leaves(self):
        display = FakeDisplay()
        physics = SpyPhysics(stop_after=4)
        session = _host_runtime.LocalRuntimeSession(
            physics, display=display, registry=FAKE_REGISTRY
        )
        self.addCleanup(session.close)
        session.registerPolicyController(simple_plan())
        display.send({"type": "play", "playing": True})
        result = []
        worker = threading.Thread(target=lambda: result.append(session.run()), daemon=True)
        worker.start()
        try:
            self._wait_until(lambda: physics.control_steps >= 1)
            display.clients = 0
            self._wait_until(lambda: display.states()[-1]["playing"] is False)
            left_at = physics.control_steps
            time.sleep(0.1)
            self.assertEqual(physics.control_steps, left_at)
            display.clients = 1
            self._wait_until(lambda: display.states()[-1]["playing"] is True)
        finally:
            display.clients = 1
            worker.join(timeout=10)
        self.assertEqual(result, [4])

    def test_a_completed_run_holds_until_the_browser_replays(self):
        """end_after_steps completes a run: the browser is told the clock
        stopped and stays in charge — play replays from the initial state."""
        display = FakeDisplay()
        physics = SpyPhysics(stop_after=5)
        session = _host_runtime.LocalRuntimeSession(
            physics, display=display, registry=FAKE_REGISTRY
        )
        self.addCleanup(session.close)
        session.registerPolicyController(simple_plan())
        session._run_step_limit = lambda parameters: 3
        display.send({"type": "play", "playing": True})
        result = []
        worker = threading.Thread(target=lambda: result.append(session.run()), daemon=True)
        worker.start()
        try:
            self._wait_until(
                lambda: display.states()
                and display.states()[-1]["playing"] is False
                and physics.control_steps == 3
            )
            time.sleep(0.1)
            self.assertEqual(physics.control_steps, 3)

            resets_before = physics.calls.count("reset")
            display.send({"type": "play", "id": "replay", "playing": True})
            self._wait_until(lambda: ("replay", True, None) in display.replies)
            self._wait_until(lambda: physics.calls.count("reset") > resets_before)
            self.assertTrue(display.states()[-1]["playing"])
            worker.join(timeout=10)
            self.assertFalse(worker.is_alive())
            # Two more steps after the replay, then the spy's own stop ends the run.
            self.assertEqual(result, [2])
        finally:
            worker.join(timeout=5)

    def test_step_capped_runs_never_enter_the_interactive_clock(self):
        display = FakeDisplay()
        display.clients = 0
        display.send({"type": "play", "playing": False})
        physics = SpyPhysics(stop_after=10)
        session = _host_runtime.LocalRuntimeSession(
            physics, display=display, registry=FAKE_REGISTRY
        )
        self.addCleanup(session.close)
        session.registerPolicyController(simple_plan())
        self.assertEqual(session.run(3), 3)
        self.assertEqual(len(display.frames), 3)
        self.assertEqual(display.messages, [])
        self.assertEqual(display.replies, [])
        self.assertEqual(display.commands, [{"id": None, "type": "play", "playing": False}])

    def test_forwarded_input_reaches_the_physics_and_the_input_snapshot(self):
        """The presentation page forwards raw device state; the runner owns the
        semantics: drag/place hit the physics, pads reach the input surface,
        reset carries its placement."""
        display = FakeDisplay()
        physics = SpyPhysics(stop_after=20)
        session = _host_runtime.LocalRuntimeSession(
            physics, display=display, registry=FAKE_REGISTRY
        )
        self.addCleanup(session.close)
        botlab_host.set_runtime_session(session)
        session.registerPolicyController(simple_plan())
        display.send({"type": "play", "playing": True})
        worker = threading.Thread(target=lambda: session.run(), daemon=True)
        worker.start()
        try:
            self._wait_until(lambda: physics.control_steps >= 1)
            # Paused, so the placement lands between steps like the browser's.
            display.send({"type": "play", "id": "pause", "playing": False})
            self._wait_until(lambda: ("pause", True, None) in display.replies)
            pad = {
                "id": "pad", "index": 0, "connected": True, "axes": [0, -1, 0, 0],
                "buttons": [{"pressed": True, "value": 1}],
            }
            display.send({"type": "gamepad", "pads": [pad]})
            display.send({"type": "touch", "active": True, "pressed": ["accelerator", "turnLeft"]})
            display.send({"type": "drag", "bodyID": 1, "force": [0, 0, 5], "point": [0.1, 0.2, 0.3]})
            frames_before = len(display.frames)
            display.send({"type": "place", "bodyID": 1, "offset": [0.5, 0, 0]})
            self._wait_until(lambda: ("place", 1, [0.5, 0.0, 0.0]) in physics.calls)
            self.assertIn(("drag", 1, [0.0, 0.0, 5.0], [0.1, 0.2, 0.3]), physics.calls)
            # Held clock: the moved pose reaches the page without a step.
            self._wait_until(lambda: len(display.frames) == frames_before + 1)
            self.assertTrue(botlab_host.gamepadPressed(0, 0))
            self.assertFalse(botlab_host.gamepadPressed(0, 1))
            self.assertAlmostEqual(botlab_host.gamepadAxis(0, 1), -1.0)
            self.assertTrue(all(reply[1] for reply in display.replies if reply[0] is not None))

            display.send({"type": "reset", "id": "respawn", "placement": "nearby"})
            self._wait_until(lambda: ("respawn", True, None) in display.replies)
            self._wait_until(lambda: "nearby" in physics.resets)
            # A reset without a placement is the initial pose.
            display.send({"type": "reset"})
            self._wait_until(lambda: physics.resets.count("initial") >= 1)
        finally:
            display.send({"type": "play", "playing": True})
            worker.join(timeout=10)
        self.assertFalse(worker.is_alive())

    def test_registration_and_steps_publish_what_the_page_renders_from(self):
        """commandNodes at registration (HUD, claimed keys, touch buttons);
        readback per step when it changes, as an intro frame so a page attached
        while the robot idles still learns the current values; claimedKeys as
        Python queries keys."""
        botlab_host.project_state().reset("/project")
        botlab_host.declareProject(
            "p", 50, 200, {"forward": {"default": 0.5, "range": [-1.0, 1.0]}}
        )
        display = FakeDisplay()
        physics = SpyPhysics(stop_after=12)
        registry = {**FAKE_REGISTRY, "obs-commands": ConstantSource}
        session = _host_runtime.LocalRuntimeSession(
            physics, display=display, registry=registry
        )
        self.addCleanup(session.close)
        botlab_host.set_runtime_session(session)
        command_node = {
            "id": "cmd", "type": "obs-commands",
            "data": {"dim": 1, "values": [0.0], "commandMode": "keyboard",
                     "parameterNames": ["forward"]},
        }
        plan = simple_plan()
        plan["nodes"].insert(0, command_node)
        session.registerPolicyController(plan)
        # The page gets the nodes as registered: imuSensors is resolved once
        # at plan load (mujocoPolicyController.parseNode), as in the browser.
        self.assertEqual(display.intro, [{
            "type": "commandNodes",
            "plans": [{"owner": None, "nodes": [
                {**command_node, "data": {**command_node["data"], "imuSensors": False}}
            ]}],
        }])

        from botlab._runtime import _command_input

        # The command vector is read before the step counter advances: steps
        # 1-2 report 0.5, step 3 onward 1.0.
        physics.fill_observations = lambda executor, last_action=None, parameters=None: (
            _command_input.report_command_readback(
                "cmd", command_node["data"], [0.5 if physics.control_steps < 2 else 1.0]
            )
        )
        display.send({"type": "play", "playing": True})
        worker = threading.Thread(target=lambda: session.run(), daemon=True)
        worker.start()

        def readbacks():
            return [message for message in display.intro if message["type"] == "readback"]

        try:
            self._wait_until(lambda: len(readbacks()) == 2)
            # Unchanged readback is not resent: the page's reportCommand contract.
            self.assertEqual(readbacks(), [
                {"type": "readback", "values": {"forward": 0.5}},
                {"type": "readback", "values": {"forward": 1.0}},
            ])
            display.send({"type": "keys", "pressed": ["KeyW"]})
            self._wait_until(lambda: botlab_host.keyPressed("w"))
            self._wait_until(lambda: len(display.intro) == 4)
            self.assertEqual(display.intro[-1], {"type": "claimedKeys", "codes": ["KeyW"]})
        finally:
            worker.join(timeout=10)
        self.assertFalse(worker.is_alive())


class PooledModelRuntimePathTest(unittest.TestCase):
    def tearDown(self):
        botlab_host.project_state().reset()

    def test_custom_predict_resolves_declared_source_with_runner_resolver(self):
        class Input:
            name = "input"
            shape = [1, 2]

        class Bound:
            inputs = {"input": np.zeros((1, 2), np.float32)}
            outputs = {"output": np.array([[3.0]], np.float32)}

            def run(self):
                self.values = self.inputs["input"].copy()

        class Session:
            bound = Bound()

            def get_inputs(self):
                return [Input()]

            def get_outputs(self):
                return [SimpleNamespace(name="output")]

            def bind(self, shapes):
                return self.bound

        class Pool:
            def __init__(self):
                self.path = None
                self.session = Session()

            def get(self, resource_id, path):
                self.path = (resource_id, path)
                return self.session

        botlab_host.project_state().reset("/project")
        botlab_host.declareResource(
            "model", "actor", "models/actor.onnx", None, None, {}
        )
        pool = Pool()
        runtime = _host_runtime.PooledModelRuntime(
            pool=pool, path_resolver=lambda source: "/assets/" + source
        )
        result = asyncio.run(runtime.predict("actor", [1.0, 2.0]))
        self.assertEqual(pool.path, ("actor", "/assets/models/actor.onnx"))
        self.assertEqual(result, [3.0])
        np.testing.assert_array_equal(Session.bound.values, [[1.0, 2.0]])

    def test_predict_model_without_model_runtime_is_explicit(self):
        session = _host_runtime.LocalRuntimeSession(SpyPhysics(), registry=FAKE_REGISTRY)
        self.addCleanup(session.close)
        with self.assertRaises(RuntimeError) as ctx:
            session._loop.run_until_complete(session.predictModel("actor.onnx", [0.0]))
        self.assertIn("without one", str(ctx.exception))

    def test_async_custom_controller_step_drives_through_session_loop(self):
        physics = SpyPhysics(stop_after=2)
        session = _host_runtime.LocalRuntimeSession(physics, registry=FAKE_REGISTRY)
        self.addCleanup(session.close)

        async def step_callback(dt, time, index):
            await asyncio.sleep(0)
            observation = await session_loop_probe(session)
            session.applyAction("robot-1", [float(observation["joint_position"][0]) + index] * 3)

        async def session_loop_probe(current_session):
            return current_session.observe("robot-1")

        session.registerStep(step_callback, ["robot-1"])
        self.assertEqual(session.run(), 2)
        steps = [call for call in physics.calls if isinstance(call, tuple) and call[0] == "step"]
        self.assertEqual([call[2] for call in steps], [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
        self.assertEqual(physics.applied, [])

    def test_async_action_hook_modifier_runs_inside_plan_loop(self):
        from botlab._runtime._processors._output import ActionHookProcessor

        physics = SpyPhysics(stop_after=1)
        session = _host_runtime.LocalRuntimeSession(
            physics,
            registry={**FAKE_REGISTRY, "proc-action-hook": ActionHookProcessor},
        )
        self.addCleanup(session.close)
        plan = {
            "nodes": [
                {"id": "c", "type": "obs-constant", "data": {"values": [3.0]}},
                {"id": "hook", "type": "proc-action-hook", "data": {}},
                {"id": "sink", "type": "out-scope", "data": {}},
            ],
            "edges": [
                {"id": "e1", "source": "c", "target": "hook"},
                {"id": "e2", "source": "hook", "target": "sink"},
            ],
            "output": {
                "policyActionNodeId": "hook",
                "kind": "raw",
                "controlNodeId": "hook",
                "controlOutputSlot": 0,
            },
        }

        async def modifier(action, frame):
            await asyncio.sleep(0)
            return [value * 2 for value in action]

        session.registerPolicyController(plan, modifier=modifier)
        session.run()
        sink = session._executor.get_processor("sink")
        self.assertEqual(sink.received, [[[6.0]]])


class GroupSpyPhysics(SpyPhysics):
    """SpyPhysics + 多机器人 scope/layout 访问器（raw ctrl 长度可配）。"""

    def __init__(self, layouts, ctrl_length=4, **kwargs):
        super().__init__(**kwargs)
        self._layouts = layouts
        self.data = SimpleNamespace(ctrl=[0.0] * ctrl_length)

    def robot_layout(self, robot_id):
        return self._layouts[robot_id]

    def robot_scope(self, robot_id):
        layout = self._layouts[robot_id]
        return {
            "qpos_start": layout["qpos_start"],
            "qvel_start": layout["qvel_start"],
            "actuator_start": layout["actuator_start"],
            "name_prefix": layout.get("name_prefix", ""),
        }

    def compose_payloads(self, actions):
        from botlab._runtime._physics import compose_scoped_actions

        return compose_scoped_actions(self._layouts, actions, self.data.ctrl)


GROUP_LAYOUTS = {
    "first": {
        "dimension": 2, "qpos_offset": 7, "qvel_offset": 6,
        "actuator_start": 0, "qpos_start": 0, "qvel_start": 0, "name_prefix": "",
    },
    "second": {
        "dimension": 2, "qpos_offset": 22, "qvel_offset": 19,
        "actuator_start": 2, "qpos_start": 15, "qvel_start": 13, "name_prefix": "r1_",
    },
}


class ObsStub:
    """is_observation 标记的观测桩：记录 set_data 收到的值。"""

    is_observation = True

    def __init__(self):
        self.output_buffers = [[0.0, 0.0]]
        self.seen = []

    def init(self, config, input_dims):
        pass

    def set_data(self, values):
        self.seen.append(list(values))

    def compute(self, inputs):
        pass


def _group_plan(robot_id, values, kind="raw"):
    output = {"policyActionNodeId": "c"}
    if kind == "raw":
        output.update({"kind": "raw", "controlNodeId": "c"})
    return {
        "robot": robot_id,
        "nodes": [
            {"id": "c", "type": "obs-constant", "data": {"values": values}},
            {"id": "sink", "type": "out-scope", "data": {}},
        ],
        "edges": [{"id": "e", "source": "c", "target": "sink"}],
        "output": output,
    }


def _declare_two_robots():
    import tempfile

    directory = tempfile.mkdtemp(prefix="botlab-group-test-")
    botlab_host.project_state().reset(directory)
    for rid in ("first", "second"):
        botlab_host.declareResource(
            "robot", rid, f"{rid}.xml", None, None,
            {"actionDimension": 2, "jointQposOffset": 7, "jointQvelOffset": 6},
        )


def _declare_robot(robot_id="robot-1"):
    import tempfile

    botlab_host.project_state().reset(tempfile.mkdtemp(prefix="botlab-robot-test-"))
    botlab_host.declareResource(
        "robot", robot_id, f"{robot_id}.xml", None, None,
        {"actionDimension": 3, "jointQposOffset": 7, "jointQvelOffset": 6},
    )


class ImuSensorsPlanLoadTest(unittest.TestCase):
    """imuSensors is resolved once at plan load (mujocoPolicyController.parseNode)."""

    def captured(self, robot, flag="absent"):
        seen = {}

        class Probe(ConstantSource):
            def init(self, config, input_dims):
                seen.update(config)
                ConstantSource.init(self, config, input_dims)

        data = {"values": [1.0]} if flag == "absent" else {"values": [1.0], "imuSensors": flag}
        plan = {
            "nodes": [{"id": "c", "type": "obs-constant", "data": data},
                      {"id": "sink", "type": "out-scope", "data": {}}],
            "edges": [{"id": "e", "source": "c", "target": "sink"}],
        }
        if robot is not None:
            plan["robot"] = robot
        session = _host_runtime.LocalRuntimeSession(
            SpyPhysics(), registry={**FAKE_REGISTRY, "obs-constant": Probe}
        )
        self.addCleanup(session.close)
        session.registerPolicyController(plan)
        return seen.get("imuSensors")

    def test_missing_field_follows_legacy_g1_rule(self):
        self.assertIs(self.captured("g1"), True)
        self.assertIs(self.captured("robot"), False)
        self.assertIs(self.captured(None), False)

    def test_explicit_field_wins_both_ways(self):
        self.assertIs(self.captured("g1", False), False)
        self.assertIs(self.captured("robot", True), True)

    def test_non_boolean_is_an_error(self):
        with self.assertRaisesRegex(RuntimeError, "imuSensors must be a boolean"):
            self.captured("robot", "yes")


class SessionGroupLoopTest(unittest.TestCase):
    """Native controller group：逐机器人 plan + 组合 payload（对照 TS scoped actions）。"""

    def tearDown(self):
        botlab_host.set_runtime_session(None)
        botlab_host.project_state().reset()

    def make_session(self, **kwargs):
        physics = GroupSpyPhysics(GROUP_LAYOUTS, **kwargs.pop("physics_kwargs", {}))
        session = _host_runtime.LocalRuntimeSession(
            physics,
            registry=kwargs.pop(
                "registry", {**FAKE_REGISTRY, "obs-stub": ObsStub}
            ),
            control_hz=kwargs.pop("control_hz", 50),
            physics_hz=kwargs.pop("physics_hz", 200),
            **kwargs,
        )
        self.addCleanup(session.close)
        return session, physics

    def test_group_runs_each_robot_plan_and_composes_ctrl(self):
        _declare_two_robots()
        session, physics = self.make_session(physics_kwargs={"stop_after": 2})
        session.registerPolicyController({
            "version": 1,
            "controllers": [
                _group_plan("first", [1.0, 2.0]),
                _group_plan("second", [9.0, 8.0]),
            ],
        })
        steps = session.run()
        self.assertEqual(steps, 2)
        step_calls = [c for c in physics.calls if isinstance(c, tuple) and c[0] == "step"]
        self.assertEqual(step_calls[0], ("step", 4, [1.0, 2.0, 9.0, 8.0], None))
        # 每个控制步：两个机器人各 fill 一次（顺序 = 声明顺序），然后一次组合 payload
        first_cycle = physics.calls[physics.calls.index("fill"):physics.calls.index("after") + 1]
        self.assertEqual(
            first_cycle,
            ["fill", "fill", ("step", 4, [1.0, 2.0, 9.0, 8.0], None), "after"],
        )

    def test_group_merges_controller_metrics_and_refuses_duplicate_names(self):
        _declare_two_robots()
        display = FakeDisplay()
        session, _physics = self.make_session(display=display)

        def plan(robot_id, metrics):
            entry = _group_plan(robot_id, [1.0, 2.0])
            entry["nodes"].append({"id": "m", "type": "obs-constant", "data": {"values": [len(robot_id)]}})
            entry["metrics"] = metrics
            return entry

        session.registerPolicyController({
            "version": 1,
            "controllers": [
                plan("first", {"a": {"nodeId": "m", "outputSlot": 0}}),
                plan("second", {"b": {"nodeId": "m", "outputSlot": 0}}),
            ],
        })
        session.run(max_control_steps=1)
        self.assertEqual(display.metrics, [{"a": 5.0, "b": 6.0}])

        # Two robots feeding one project metric would be ambiguous on the wire.
        with self.assertRaises(ValueError) as ctx:
            session.registerPolicyController({
                "version": 1,
                "controllers": [
                    plan("first", {"a": {"nodeId": "m", "outputSlot": 0}}),
                    plan("second", {"a": {"nodeId": "m", "outputSlot": 0}}),
                ],
            })
        self.assertIn('Multiple controllers publish metric "a"', str(ctx.exception))

    def test_group_scopes_observation_bindings(self):
        _declare_two_robots()
        session, _physics = self.make_session(physics_kwargs={"stop_after": 1})
        plans = []
        for rid in ("first", "second"):
            plan = _group_plan(rid, [1.0, 2.0])
            plan["nodes"].insert(
                0, {"id": "obs", "type": "obs-stub", "data": {"dim": 2}}
            )
            plan["edges"] = [
                {"id": "e1", "source": "c", "target": "obs"},
                {"id": "e2", "source": "obs", "target": "sink"},
            ]
            plans.append(plan)
        session.registerPolicyController({"version": 1, "controllers": plans})
        second_executor = session._groups[1]["executor"]
        binding = second_executor.observation_bindings[0]
        self.assertEqual(binding["qposOffset"], 15)
        self.assertEqual(binding["qvelOffset"], 13)
        self.assertEqual(binding["namePrefix"], "r1_")
        self.assertEqual(binding["nodeId"], "second:obs")
        self.assertEqual(binding["owner"], "second")
        self.assertEqual(binding["data"]["robot"], "second")
        self.assertEqual(binding["scanKey"], "controller-2:obs")
        # Public introspection carries the owner-qualified id; the executor
        # keeps the plan-local id.
        compiled = session.compiled_plans()
        self.assertEqual(
            [node["id"] for node in compiled[0]["nodes"]],
            ["first:obs", "first:c", "first:sink"],
        )
        self.assertEqual(
            [node["id"] for node in compiled[1]["nodes"]],
            ["second:obs", "second:c", "second:sink"],
        )
        self.assertEqual(compiled[1]["executor"].get_processor("obs") is not None, True)
        command_plans = session.command_plans()
        self.assertEqual(command_plans, [
            {"owner": "first", "nodes": []}, {"owner": "second", "nodes": []},
        ])

    def test_group_command_nodes_carry_owner_scoped_ids(self):
        _declare_two_robots()
        display = FakeDisplay()
        session, _physics = self.make_session(
            display=display,
            registry={**FAKE_REGISTRY, "obs-stub": ObsStub, "obs-commands": CommandSource},
        )
        plans = []
        for rid in ("first", "second"):
            plan = _group_plan(rid, [1.0, 2.0])
            plan["nodes"].insert(0, {
                "id": "commands", "type": "obs-commands",
                "data": {"dim": 1, "parameterNames": ["bias"],
                         "commandMode": "keyboard"},
            })
            plan["nodes"].append({"id": "cmdsink", "type": "out-scope", "data": {}})
            plan["edges"].append({"id": "ec", "source": "commands", "target": "cmdsink"})
            plans.append(plan)
        session.registerPolicyController({"version": 1, "controllers": plans})
        command_plans = session.command_plans()
        self.assertEqual(
            [(plan["owner"], [node["id"] for node in plan["nodes"]]) for plan in command_plans],
            [("first", ["first:commands"]), ("second", ["second:commands"])],
        )
        self.assertEqual(display.intro[-1], {"type": "commandNodes", "plans": command_plans})
        for plan in command_plans:
            self.assertNotIn("values", plan["nodes"][0]["data"])
        self.assertEqual(session._command_node_ids, ("first:commands", "second:commands"))
        command_bindings = [
            binding for plan in session.compiled_plans()
            for binding in plan["executor"].observation_bindings
            if binding["type"] == "obs-commands"
        ]
        self.assertEqual(
            [binding["nodeId"] for binding in command_bindings],
            ["first:commands", "second:commands"],
        )
        # A step writes the evaluated command vector into the compiled node;
        # the registered introspection keeps the declaration only.
        command_bindings[0]["data"]["values"] = [0.25]
        self.assertEqual(session.command_plans(), command_plans)
        self.assertNotIn("values", command_plans[0]["nodes"][0]["data"])
        command_input.report_command_readback(
            "first:commands", {"parameterNames": ["bias"]}, [0.25]
        )
        command_input.report_command_readback(
            "second:commands", {"parameterNames": ["bias"]}, [0.75]
        )
        self.assertEqual(session.command_readback(), {"bias": 0.75})

    def test_single_plan_obs_actions_checks_the_plan_robot(self):
        _declare_two_robots()
        session, _physics = self.make_session(
            registry={**FAKE_REGISTRY, "obs-stub": ObsStub, "obs-actions": ObsStub}
        )

        def plan_with_action(reference=None):
            plan = _group_plan("first", [1.0, 2.0])
            data = {"dim": 2} if reference is None else {"dim": 2, "robot": reference}
            plan["nodes"].insert(0, {"id": "act", "type": "obs-actions", "data": data})
            plan["edges"] = [{"id": "e0", "source": "act", "target": "sink"}]
            return plan

        with self.assertRaisesRegex(
            RuntimeError, "obs-actions may only read its own robot's last action"
        ):
            session.registerPolicyController(plan_with_action("second"))
        # Its own robot as an explicit reference is legal and keeps its scope.
        session.registerPolicyController(plan_with_action("first"))
        binding = session._executor.observation_bindings[0]
        self.assertEqual(binding["nodeId"], "act")
        self.assertEqual(binding["owner"], "first")
        self.assertEqual(binding["data"]["robot"], "first")
        self.assertEqual((binding["qposOffset"], binding["qvelOffset"]), (0, 0))

    def test_group_unresolvable_robot_reference_is_explicit(self):
        _declare_two_robots()
        session, _physics = self.make_session()
        plans = []
        for rid in ("first", "second"):
            plan = _group_plan(rid, [1.0, 2.0])
            plan["nodes"].insert(
                0, {"id": "obs", "type": "obs-stub", "data": {"dim": 2, "robot": "missing"}}
            )
            plan["edges"] = [
                {"id": "e1", "source": "c", "target": "obs"},
                {"id": "e2", "source": "obs", "target": "sink"},
            ]
            plans.append(plan)
        with self.assertRaisesRegex(
            RuntimeError, 'references robot "missing", which has no scene offsets'
        ):
            session.registerPolicyController({"version": 1, "controllers": plans})

    def test_group_robot_reference_selects_its_scope(self):
        _declare_two_robots()
        session, _physics = self.make_session()
        plans = []
        for rid, ref in (("first", None), ("second", "first")):
            plan = _group_plan(rid, [1.0, 2.0])
            data = {"dim": 2} if ref is None else {"dim": 2, "robot": ref}
            plan["nodes"].insert(0, {"id": "obs", "type": "obs-stub", "data": data})
            plan["edges"] = [
                {"id": "e1", "source": "c", "target": "obs"},
                {"id": "e2", "source": "obs", "target": "sink"},
            ]
            plans.append(plan)
        session.registerPolicyController({"version": 1, "controllers": plans})
        binding = session._groups[1]["executor"].observation_bindings[0]
        self.assertEqual((binding["qposOffset"], binding["qvelOffset"]), (0, 0))

    def test_single_plan_robot_reference_selects_its_scope(self):
        _declare_two_robots()
        session, _physics = self.make_session()
        plan = _group_plan("first", [1.0, 2.0])
        plan["nodes"].insert(0, {"id": "obs", "type": "obs-stub", "data": {"dim": 2, "robot": "second"}})
        plan["edges"] = [
            {"id": "e1", "source": "c", "target": "obs"},
            {"id": "e2", "source": "obs", "target": "sink"},
        ]
        session.registerPolicyController(plan)
        binding = session._executor.observation_bindings[0]
        self.assertEqual(
            (binding["qposOffset"], binding["qvelOffset"], binding["namePrefix"]),
            (15, 13, "r1_"),
        )
        self.assertEqual(binding["scanKey"], "obs")
        # A single plan keeps its plan-local node id; the observed robot is
        # the explicit reference while the compiling robot stays the owner.
        self.assertEqual(binding["nodeId"], "obs")
        self.assertEqual(binding["owner"], "first")
        self.assertEqual(binding["data"]["robot"], "second")

    def test_group_registration_closes_observation_binding(self):
        _declare_two_robots()
        session, _physics = self.make_session()
        session.registerPolicyController({"version": 1, "controllers": [
            _group_plan("first", [1.0, 2.0]), _group_plan("second", [1.0, 2.0]),
        ]})
        with self.assertRaisesRegex(RuntimeError, "before Simulation.run"):
            session.registerObservations("first", {"late": {"type": "obs-mujoco-query", "data": {}}})

    def test_single_plan_unresolvable_robot_reference_is_explicit(self):
        _declare_two_robots()
        session, _physics = self.make_session()
        plan = _group_plan("first", [1.0, 2.0])
        plan["nodes"].insert(0, {"id": "obs", "type": "obs-stub", "data": {"dim": 2, "robot": "missing"}})
        plan["edges"] = [
            {"id": "e1", "source": "c", "target": "obs"},
            {"id": "e2", "source": "obs", "target": "sink"},
        ]
        with self.assertRaisesRegex(
            RuntimeError, 'references robot "missing", which has no scene offsets'
        ):
            session.registerPolicyController(plan)

    def test_single_plan_without_a_reference_reads_its_own_scope(self):
        # No data.robot anywhere: the node reads the plan's own robot scope and
        # the binding records that robot as data.robot (parseNode).
        session = _host_runtime.LocalRuntimeSession(
            GroupSpyPhysics(GROUP_LAYOUTS), registry={**FAKE_REGISTRY, "obs-stub": ObsStub}
        )
        self.addCleanup(session.close)
        plan = _group_plan("second", [1.0, 2.0])
        plan["nodes"].insert(0, {"id": "obs", "type": "obs-stub", "data": {"dim": 2}})
        plan["edges"] = [
            {"id": "e1", "source": "c", "target": "obs"},
            {"id": "e2", "source": "obs", "target": "sink"},
        ]
        session.registerPolicyController(plan)
        binding = session._executor.observation_bindings[0]
        self.assertEqual(
            (binding["qposOffset"], binding["qvelOffset"], binding["namePrefix"]),
            (15, 13, "r1_"),
        )
        self.assertEqual(binding["nodeId"], "obs")
        self.assertEqual(binding["data"]["robot"], "second")
        self.assertEqual(binding["owner"], "second")
        self.assertEqual(binding["scanKey"], "obs")

    def test_group_requires_full_coverage(self):
        _declare_two_robots()
        session, _physics = self.make_session()
        with self.assertRaisesRegex(RuntimeError, "cover every declared robot"):
            session.registerPolicyController({
                "version": 1,
                "controllers": [_group_plan("first", [1.0, 2.0])],
            })

    def test_group_rejects_duplicate_robots(self):
        _declare_two_robots()
        session, _physics = self.make_session()
        with self.assertRaisesRegex(RuntimeError, "distinct robots"):
            session.registerPolicyController({
                "version": 1,
                "controllers": [
                    _group_plan("first", [1.0, 2.0]),
                    _group_plan("first", [3.0, 4.0]),
                ],
            })

    def test_group_merges_pd_with_absolute_indices(self):
        _declare_two_robots()

        class PdStub:
            def __init__(self):
                self.output_buffers = [[0.0, 0.0]]

            def init(self, config, input_dims):
                pass

            def compute(self, inputs):
                pass

            def get_substep_pd(self):
                return {
                    "target": [0.5, 0.6], "kps": [40.0, 40.0], "kds": [4.0, 4.0],
                    "effort_min": [-10.0, -10.0], "effort_max": [10.0, 10.0],
                }

        physics = GroupSpyPhysics(GROUP_LAYOUTS, stop_after=1)
        session = _host_runtime.LocalRuntimeSession(
            physics, registry={**FAKE_REGISTRY, "proc-pd": PdStub},
        )
        self.addCleanup(session.close)
        plans = []
        for rid in ("first", "second"):
            plan = _group_plan(rid, [1.0, 2.0], kind="pd")
            plan["nodes"].insert(1, {"id": "pd", "type": "proc-pd", "data": {}})
            plan["edges"] = [
                {"id": "e1", "source": "c", "target": "pd"},
                {"id": "e2", "source": "pd", "target": "sink"},
            ]
            plan["output"] = {"policyActionNodeId": "c", "pdNodeId": "pd"}
            plans.append(plan)
        session.registerPolicyController({"version": 1, "controllers": plans})
        session.run()
        step_calls = [c for c in physics.calls if isinstance(c, tuple) and c[0] == "step"]
        _label, _steps, ctrl, substep_pd = step_calls[0]
        self.assertIsNone(ctrl)
        self.assertEqual(list(substep_pd["target"]), [0.5, 0.6, 0.5, 0.6])
        # first: qpos 偏移 7 / ctrl 0；second: scope 平移后 22 / 2
        self.assertEqual(list(substep_pd["qpos_indices"]), [7, 8, 22, 23])
        self.assertEqual(list(substep_pd["qvel_indices"]), [6, 7, 19, 20])
        self.assertEqual(list(substep_pd["ctrl_indices"]), [0, 1, 2, 3])

    def test_group_actuator_overlap_is_explicit(self):
        _declare_two_robots()
        overlapping = {
            "first": dict(GROUP_LAYOUTS["first"]),
            "second": {**GROUP_LAYOUTS["second"], "actuator_start": 1},
        }
        physics = GroupSpyPhysics(overlapping, stop_after=1)
        session = _host_runtime.LocalRuntimeSession(physics, registry=FAKE_REGISTRY)
        self.addCleanup(session.close)
        session.registerPolicyController({
            "version": 1,
            "controllers": [
                _group_plan("first", [1.0, 2.0]),
                _group_plan("second", [9.0, 8.0]),
            ],
        })
        with self.assertRaisesRegex(RuntimeError, "actuator scopes overlap"):
            session.run()


if __name__ == "__main__":
    unittest.main()


class CommandNodeOwnershipTest(unittest.TestCase):
    """A session owns the command input of its own obs-commands nodes and
    releases it on close: nothing leaks into the next session of the process."""

    def tearDown(self):
        botlab_host.set_runtime_session(None)
        botlab_host.project_state().reset()
        command_input.release_all_command_nodes()

    def make_session(self, command_nodes):
        session = _host_runtime.LocalRuntimeSession(
            SpyPhysics(), registry={**FAKE_REGISTRY, "obs-commands": ConstantSource}
        )
        nodes = [{"id": node_id, "type": "obs-commands", "data": {"values": [1.0]}}
                 for node_id in command_nodes]
        nodes.extend({"id": f"sink-{node_id}", "type": "out-scope", "data": {}} for node_id in command_nodes)
        session.registerPolicyController({
            "nodes": nodes,
            "edges": [{"id": f"e{index}", "source": node_id, "target": f"sink-{node_id}"}
                      for index, node_id in enumerate(command_nodes)],
        })
        return session

    def test_readback_is_limited_to_the_sessions_own_nodes(self):
        first = self.make_session(["a"])
        second = self.make_session(["b"])
        self.addCleanup(second.close)
        self.addCleanup(first.close)
        # No display: the nodes are still remembered as this session's.
        self.assertEqual(first._command_node_ids, ("a",))
        self.assertEqual(second._command_node_ids, ("b",))
        command_input.report_command_readback("a", {"parameterNames": ["x"]}, [1.0])
        command_input.report_command_readback("b", {"parameterNames": ["y"]}, [2.0])
        self.assertEqual(first.command_readback(), {"x": 1.0})
        self.assertEqual(second.command_readback(), {"y": 2.0})

    def test_close_releases_ramps_injections_and_readback(self):
        session = self.make_session(["cmd"])
        config = {"dim": 1, "parameterNames": ["x"], "values": [0.0], "commandMode": "keyboard",
                  "cmdMin": [-1.0], "cmdMax": [1.0],
                  "commandBindings": {"x": {"increase": "KeyW", "decrease": "KeyS"}}}
        command_input.set_pressed_keys(("KeyW",))
        # A ramp state for the node, an injected command and a readback entry.
        command_input.command_vector(config, "cmd", None, now_seconds=0.0)
        command_input.command_vector(config, "cmd", None, now_seconds=0.1)
        self.assertIn("cmd", command_input._keyboard_states)
        set_injected_command("cmd", [0.5])
        command_input.report_command_readback("cmd", {"parameterNames": ["x"]}, [0.5])
        self.assertEqual(session.command_readback(), {"x": 0.5})
        command_input.set_pressed_keys(())

        session.close()
        self.assertEqual(session._command_node_ids, ())
        self.assertNotIn("cmd", command_input._keyboard_states)
        self.assertEqual(command_input.command_readback(), {})
        # The next session with the same node id starts from rest, not from
        # the ramp the closed one left behind.
        vector = command_input.command_vector(config, "cmd", None, now_seconds=0.0)
        self.assertEqual(float(vector[0]), 0.0)
        self.assertEqual(command_input.command_readback(), {})

    def test_close_reports_a_failed_release_without_stopping_the_others(self):
        session = self.make_session(["a", "b"])
        original = command_input.release_command_node

        def failing(node_id):
            if node_id == "a":
                raise RuntimeError("release failed")
            return original(node_id)

        command_input.release_command_node = failing
        try:
            with self.assertRaisesRegex(RuntimeError, "release failed"):
                session.close()
        finally:
            command_input.release_command_node = original
        # ``b`` was released regardless, and the session is closed for good.
        self.assertEqual(session._command_node_ids, ())
        self.assertNotIn("b", command_input._keyboard_states)
        session.close()  # idempotent


class GroupRegistrationTest(unittest.TestCase):
    """A controller group's modifiers: one slot per sub-plan, none optional
    by accident; a rejected registration leaves the session as it was."""

    def tearDown(self):
        botlab_host.set_runtime_session(None)
        botlab_host.project_state().reset()

    def make_session(self):
        _declare_two_robots()
        session = _host_runtime.LocalRuntimeSession(
            GroupSpyPhysics(GROUP_LAYOUTS), registry=FAKE_REGISTRY
        )
        self.addCleanup(session.close)
        return session

    @staticmethod
    def sub_plan(robot_id, values):
        return _group_plan(robot_id, values)

    def test_modifier_slots_must_align_with_the_controllers(self):
        session = self.make_session()
        group = {"version": 1, "controllers": [self.sub_plan("first", [1.0, 2.0]),
                                               self.sub_plan("second", [9.0, 8.0])]}
        for bad in (lambda action, frame: action, [lambda a, f: a], [None, None, None]):
            with self.subTest(bad=bad), self.assertRaisesRegex(
                ValueError, "one modifier slot per controller"
            ):
                session.registerPolicyController(group, modifier=bad)
        self.assertFalse(session.has_controller_group)
        # All-None is the plain group, and a rejected re-registration keeps
        # the plans that were already running.
        session.registerPolicyController(group, modifier=[None, None])
        first_executors = [entry["executor"] for entry in session.compiled_plans()]
        with self.assertRaises(ValueError):
            session.registerPolicyController(group, modifier=[lambda a, f: a])
        self.assertEqual([entry["executor"] for entry in session.compiled_plans()], first_executors)

    def test_a_modifier_needs_its_sub_plans_hook_node(self):
        from botlab._runtime._processors._output import ActionHookProcessor

        _declare_two_robots()
        session = _host_runtime.LocalRuntimeSession(
            GroupSpyPhysics(GROUP_LAYOUTS),
            registry={**FAKE_REGISTRY, "proc-action-hook": ActionHookProcessor},
        )
        self.addCleanup(session.close)

        def with_hook(robot_id, values):
            plan = self.sub_plan(robot_id, values)
            plan["nodes"].insert(1, {"id": "hook", "type": "proc-action-hook", "data": {}})
            plan["edges"] = [{"id": "e1", "source": "c", "target": "hook"},
                             {"id": "e2", "source": "hook", "target": "sink"}]
            plan["output"].update(policyActionNodeId="hook", controlNodeId="hook")
            return plan

        group = {"version": 1, "controllers": [with_hook("first", [1.0, 2.0]),
                                               self.sub_plan("second", [9.0, 8.0])]}
        with self.assertRaisesRegex(RuntimeError, "no proc-action-hook node"):
            session.registerPolicyController(group, modifier=[lambda a, f: a, lambda a, f: a])
        self.assertFalse(session.has_controller_group)
        # The slot without a hook takes None; the one with it takes the callable.
        seen = []

        def double(action, frame):
            seen.append(list(action))
            return [value * 2 for value in action]

        session.registerPolicyController(group, modifier=[double, None])
        self.assertEqual(session.run(max_control_steps=1), 1)
        physics = session._physics
        self.assertEqual(seen, [[1.0, 2.0]])
        steps = [call for call in physics.calls if isinstance(call, tuple) and call[0] == "step"]
        self.assertEqual(steps, [("step", 4, [2.0, 4.0, 9.0, 8.0], None)])

    def test_obs_actions_reads_only_its_own_robots_action(self):
        _declare_two_robots()
        session = _host_runtime.LocalRuntimeSession(
            GroupSpyPhysics(GROUP_LAYOUTS), registry={**FAKE_REGISTRY, "obs-actions": ObsStub}
        )
        self.addCleanup(session.close)

        def plan(robot_id, values, reference=None):
            entry = self.sub_plan(robot_id, values)
            data = {"dim": 2} if reference is None else {"dim": 2, "robot": reference}
            entry["nodes"].insert(0, {"id": "act", "type": "obs-actions", "data": data})
            entry["edges"] = [{"id": "e0", "source": "act", "target": "sink"}]
            return entry

        group = {"version": 1, "controllers": [plan("first", [1.0, 2.0]),
                                               plan("second", [9.0, 8.0], "first")]}
        with self.assertRaisesRegex(
            RuntimeError, "obs-actions may only read its own robot's last action"
        ):
            session.registerPolicyController(group)
        self.assertFalse(session.has_controller_group)
        session.registerPolicyController({
            "version": 1,
            "controllers": [plan("first", [1.0, 2.0]), plan("second", [9.0, 8.0])],
        })
        # Each binding names the robot whose plan compiled it, whatever node
        # type it is: that is whose last action an obs-actions node reads.
        owners = [(entry["robot_id"], binding["nodeId"], binding["owner"])
                  for entry in session._groups
                  for binding in entry["executor"].observation_bindings]
        self.assertEqual(owners, [("first", "first:act", "first"), ("second", "second:act", "second")])
        self.assertEqual(
            [binding["data"]["robot"] for entry in session._groups
             for binding in entry["executor"].observation_bindings],
            ["first", "second"],
        )


class ImuSensorsNodeRobotTest(unittest.TestCase):
    """C10: ``imuSensors`` follows the robot the node observes."""

    def captured(self, robot, reference=None):
        seen = {}

        class Probe(ConstantSource):
            def init(self, config, input_dims):
                seen.update(config)
                ConstantSource.init(self, config, input_dims)

        data = {"values": [1.0]}
        if reference:
            data["robot"] = reference
        plan = {"nodes": [{"id": "c", "type": "obs-constant", "data": data},
                          {"id": "sink", "type": "out-scope", "data": {}}],
                "edges": [{"id": "e", "source": "c", "target": "sink"}]}
        if robot is not None:
            plan["robot"] = robot
        session = _host_runtime.LocalRuntimeSession(
            SpyPhysics(), registry={**FAKE_REGISTRY, "obs-constant": Probe}
        )
        self.addCleanup(session.close)
        session.registerPolicyController(plan)
        return seen.get("imuSensors")

    def test_the_nodes_robot_reference_decides(self):
        self.assertIs(self.captured("robot", reference="g1"), True)
        self.assertIs(self.captured("g1", reference="robot"), False)
        # Without a reference the plan's robot decides, as before.
        self.assertIs(self.captured("g1"), True)
        self.assertIs(self.captured("robot"), False)


class PooledModelBindingTest(unittest.TestCase):
    """``Model.predict`` binds once per shape and reads every output type."""

    def tearDown(self):
        botlab_host.project_state().reset()

    def _runtime(self, session):
        botlab_host.project_state().reset("/project")
        botlab_host.declareResource("model", "actor", "models/actor.onnx", None, None, {})

        class Pool:
            def get(self, resource_id, path):
                return session

        return _host_runtime.PooledModelRuntime(pool=Pool())

    def test_predict_dynamic_width_and_validation(self):
        class Session:
            def get_inputs(self):
                return [SimpleNamespace(name="obs", shape=["batch", 2])]

            def get_outputs(self):
                return [SimpleNamespace(name="action", shape=["batch", 2])]

            def bind(self, shapes):
                buffer = np.zeros(shapes["obs"], np.float32)
                return SimpleNamespace(inputs={"obs": buffer}, outputs={"action": buffer}, run=lambda: None)

        runtime = self._runtime(Session())
        for values in ([1, 2], [1, 2, 3, 4], [3, 4]):
            self.assertEqual(asyncio.run(runtime.predict("actor", values)), values)
        for values, error in (([1], "cannot fit"), ([1, float("inf")], "not finite"),
                              (["1", "2"], "flat numeric"), ([[1, 2]], "flat numeric")):
            with self.assertRaisesRegex(ValueError, error):
                asyncio.run(runtime.predict("actor", values))

    def test_predict_binds_once_per_shape(self):
        class Input:
            name, shape = "input", [1, 2]

        class Bound:
            inputs = {"input": np.zeros((1, 2), np.float32)}
            outputs = {"output": np.zeros((1, 2), np.float32)}
            runs = 0

            def run(self):
                self.outputs["output"][...] = self.inputs["input"] * 2
                Bound.runs += 1

        class Session:
            binds = 0

            def get_inputs(self):
                return [Input()]

            def get_outputs(self):
                return [SimpleNamespace(name="output")]

            def bind(self, shapes):
                Session.binds += 1
                return Bound()

        runtime = self._runtime(Session())
        for _ in range(3):
            self.assertEqual(asyncio.run(runtime.predict("actor", [1.0, 2.0])), [2.0, 4.0])
        self.assertEqual((Session.binds, Bound.runs), (1, 3))

    def test_predict_reads_an_integer_output_without_the_float32_check(self):
        class Input:
            name, shape = "input", [1, 2]

        class Bound:
            inputs = {"input": np.zeros((1, 2), np.float32)}
            outputs = {"code": np.zeros((1, 2), np.int64), "hidden": np.zeros((1, 2), np.float64)}

            def run(self):
                self.outputs["code"][...] = self.inputs["input"].astype(np.int64) + 1
                # ``hidden`` is left as the runtime last wrote it.

        bound = Bound()

        class Session:
            def get_inputs(self):
                return [Input()]

            def get_outputs(self):
                return [SimpleNamespace(name="code"), SimpleNamespace(name="hidden")]

            def bind(self, shapes):
                return bound

        runtime = self._runtime(Session())
        self.assertEqual(asyncio.run(runtime.predict("actor", [1.0, 2.0])), [2.0, 3.0])
        bound.outputs["code"][0, 1] = 2 ** 40  # an integer past float32: still finite, kept as it is
        self.assertEqual(asyncio.run(runtime.predict("actor", [1.0, 2.0])), [2.0, 3.0])
        bound.outputs["hidden"][0, 0] = np.nan
        with self.assertRaises(ValueError) as ctx:
            asyncio.run(runtime.predict("actor", [1.0, 2.0]))
        self.assertIn('output "hidden" is not finite at index 0', str(ctx.exception))
