"""``LocalRuntimeSession.compute_control``: one control step computed from a
snapshot the caller supplies, with the physics owned elsewhere.

The controller consumes a frame and emits buffers without owning the clock:
parameters and raw input override one call only, a reset the controller asks
for goes to the caller, nothing touches the local physics. Ported from the
OMO runtime's control-contract tests, with bp's explicit ramp clock
(``now_seconds`` in the fill context) and full-vector ``Robot.observe()``.
"""

from types import SimpleNamespace

import pytest

from botlab import ControllerInput, ControllerOutput, open_headless
from tests.test_headless import IDENTITY_ONNX, _pendulum_project
from tests.test_native_run_multirobot import NATIVE_GROUP_CONTROLLER

np = pytest.importorskip("numpy")
pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")


def _project(tmp_path, controller):
    project = _pendulum_project(tmp_path / "project", IDENTITY_ONNX)
    path = project / "controller.py"
    declarations = path.read_text().partition("def create_controller")[0]
    path.write_text(declarations + controller)
    return project


class InputSnapshot:
    """A producer that fills every binding from hand-made samples and hands
    back a raw state; it records what the session asked for."""

    def __init__(self, session, state, slots=None, now=None):
        self.session = session
        self.state = state
        self.slots = slots or {}
        self.actions = []
        self.parameters = []

    def __call__(self, last_action, read_parameter):
        self.actions.append(None if last_action is None else np.array(last_action).tolist())
        self.parameters.append(read_parameter("gain"))
        for binding in self.session.observation_bindings():
            kind = binding["type"]
            self.slots.setdefault(kind, [[1.0, 2.0, 3.0]])
            binding["processor"].set_data_all(self.slots[kind])
        return self.state


def test_custom_step_uses_one_external_frame_and_restores_live_inputs(tmp_path):
    project = _project(tmp_path, '''
from botlab import Controller, Sensor

camera = Sensor("pole", config={"outputMode": "depth", "width": 2, "height": 1})

def create_controller(sim):
    robot.bind_observations(xyz=robot.body_position("pole"))

    class Custom(Controller):
        async def step(self, sample, frame):
            assert sample == robot.observe()
            assert sample["joint_torque"] == [0.75]
            assert sample["xyz"] == [1., 2., 3.]
            assert camera.observe()["data"] == [0.25, 0.5]
            assert robot.key_pressed("KeyW")
            value = sample["joint_position"][0] + sim.parameters.get("gain")
            sim.metrics.update({"value": value})
            sim.emit_scene({"value": value})
            return await actor.predict([value])

    return Custom(robot)
''')
    with open_headless(project) as run:
        session = run.session
        session.register_scene_event_receiver(lambda event: None)
        session.reset_for_run(reset_physics=False)
        session._physics = None  # a computed step never reads the local simulator
        data = SimpleNamespace(qpos=[0.25], qvel=[0.5], ctrl=[0.0], actuator_force=[0.75], time=0.0)
        sample = InputSnapshot(session, data, slots={"obs-camera": [[0.25, 0.5]]})
        from botlab._runtime import _command_input

        before = _command_input.pressed_keys()
        result = session.compute_control(ControllerInput(
            index=0, fill_observations=sample, parameters={"gain": 2.0},
            commands=[{"type": "keys", "pressed": ["KeyW"]}],
        ))
        assert isinstance(result, ControllerOutput)
        assert result.control == [2.25]
        assert result.substep_pd is None and result.action is None
        assert result.frame.index == 0 and not result.completed
        assert result.metrics == {"value": 2.25}
        assert result.scene_events == [{"value": 2.25}]
        assert result.calls == 1 and result.inference_ms > 0
        assert result.claimed_keys == ["KeyW"]
        # The overrides held for the call only; the state is the caller's.
        assert sample.parameters == [2.0]
        assert session._fill_parameters("gain") == 1
        assert _command_input.pressed_keys() == before
        assert data.ctrl == [0.0] and run.physics.data.time == 0
        # The snapshot's camera frame is what the controller observed.
        kinds = sorted(binding["type"] for binding in session.observation_bindings())
        assert kinds == ["obs-camera", "obs-mujoco-query"]


def test_discard_output_and_resample_once_on_reset(tmp_path):
    project = _project(tmp_path, '''
def create_controller(sim):
    def modify(action, frame):
        assert robot.key_pressed("space")
        if frame.index == 5:
            sim.request_reset("restart")
        sim.emit_scene({"index": frame.index})
        return [action[0] + sim.parameters.get("gain")]
    return PolicyController(robot, control=robot.commands("gain").action(modify=modify))
''')
    with open_headless(project) as run:
        session = run.session
        session.register_scene_event_receiver(lambda event: None)
        session.reset_for_run(reset_physics=False)
        session._physics = None
        actions, resets, clock = [], [], []

        def sample(last, parameter):
            from botlab._runtime._observations import fill_observation

            actions.append(None if last is None else list(last))
            for binding in session.observation_bindings():
                fill_observation(
                    binding, {"model": None, "data": None, "parameters": parameter, "now_seconds": clock[-1]},
                )

        def reset(reason, spec):
            resets.append((reason, spec))
            clock.append(0.0)  # the caller's clock restarts with the scene
            return 0.0

        clock.append(5 * 0.02)
        result = session.compute_control(ControllerInput(
            index=5, last_action=[-1.0], fill_observations=sample, reset=reset,
            parameters={"gain": 2.0}, commands=[{"type": "keys", "pressed": ["Space"]}],
        ))
        # The pre-reset output is discarded; the step is rebuilt from the
        # reset sample, with no action to feed back.
        assert actions == [[-1.0], None]
        assert resets == [("restart", None)]
        assert result.scene_events == [{"index": 0}]
        assert result.frame.index == 0 and list(result.control) == [4.0]
        assert result.readback == {"gain": 2.0}
        assert result.claimed_keys == ["Space"]
        assert run.physics.data.time == 0 and run.physics.data.ctrl.tolist() == [0.0]

        # Overrides are restored even when the sample is rejected.
        def fail(last, parameter):
            assert session.key_pressed("KeyW") and parameter("gain") == 0
            raise RuntimeError("sample rejected")

        clock.append(0.06)
        with pytest.raises(RuntimeError, match="sample rejected"):
            session.compute_control(ControllerInput(
                index=6, fill_observations=fail, parameters={"gain": 0.0},
                commands=[{"type": "keys", "pressed": ["KeyW"]}],
            ))
        assert session._fill_parameters("gain") == 1
        assert not session.key_pressed("KeyW")


@pytest.mark.parametrize("count", [0, 2])
def test_callback_ctrl_width_is_independent_of_scalar_joint_count(tmp_path, count):
    """The ctrl width is the robot's action dimension, not its joint count:
    a passive robot (0) still runs a frame, two actuators take two values."""
    project = _project(tmp_path, '''
from botlab import Controller

class Custom(Controller):
    def reset(self):
        pass

    def step(self, sample, frame):
        return [0.125] * WIDTH

def create_controller(sim):
    return Custom(robot)
'''.replace("WIDTH", str(count)))
    controller = project / "controller.py"
    controller.write_text(
        controller.read_text().replace('"actionDimension": 1', f'"actionDimension": {count}')
    )
    joints = "".join(
        f'<joint name="hinge{index}" type="hinge" axis="{axis}"/>'
        for index, axis in enumerate(("0 1 0", "1 0 0"))
    )
    actuators = "".join(
        f'<position joint="hinge{index}" ctrlrange="-1 1"/>' for index in range(count)
    )
    (project / "assets" / "robot.xml").write_text(f"""<mujoco>
  <option timestep="0.005"/>
  <worldbody>
    <body name="pole">
      {joints}
      <geom type="capsule" fromto="0 0 0 0 0 -1" size="0.05" mass="1"/>
    </body>
  </worldbody>
  <actuator>{actuators}</actuator>
</mujoco>
""")
    with open_headless(project) as run:
        run.step()
        assert run.last_output.action_buffers() == {"ctrl": [0.125] * count}
        assert run.physics.data.time == pytest.approx(0.02)


def test_callback_motion_reset_maps_joints_and_restarts_at_the_requested_clock(tmp_path):
    from tests.conftest import write_motion_npz

    project = _project(tmp_path, '''
from botlab import Controller, Motion
motion = Motion("assets/clip.npz", name="move")

def create_controller(sim):
    class Move(Controller):
        def step(self, sample, frame):
            if frame.index == 8:
                sim.reset_to(motion, frame=2, root_body=0, joint_indices=[1], reason="switch")
            return self.robot.position_pd(sample["joint_position"], kp=4.0, kd=1.0, effort_limit=10.0)

    return Move(robot)
''')
    write_motion_npz(project / "assets" / "clip.npz", dofs=2)
    with open_headless(project) as run:
        session = run.session
        session.reset_for_run(reset_physics=False)
        session._physics = None
        data = SimpleNamespace(qpos=[0.25], qvel=[0.0], ctrl=[0.0], actuator_force=[0.0], time=0.0)

        def reset(reason, spec):
            assert reason == "switch"
            assert spec == {"motionId": "move", "frame": 2, "rootBody": 0, "jointIndices": [1]}
            data.qpos = [0.75]
            return 2 / 50

        step = session.compute_control(ControllerInput(
            index=8, fill_observations=InputSnapshot(session, data), reset=reset,
        ))
        assert step.frame.index == 2 and step.frame.time == pytest.approx(2 / 50)
        assert step.action_buffers() == {"substepPd": {
            "target": [0.75], "kps": [4.0], "kds": [1.0],
            "effortMin": [-10.0], "effortMax": [10.0],
            "ctrlIndices": [0], "qposIndices": [0], "qvelIndices": [0],
        }}


def test_session_introspection_for_a_plan(tmp_path):
    """What an external driver asks the session before stepping."""
    with open_headless(_pendulum_project(tmp_path / "project", IDENTITY_ONNX)) as run:
        session = run.session
        assert session.has_custom_controller is False
        assert session.has_controller_group is False
        (plan,) = session.compiled_plans()
        assert plan["robot_id"] is None
        types = [node["type"] for node in plan["nodes"]]
        assert types[0] == "obs-commands" and types[-1] == "out-mujoco"
        assert "model-onnx" in types
        assert plan["executor"] is session._executor
        assert plan["output"]["kind"] == "raw"
        # A single plan's raw output is the whole ctrl vector: the snapshot
        # need not carry the scene's current ctrl (a controller group does).
        assert session.controller_fields() == set()
        kinds = [binding["type"] for binding in session.observation_bindings()]
        assert kinds == ["obs-commands"]
        (command_plan,) = session.command_plans()
        assert command_plan["owner"] is None
        assert [node["id"] for node in command_plan["nodes"]] == ["commands"]
        # A plan has no state machines and no sensors to observe.
        assert session._machines == {}


def test_introspection_is_stable_across_steps(tmp_path):
    with open_headless(_pendulum_project(tmp_path / "project", IDENTITY_ONNX)) as run:
        session = run.session
        before = [
            (plan["owner"], [(node["id"], node["type"]) for node in plan["nodes"]])
            for plan in session.command_plans()
        ]
        ids = [id(binding) for binding in session.observation_bindings()]
        run.step()
        assert [
            (plan["owner"], [(node["id"], node["type"]) for node in plan["nodes"]])
            for plan in session.command_plans()
        ] == before
        assert [id(binding) for binding in session.observation_bindings()] == ids


def test_controller_fields_for_a_custom_controller(tmp_path):
    project = _project(tmp_path, '''
from botlab import Controller

class Custom(Controller):
    def reset(self):
        pass

    def step(self, sample, frame):
        return [0.0]

def create_controller(sim):
    robot.bind_observations(xyz=robot.body_position("pole"))
    return Custom(robot)
''')
    with open_headless(project) as run:
        session = run.session
        assert session.has_custom_controller is True
        assert session.compiled_plans() == ()
        assert session.controller_fields() == {"ctrl", "actuator_force"}
        assert session.command_plans() == []
        bindings = session.observation_bindings()
        robot_id = run.manifest["resources"][0]["id"]
        assert [(b["type"], b.get("field"), b.get("owner")) for b in bindings] == [
            ("obs-mujoco-query", "xyz", robot_id)
        ]
        assert bindings[0]["nodeId"] == f"{robot_id}:field:xyz"
        assert bindings[0]["qposOffset"] == 0 and bindings[0]["qvelOffset"] == 0


def test_step_native_matches_the_headless_step(tmp_path):
    with open_headless(_pendulum_project(tmp_path / "project", IDENTITY_ONNX)) as run:
        session = run.session
        session.reset_for_run()
        outputs = [session.step_native(index, None) for index in range(3)]
        assert all(isinstance(output, ControllerOutput) for output in outputs)
        assert [output.frame.index for output in outputs] == [0, 1, 2]
        assert session.steps_completed == 3
        assert outputs[-1].control == [1.0]
        assert outputs[-1].metrics == {}
        assert outputs[-1].scene_events == []
        assert outputs[-1].decisions == []
        assert outputs[-1].readback == {"gain": 1.0}
        assert outputs[-1].calls == 1
        assert run.physics.data.time == pytest.approx(3 * 0.02)


def test_reset_for_run_can_leave_the_physics_alone(tmp_path):
    with open_headless(_pendulum_project(tmp_path / "project", IDENTITY_ONNX)) as run:
        session = run.session
        session.reset_for_run()
        run.step()
        run.step()
        assert run.physics.data.time > 0
        state = run.physics.data.qpos.copy()
        session.reset_for_run(reset_physics=False)
        assert session.completed is False
        assert run.physics.data.qpos.tolist() == state.tolist()
        assert session.steps_completed == 2  # the session's counter is the caller's


def test_compute_control_refuses_a_closed_or_completed_session(tmp_path):
    with open_headless(_pendulum_project(tmp_path / "project", IDENTITY_ONNX)) as run:
        session = run.session
        session.close()
        with pytest.raises(RuntimeError, match="closed"):
            session.compute_control(ControllerInput(index=0, fill_observations=lambda *_: None))


def test_invalid_input_samples_are_refused_before_anything_runs(tmp_path):
    with open_headless(_pendulum_project(tmp_path / "project", IDENTITY_ONNX)) as run:
        session = run.session
        session.reset_for_run(reset_physics=False)
        session._physics = None
        asked = []

        def sample(last, parameter):
            asked.append(1)

        with pytest.raises(ValueError, match="duplicate input sample"):
            session.compute_control(ControllerInput(
                index=0, fill_observations=sample,
                commands=[{"type": "keys", "pressed": []}, {"type": "keys", "pressed": []}],
            ))
        with pytest.raises(ValueError, match="unknown command type"):
            session.compute_control(ControllerInput(
                index=0, fill_observations=sample, commands=[{"type": "play", "playing": True}],
            ))
        assert asked == []


def test_snapshot_without_a_sensor_frame_is_explicit(tmp_path):
    project = _project(tmp_path, '''
from botlab import Controller, Sensor

camera = Sensor("pole", config={"outputMode": "depth", "width": 2, "height": 1})

def create_controller(sim):
    class Custom(Controller):
        def reset(self):
            pass

        def step(self, sample, frame):
            return [0.0]

    class Watch(Controller):
        def reset(self):
            pass

        def step(self, sample, frame):
            return [camera.observe()["data"][0]]

    return Watch(robot)
''')
    with open_headless(project) as run:
        session = run.session
        session.reset_for_run(reset_physics=False)
        session._physics = None
        data = SimpleNamespace(qpos=[0.0], qvel=[0.0], ctrl=[0.0], actuator_force=[0.0], time=0.0)
        with pytest.raises(RuntimeError, match='did not include sensor "pole"'):
            session.compute_control(ControllerInput(
                index=0, fill_observations=lambda *_: data,
            ))


def test_local_custom_controller_reset_stays_immediate(tmp_path):
    """bp's own physics: a custom controller's in-step reset applies at once,
    as before; only a caller-supplied reset handler defers it."""
    project = _project(tmp_path, '''
import sys
from botlab import Controller

RECORDED = []

class Reset(Controller):
    def __init__(self, robot, sim):
        super().__init__(robot)
        self.sim = sim

    def reset(self):
        RECORDED.append("controller reset")

    def step(self, sample, frame):
        RECORDED.append(("step", frame.index))
        if frame.index == 2:
            self.sim.request_reset("again")
        return [0.0]

def create_controller(sim):
    return Reset(robot, sim)
''')
    with open_headless(project) as run:
        import sys

        run.steps(4)
        recorded = sys.modules["controller"].RECORDED
        # One callback per step, the reset applied inside step 2 (the physics
        # clock restarts), the controller's reset() run by the run reset only.
        assert recorded == ["controller reset", ("step", 0), ("step", 1), ("step", 2), ("step", 3)]
        # The reset landed inside step 2: the clock restarted there, so two
        # periods of physics have run since.
        assert run.physics.data.time == pytest.approx(2 * 0.02)


def test_available_metrics_reduces_the_bindings_of_a_step(tmp_path):
    project = _project(tmp_path, '''
from botlab import PolicyController

def create_controller(sim):
    # The metric is the only reader of the projected gravity.
    action = actor(robot.commands("gain")).action()
    return PolicyController(robot, control=action, metrics={"g": robot.projected_gravity()[[2]]})
''')
    with open_headless(project) as run:
        session = run.session
        session.reset_for_run(reset_physics=False)
        session._physics = None
        before = [binding["type"] for binding in session.observation_bindings()]
        assert sorted(before) == ["obs-commands", "obs-projected-gravity"]
        missing = {b["nodeId"] for b in session.observation_bindings()
                   if b["type"] == "obs-projected-gravity"}
        with session.available_metrics(missing) as bindings:
            # Only the commands node is left to fill; the metric over the
            # missing source is not published while the context holds.
            assert [binding["type"] for binding in bindings] == ["obs-commands"]
            assert session._metric_bindings == []
            executor = session.compiled_plans()[0]["executor"]
            assert [b["type"] for b in executor.observation_bindings] == ["obs-commands"]
            assert [step[0] for step in executor._steps].count("commands") == 1
        assert sorted(b["type"] for b in session.observation_bindings()) == sorted(before)
        assert len(session._metric_bindings) == 1


# ---------------------------------------------------------------------------
# controller groups: one modifier per sub-plan, clips shared per registration
# ---------------------------------------------------------------------------

GROUP_DECLARATIONS = NATIVE_GROUP_CONTROLLER.partition("def create_controller")[0]


def group_project(tmp_path, controller, files=None):
    from tests.test_native_run_multirobot import _project

    return _project(tmp_path, GROUP_DECLARATIONS + controller, files)


def test_group_modifiers_and_mixed_payloads_preserve_external_ctrl(tmp_path):
    """C12: each sub-plan may carry its own modify hook; a mixed raw/PD group
    composes onto the snapshot's ctrl and keeps the slots nobody owns."""
    project = group_project(tmp_path, '''
from botlab import PolicyController, constant

def create_controller(sim):
    def raw(action, frame):
        return [action[0] + frame.index]

    async def target(action, frame):
        return [action[0] - frame.index]

    return [
        PolicyController(second, target=constant([3.0]).action(modify=target),
                         kp=5.0, kd=1.0, effort_limit=10.0),
        PolicyController(first, control=constant([2.0]).action(modify=raw)),
    ]
''')
    with open_headless(project) as run:
        session = run.session
        session.reset_for_run(reset_physics=False)
        assert session.controller_fields() == {"ctrl"}
        assert session.has_controller_group is True
        assert [plan["robot_id"] for plan in session.compiled_plans()] == ["second", "first"]
        session._physics = None
        data = SimpleNamespace(ctrl=[0.0, 0.25], qpos=run.physics.data.qpos.copy(),
                               qvel=run.physics.data.qvel.copy())

        def sample(last, parameters):
            from botlab._runtime._observations import fill_observation

            for binding in session.observation_bindings():
                fill_observation(binding, {"model": run.physics.model, "data": data, "parameters": parameters})
            return data

        result = session.compute_control(ControllerInput(index=1, fill_observations=sample))
        assert result.action_buffers() == {
            "ctrl": [3.0, 0.25],
            "substepPd": {
                "target": [2.0], "kps": [5.0], "kds": [1.0],
                "effortMin": [-10.0], "effortMax": [10.0],
                "ctrlIndices": [1], "qposIndices": [15], "qvelIndices": [13],
            },
        }
        # Each plan's policy action is what its hook returned at frame index 1.
        assert result.action["second"].tolist() == [2.0] and result.action["first"].tolist() == [3.0]
        assert data.ctrl == [0.0, 0.25] and run.physics.data.time == 0.0


def test_group_modifiers_run_locally_too(tmp_path):
    project = group_project(tmp_path, '''
from botlab import PolicyController, constant

def create_controller(sim):
    def scaled(action, frame):
        return [action[0] * (frame.index + 1)]

    return [
        PolicyController(first, control=constant([0.5]).action(modify=scaled)),
        PolicyController(second, control=constant([0.25]).action()),
    ]
''')
    with open_headless(project) as run:
        session = run.session
        session.reset_for_run()
        first = session.step_native(0, {"first": None, "second": None})
        second = session.step_native(1, first.action)
        # The hook sees the frame index of its own plan; the other plan is untouched.
        assert first.control == [0.5, 0.25]
        assert second.control == [1.0, 0.25]
        assert first.action == {"first": np.float32([0.5]), "second": np.float32([0.25])}


def test_motion_channels_are_immutable_and_shared_only_during_one_compile(tmp_path, monkeypatch):
    from botlab._runtime._physics import MujocoPhysics
    from tests.conftest import write_motion_npz

    project = group_project(tmp_path, '''
from botlab import Motion, PolicyController, clock
clip = Motion("clip.npz")

def create_controller(sim):
    def make(robot, offset):
        time = clock(unit="steps") * 0.02 + offset
        values = clip.sample(time, channel="joint_position", indices=["joint_0"])
        return PolicyController(robot, control=values.action())
    return [make(first, 0.0), make(second, 0.02)]
''')
    original = MujocoPhysics.load_motion
    calls = []

    def load(self, source):
        calls.append(source)
        return original(self, source)

    monkeypatch.setattr(MujocoPhysics, "load_motion", load)
    for index, frames in enumerate((4, 5)):
        write_motion_npz(project / "clip.npz", frames=frames, dofs=1)
        with open_headless(project) as run:
            samples = []
            for plan in run.session.compiled_plans():
                node, = [n for n in plan["nodes"] if n["type"] == "proc-motion-sample"]
                assert node["id"].startswith(plan["robot_id"] + ":")
                local_id = node["id"].removeprefix(plan["robot_id"] + ":")
                samples.append((node["data"]["motionData"], plan["executor"].get_processor(local_id)))
            (clip, first), (other_clip, second) = samples
            # One load per registration, however many sub-plans read the clip.
            assert len(calls) == index + 1
            assert clip is other_clip and clip["frame_count"] == frames
            assert first is not second and not np.shares_memory(first.output_buffers[0], second.output_buffers[0])
            assert np.shares_memory(first._frames, second._frames)
            with pytest.raises(TypeError):
                clip["fps"] = 0
            with pytest.raises(ValueError, match="read-only"):
                clip["joint_position"][0] = 0
            np.testing.assert_allclose(run.step().control, clip["joint_position"][:2])
            np.testing.assert_allclose(run.step().control, clip["joint_position"][1:3], rtol=1e-6)

def test_control_payload_is_public_before_the_first_step(tmp_path):
    project = _project(tmp_path, '''
from botlab import PolicyController, constant

def create_controller(sim):
    return PolicyController(robot, target=constant([0.0]).action(),
                            kp=5.0, kd=1.0, effort_limit=10.0)
''')
    with open_headless(project) as run:
        ctrl, substep_pd = run.session.control_payload()
        assert ctrl is None
        assert set(substep_pd) >= {
            "target", "kps", "kds", "effort_min", "effort_max",
            "ctrl_indices", "qpos_indices", "qvel_indices",
        }
        assert list(substep_pd["kps"]) == [5.0]


# ---------------------------------------------------------------------------
# per-session static key declarations and command readback fast paths
# ---------------------------------------------------------------------------


class _UserInputSource:
    is_observation = True

    def __init__(self):
        self.output_buffers = [[0.0]]

    def init(self, config, input_dims):
        self.output_buffers = [[0.0] * int(config.get("dim", 1))]

    def compute(self, inputs):
        pass


def _key_plan(keys=None, node_id="ui", values=(1.0, 2.0)):
    from tests.runtime.test_host_runtime import simple_plan

    plan = simple_plan()
    plan["nodes"][0]["data"]["values"] = list(values)
    if keys is not None:
        plan["nodes"].insert(0, {
            "id": node_id, "type": "obs-user-input",
            "data": {"keys": list(keys), "dim": len(keys) + 84},
        })
        plan["edges"].append({
            "id": "e-ui", "source": node_id, "target": "sink",
            "sourcePort": "out-0", "targetPort": "in-1",
        })
    return plan


def _key_session():
    from botlab._runtime._host_runtime import LocalRuntimeSession
    from tests.runtime.test_host_runtime import FAKE_REGISTRY, SpyPhysics

    return LocalRuntimeSession(
        SpyPhysics(),
        registry={**FAKE_REGISTRY, "obs-user-input": _UserInputSource},
    )


def _step_plan(session, index=0, last_action=None, fill=None):
    return session.compute_control(ControllerInput(
        index=index,
        fill_observations=fill or (lambda *_: None),
        last_action=last_action,
    ))


def test_plan_without_user_input_keeps_empty_claimed_keys():
    session = _key_session()
    try:
        session.registerPolicyController(_key_plan(None))
        assert session._declared_user_input_keys() == set()
        result = _step_plan(session)
        assert result.claimed_keys == []
    finally:
        session.close()


def test_static_and_dynamic_keys_are_merged_deduped_and_sorted():
    session = _key_session()
    try:
        session.registerPolicyController(_key_plan(["KeyW", "Space", "KeyW"]))
        assert session._declared_user_input_keys() == {"KeyW", "Space"}
        assert session.key_pressed("w") is False  # normalized to KeyW, overlaps static
        assert session.key_pressed("KeyA") is False
        result = _step_plan(session)
        # Static and dynamically queried keys dedupe and sort together.
        assert result.claimed_keys == ["KeyA", "KeyW", "Space"]
        # Steady-state steps do not walk the plan nodes to extract declarations.
        touched = []

        class CountingNodes(list):
            def __iter__(self):
                touched.append(1)
                return super().__iter__()

        session._plan_nodes = CountingNodes(session._plan_nodes)
        for index in range(1, 4):
            step = _step_plan(session, index)
            assert step.claimed_keys == ["KeyA", "KeyW", "Space"]
        assert touched == []
    finally:
        session.close()


def test_group_claimed_keys_union_and_sessions_stay_isolated():
    from botlab._runtime._host_runtime import LocalRuntimeSession
    from tests.runtime.test_host_runtime import (
        FAKE_REGISTRY,
        GROUP_LAYOUTS,
        GroupSpyPhysics,
        _declare_two_robots,
    )

    _declare_two_robots()
    first = LocalRuntimeSession(
        GroupSpyPhysics(GROUP_LAYOUTS),
        registry={**FAKE_REGISTRY, "obs-user-input": _UserInputSource},
    )
    second = _key_session()
    try:
        controllers = []
        for robot_id, keys in (("first", ["KeyB"]), ("second", ["KeyA", "KeyB"])):
            plan = _key_plan(keys)
            plan["robot"] = robot_id
            controllers.append(plan)
        first.registerPolicyController({"version": 1, "controllers": controllers})
        assert first._declared_user_input_keys() == {"KeyA", "KeyB"}
        assert first.key_pressed("KeyC") is False
        result = _step_plan(first)
        assert result.claimed_keys == ["KeyA", "KeyB", "KeyC"]

        second.registerPolicyController(_key_plan(["KeyD"]))
        assert second.key_pressed("KeyC") is False
        other = _step_plan(second)
        assert other.claimed_keys == ["KeyC", "KeyD"]
    finally:
        second.close()
        first.close()


def test_reset_and_plan_replacement_refresh_static_keys():
    session = _key_session()
    try:
        session.registerPolicyController(_key_plan(["KeyA", "KeyB"]))
        assert _step_plan(session).claimed_keys == ["KeyA", "KeyB"]

        session.reset_for_run(reset_physics=False)
        assert session._declared_user_input_keys() == {"KeyA", "KeyB"}
        assert _step_plan(session).claimed_keys == ["KeyA", "KeyB"]

        session.registerPolicyController(_key_plan(None))
        assert session._declared_user_input_keys() == set()
        assert _step_plan(session).claimed_keys == []

        session.registerPolicyController(_key_plan(["KeyC"]))
        assert session._declared_user_input_keys() == {"KeyC"}
        assert _step_plan(session).claimed_keys == ["KeyC"]
    finally:
        session.close()


class _CommandSource:
    is_observation = True

    def __init__(self):
        self.output_buffers = [[0.0]]

    def init(self, config, input_dims):
        values = config.get("values", [0.0] * int(config.get("dim", 1)))
        self.output_buffers = [list(values)]

    def compute(self, inputs):
        pass


def _command_plan(command_id="cmd", parameter="x"):
    from tests.runtime.test_host_runtime import simple_plan

    plan = simple_plan()
    plan["nodes"].insert(0, {
        "id": command_id, "type": "obs-commands",
        "data": {
            "dim": 1, "values": [0.0], "commandMode": "keyboard",
            "parameterNames": [parameter],
        },
    })
    plan["edges"].append({
        "id": "e-cmd", "source": command_id, "target": "sink",
        "sourcePort": "out-0", "targetPort": "in-1",
    })
    return plan


def _command_session():
    from botlab._runtime._host_runtime import LocalRuntimeSession
    from tests.runtime.test_host_runtime import FAKE_REGISTRY, SpyPhysics

    return LocalRuntimeSession(
        SpyPhysics(),
        registry={**FAKE_REGISTRY, "obs-commands": _CommandSource},
    )


def test_plan_without_commands_returns_fresh_empty_readback_without_calls():
    session = _command_session()
    try:
        session.registerPolicyController(_key_plan(None))
        assert session._command_node_ids == ()
        original = session.command_readback
        calls = []

        def counting_readback():
            calls.append(1)
            return original()

        session.command_readback = counting_readback
        first = _step_plan(session, 0)
        second = _step_plan(session, 1)
        assert calls == []
        assert first.readback == {} and second.readback == {}
        assert first.readback is not second.readback
        first.readback["x"] = 1.0
        third = _step_plan(session, 2)
        assert third.readback == {}
        assert second.readback == {}
    finally:
        session.close()


def test_command_readback_retains_last_values_and_isolates_sessions():
    from botlab._runtime import _command_input

    first = _command_session()
    second = _command_session()
    try:
        first.registerPolicyController(_command_plan("cmd-a", "x"))
        second.registerPolicyController(_command_plan("cmd-b", "y"))
        assert first._command_node_ids == ("cmd-a",)
        assert second._command_node_ids == ("cmd-b",)
        _command_input.report_command_readback(
            "cmd-a", {"parameterNames": ["x"]}, [0.25]
        )
        _command_input.report_command_readback(
            "cmd-b", {"parameterNames": ["y"]}, [0.75]
        )
        first_result = _step_plan(first, 0)
        assert first_result.readback == {"x": 0.25}
        # No new input keeps the last value, and sessions never see each other.
        again = _step_plan(first, 1)
        assert again.readback == {"x": 0.25}
        second_result = _step_plan(second, 0)
        assert second_result.readback == {"y": 0.75}
        first_result.readback["x"] = 9.0
        assert _step_plan(first, 2).readback == {"x": 0.25}
        # The underlying API keeps None (all nodes) distinct from () (none).
        assert _command_input.command_readback(None) == {"x": 0.25, "y": 0.75}
        assert _command_input.command_readback(()) == {}
    finally:
        second.close()
        first.close()


def test_group_command_readback_merges_owner_scoped_nodes():
    from botlab._runtime import _command_input
    from botlab._runtime._host_runtime import LocalRuntimeSession
    from tests.runtime.test_host_runtime import (
        FAKE_REGISTRY,
        GROUP_LAYOUTS,
        GroupSpyPhysics,
        _declare_two_robots,
    )

    _declare_two_robots()
    session = LocalRuntimeSession(
        GroupSpyPhysics(GROUP_LAYOUTS),
        registry={**FAKE_REGISTRY, "obs-commands": _CommandSource},
    )
    try:
        controllers = []
        for robot_id, parameter in (("first", "x"), ("second", "y")):
            plan = _command_plan("commands", parameter)
            plan["robot"] = robot_id
            controllers.append(plan)
        session.registerPolicyController({"version": 1, "controllers": controllers})
        assert session._command_node_ids == ("first:commands", "second:commands")
        _command_input.report_command_readback(
            "first:commands", {"parameterNames": ["x"]}, [0.5]
        )
        _command_input.report_command_readback(
            "second:commands", {"parameterNames": ["y"]}, [1.5]
        )
        result = _step_plan(session, 0)
        assert result.readback == {"x": 0.5, "y": 1.5}
    finally:
        session.close()
        _command_input.release_all_command_nodes()


# ---------------------------------------------------------------------------
# the two per-step fast paths of #51 / #52, pinned by call counts
# ---------------------------------------------------------------------------


def _key_registry():
    from tests.runtime.test_host_runtime import FAKE_REGISTRY

    return {**FAKE_REGISTRY, "obs-user-input": _UserInputSource}


def _command_registry():
    from tests.runtime.test_host_runtime import FAKE_REGISTRY

    return {**FAKE_REGISTRY, "obs-commands": _CommandSource}


def _spy_key_collection(session):
    """Count the declared-key collections of ``session`` (``"collect"``) and
    make every registered plan's node list report being walked (``"walk"``)."""
    calls = []
    original = session._collect_declared_user_input_keys

    def counted():
        calls.append("collect")
        return original()

    session._collect_declared_user_input_keys = counted

    class Walking(list):
        def __iter__(self):
            calls.append("walk")
            return super().__iter__()

    if isinstance(session._plan_nodes, list):
        session._plan_nodes = Walking(session._plan_nodes)
    for entry in session._groups:
        if isinstance(entry["nodes"], list):
            entry["nodes"] = Walking(entry["nodes"])
    return calls


def _two_robot_key_group():
    from botlab._runtime._host_runtime import LocalRuntimeSession
    from tests.runtime.test_host_runtime import (
        GROUP_LAYOUTS,
        GroupSpyPhysics,
        _declare_two_robots,
    )

    _declare_two_robots()
    controllers = []
    for robot_id, keys in (("first", ["w", "KeyS"]), ("second", ["KeyD"])):
        plan = _key_plan(keys)
        plan["robot"] = robot_id
        controllers.append(plan)
    session = LocalRuntimeSession(GroupSpyPhysics(GROUP_LAYOUTS), registry=_key_registry())
    return session, {"version": 1, "controllers": controllers}


def test_steady_steps_neither_collect_keys_nor_walk_plan_nodes():
    """#51: one collection per registration and per reset; a steady-state
    step neither calls the collection nor walks a node list."""
    session = _key_session()
    try:
        session.registerPolicyController(_key_plan(["KeyA"]))
        calls = _spy_key_collection(session)
        for index in range(50):
            assert _step_plan(session, index).claimed_keys == ["KeyA"]
        assert calls == []

        session.reset_for_run(reset_physics=False)
        # The reset rebuilt the set from the registered plan, exactly once.
        assert calls == ["collect", "walk"]
        for index in range(50, 70):
            assert _step_plan(session, index).claimed_keys == ["KeyA"]
        assert calls == ["collect", "walk"]
    finally:
        session.close()


def test_steady_group_steps_neither_collect_keys_nor_walk_member_plans():
    session, group = _two_robot_key_group()
    try:
        session.registerPolicyController(group)
        assert session._declared_user_input_keys() == {"KeyW", "KeyS", "KeyD"}
        calls = _spy_key_collection(session)
        for index in range(50):
            assert _step_plan(session, index).claimed_keys == ["KeyD", "KeyS", "KeyW"]
        assert calls == []

        session.reset_for_run(reset_physics=False)
        # Both member plans are read, once, and then never again.
        assert calls == ["collect", "walk", "walk"]
        for index in range(50, 70):
            _step_plan(session, index)
        assert calls == ["collect", "walk", "walk"]
    finally:
        session.close()


def test_in_step_reset_rebuilds_the_declared_keys_once():
    from botlab._runtime._host_runtime import LocalRuntimeSession
    from botlab._runtime._processors._output import ActionHookProcessor
    from tests.runtime.test_host_runtime import FAKE_REGISTRY, SpyPhysics

    session = LocalRuntimeSession(
        SpyPhysics(stop_after=10**9),
        registry={
            **FAKE_REGISTRY, "obs-user-input": _UserInputSource,
            "proc-action-hook": ActionHookProcessor,
        },
    )
    try:
        plan = _key_plan(["KeyA"])
        plan["nodes"].insert(2, {"id": "hook", "type": "proc-action-hook", "data": {}})
        plan["edges"] = [
            # The user-input node keeps its edge to the sink; the constant
            # now reaches it through the hook the modifier hangs on.
            edge for edge in plan["edges"] if edge["source"] != "c"
        ] + [
            {"id": "e-c", "source": "c", "target": "hook"},
            {"id": "e-hook", "source": "hook", "target": "sink"},
        ]
        plan["output"] = {
            "policyActionNodeId": "hook", "kind": "raw",
            "controlNodeId": "hook", "controlOutputSlot": 0,
        }

        def modify(action, frame):
            if frame.index == 2:
                session.requestReset("probe")
            return action

        session.registerPolicyController(plan, modifier=modify)
        calls = _spy_key_collection(session)
        resets = []
        for index in range(4):
            result = session.compute_control(ControllerInput(
                index=index,
                fill_observations=lambda *_: None,
                reset=lambda reason, spec: resets.append(reason) or 0.0,
            ))
            assert result.claimed_keys == ["KeyA"]
        # One request: at plan frame 2 (the plan's clock restarts at the reset,
        # so control step 3 is plan frame 1).
        assert resets == ["probe"]
        # The reset rebuilt that step's action from the reset state and
        # collected the declarations once more for it; every other step none.
        assert calls == ["collect", "walk"]
    finally:
        session.close()


def test_declared_keys_are_normalized_like_queried_keys():
    """A plan may declare ``"w"``: the node reads it as ``KeyW``, so the page
    must be told ``KeyW``. Static and dynamic keys share one namespace."""
    from botlab._runtime._observations import user_input_vector

    session = _key_session()
    try:
        session.registerPolicyController(_key_plan(["w", "space", "KeyW", "shift"]))
        assert session._declared_user_input_keys() == {"KeyW", "Space", "ShiftLeft"}
        assert session.key_pressed("KeyW") is False  # the same key, queried
        assert _step_plan(session).claimed_keys == ["KeyW", "ShiftLeft", "Space"]
        # A key the node refuses claims nothing; the node's own error names it
        # when the plan first runs, as before.
        session.registerPolicyController(_key_plan(["not a key", "1"]))
        assert session._declared_user_input_keys() == {"Digit1"}
    finally:
        session.close()
    with pytest.raises(ValueError, match="user_input must be a KeyboardEvent.code"):
        user_input_vector({"keys": ["not a key"], "dim": 85})


def test_display_is_told_the_declared_keys_once_and_the_growing_union():
    from botlab._runtime._host_runtime import LocalRuntimeSession
    from tests.runtime.test_host_runtime import FakeDisplay, SpyPhysics

    display = FakeDisplay()
    session = LocalRuntimeSession(
        SpyPhysics(stop_after=10**9), display=display, registry=_key_registry()
    )
    try:
        session.registerPolicyController(_key_plan(["w", "KeyS"]))
        session._publish_claimed_keys()
        session._publish_claimed_keys()  # unchanged: not resent
        claimed = [message for message in display.intro if message["type"] == "claimedKeys"]
        assert claimed == [{"type": "claimedKeys", "codes": ["KeyS", "KeyW"]}]
        assert session.key_pressed("a") is False
        session._publish_claimed_keys()
        claimed = [message for message in display.intro if message["type"] == "claimedKeys"]
        assert claimed[-1] == {"type": "claimedKeys", "codes": ["KeyA", "KeyS", "KeyW"]}
        assert len(claimed) == 2
    finally:
        session.close()


def test_no_command_plan_never_reaches_the_underlying_readback(monkeypatch):
    """#52: with no obs-commands node the per-step result skips the session's
    readback entirely (the underlying API is not called); a plan that owns a
    command node is still read back once per step."""
    from botlab._runtime import _command_input

    original = _command_input.command_readback
    calls = []

    def counting(node_ids=None):
        calls.append(node_ids)
        return original(node_ids)

    monkeypatch.setattr(_command_input, "command_readback", counting)
    plain = _command_session()
    commanded = _command_session()
    try:
        plain.registerPolicyController(_key_plan(None))
        commanded.registerPolicyController(_command_plan("cmd", "x"))
        outputs = []
        for index in range(20):
            outputs.append(_step_plan(plain, index))
            assert _step_plan(commanded, index).readback == {}
        # The control output is computed as usual; the readback is empty.
        assert all(output.control is not None for output in outputs)
        assert [output.readback for output in outputs] == [{}] * 20
        assert calls == [("cmd",)] * 20
        assert all(output.claimed_keys == [] for output in outputs)
    finally:
        commanded.close()
        plain.close()


def test_interactive_readback_is_skipped_without_command_nodes(monkeypatch):
    """The display's per-step readback follows the same rule: no command
    node, no readback call."""
    from botlab._runtime import _command_input
    from botlab._runtime._host_runtime import LocalRuntimeSession
    from tests.runtime.test_host_runtime import FakeDisplay, SpyPhysics

    original = _command_input.command_readback
    calls = []

    def counting(node_ids=None):
        calls.append(node_ids)
        return original(node_ids)

    monkeypatch.setattr(_command_input, "command_readback", counting)
    display = FakeDisplay()
    session = LocalRuntimeSession(
        SpyPhysics(stop_after=10**9), display=display, registry=_command_registry()
    )
    try:
        session.registerPolicyController(_key_plan(None))

        def readbacks():
            return [m for m in display.intro if m["type"] == "readback"]

        for index in range(5):
            _step_plan(session, index)
            session._publish_readback()
        assert calls == []
        assert readbacks() == []

        session.registerPolicyController(_command_plan("cmd", "x"))
        _command_input.report_command_readback("cmd", {"parameterNames": ["x"]}, [0.5])
        assert _step_plan(session, 0).readback == {"x": 0.5}
        session._publish_readback()
        assert calls == [("cmd",), ("cmd",)]  # the step's read, the page's read
        assert readbacks() == [{"type": "readback", "values": {"x": 0.5}}]
        # Unchanged values are not resent (the page's reportCommand contract).
        _step_plan(session, 1)
        session._publish_readback()
        assert len(readbacks()) == 1
    finally:
        session.close()


def test_failed_reregistration_leaves_no_stale_declarations():
    """#51: the cached set describes the registered plans at every moment. A
    registration that fails after the plan was swapped in must not leave the
    previous plan's keys behind."""
    from botlab._runtime._host_runtime import LocalRuntimeSession
    from tests.runtime.test_host_runtime import SpyPhysics

    class FailingScans(SpyPhysics):
        def declare_scans(self, plans, substeps):
            raise RuntimeError("scan body not in the model")

    session = LocalRuntimeSession(
        FailingScans(stop_after=10**9),
        registry={**_key_registry(), "obs-ray-scan": _UserInputSource},
    )
    try:
        session.registerPolicyController(_key_plan(["KeyA"]))
        assert session._declared_user_input_keys() == {"KeyA"}

        broken = _key_plan(["KeyB"])
        broken["nodes"].append({"id": "scan", "type": "obs-ray-scan", "data": {"dim": 1}})
        broken["edges"].append({
            "id": "e-scan", "source": "scan", "target": "sink",
            "sourcePort": "out-0", "targetPort": "in-2",
        })
        with pytest.raises(RuntimeError, match="scan body not in the model"):
            session.registerPolicyController(broken)
        # The plan was swapped in before the failure: so were its keys.
        assert session._declared_user_input_keys() == {"KeyB"}
        assert [node["id"] for node in session.compiled_plans()[0]["nodes"][-1:]] == ["scan"]
        # The next registration starts from its own plan, not from either.
        session.registerPolicyController(_key_plan(["KeyC"]))
        assert session._declared_user_input_keys() == {"KeyC"}
        assert _step_plan(session).claimed_keys == ["KeyC"]
    finally:
        session.close()


def test_group_without_command_nodes_skips_the_readback_too(monkeypatch):
    """#52 for a controller group: no member owns a command node, so no step
    reads anything back — the result is a fresh empty dict, as for one plan."""
    from botlab._runtime import _command_input
    from botlab._runtime._host_runtime import LocalRuntimeSession
    from tests.runtime.test_host_runtime import (
        GROUP_LAYOUTS,
        GroupSpyPhysics,
        _declare_two_robots,
    )

    original = _command_input.command_readback
    calls = []

    def counting(node_ids=None):
        calls.append(node_ids)
        return original(node_ids)

    monkeypatch.setattr(_command_input, "command_readback", counting)
    _declare_two_robots()
    session = LocalRuntimeSession(GroupSpyPhysics(GROUP_LAYOUTS), registry=_command_registry())
    try:
        controllers = []
        for robot_id in ("first", "second"):
            plan = _key_plan(None)
            plan["robot"] = robot_id
            controllers.append(plan)
        session.registerPolicyController({"version": 1, "controllers": controllers})
        assert session._command_node_ids == ()
        outputs = [_step_plan(session, index) for index in range(10)]
        assert calls == []
        assert [output.readback for output in outputs] == [{}] * 10
        assert len({id(output.readback) for output in outputs}) == 10  # one dict per step
        # Another session's command node in the same process stays invisible.
        other = _command_session()
        try:
            other.registerPolicyController(_command_plan("cmd", "x"))
            _command_input.report_command_readback("cmd", {"parameterNames": ["x"]}, [0.75])
            assert _step_plan(other, 0).readback == {"x": 0.75}
            assert _step_plan(session, 10).readback == {}
        finally:
            other.close()
        assert calls == [("cmd",)]
    finally:
        session.close()
        _command_input.release_all_command_nodes()


def test_feedforward_is_sampled_once_then_added_before_each_substep_clip(tmp_path):
    project = _project(tmp_path, '''
from botlab import constant

def create_controller(sim):
    return PolicyController(robot, target=constant([0.5]).action(),
                            kp=4.0, kd=0.0, effort_limit=1.0, tau_ff=-1.5 * robot.commands("gain"))
''')
    with open_headless(project) as run:
        run.step()
        first = run.last_output.substep_pd
        assert first["target"].base.shape == (6, 1)
        assert first["tau_ff"].base is first["target"].base
        assert run.last_output.action_buffers()["substepPd"]["tauFf"] == [-1.5]
        # The unbounded PD term starts at 2.0, so a separate PD clamp would give -0.5.
        assert 0.49 < run.physics.data.ctrl[0] < 0.5
        run.set_parameter("gain", 2)
        run.step()
        assert run.last_output.substep_pd["tau_ff"].tolist() == [-3.0]
        assert first["tau_ff"].tolist() == [-1.5]
        assert run.physics.data.ctrl[0] == -1


def test_mixed_pd_group_zero_fills_only_the_robots_without_feedforward(tmp_path):
    project = group_project(tmp_path, '''
from botlab import PolicyController, constant

def create_controller(sim):
    return [
        PolicyController(second, target=constant([0.0]).action(), kp=0, kd=0, effort_limit=4, tau_ff=-3),
        PolicyController(first, target=constant([0.0]).action(), kp=0, kd=0, effort_limit=4),
    ]
''')
    with open_headless(project) as run:
        run.step()
        pd = run.last_output.action_buffers()["substepPd"]
        assert pd["ctrlIndices"] == [1, 0]
        assert pd["tauFf"] == [-3, 0]
        np.testing.assert_array_equal(run.physics.data.ctrl, [0, -3])
