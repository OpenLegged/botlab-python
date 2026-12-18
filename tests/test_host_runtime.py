"""Unit tests for the host's runtime-session hook and project_state view."""

from __future__ import annotations

import pytest

from botlab import _host
from botlab._host import BotLabError

ROBOT_CONFIG = {"actionDimension": 3, "jointQposOffset": 7, "jointQvelOffset": 6}


class FakeSession:
    def __init__(self):
        self.calls = []

    def observe(self, rid):
        self.calls.append(("observe", rid))
        return {"qpos": [0.0] * 10}

    def applyAction(self, rid, action):
        self.calls.append(("applyAction", rid, list(action)))

    async def predictModel(self, rid, values):
        self.calls.append(("predictModel", rid, list(values)))
        return [0.5]

    def updateOverlay(self, overlay):
        self.calls.append(("updateOverlay", dict(overlay)))

    def updateControlsHud(self, items):
        self.calls.append(("updateControlsHud", list(items)))

    def applyExternalForce(self, rid, body, force):
        self.calls.append(("applyExternalForce", rid, body, list(force)))

    def registerStep(self, proxy, robot_ids=None):
        self.calls.append(("registerStep", robot_ids))

    def registerReset(self, proxy):
        self.calls.append(("registerReset",))

    def requestReset(self, reason, spec=None):
        self.calls.append(("requestReset", reason, spec))

    def registerObservations(self, rid, bindings):
        self.calls.append(("registerObservations", rid, bindings))

    def registerComputation(self, name, run, reset):
        self.calls.append(("registerComputation", name))

    def emitScene(self, event):
        self.calls.append(("emitScene", dict(event)))

    def sceneEvents(self):
        self.calls.append(("sceneEvents",))
        return [{"kind": "ball"}]

    def readMujoco(self, rid, query, target=None, start=None, length=None):
        self.calls.append(("readMujoco", rid, query, target, start, length))
        return [0.25]


@pytest.fixture()
def clean_state():
    _host.end_project_declaration()
    _host.set_runtime_session(None)
    yield
    _host.set_runtime_session(None)
    _host.end_project_declaration()


def test_runtime_calls_raise_without_session(clean_state):
    with pytest.raises(BotLabError, match="offline packager never steps"):
        _host.observe("Robot")
    with pytest.raises(BotLabError, match="offline packager never infers"):
        _host.predictModel("Actor", [0.0])
    with pytest.raises(BotLabError, match="live simulation runtime"):
        _host.updateMetrics({"x": 1.0})
    with pytest.raises(BotLabError, match="live simulation runtime"):
        _host.updateOverlay({"tag": {"kind": "label"}})
    with pytest.raises(BotLabError, match="live simulation runtime"):
        _host.updateControlsHud([{"input": "W", "action": "Move"}])
    with pytest.raises(BotLabError, match="live simulation runtime"):
        _host.applyExternalForce("Robot", "pelvis", [1.0, 0.0, 0.0])
    with pytest.raises(BotLabError, match="live simulation runtime"):
        _host.loadMotion("walk")
    with pytest.raises(BotLabError, match="live simulation runtime"):
        _host.readMujoco("Robot", "qpos")
    with pytest.raises(BotLabError, match="live simulation runtime"):
        _host.requestReset("why")


def test_offline_registration_records_a_custom_controller(clean_state):
    """Without a runtime session the packager cannot step a custom Controller, so
    registration only records the fact: the package is then written without a plan
    (the editor and the native runner execute main.py live)."""
    _host.begin_project_declaration({})
    _host.registerReset(lambda: None)
    _host.registerStep(lambda: None, ["Robot"])
    assert _host.ACTIVE.has_custom_controller is True
    assert _host.ACTIVE.policy_controller_plan is None


def test_interactive_input_reads_neutral_without_devices(clean_state):
    # The native runner captures no keyboard/gamepad input; queries stay
    # falsy instead of raising so the same controller code runs headless.
    assert _host.keyPressed("Space") is False
    assert _host.gamepadPressed(0, 0) is False
    assert _host.gamepadPressed(3, 16) is False
    assert _host.gamepadAxis(0, 0) == 0.0
    assert _host.gamepadAxis(3, 3) == 0.0


def test_sdk_input_and_presentation_helpers_reach_the_host(clean_state):
    from botlab import Robot, Simulation

    robot = Robot._from_id("Robot")
    assert robot.key_pressed("Space") is False
    assert robot.gamepad_pressed(16, gamepad=3) is False
    assert robot.gamepad_axis(3, gamepad=3) == 0.0

    simulation = Simulation()
    with pytest.raises(BotLabError, match="live simulation runtime"):
        simulation.overlay.update({})
    with pytest.raises(BotLabError, match="live simulation runtime"):
        simulation.controls_hud.update([])


def test_runtime_calls_delegate_to_installed_session(clean_state):
    session = FakeSession()
    _host.set_runtime_session(session)

    assert _host.observe("Robot") == {"qpos": [0.0] * 10}
    _host.applyAction("Robot", [1.0, 2.0, 3.0])
    _host.requestReset("tilted", {"motionId": "walk"})
    _host.updateOverlay({"tag": {"kind": "label"}})
    _host.updateControlsHud([{"input": "W", "action": "Move"}])
    _host.applyExternalForce("Robot", "pelvis", [1.0, 0.0, 0.0])
    _host.registerStep(lambda: None, ["Robot"])

    # The session owns the async shape; the delegation must pass it through.
    import asyncio

    assert asyncio.run(_host.predictModel("Actor", [0.25])) == [0.5]

    assert session.calls == [
        ("observe", "Robot"),
        ("applyAction", "Robot", [1.0, 2.0, 3.0]),
        ("requestReset", "tilted", {"motionId": "walk"}),
        ("updateOverlay", {"tag": {"kind": "label"}}),
        ("updateControlsHud", [{"input": "W", "action": "Move"}]),
        ("applyExternalForce", "Robot", "pelvis", [1.0, 0.0, 0.0]),
        ("registerStep", ["Robot"]),
        ("predictModel", "Actor", [0.25]),
    ]


def test_uninstalling_session_restores_offline_errors(clean_state):
    _host.set_runtime_session(FakeSession())
    _host.set_runtime_session(None)
    with pytest.raises(BotLabError, match="offline packager never steps"):
        _host.observe("Robot")


def test_robot_read_keeps_its_whole_chain_through_the_session(clean_state):
    """Robot.read() stays public SDK: it reads the live MuJoCo state inside
    Controller.step, next to the frozen observe() snapshot."""
    from botlab import Robot

    session = FakeSession()
    _host.set_runtime_session(session)
    robot = Robot._from_id("Robot")
    assert robot.read("site.xpos", target="tool", start=1, length=3) == [0.25]
    assert session.calls == [("readMujoco", "Robot", "site.xpos", "tool", 1, 3)]
    _host.set_runtime_session(None)
    with pytest.raises(BotLabError, match="offline packager never steps"):
        robot.read("qpos")


def test_scene_events_delegate_to_the_session_and_stay_explicit_offline(clean_state):
    from botlab import Simulation

    simulation = Simulation()
    session = FakeSession()
    _host.set_runtime_session(session)
    simulation.emit_scene({"kind": "ball", "pose": [1.0, 0.0]})
    assert simulation.scene_events == [{"kind": "ball"}]
    assert session.calls[-2:] == [
        ("emitScene", {"kind": "ball", "pose": [1.0, 0.0]}),
        ("sceneEvents",),
    ]
    with pytest.raises(TypeError, match="emit_scene requires an event dictionary"):
        simulation.emit_scene(["ball"])
    _host.set_runtime_session(None)
    # No runtime, or a runtime without a simulator-side scene: never a silent
    # no-op or an empty list.
    with pytest.raises(BotLabError, match="simulator-side scene module"):
        simulation.emit_scene({"kind": "ball"})
    with pytest.raises(BotLabError, match="simulator-side scene module"):
        _ = simulation.scene_events


def test_bind_observations_validates_and_records_offline(clean_state):
    from botlab import Robot

    _host.begin_project_declaration({})
    _host.declareResource("robot", "Robot", "robot.xml", None, None, ROBOT_CONFIG)
    robot = Robot._from_id("Robot")
    query = {"type": "obs-mujoco-query",
             "data": {"query": "site.xpos", "target": "tool", "length": 3, "dim": 3}}
    robot.bind_observations(tool=robot.mujoco("site.xpos", 3, target="tool"))
    robot.bind_observations(load=robot.sensor_data("load", size=6))
    assert _host.ACTIVE._bound_observations == {"Robot": {
        "tool": query,
        "load": {"type": "obs-mujoco-query",
                 "data": {"query": "sensor.data", "target": "load", "length": 6, "dim": 6}},
    }}
    # A bound field never shadows a built-in one, and is bound once.
    for field in ("qpos", "qvel", "scene_qpos", "scene_qvel", "robot_qpos", "robot_qvel"):
        with pytest.raises(ValueError, match=f"bind_observations invalid or reserved field '{field}'"):
            robot.bind_observations(**{field: robot.mujoco("qpos", 3)})
    with pytest.raises(ValueError, match="bind_observations invalid or reserved field ' padded '"):
        robot.bind_observations(**{" padded ": robot.mujoco("qpos", 3)})
    with pytest.raises(BotLabError, match='Invalid or duplicate observation name "tool"'):
        robot.bind_observations(tool=robot.mujoco("site.xpos", 3, target="tool"))
    # Only a direct MuJoCo query Signal: a named observation, a derived
    # expression or an output slot is refused.
    with pytest.raises(TypeError, match="bind_observations field 'dof' requires a direct MuJoCo query Signal"):
        robot.bind_observations(dof=robot.base_height())
    with pytest.raises(TypeError, match="bind_observations field 'scaled' requires a direct MuJoCo query Signal"):
        robot.bind_observations(scaled=robot.mujoco("qpos", 3) * 2.0)
    with pytest.raises(ValueError, match="bind_observations requires at least one named signal"):
        robot.bind_observations()
    with pytest.raises(BotLabError, match="Unknown resource 'Arm'"):
        Robot._from_id("Arm").bind_observations(tool=robot.mujoco("qpos", 3))
    _host.registerStep(lambda: None, ["Robot"])
    with pytest.raises(BotLabError, match="bind_observations must be called in create_controller before"):
        robot.bind_observations(late=robot.mujoco("qpos", 3))


def test_register_computation_only_matters_to_a_runtime(clean_state):
    """Packaging collects the plan a compute() node sits in; the project
    functions are handed to a runtime session and nothing else."""
    run = lambda vectors, dt, time, index: [vectors[0]]  # noqa: E731
    reset = lambda: None  # noqa: E731
    _host.registerComputation("sense", run, reset)  # offline: no error, nothing kept
    session = FakeSession()
    _host.set_runtime_session(session)
    _host.registerComputation("sense", run, reset)
    assert session.calls == [("registerComputation", "sense")]


def test_project_state_reset_collects_a_flat_manifest(clean_state, tmp_path):
    state = _host.project_state()
    state.reset(str(tmp_path))
    _host.declareResource("robot", "Robot", "assets/robot/scene.xml", None, None, ROBOT_CONFIG)
    _host.declareProject("Native Duck", 50, 200, {"speed": {"default": 0.4, "range": [0, 1]}})

    manifest = state.manifest()
    assert manifest["name"] == "Native Duck"
    assert manifest["control_hz"] == 50
    assert manifest["physics_hz"] == 200
    assert manifest["parameters"]["speed"]["default"] == 0.4
    assert manifest["resources"][0]["id"] == "Robot"
    assert state.directory == str(tmp_path)

    resource = state.resource("Robot")
    assert resource["kind"] == "robot"
    assert state.resource("Robot", "robot") is resource
    with pytest.raises(BotLabError, match="expected model"):
        state.resource("Robot", "model")


def test_project_state_defaults_frequencies_and_falls_back_to_directory_name(
    clean_state, tmp_path
):
    # project() is optional in the two-file contract: no declaration means the
    # 50/200 Hz defaults and the directory name as the project name.
    state = _host.project_state()
    state.reset(str(tmp_path))
    _host.declareResource("robot", "Robot", "assets/robot/scene.xml", None, None, ROBOT_CONFIG)

    manifest = state.manifest()
    assert manifest["name"] == tmp_path.name
    assert manifest["control_hz"] == 50
    assert manifest["physics_hz"] == 200


def test_project_state_without_declarations_raises(clean_state):
    _host.project_state().reset(None)
    with pytest.raises(BotLabError, match="reset\\(directory\\) first"):
        _host.project_state().manifest()
    with pytest.raises(BotLabError, match="reset\\(directory\\) first"):
        _host.project_state().resource("Robot")


def test_reset_replaces_previous_declarations(clean_state, tmp_path):
    state = _host.project_state()
    state.reset(str(tmp_path))
    _host.declareResource("robot", "Robot", "assets/robot/scene.xml", None, None, ROBOT_CONFIG)
    state.reset(str(tmp_path))
    with pytest.raises(BotLabError, match="Unknown resource"):
        state.resource("Robot")


def test_set_parameter_overrides_the_declared_default(clean_state, tmp_path):
    state = _host.project_state()
    state.reset(str(tmp_path))
    _host.declareResource("robot", "Robot", "assets/robot/scene.xml", None, None, ROBOT_CONFIG)
    _host.declareProject("Native Duck", 50, 200, {"speed": {"default": 0.4, "range": [0, 1]}})

    # The runtime query (used by _fill_parameters every control step) sees the
    # override; the declared default in the manifest stays untouched.
    assert _host.parameter("speed") == 0.4
    state.set_parameter("speed", 0.9)
    assert _host.parameter("speed") == 0.9
    assert state.manifest()["parameters"]["speed"]["default"] == 0.4


def test_set_parameter_validates_like_the_declaration(clean_state, tmp_path):
    state = _host.project_state()
    state.reset(str(tmp_path))
    _host.declareResource("robot", "Robot", "assets/robot/scene.xml", None, None, ROBOT_CONFIG)
    _host.declareProject("Native Duck", 50, 200, {"speed": {"default": 0.4, "range": [0, 1]}})

    with pytest.raises(BotLabError, match="not declared"):
        state.set_parameter("heading", 0.5)
    with pytest.raises(BotLabError, match="outside its range"):
        state.set_parameter("speed", 2.0)
    with pytest.raises(BotLabError, match="finite number"):
        state.set_parameter("speed", float("nan"))
    assert _host.parameter("speed") == 0.4


def test_set_parameter_without_declarations_raises(clean_state):
    _host.project_state().reset(None)
    with pytest.raises(BotLabError, match="reset\\(directory\\) first"):
        _host.project_state().set_parameter("speed", 0.5)
