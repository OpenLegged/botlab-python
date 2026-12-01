"""Unit tests for the static host: declaration collection and validation."""

from __future__ import annotations

import pytest

from botlab import _host
from botlab._host import BotLabError


@pytest.fixture()
def session():
    return _host.begin_project_declaration(lambda preset_id: None)


def test_declare_robot_without_preset_requires_calibration(session):
    with pytest.raises(BotLabError, match="actionDimension"):
        session.declare_resource("robot", "Robot", "assets/robot/scene.xml", None, None, {})


def test_declare_project_requires_integer_frequency_ratio(session):
    session.declare_resource(
        "robot", "Robot", "assets/robot/scene.xml", None, None,
        {"actionDimension": 14, "jointQposOffset": 7, "jointQvelOffset": 6},
    )
    with pytest.raises(BotLabError, match="integer multiple"):
        session.declare_project("Test", 50, 201, {})


def test_declare_project_rejects_unknown_parameter_fields(session):
    session.declare_resource(
        "robot", "Robot", "assets/robot/scene.xml", None, None,
        {"actionDimension": 14, "jointQposOffset": 7, "jointQvelOffset": 6},
    )
    with pytest.raises(BotLabError, match="unknown field"):
        session.declare_project("Test", None, None, {"speed": {"default": 0, "mystery": 1}})


def test_duplicate_resource_id_rejected(session):
    session.declare_resource(
        "robot", "Robot", "assets/robot/scene.xml", None, None,
        {"actionDimension": 14, "jointQposOffset": 7, "jointQvelOffset": 6},
    )
    with pytest.raises(BotLabError, match="already declared"):
        session.declare_resource("model", "Robot", "assets/models/a.onnx", None, None, {})


def test_resource_source_rejects_unsafe_paths(session):
    with pytest.raises(BotLabError, match="safe project-relative"):
        session.declare_resource("model", "M", "../escape.onnx", None, None, {})
    with pytest.raises(BotLabError, match="safe project-relative"):
        session.declare_resource("model", "M2", "/abs/path.onnx", None, None, {})


def test_manifest_defaults_match_browser_shape(session):
    session.declare_resource(
        "robot", "Robot", "assets/robot/scene.xml", None, None,
        {"actionDimension": 14, "jointQposOffset": 7, "jointQvelOffset": 6},
    )
    session.declare_project("Named", None, None, {})
    manifest = session.project_manifest("Fallback")
    assert manifest == {
        "botlab": 1,
        "project": {"name": "Named", "entry": "main.py"},
        "runtime": {
            "language": "python",
            "simulator": "mujoco",
            "version": "3",
            "controlHz": 50,
            "physicsHz": 200,
        },
        "resources": [
            {
                "id": "Robot",
                "kind": "robot",
                "source": "assets/robot/scene.xml",
                "config": {
                    "actionDimension": 14,
                    "jointQposOffset": 7,
                    "jointQvelOffset": 6,
                },
            }
        ],
        "parameters": {},
        "outputs": {"variables": [], "curves": []},
    }


def test_project_requires_a_robot(session):
    session.declare_project("Empty", None, None, {})
    with pytest.raises(BotLabError, match="must declare a robot"):
        session.project_manifest("Fallback")


def test_parameter_range_feeds_sdk_queries(session):
    session.declare_resource(
        "robot", "Robot", "assets/robot/scene.xml", None, None,
        {"actionDimension": 3, "jointQposOffset": 7, "jointQvelOffset": 6},
    )
    session.declare_project(
        "P", None, None,
        {"speed": {"default": 0.0, "range": [-1.0, 1.0], "step": 0.1}},
    )
    session.finish_declaration()
    assert _host.parameterRange("speed") == [-1.0, 1.0]
    assert _host.parameterRange("missing") is None
    assert _host.parameter("speed") == 0.0
    assert _host.actionDimension("Robot") == 3
    _host.end_project_declaration()


def test_declaration_channel_closes_after_finish(session):
    session.declare_resource(
        "robot", "Robot", "assets/robot/scene.xml", None, None,
        {"actionDimension": 3, "jointQposOffset": 7, "jointQvelOffset": 6},
    )
    session.finish_declaration()
    with pytest.raises(BotLabError, match="being applied"):
        session.declare_resource("model", "M", "assets/models/a.onnx", None, None, {})


OBSERVATION = {"schema": "botlab.observation.profile.v1", "bodies": ["soccer_ball"]}


def _declare_robot_and_project(session):
    session.declare_resource(
        "robot", "Robot", "assets/robot/scene.xml", None, None,
        {"actionDimension": 3, "jointQposOffset": 7, "jointQvelOffset": 6},
    )
    session.declare_project("P", None, None, {})


def test_manifest_carries_observation_declaration(session):
    """The declaration travels in the manifest (the browser checks the body
    names against its composed scene); the native runtime reads the same
    entry through its flat manifest."""
    _declare_robot_and_project(session)
    session.declare_observation({**OBSERVATION, "bodies": ["soccer_ball", "goal_net"]})
    expected = {"schema": "botlab.observation.profile.v1", "worldBodies": ["soccer_ball", "goal_net"]}
    assert session.project_manifest("Fallback")["observation"] == expected
    session.finish_declaration()
    assert _host.project_state().manifest()["observation"] == expected
    _host.end_project_declaration()


def test_manifest_without_observation_has_no_key(session):
    _declare_robot_and_project(session)
    assert "observation" not in session.project_manifest("Fallback")
    assert "observation" not in _host.project_state().manifest()
    _host.end_project_declaration()


def test_declare_observation_requires_project_first(session):
    with pytest.raises(BotLabError, match=r"requires project\(\) first"):
        session.declare_observation(OBSERVATION)


def test_declare_observation_only_once(session):
    _declare_robot_and_project(session)
    session.declare_observation(OBSERVATION)
    with pytest.raises(BotLabError, match="can only be called once"):
        session.declare_observation(OBSERVATION)


def test_declare_observation_after_finish_rejected(session):
    _declare_robot_and_project(session)
    session.finish_declaration()
    with pytest.raises(BotLabError, match="being applied"):
        session.declare_observation(OBSERVATION)
    _host.end_project_declaration()


# Same cases as BotLab's observationDeclaration.test.ts: no aliases, no
# silent fixes — the message is what the browser compile would print.
@pytest.mark.parametrize(("observation", "message"), [
    (None, "must be a mapping"),
    (["soccer_ball"], "must be a mapping"),
    ({"schema": "botlab.observation.profile.v2", "bodies": ["soccer_ball"]},
     'schema must be "botlab.observation.profile.v1"'),
    ({"schema": "botlab.observation.profile.v1", "bodies": ["soccer_ball"], "feedback": True},
     'unknown field "feedback"'),
    ({"schema": "botlab.observation.profile.v1", "world_bodies": ["soccer_ball"]},
     'unknown field "world_bodies"'),
    ({"schema": "botlab.observation.profile.v1", "bodies": []}, "non-empty array"),
    ({"schema": "botlab.observation.profile.v1", "bodies": "soccer_ball"}, "non-empty array"),
    ({"schema": "botlab.observation.profile.v1", "bodies": [f"body-{i}" for i in range(17)]},
     "exceeds 16 entries"),
    ({"schema": "botlab.observation.profile.v1", "bodies": [""]}, r"bodies\[0\]"),
    ({"schema": "botlab.observation.profile.v1", "bodies": [" soccer_ball "]}, r"bodies\[0\]"),
    ({"schema": "botlab.observation.profile.v1", "bodies": [17]}, r"bodies\[0\]"),
    ({"schema": "botlab.observation.profile.v1", "bodies": ["soccer_ball", "soccer_ball"]},
     'repeats "soccer_ball"'),
])
def test_invalid_observation_declarations(session, observation, message):
    _declare_robot_and_project(session)
    with pytest.raises(BotLabError, match=message):
        session.declare_observation(observation)


def test_json_value_normalizes_integer_floats_and_rejects_nan():
    with pytest.raises(BotLabError, match="finite"):
        _host._json_value(float("nan"), "x")
    assert _host._json_value(1.0, "x") == 1
    assert isinstance(_host._json_value(1.0, "x"), int)
    assert _host._json_value({"b": 1, "a": [True, None]}, "x") == {"a": [True, None], "b": 1}


def test_option_parameter_membership(session):
    options = [{"label": "Walk", "value": 2}, {"label": "Jump", "value": 7}]
    session.declare_project("Options", 50, 200, {"mode": {"default": 2, "options": options}})
    session.set_parameter("mode", 7)
    assert session.parameter("mode") == 7
    for value in (3, 2.5, True):
        with pytest.raises(BotLabError):
            session.set_parameter("mode", value)


@pytest.mark.parametrize("spec", [
    {"default": 1, "options": []},
    {"default": 1, "options": [{"label": "A", "value": 2}]},
    {"default": 1, "options": [{"label": "", "value": 1}]},
    {"default": 1, "options": [{"label": "A", "value": 1}] * 2},
    {"default": 1.5, "options": [{"label": "A", "value": 1.5}]},
    {"default": 1, "range": [0, 2], "options": [{"label": "A", "value": 1}]},
    {"default": 1, "step": 1, "options": [{"label": "A", "value": 1}]},
    {"default": 1, "options": [{"label": "A", "value": 1, "extra": True}]},
])
def test_invalid_option_parameters(session, spec):
    with pytest.raises(BotLabError):
        session.declare_project("Options", 50, 200, {"mode": spec})
def test_read_project_file_needs_a_directory(session):
    with pytest.raises(BotLabError, match="needs a project directory"):
        _host.read_project_file("config/runtime.yaml")


def test_read_config_feeds_every_declaration_chain(project_dir):
    """The four config-driven chains end to end: project(), Sensor,
    commands(parameters=...) and control_profile(...) all read their
    declaration data from config/*.yaml through the vendored SDK."""
    from botlab._project import load_project

    config = project_dir / "config"
    config.mkdir()
    (config / "runtime.yaml").write_text(
        "name: Config Demo\ncontrol_hz: 50\nphysics_hz: 200\n", encoding="utf-8"
    )
    (config / "parameters.yaml").write_text(
        "forward_velocity: {default: 0.0, range: [-0.5, 0.5]}\n"
        "yaw_rate: {default: 0.0, range: [-1, 1]}\n",
        encoding="utf-8",
    )
    (config / "observation.yaml").write_text(
        "depth_camera:\n"
        "  source: assets/robot/scene.xml\n"
        "  config: {outputMode: depth}\n"
        "  name: DepthCamera\n",
        encoding="utf-8",
    )
    (config / "io.yaml").write_text(
        "mode_command:\n"
        "  parameters: [forward_velocity, yaw_rate]\n"
        "  keyboard:\n"
        "    bindings:\n"
        "      forward_velocity: {increase: KeyW, decrease: KeyS}\n",
        encoding="utf-8",
    )
    (config / "control.yaml").write_text(
        "state_node: state-machine\n"
        "vx: forward_velocity\n"
        "yaw_rate: yaw_rate\n"
        "motion_states: [0]\n"
        'states: {"0": WALK}\n'
        "actions:\n"
        "  - {name: sit, event_value: 1, allowed_states: [0], target_states: [3]}\n",
        encoding="utf-8",
    )
    (project_dir / "controller.py").write_text(
        "from botlab import (PolicyController, Robot, Sensor, control_profile,\n"
        "                    declare_control, project, read_config)\n"
        "\n"
        'runtime = read_config("config/runtime.yaml")\n'
        "project(**runtime, parameters=read_config(\"config/parameters.yaml\"))\n"
        'robot = Robot("assets/robot/scene.xml", preset="robot.preset.yaml")\n'
        'Sensor(**read_config("config/observation.yaml")["depth_camera"])\n'
        "declare_control(control_profile(robot, **read_config(\"config/control.yaml\")))\n"
        "\n"
        "\n"
        "def create_controller(sim):\n"
        '    command = robot.commands(**read_config("config/io.yaml")["mode_command"])\n'
        "    return PolicyController(robot, control=command.action())\n",
        encoding="utf-8",
    )

    loaded = load_project(project_dir)
    manifest = loaded.manifest
    assert manifest["project"]["name"] == "Config Demo"
    assert manifest["runtime"]["controlHz"] == 50
    sensor = next(r for r in manifest["resources"] if r["kind"] == "sensor")
    assert sensor["id"] == "DepthCamera"
    assert sensor["config"] == {"outputMode": "depth"}
    command = next(n for n in loaded.compiled_plan["nodes"] if n["type"] == "obs-commands")["data"]
    assert command["parameterNames"] == ["forward_velocity", "yaw_rate"]
    assert command["cmdMin"] == [-0.5, -1]
    assert command["cmdMax"] == [0.5, 1]

    # load_project closes its session on the way out; the path sandbox holds
    # inside a live declaration window.
    session = _host.begin_project_declaration(lambda preset_id: None, project_dir)
    assert _host.read_project_file("config/runtime.yaml").startswith("name: Config Demo")
    with pytest.raises(BotLabError, match="inside the project directory"):
        _host.read_project_file("../escape.yaml")
    with pytest.raises(BotLabError, match="was not found"):
        _host.read_project_file("config/missing.yaml")
    session.finish_declaration()
    _host.end_project_declaration()


def test_read_config_feeds_observation_declaration(project_dir):
    """declare_observation(observation_profile(**read_config(...))) through the
    vendored SDK: the project manifest carries the profile, which is what the
    browser checks against its composed scene when the release is applied."""
    from botlab._project import load_project

    config = project_dir / "config"
    config.mkdir()
    (config / "runtime.yaml").write_text("name: Ball Demo\n", encoding="utf-8")
    (config / "observation.yaml").write_text("bodies: [soccer_ball]\n", encoding="utf-8")
    (project_dir / "controller.py").write_text(
        "from botlab import (Model, PolicyController, Robot, concat, declare_observation,\n"
        "                    observation_profile, project, read_config)\n"
        "\n"
        'project(**read_config("config/runtime.yaml"))\n'
        'robot = Robot("assets/robot/scene.xml", preset="robot.preset.yaml")\n'
        'actor = Model("assets/models/policy.onnx")\n'
        'declare_observation(observation_profile(**read_config("config/observation.yaml")))\n'
        "\n"
        "\n"
        "def create_controller(sim):\n"
        "    observation = concat([\n"
        "        robot.projected_gravity(),\n"
        "        robot.joint_position(default=robot.default_angles),\n"
        "    ])\n"
        "    action = actor(observation).action()\n"
        "    control = robot.default_angles + robot.action_scale * action[robot.motor_order]\n"
        "    return PolicyController(robot, control=control)\n",
        encoding="utf-8",
    )

    loaded = load_project(project_dir)
    assert loaded.manifest["project"]["name"] == "Ball Demo"
    assert loaded.manifest["observation"] == {
        "schema": "botlab.observation.profile.v1", "worldBodies": ["soccer_ball"],
    }


def test_localized_parameter_labels():
    spec = _host._declared_parameter("mode", {
        "label": {"en": " Mode ", "zh": "模式"},
        "default": 2,
        "options": [{"label": {"en": "Walk", "zh": "行走"}, "value": 2}],
    })
    assert spec["label"] == {"en": "Mode", "zh": "模式"}
    assert spec["options"] == [{"label": {"en": "Walk", "zh": "行走"}, "value": 2}]


@pytest.mark.parametrize(("label", "message"), [
    ({"zh": "速度"}, 'must include an "en" entry'),
    ({"en": "Speed", "fr": "Vitesse"}, "unsupported locales"),
    ({"en": "Speed", "zh": " "}, "zh must be a non-empty string"),
    (["Speed"], "must be a non-empty string or a"),
])
def test_invalid_localized_parameter_labels(label, message):
    with pytest.raises(BotLabError, match=message):
        _host._declared_parameter("speed", {"default": 0, "label": label})
