"""Robot limits use native joint names, independent of actuator order."""

from copy import deepcopy

import pytest

from botlab._host import BotLabError
from botlab._project import load_project
from botlab.sdk._limits import config_field, resolve_limits

CURVE = {"max_effort": 3, "rated_speed": 2, "no_load_speed": 5}
PRESET = {
    "actionDimension": 2, "jointNames": ["b", "a"], "kp": [10, 20], "kd": 0.6,
    "limits": {
        "position": [-1.5, 1.5], "velocity": {"a": [-3, 4], "b": [-5, 5]},
        "effort": {"a": [-8, 7], "b": [-5, 6]},
        "gains": {"kp": {"a": [0, 25], "b": [1, 12]}, "kd": [0, 1], "safe_damping": 1.5},
        "slew": 2, "torqueSpeed": {"a": CURVE, "b": CURVE},
    },
}


def test_expand_all_presets_without_mutating_the_manifest_or_sharing_ranges():
    config = deepcopy(PRESET)
    limits = resolve_limits(config)
    assert list(limits["effort"]) == ["b", "a"]
    assert limits["velocity"] == config["limits"]["velocity"]
    assert limits["position"] == {"a": [-1.5, 1.5], "b": [-1.5, 1.5]}
    assert limits["gains"]["kp"] == {"a": [0, 25], "b": [1, 12]}
    assert limits["gains"]["kd"] == {"a": [0, 1], "b": [0, 1]}
    assert limits["gains"]["safe_damping"] == 1.5
    assert limits["slew"] == {"a": 2, "b": 2}
    assert limits["torqueSpeed"] == {"a": CURVE, "b": CURVE}
    limits["position"]["a"][0] = -2
    assert limits["position"]["b"][0] == -1.5
    assert config_field(config, "effortLimit") == [5, 7]
    assert config_field(config, "kd") == [0.6, 0.6]
    assert config == PRESET


def test_partial_and_legacy_config():
    assert resolve_limits({"effortLimit": [4]}) == {}
    assert config_field({"effortLimit": [4]}, "effortLimit") == [4]
    config = dict(PRESET, limits={"slew": {"a": 5, "b": 2}}, effortLimit=[5, 7])
    assert resolve_limits(config) == {"slew": {"b": 2, "a": 5}}
    assert config_field(config, "effortLimit") == [5, 7]
    with pytest.raises(ValueError, match="symmetric"):
        config_field(dict(PRESET, limits={"effort": [0, 2]}), "effortLimit")


@pytest.mark.parametrize(("change", "error"), [
    ({"jointPositionLimits": {}}, "conflicts"),
    ({"torqueSpeed": None}, "conflicts"),
    ({"effortLimit": [1, 2]}, "conflicts"),
    ({"actionDimension": True}, "jointNames"),
    ({"jointNames": ["a", "a"]}, "jointNames"),
    ({"jointNames": ["a ", "b"]}, "jointNames"),
    ({"kp": [11]}, "kp"),
    ({"kd": [0.5, 2]}, "gains.kd"),
    ({"kp": [-1, 1]}, "gains.kp"),
    ({"limits": {}}, "non-empty"),
    ({"limits": {"range": []}}, "unknown field"),
    ({"limits": {"position": [1, 0]}}, "min exceeds"),
    ({"limits": {"effort": 4}}, "min, max"),
    ({"limits": {"velocity": {"a": [0, 2]}}}, "jointNames"),
    ({"limits": {"slew": {"a": 2, "b": 2, "c": 1}}}, "jointNames"),
    ({"limits": {"slew": False}}, "positive"),
    ({"limits": {"slew": 0}}, "positive"),
    ({"limits": {"gains": {"safe_damping": float("inf")}}}, "positive"),
    ({"limits": {"gains": {"kp": [-1, 10]}}}, "nonnegative"),
    ({"limits": {"gains": {"kp": [True, 10]}}}, "finite"),
    ({"limits": {"gains": {"ki": [1, 10]}}}, "unknown field"),
    ({"limits": {"torqueSpeed": CURVE}}, "jointNames"),
    ({"limits": {"torqueSpeed": {"a": CURVE, "b": dict(CURVE, extra=0)}}}, "unknown field"),
    ({"limits": {"torqueSpeed": {"a": CURVE, "b": dict(CURVE, rated_speed=5)}}}, "rated_speed"),
    ({"limitPdTargetToJointRange": "false"}, "true or false"),
])
def test_bad_limits_rejected_at_load(change, error):
    with pytest.raises(ValueError, match=error):
        resolve_limits(dict(PRESET, **change))


@pytest.mark.parametrize(("extra", "message"), [
    ("  typo: 3", "unknown field"),
    ("  slew: 3\n  slew: 4", "Duplicate preset key"),
])
def test_declaration_rejects_malformed_yaml(project_dir, extra, message):
    preset = project_dir / "robot.preset.yaml"
    with preset.open("a") as file:
        file.write(f"\njointNames: [a, b, c]\nlimits:\n{extra}\n")
    with pytest.raises(BotLabError, match=message):
        load_project(project_dir)
