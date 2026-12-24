"""The model supplies calibration, while the project opts into command guards."""
from copy import deepcopy
from math import pi

import pytest
import yaml

from botlab import open_headless
from botlab._cli import main
from botlab._errors import BotLabError
from botlab._preset_resolution import generate_preset, resolve_preset, resolve_preset_path
from botlab._project import load_project
from botlab._runtime._physics import MujocoPhysics
from botlab.control_plan import PLAN_FILE, export_control_plan
from tests.conftest import MAIN
from tests.runtime.test_physics import HINGE_XML, make_pd, robot_resource

mj = pytest.importorskip("mujoco")

RANGE_CHECK = "limitPdTargetToJointRange"
RUNTIME = {"limit_pd_target_to_joint_range": True}
MODEL = HINGE_XML.replace('gear="1"', 'gear="1" ctrlrange="-5 5"')
LAYOUT = robot_resource(jointNames=["hinge"])["config"]


def test_compiled_model_includes_defaults_native_order_and_signed_effort(tmp_path):
    (tmp_path / "body.xml").write_text("""
    <mujoco><worldbody><body><freejoint/><geom size="0.2"/>
      <body><joint name="elbow" class="arm"/><geom size="0.1"/>
        <body><joint name="wheel" limited="false" range="-10 10"/><geom size="0.05"/></body>
      </body>
    </body></worldbody></mujoco>
    """)
    path = tmp_path / "robot.xml"
    path.write_text("""
    <mujoco>
      <default><default class="arm"><joint range="-90 45" actuatorfrcrange="-3 4"/></default></default>
      <include file="body.xml"/>
      <actuator>
        <motor joint="wheel" gear="-2" ctrlrange="-3 4" forcerange="-4 3"/>
        <motor joint="elbow" ctrlrange="-2 8"/>
      </actuator>
    </mujoco>
    """)
    result = resolve_preset_path({}, path, root=tmp_path)
    assert result.config == {
        "actionDimension": 2, "jointNames": ["elbow", "wheel"], "jointQposOffset": 7,
        "jointQvelOffset": 6, "actuatorJointOrder": [1, 0],
    }
    limits = result.effective["limits"]
    assert limits["position"] == {"elbow": [-pi / 2, pi / 4], "wheel": None}
    assert limits["effort"] == {"elbow": [-2, 4], "wheel": [-6, 6]}
    assert set(result.sources.values()) == {"mjcf", "default"}
    assert len(result.warnings) == 1 and "limits.position, limits.effort" in result.warnings[0]
    assert result.effective[RANGE_CHECK] is False
    assert "defaultJointPositions" not in result.effective


def test_root_bounds_and_generation_do_not_rewrite_inputs(tmp_path, capsys):
    root = tmp_path / "root"
    root.mkdir()
    robot = root / "robot.xml"
    (tmp_path / "outside.xml").write_text(MODEL)
    robot.write_text('<mujoco><include file="../outside.xml"/></mujoco>')
    with pytest.raises(BotLabError, match="escapes"):
        resolve_preset_path({}, robot, root=root)
    robot.write_text(MODEL)
    assert main(["preset", str(robot)]) == 0
    expected = generate_preset(robot)
    assert yaml.safe_load(capsys.readouterr().out) == expected
    out = root / "robot.preset.yaml"
    assert main(["preset", str(robot), "--out", str(out)]) == 0
    assert expected == yaml.safe_load(out.read_text())
    assert set(expected) == {"kind", *LAYOUT, RANGE_CHECK, "limits"}
    assert expected["kind"] == "robot" and expected[RANGE_CHECK] is False
    assert expected["limits"] == {"position": {"hinge": None}, "effort": {"hinge": [-5, 5]}}
    reloaded = resolve_preset_path(expected, robot, root=root)
    assert reloaded.effective == expected and not reloaded.warnings
    assert main(["preset", str(robot), "--out", str(robot)]) == 2
    assert robot.read_text() == MODEL


def test_auto_actuators_and_unbounded_passive_robot(tmp_path):
    path = tmp_path / "robot.xml"
    path.write_text(HINGE_XML.split("<actuator>")[0].replace('type="hinge"', 'actuatorfrcrange="-3 6"') + "</mujoco>")
    with pytest.raises(ValueError, match="no actuators"):
        generate_preset(path)
    result = generate_preset(path, auto_actuators=True)
    assert result["limits"]["effort"] == {"hinge": [-3, 6]}
    assert result["autoActuators"] is True
    assert resolve_preset({"actionDimension": 0}).effective == {
        "actionDimension": 0, "jointQposOffset": 0, "jointQvelOffset": 0,
    }


def test_explicit_precedence_migration_and_readonly_legacy_aliases():
    model = mj.MjModel.from_xml_string(MODEL)
    curve = {"hinge": {"max_effort": 2, "rated_speed": 3, "no_load_speed": 5}}
    old = {
        **LAYOUT, "initialQpos": [1], "kp": 2, "actionScale": 0.2,
        "effortLimit": 7, "jointPositionLimits": {"hinge": [-2, 2]}, "torqueSpeed": curve,
    }
    saved = deepcopy(old)
    result = resolve_preset(old, model)
    assert old == result.config == saved
    assert result.effective["limits"] == {
        "effort": {"hinge": [-7, 7]}, "position": {"hinge": [-2, 2]}, "torqueSpeed": curve,
    }
    assert result.sources["defaultJointPositions"] == "legacy"
    assert result.effective["defaultJointPositions"] == [1]
    assert result.sources["limits.effort"] == "legacy"
    assert result.sources[RANGE_CHECK] == "default" and not result.effective[RANGE_CHECK]
    assert result.sources["kp"] == result.sources["actionScale"] == "preset"
    assert sum("differs" in message for message in result.warnings) == 2
    assert "limits" not in result.config
    new = dict(old, limits={"effort": [-1, 1], "gains": {"safe_damping": 2}})
    result = resolve_preset(new, model)
    assert result.config["limits"] == {"effort": [-1, 1]}
    assert "effortLimit" not in result.config
    assert result.sources["limits.effort"] == "preset"
    assert any("overrides" in message for message in result.warnings)
    assert any("safe_damping" in message for message in result.warnings)
    assert new["limits"]["gains"] == {"safe_damping": 2}


def test_explicit_range_check_and_runtime_precedence():
    old = dict(LAYOUT, limits={"position": [-1, 1], "effort": [-5, 5]})
    result = resolve_preset(old)
    assert result.sources[RANGE_CHECK] == "legacy" and result.effective[RANGE_CHECK]
    assert any("limits.position" in message and RANGE_CHECK in message for message in result.warnings)
    disabled = resolve_preset(old, runtime={"limit_pd_target_to_joint_range": False})
    assert disabled.sources[RANGE_CHECK] == "legacy" and not disabled.effective[RANGE_CHECK]
    assert any("deprecated" in message for message in disabled.warnings)
    result = resolve_preset(dict(old, limitPdTargetToJointRange=False), runtime=RUNTIME)
    assert result.sources[RANGE_CHECK] == "preset" and not result.effective[RANGE_CHECK]
    runtime = resolve_preset({}, mj.MjModel.from_xml_string(MODEL), runtime=RUNTIME)
    assert runtime.config["limits"] == {"position": {"hinge": None}}
    assert runtime.effective[RANGE_CHECK] and runtime.sources[RANGE_CHECK] == "legacy"


@pytest.mark.parametrize("extra", [
    {"jointNames": ["other"]}, {"jointNames": None}, {"actionDimension": 3},
    {"actuatorJointOrder": [False]}, {"limits": {"position": {"other": None}}},
    {"limits": {"effort": {"hinge": None}}}, {"effortLimit": -1}, {"limits": {}},
    {"limitPdTargetToJointRange": 1},
])
def test_malformed_explicit_values_never_silently_fill_from_the_model(extra):
    with pytest.raises(ValueError):
        resolve_preset(extra, mj.MjModel.from_xml_string(MODEL))


def test_ambiguous_transmission_and_servo_ctrlrange_are_not_invented_torque_limits():
    duplicate = MODEL.replace("</actuator>", '<motor joint="hinge"/></actuator>')
    with pytest.raises(ValueError, match="one joint transmission"):
        resolve_preset({}, mj.MjModel.from_xml_string(duplicate))
    servo = MODEL.replace("<motor ", '<position kp="10" ')
    model = mj.MjModel.from_xml_string(servo)
    with pytest.raises(ValueError, match="limits.effort"):
        resolve_preset({}, model)
    partial = resolve_preset(LAYOUT, model, strict=False)
    assert "effort" not in partial.effective["limits"]
    assert any("limits.effort" in text for text in partial.warnings)


@pytest.mark.parametrize("kind", ["position", "velocity"])
def test_servo_targets_are_not_torques(kind):
    servo = 'position kp="10"' if kind == "position" else 'velocity kv="3"'
    xml = MODEL.replace("<motor ", f'<{servo} forcerange="-0.1 0.1" ')
    preset = resolve_preset({}, mj.MjModel.from_xml_string(xml)).effective
    assert preset["limits"]["effort"] == {"hinge": [-0.1, 0.1]}
    preset["limits"][kind] = [-0.3, 0.3]
    sim = MujocoPhysics.from_xml_string(xml, mj, resources=[robot_resource(**preset)])
    sim.step_substeps(1, ctrl=[0.25])
    assert sim.data.ctrl[0] == 0.25
    assert abs(sim.data.actuator_force[0]) <= 0.1
    if kind == "position":
        sim.step_substeps(1, ctrl=[0.5])
        sim.set_pd_target_range_check(True)
    with pytest.raises(ValueError, match=kind):
        sim.step_substeps(1, ctrl=[0.5])
    with pytest.raises(ValueError, match="substep PD"):
        sim.step_substeps(1, substep_pd=make_pd([0.3], [1], [1], [-1], [1]))


def test_geared_direct_motor_converts_ctrl_to_joint_effort():
    xml = MODEL.replace('gear="1"', 'gear="-2"')
    preset = resolve_preset({}, mj.MjModel.from_xml_string(xml)).effective
    preset["limits"]["effort"] = [-2, 1]
    sim = MujocoPhysics.from_xml_string(xml, mj, resources=[robot_resource(**preset)])
    sim.step_substeps(1, ctrl=[1])
    assert sim.data.ctrl[0] == 1
    with pytest.raises(ValueError, match="effort"):
        sim.step_substeps(1, ctrl=[-1])


def _project(directory, config, *, read_default=False):
    (directory / "main.py").write_text(MAIN)
    (directory / "robot.xml").write_text(MODEL)
    (directory / "robot.preset.yaml").write_text(yaml.safe_dump({"kind": "robot", **config}))
    (directory / "controller.py").write_text(f"""
from botlab import PolicyController, Robot, project, constant
project("Preset", control_hz=50, physics_hz=200)
robot = Robot("robot.xml", preset="robot.preset.yaml")
def create_controller(sim):
    assert robot.action_dimension() == 1
    if {read_default}:
        assert robot.default_joint_positions() == [0.1]
    return PolicyController(robot, target=constant([0.8]).action())
""")


def test_host_and_static_plan_use_the_same_calibration_without_rewriting_the_preset(tmp_path):
    raw = {"kp": 10, "kd": 1, "initialQpos": [0.1]}
    _project(tmp_path, raw)
    with pytest.warns(UserWarning, match="filled from MJCF"):
        project = load_project(tmp_path)
    source = project.manifest["resources"][0]["config"]
    assert "limits" not in source and "jointNames" not in source
    for static in (False, True):
        if static:
            (tmp_path / PLAN_FILE).write_bytes(export_control_plan(project))
        with pytest.warns(UserWarning, match="filled from MJCF") as caught, open_headless(tmp_path) as run:
            result = run.session.preset_resolution("robot.xml")
            assert result.effective["defaultJointPositions"] == [0.1]
            assert "defaultJointPositions" not in result.config
            assert "limits" not in result.config
            assert result.effective["limits"]["effort"] == {"hinge": [-5, 5]}
            run.step()
            assert 0 < run.physics.data.ctrl[0] <= 5
        assert not any("using legacy initialQpos" in str(item.message) for item in caught)
    assert yaml.safe_load((tmp_path / "robot.preset.yaml").read_text()) == {"kind": "robot", **raw}


def test_default_pose_fallback_is_lazy_and_warns_when_used(tmp_path):
    raw = {"initialQpos": [0.1], "kp": 2, "kd": 0}
    _project(tmp_path, raw, read_default=True)
    with pytest.warns(UserWarning, match="using legacy initialQpos"):
        load_project(tmp_path)
    del raw["initialQpos"]
    _project(tmp_path, raw, read_default=True)
    with pytest.raises(BotLabError, match="defaultJointPositions"):
        load_project(tmp_path)


def test_static_plan_keeps_raw_duplicate_alias_but_only_uses_explicit_effort(tmp_path):
    raw = {**LAYOUT, "kp": 4, "kd": 1, "limits": {"effort": [-2, 2]}, "effortLimit": 1}
    _project(tmp_path, raw)
    project = load_project(tmp_path)
    assert project.manifest["resources"][0]["config"] == raw
    (tmp_path / PLAN_FILE).write_bytes(export_control_plan(project))
    with pytest.warns(UserWarning, match="overrides"), open_headless(tmp_path) as run:
        assert "effortLimit" not in run.session.preset_resolution("robot.xml").config
        run.step()
        assert 1 < run.physics.data.ctrl[0] <= 2


@pytest.mark.parametrize(("fields", "runtime", "check"), [
    ({"limits": {"position": [-0.2, 0.2]}}, None, True),
    ({"limits": {"position": [-0.2, 0.2]}}, False, False),
    ({"jointPositionLimits": [-0.2, 0.2]}, None, False),
    ({"jointPositionLimits": [-0.2, 0.2]}, True, True),
    ({"limits": {"position": [-0.2, 0.2]}, RANGE_CHECK: False}, True, False),
])
def test_pd_compatibility_matches_on_source_and_exported_plan(tmp_path, fields, runtime, check):
    raw = {**LAYOUT, **fields, "kp": 10, "kd": 0, "effortLimit": 5}
    _project(tmp_path, raw)
    if runtime is not None:
        (tmp_path / "config").mkdir()
        (tmp_path / "config/runtime.yaml").write_text(yaml.safe_dump({"limit_pd_target_to_joint_range": runtime}))
    project = load_project(tmp_path)
    assert project.manifest["resources"][0]["config"] == raw
    for static in (False, True):
        if static:
            (tmp_path / PLAN_FILE).write_bytes(export_control_plan(project))
        with open_headless(tmp_path) as run:
            assert run.session.preset_resolution("robot.xml").effective[RANGE_CHECK] is check
            if check:
                with pytest.raises(ValueError, match="limits.position"):
                    run.step()
                assert run.physics.data.time == 0
            else:
                run.step()
                assert run.physics.data.ctrl[0] == 5


def test_required_model_data_is_enforced_without_explicit_layout(tmp_path):
    _project(tmp_path, {})
    (tmp_path / "robot.xml").write_text(HINGE_XML)
    with pytest.raises(BotLabError, match="limits.effort"):
        load_project(tmp_path)


def test_legacy_curve_is_available_as_data_only_in_sdk_simulation():
    curve = {"hinge": {"max_effort": 2, "rated_speed": 3, "no_load_speed": 5}}
    result = resolve_preset({"torqueSpeed": curve}, mj.MjModel.from_xml_string(MODEL))
    assert result.effective["limits"]["torqueSpeed"] == curve
    assert "limits" not in result.config
    assert any("data only" in message for message in result.warnings)


def test_inline_resolution_reorders_actuators_without_changing_the_declaration(tmp_path):
    from tests.test_headless_actuator_mapping import mapped_project

    folder = mapped_project(tmp_path / "robot", floating=True, order=[1, 0], mapping=None)
    with pytest.warns(UserWarning, match="actuatorJointOrder"), open_headless(folder) as run:
        result = run.session.preset_resolution("robot.xml")
        assert result.config["actuatorJointOrder"] == [1, 0]
        assert result.effective["jointNames"] == ["joint0", "joint1"]
        assert "actuatorJointOrder" not in run.manifest["resources"][0]["config"]
        run.step()
        assert run.physics.data.qpos[-1] < 0 < run.physics.data.qpos[-2]
