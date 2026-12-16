"""compute(), user_input() and policy_bank(enabled=...) through a whole project
(the public SDK exactly as a project writes it): the plan the packager
collects, the cross-robot observation reference, and what a per-frame Python
node means for the package (no compiled plan, the archive still written)."""

from __future__ import annotations

import shutil
from pathlib import Path
from unittest import mock

import pytest

from botlab import Signal, _project
from botlab._errors import BotLabError
from botlab._project import load_project
from botlab._release import create_project_archive, create_release_zip
from botlab.sdk._plan import _control_plan
from tests.conftest import MAIN, unpack_project_archive

ARM_CONFIG = '"actionDimension": 1, "jointQposOffset": 0, "jointQvelOffset": 0'

# The two real branches of BotLab's src/domain/python/golden/computation.json:
# a policy bank gated by a compute node that reads another robot and the
# keyboard, next to a plain joint controller. The robot config carries the
# offsets this packager requires of every robot.
TWO_ARMS = f'''
from botlab import Model, PolicyController, Robot, compute, policy_bank, project, user_input

project("Two arms")
left = Robot("assets/robot/arm.xml", name="left", config={{{ARM_CONFIG}}})
right = Robot("assets/robot/arm.xml", name="right", config={{{ARM_CONFIG}}})
drive = Model("assets/models/drive.onnx", name="drive")


def prepare(values, frame):
    return {{"mode": [0], "state": values["tip"][:2], "enabled": values["keys"][:1]}}


def create_controller(sim):
    signals = compute("sense", inputs={{
        "tip": right.body_position("tip"), "keys": user_input(["KeyR", "KeyS", "KeyR"]),
    }}, outputs={{"mode": 1, "state": 2, "enabled": 1}}, run=prepare)
    action = policy_bank(signals["mode"], {{"move": signals["state"]}},
        [{{"key": "move", "mode": 0, "model": drive, "output_dim": 1}}], enabled=signals["enabled"])
    return [
        PolicyController(left, control=action.action()),
        PolicyController(right, control=right.joint_position(order="native").action()),
    ]
'''


@pytest.fixture()
def two_arms(tmp_path: Path) -> Path:
    (tmp_path / "controller.py").write_text(TWO_ARMS, encoding="utf-8")
    (tmp_path / "main.py").write_text(MAIN, encoding="utf-8")
    robot_dir = tmp_path / "assets" / "robot"
    robot_dir.mkdir(parents=True)
    (robot_dir / "arm.xml").write_text("<mujoco/>", encoding="utf-8")
    model_dir = tmp_path / "assets" / "models"
    model_dir.mkdir(parents=True)
    shutil.copyfile(Path(__file__).parent / "assets" / "identity.onnx", model_dir / "drive.onnx")
    return tmp_path


def load_with_plan(project_dir: Path):
    """load_project, plus the plan it collected before deciding what to carry."""
    captured = {}
    decide = _project._plan_has_computation

    def spy(plan):
        captured["plan"] = plan
        return decide(plan)

    with mock.patch.object(_project, "_plan_has_computation", spy):
        project = load_project(project_dir)
    return project, captured["plan"]


def test_a_compute_project_keeps_its_plan_out_of_the_package(two_arms: Path):
    project, plan = load_with_plan(two_arms)

    assert [controller["robot"] for controller in plan["controllers"]] == ["left", "right"]
    left = plan["controllers"][0]
    nodes = {node["id"]: node for node in left["nodes"]}
    assert nodes["sense"]["type"] == "proc-python"
    assert nodes["sense"]["data"] == {
        "computation": "sense", "inputNames": ["tip", "keys"],
        "outputNames": ["mode", "state", "enabled"], "outputDims": [1, 2, 1],
    }
    assert nodes["drive"]["data"]["enabledSlot"] == 2
    assert nodes["drive"]["data"]["policies"][0]["inputSlot"] == 1
    # The drive bank reads the gate: its third input is sense's third output.
    wired = [{key: edge[key] for key in ("source", "sourcePort", "target", "targetPort")} for edge in left["edges"]]
    assert {"source": "sense", "sourcePort": "out-2", "target": "drive", "targetPort": "in-2"} in wired

    # Per-frame project Python: the archive is written for the editor and the
    # native runner, without a compiled plan — the embed has no Python.
    assert project.compiled_plan is None
    assert (project.plan_has_modifier, project.has_custom_controller) == (False, False)
    package = unpack_project_archive(create_project_archive(project))
    assert package["compiled"] is None
    assert "controller.py" in package["entries"]
    with pytest.raises(BotLabError, match="carries no compiled plan.*compute\\(\\) node"):
        create_release_zip(project)


def test_an_observation_read_across_robots_names_the_robot_it_reads(two_arms: Path):
    _project, plan = load_with_plan(two_arms)
    left, right = plan["controllers"]

    # left's plan reads right's tip: the node says which robot it samples, and
    # the browser engine scopes it there. left's own nodes carry no reference.
    tip = left["nodes"][0]
    assert (tip["id"], tip["type"], tip["data"]["target"]) == ("mujoco-body.xpos", "obs-mujoco-query", "tip")
    assert tip["data"]["robot"] == "right"
    assert "robot" not in left["nodes"][1]["data"]  # user-input
    assert "robot" not in left["nodes"][3]["data"]  # drive
    # right's own controller reads right: its owner, so no explicit reference.
    assert right["nodes"][0]["data"] == {"dim": 1}
    assert right["nodes"][0]["type"] == "obs-dof-pos"


def test_user_input_declares_each_key_once(two_arms: Path):
    _project, plan = load_with_plan(two_arms)
    keys = plan["controllers"][0]["nodes"][1]
    assert keys["type"] == "obs-user-input"
    assert keys["data"] == {"keys": ["KeyR", "KeyS"], "dim": 86}


def test_the_robot_reference_never_reaches_the_signal_itself(two_arms: Path):
    """_plan_value hands the plan a fresh node value: writing data.robot there
    leaves the Signal's own data untouched (a Signal reused in the plan of the
    robot it belongs to must not carry the reference)."""
    from botlab import Robot, _host

    _host.begin_project_declaration({})
    try:
        right = Robot("arm.xml", name="right", config={"actionDimension": 1, "jointQposOffset": 0, "jointQvelOffset": 0})
        tip = right.body_position("tip")
        assert "robot" not in tip._data

        def plan_for(owner):
            hook = tip.action()
            sink = Signal("out-mujoco", "controller", {}, (hook,))
            return _control_plan(owner, sink, control_signal=hook)[0]

        node = next(node for node in plan_for("left")["nodes"] if node["id"] == tip._label)
        assert node["data"]["robot"] == "right"
        assert "robot" not in tip._data
        node = next(node for node in plan_for("right")["nodes"] if node["id"] == tip._label)
        assert "robot" not in node["data"]
        assert "robot" not in tip._data
    finally:
        _host.end_project_declaration()


def test_last_action_cannot_cross_robots(two_arms: Path):
    from botlab import PolicyController, Robot, _host

    config = {"actionDimension": 1, "jointQposOffset": 0, "jointQvelOffset": 0}
    _host.begin_project_declaration({})
    try:
        left = Robot("arm.xml", name="left", config=config)
        right = Robot("arm.xml", name="right", config=config)
        with pytest.raises(ValueError, match="last_action belongs to the output robot's own branch"):
            PolicyController(left, control=right.last_action().action())
        # Its own branch is the one place it reads, without an explicit reference.
        own = PolicyController(right, control=right.last_action().action())._plan_data
        assert all("robot" not in node["data"] for node in own["nodes"])
        assert isinstance(PolicyController(left, control=left.last_action().action())._plan_data, dict)
    finally:
        _host.end_project_declaration()
