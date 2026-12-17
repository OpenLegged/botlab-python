"""Named joints compile to scalar selections in each robot's native order."""

import pytest

from botlab import PolicyController, Robot, _host, concat


@pytest.fixture(autouse=True)
def declaration():
    _host.begin_project_declaration(lambda _: None)
    yield
    _host.end_project_declaration()


def robot_with_names(names, name="robot"):
    config = {
        "actionDimension": 2,
        "jointQposOffset": 7,
        "jointQvelOffset": 6,
        "policyJointOrder": [1, 0],
    }
    if names is not None:
        config["jointNames"] = names
    return Robot("assets/robot/scene.xml", name=name, config=config)


@pytest.mark.parametrize(("names", "hip", "q2"), [
    (["left_hip", "q2"], 0, 1),
    (["q2", "left_hip"], 1, 0),
])
def test_named_signals_compile_to_native_indices(names, hip, q2):
    robot = robot_with_names(names)

    def plan(position, velocity):
        target = concat([position, velocity]).action()
        return PolicyController(robot, target=target, kp=1, kd=1, effort_limit=1).plan

    assert plan(robot.joint("left_hip").position(), robot.joint("q2").velocity()) == plan(
        robot.joint_position(order="native").at(hip),
        robot.joint_velocity(order="native").at(q2),
    )


def test_named_joint_keeps_the_observed_robot_in_another_robots_plan():
    left = robot_with_names(["q1", "q2"], name="left")
    right = robot_with_names(["q2", "q1"], name="right")
    joint = right.joint("q1")
    named = concat([joint.position(), joint.velocity()]).action()
    indexed = concat([
        right.joint_position(order="native").at(1),
        right.joint_velocity(order="native").at(1),
    ]).action()
    plan = PolicyController(left, control=named).plan
    assert plan == PolicyController(left, control=indexed).plan
    assert [n["data"]["robot"] for n in plan["nodes"] if n["type"].startswith("obs-")] == [
        "right", "right",
    ]


@pytest.mark.parametrize("names", [
    None, "q1", ["q1"], ["q1", "q2", "q3"], ["q1", "q1"],
    ["q1", ""], ["q1", " q2"], ["q1", "q2 "], ["q1", 2],
])
def test_named_lookup_requires_a_complete_unambiguous_table(names):
    robot = robot_with_names(names)
    # Existing vector observations have no dependency on jointNames.
    robot.joint_position(order="native")
    robot.joint_velocity()
    with pytest.raises(ValueError, match="jointNames"):
        robot.joint("q1")


@pytest.mark.parametrize(("name", "message"), [
    ("q3", "unknown joint 'q3'"), (" q1", "unknown joint ' q1'"),
    ("", "joint name"), (1, "joint name"),
])
def test_invalid_joint_name_does_not_select_another_joint(name, message):
    robot = robot_with_names(["q1", "q2"])
    with pytest.raises(ValueError, match=message):
        robot.joint(name)
