"""The plan half of the signal observations in the offline host — stdlib only.

``botlab._host.declare_sensor_samples_width`` and ``physics_steps_per_control_tick``
are the native counterparts of ``sensorSamplesObservation.ts``
``declareSensorSamplesWidth`` and of ``pythonProjectMujocoSchedule``'s physics
steps per control step. The browser bridge writes the count into every
``obs-sensor-samples`` node when a controller is registered — before anything
reads the node's width — so the plan a release package stores says it outright.
The offline host (what ``botlab build`` / ``validate`` run) does the same here,
which is what lets a package built by this CLI carry the plan the editor would
store for the project, and lets the release validator accept the node types the
signal family needs.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest

from botlab._cli import main
from botlab._contract import SUPPORTED_NODE_TYPES
from botlab._host import (
    BotLabError,
    HostSession,
    declare_sensor_samples_width,
    physics_steps_per_control_tick,
)
from botlab._preset_files import _preset_lookup
from botlab._project import load_project, validate_compiled_plan
from botlab._release import COMPILED_PLAN_ENTRY, create_release_zip
from tests.conftest import unpack_project_archive

# Every signal the family adds, through the public SDK exactly as a project writes it.
CONTROLLER = '''
from botlab import PolicyController, Robot, dropout, noise, project, sample_hold, take

project("Signal Duck", control_hz=50, physics_hz=250)
robot = Robot("assets/robot/scene.xml", preset="robot.preset.yaml")

def create_controller(sim):
    rows = robot.sensor_samples("imu_gyro", size=3)
    ranges = robot.ray_scan([(1.0, 0.0, 0.0)], body="pelvis", max_distance=5.0)
    held = sample_hold(ranges, every=3)
    noisy = noise(held, scale=0.01, bias=0.0, seed=7)
    lossy = dropout(noisy, probability=0.1, fill=0.0, seed=11)
    control = take(lossy, [0]) + take(rows, [5]) * 0.0
    return PolicyController(robot, control=control.action())
'''

PRESET = """
kind: robot
actionDimension: 3
jointQposOffset: 7
jointQvelOffset: 6
policyJointOrder: [0, 1, 2]
motorJointOrder: [0, 1, 2]
actionScale: 1.0
defaultJointPositions: [0.1, 0.2, 0.3]
"""

MAIN = (
    "from botlab import Simulation\n"
    "from controller import create_controller\n"
    "\n"
    "sim = Simulation.from_project()\n"
    "sim.run(create_controller(sim))\n"
)

SIGNAL_TYPES = {
    "obs-ray-scan", "obs-sensor-samples", "proc-sample-hold", "proc-signal-dropout",
}


def sampling_node(**data):
    return {"id": "rows", "type": "obs-sensor-samples", "data": data}


def plan_with(*nodes):
    return {"nodes": list(nodes)}


def test_physics_steps_per_control_tick_is_the_project_rate():
    assert physics_steps_per_control_tick(50, 200) == 4
    assert physics_steps_per_control_tick(50, 500) == 10
    assert physics_steps_per_control_tick(200, 200) == 1
    assert physics_steps_per_control_tick(25, 250) == 10


@pytest.mark.parametrize(
    ("control_hz", "physics_hz", "message"),
    [
        (60, 200, "Python project control period must be an integer multiple of physics timestep"),
        (7, 200, "Python project control period must be an integer multiple of physics timestep"),
        (1, 1000, "Python project control period physics steps must be between 1 and 250"),
        (3_000_000, 3_000_000, "Python project control period must be between 0.000001 and 1"),
    ],
)
def test_physics_steps_per_control_tick_refuses_what_the_browser_refuses(control_hz, physics_hz, message):
    with pytest.raises(BotLabError, match=message):
        physics_steps_per_control_tick(control_hz, physics_hz)


def test_writes_the_physics_steps_per_control_step_and_the_width_into_every_sampling_node():
    plans = [
        plan_with({"id": "a", "type": "obs-constant", "data": {"dim": 1}}, sampling_node(target="gyro", size=3)),
        plan_with({"id": "rows", "type": "obs-sensor-samples", "data": {"target": "touch", "size": 1}}),
    ]
    asked = 0

    def substeps():
        nonlocal asked
        asked += 1
        return 4

    declare_sensor_samples_width(plans, substeps)

    assert plans[0]["nodes"][1]["data"] == {"target": "gyro", "size": 3, "substeps": 4, "dim": 12}
    assert plans[1]["nodes"][0]["data"] == {"target": "touch", "size": 1, "substeps": 4, "dim": 4}
    # The node that is not a sampling node is left alone.
    assert plans[0]["nodes"][0]["data"] == {"dim": 1}
    # Asked for once, however many nodes there are.
    assert asked == 1


def test_asks_for_the_rate_only_when_a_plan_holds_a_sampling_node():
    asked = []
    substeps = lambda: asked.append(1)  # noqa: E731

    declare_sensor_samples_width([plan_with({"id": "a", "type": "obs-constant", "data": {}})], substeps)
    declare_sensor_samples_width([{"nodes": []}], substeps)
    declare_sensor_samples_width([{}], substeps)

    assert asked == []


def test_keeps_a_count_the_plan_already_states_when_it_is_the_one_this_project_runs():
    plans = [plan_with(sampling_node(target="gyro", size=3, substeps=4, dim=12))]

    declare_sensor_samples_width(plans, lambda: 4)

    assert plans[0]["nodes"][0]["data"] == {"target": "gyro", "size": 3, "substeps": 4, "dim": 12}


def test_refuses_a_plan_sized_for_another_number_of_physics_steps():
    plans = [plan_with(sampling_node(target="gyro", size=3, substeps=8, dim=24))]

    with pytest.raises(BotLabError) as caught:
        declare_sensor_samples_width(plans, lambda: 4)

    assert str(caught.value) == (
        '[sensorSamples] node "rows" declares 8 physics substeps per control step, but '
        "this project runs 4"
    )
    # Left as it was: nothing was rewritten to make the plan fit.
    assert plans[0]["nodes"][0]["data"] == {"target": "gyro", "size": 3, "substeps": 8, "dim": 24}


@pytest.mark.parametrize("size", [None, 0, 1.5, "3", True, -(2 ** 53), 2 ** 53])
def test_refuses_the_row_width(size):
    plans = [plan_with(sampling_node(target="gyro", size=size))]
    with pytest.raises(BotLabError) as caught:
        declare_sensor_samples_width(plans, lambda: 4)
    assert str(caught.value) == '[sensorSamples] node "rows" size must be a positive integer'


def test_refuses_a_sampling_node_without_data():
    with pytest.raises(BotLabError) as caught:
        declare_sensor_samples_width(
            [plan_with({"id": "rows", "type": "obs-sensor-samples"})], lambda: 4
        )
    assert str(caught.value) == '[sensorSamples] node "rows" data must be a mapping'


def test_the_rate_is_only_asked_for_after_the_node_itself_checked_out():
    def refuse():
        raise AssertionError("the rate was asked for before the node was checked")

    with pytest.raises(BotLabError, match="size must be a positive integer"):
        declare_sensor_samples_width([plan_with(sampling_node(target="gyro", size=0))], refuse)


def test_whitelist_accepts_the_signal_family_node_types():
    assert SIGNAL_TYPES <= SUPPORTED_NODE_TYPES


def test_the_signal_family_is_reachable_from_the_top_level_package():
    # A project writes ``from botlab import dropout, sample_hold``. The SDK mirror
    # gained the two names with this node family; the package's own re-export list
    # has to carry them too, or the processors exist and nothing can declare them.
    import botlab
    import botlab.sdk as sdk

    assert {"dropout", "noise", "sample_hold"} <= set(botlab.__all__)
    assert callable(botlab.dropout) and callable(botlab.sample_hold)
    assert botlab.dropout is sdk.dropout and botlab.sample_hold is sdk.sample_hold
    # Every public SDK name is reachable as ``botlab.<name>``.
    assert set(sdk.__all__) <= set(botlab.__all__)
    assert all(hasattr(botlab, name) for name in sdk.__all__)


def write_signal_project(directory: Path, controller: str = CONTROLLER) -> Path:
    (directory / "controller.py").write_text(controller, encoding="utf-8")
    (directory / "main.py").write_text(MAIN, encoding="utf-8")
    (directory / "robot.preset.yaml").write_text(PRESET, encoding="utf-8")
    robot_dir = directory / "assets" / "robot"
    robot_dir.mkdir(parents=True)
    (robot_dir / "scene.xml").write_text("<mujoco/>", encoding="utf-8")
    return directory


@pytest.fixture()
def signal_project(tmp_path: Path) -> Path:
    return write_signal_project(tmp_path)


def test_offline_registration_writes_the_sampling_width_into_the_stored_plan(signal_project: Path):
    project = load_project(signal_project)
    nodes = {node["type"]: node for node in project.compiled_plan["nodes"]}

    # 250 physics Hz over 50 control Hz: five rows of three values, said outright.
    assert nodes["obs-sensor-samples"]["data"] == {
        "target": "imu_gyro", "size": 3, "substeps": 5, "dim": 15,
    }
    # The ray scan carries every field the SDK wrote, the plan-level contract untouched.
    assert nodes["obs-ray-scan"]["data"] == {
        "dim": 1, "directions": [1.0, 0.0, 0.0], "body": "pelvis", "offset": [0.0, 0.0, 0.0],
        "maxDistance": 5.0, "sweepSteps": 1,
    }
    assert nodes["proc-sample-hold"]["data"] == {"every": 3}
    assert nodes["proc-signal-dropout"]["data"] == {"probability": 0.1, "fill": 0.0, "seed": 11}
    assert nodes["proc-signal-noise"]["data"] == {
        "distribution": "uniform", "scale": 0.01, "bias": 0.0, "seed": 7,
    }
    # The plan passes the release validator, node types included.
    validate_compiled_plan(project.compiled_plan, project.manifest)


def test_offline_registration_rates_a_sampling_node_by_the_declared_project(tmp_path: Path):
    project_dir = write_signal_project(
        tmp_path, CONTROLLER.replace("control_hz=50, physics_hz=250", "control_hz=100, physics_hz=200")
    )
    project = load_project(project_dir)
    node = next(node for node in project.compiled_plan["nodes"] if node["type"] == "obs-sensor-samples")
    assert (node["data"]["substeps"], node["data"]["dim"]) == (2, 6)


def test_offline_registration_defaults_the_rate_and_leaves_the_callers_plan_alone():
    session = HostSession(_preset_lookup(Path(".")))
    plan = plan_with(
        {"id": "hook", "type": "proc-action-hook", "data": {}},
        sampling_node(target="gyro", size=2),
    )

    session.register_policy_controller(plan)

    # project() defaults: 50 Hz control, 200 Hz physics.
    assert session.policy_controller_plan["nodes"][1]["data"] == {
        "target": "gyro", "size": 2, "substeps": 4, "dim": 8,
    }
    assert plan["nodes"][1]["data"] == {"target": "gyro", "size": 2}


def test_offline_registration_refuses_a_count_this_project_does_not_run():
    session = HostSession(_preset_lookup(Path(".")))
    session.declare_project("Duck", None, 500, {})
    plan = plan_with(
        {"id": "hook", "type": "proc-action-hook", "data": {}},
        sampling_node(target="gyro", size=2, substeps=4, dim=8),
    )

    with pytest.raises(BotLabError) as caught:
        session.register_policy_controller(plan)

    assert str(caught.value) == (
        '[sensorSamples] node "rows" declares 4 physics substeps per control step, but '
        "this project runs 10"
    )
    assert session.policy_controller_plan is None


def test_offline_registration_writes_the_width_into_every_controller_of_a_group():
    session = HostSession(_preset_lookup(Path(".")))
    session.declare_project("Duck", None, 250, {})
    group = {
        "version": 1,
        "controllers": [
            plan_with({"id": "hook", "type": "proc-action-hook", "data": {}}, sampling_node(target="a", size=1)),
            plan_with({"id": "hook", "type": "proc-action-hook", "data": {}}, sampling_node(target="b", size=3)),
        ],
    }

    session.register_policy_controller(group)

    widths = [
        node["data"] for entry in session.policy_controller_plan["controllers"]
        for node in entry["nodes"] if node["type"] == "obs-sensor-samples"
    ]
    assert widths == [
        {"target": "a", "size": 1, "substeps": 5, "dim": 5},
        {"target": "b", "size": 3, "substeps": 5, "dim": 15},
    ]


def test_offline_registration_without_a_sampling_node_never_touches_the_plan():
    session = HostSession(_preset_lookup(Path(".")))
    plan = plan_with(
        {"id": "c", "type": "obs-constant", "data": {"dim": 2, "values": [1.0, 2.0]}},
        {"id": "hook", "type": "proc-action-hook", "data": {}},
    )

    session.register_policy_controller(plan)

    assert session.policy_controller_plan == plan


def test_build_and_validate_accept_the_signal_family_and_ship_the_sampling_width(
    signal_project: Path, tmp_path_factory, capsys
):
    assert main(["validate", str(signal_project)]) == 0
    capsys.readouterr()
    target = tmp_path_factory.mktemp("exports") / "signal.zip"
    assert main(["build", str(signal_project), "--out", str(target)]) == 0
    assert "unsupported node type" not in capsys.readouterr().out
    with zipfile.ZipFile(io.BytesIO(target.read_bytes())) as archive:
        names = archive.namelist()
    assert "compiled.json" not in names  # a project archive; the width rides in release.zip

    release = create_release_zip(load_project(signal_project))
    unpacked = unpack_project_archive(release)
    compiled = unpacked["compiled"]["compiledController"]
    assert compiled["runtime"]["requiredNodeTypes"] == sorted({
        "obs-ray-scan", "obs-sensor-samples", "proc-sample-hold", "proc-signal-dropout",
        "proc-signal-noise", "proc-reorder", "proc-math", "proc-vector-math",
        "proc-action-hook", "out-mujoco",
    })
    node = next(n for n in compiled["plan"]["nodes"] if n["type"] == "obs-sensor-samples")
    assert (node["data"]["substeps"], node["data"]["dim"]) == (5, 15)
    with zipfile.ZipFile(io.BytesIO(release)) as archive:
        assert COMPILED_PLAN_ENTRY in archive.namelist()
        assert json.loads(archive.read(COMPILED_PLAN_ENTRY)) == unpacked["compiled"]
