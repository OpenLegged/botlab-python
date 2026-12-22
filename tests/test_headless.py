"""The public headless rollout API: open, step, record, inject parameters.

Porting a policy into BotLab used to mean re-implementing ``botlab-run``'s
private assembly and control loop (session internals, physics fill order,
payload extraction) just to measure tracking quality — the verification
script for the GMTrack CASBOT02 port touched eight private attributes. These
tests pin the supported surface: the same loop, one control step at a time,
with parameter overrides that take effect mid-rollout.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")

from botlab import HeadlessRun, StepRecord, load_motion, open_headless  # noqa: E402
from botlab._host import BotLabError  # noqa: E402
from tests.conftest import write_motion_folder, write_motion_npz  # noqa: E402

TESTS_DIR = Path(__file__).resolve().parent
IDENTITY_ONNX = (TESTS_DIR / "assets" / "identity.onnx").read_bytes()
NEGATE_ONNX = (TESTS_DIR / "assets" / "negate.onnx").read_bytes()

PENDULUM_MJCF = """<mujoco>
  <worldbody>
    <body name="pole">
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0 0 -1" size="0.05" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="hinge" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""

# The identity model passes its observation through, so the recorded action IS
# the commands observation — the declared parameter's current value.
CONTROLLER = '''\
from botlab import Model, PolicyController, Robot, concat, project

project("Headless Duck", control_hz=50, physics_hz=200,
        parameters={"gain": {"default": 1.0, "range": [0.0, 2.0]}})
robot = Robot("assets/robot.xml", config={
    "actionDimension": 1,
    "jointQposOffset": 0,
    "jointQvelOffset": 0,
    "policyJointOrder": [0],
    "motorJointOrder": [0],
    "defaultJointPositions": [0.0],
    "actionScale": 1.0,
})
actor = Model("assets/policy.onnx")

def create_controller(sim):
    observation = concat([robot.commands("gain")])
    action = actor(observation).action()
    control = robot.default_angles + robot.action_scale * action[robot.motor_order]
    return PolicyController(robot, control=control)
'''

MAIN = (
    "from botlab import Simulation\n"
    "from controller import create_controller\n"
    "\n"
    "sim = Simulation.from_project()\n"
    "sim.run(create_controller(sim))\n"
)


def _pendulum_project(directory: Path, model_bytes: bytes) -> Path:
    # The project layout the editor and the packager's loader (load_project)
    # both require: binary resources under assets/, sources outside it.
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "controller.py").write_text(CONTROLLER, encoding="utf-8")
    (directory / "main.py").write_text(MAIN, encoding="utf-8")
    assets = directory / "assets"
    assets.mkdir()
    (assets / "robot.xml").write_text(PENDULUM_MJCF, encoding="utf-8")
    (assets / "policy.onnx").write_bytes(model_bytes)
    return directory


# The mappings form: a discrete command is a control quantity, not a parameter —
# no parameter axis, the mappings' values (1, 2) are the value set, rest is 0.
MAPPED_CONTROLLER = CONTROLLER.replace(
    'parameters={"gain": {"default": 1.0, "range": [0.0, 2.0]}}',
    'parameters={}',
).replace(
    'observation = concat([robot.commands("gain")])',
    'observation = concat([robot.commands(keyboard={"mappings": [\n'
    '        {"key": "KeyX", "value": 1},\n'
    '        {"key": "KeyZ", "value": 2},\n'
    '    ]})])',
)


@pytest.fixture()
def mapped_pendulum_project(tmp_path: Path) -> Path:
    directory = _pendulum_project(tmp_path / "mapped", IDENTITY_ONNX)
    (directory / "controller.py").write_text(MAPPED_CONTROLLER, encoding="utf-8")
    return directory


def test_set_command_injects_a_mapped_value_until_cleared(mapped_pendulum_project: Path):
    with open_headless(mapped_pendulum_project) as run:
        # No injection: the commands node rests at its resting code (0).
        assert float(run.step().action[0]) == 0.0

        # The browser's CLI/AI command channel, headless: the injected value
        # covers the node output from the next control step on.
        run.set_command("commands", [1])
        assert float(run.step().action[0]) == 1.0
        run.set_command("commands", [2])
        assert float(run.step().action[0]) == 2.0

        run.clear_command("commands")
        assert float(run.step().action[0]) == 0.0

        # Values are code-checked like set_parameter range-checks a slider.
        with pytest.raises(ValueError, match="must be the resting code or one of 1, 2"):
            run.set_command("commands", [7])
        with pytest.raises(ValueError, match="expects 1 value"):
            run.set_command("commands", [1, 2])
        with pytest.raises(ValueError, match="not a mapped commands node"):
            run.set_command("heading", [1])


def test_command_injection_survives_reset_like_parameter_overrides(
    mapped_pendulum_project: Path,
):
    with open_headless(mapped_pendulum_project) as run:
        # Before the first step, the auto-reset inside step() must not eat the
        # injection — parameter overrides survive reset, and so do commands.
        run.set_command("commands", [2])
        assert float(run.step().action[0]) == 2.0

        run.reset()
        assert float(run.step().action[0]) == 2.0

        run.clear_command("commands")
        assert float(run.step().action[0]) == 0.0


@pytest.fixture()
def pendulum_project(tmp_path: Path) -> Path:
    return _pendulum_project(tmp_path, IDENTITY_ONNX)


def test_headless_run_steps_and_records(pendulum_project: Path):
    import numpy as np

    original_cwd = Path().resolve()
    with open_headless(pendulum_project) as run:
        assert isinstance(run, HeadlessRun)
        assert run.control_hz == 50
        assert run.physics_hz == 200
        assert run.manifest["parameters"]["gain"]["default"] == 1.0

        records = run.steps(5)
        assert len(records) == 5
        assert [record.frame.index for record in records] == list(range(5))
        assert all(isinstance(record, StepRecord) for record in records)
        assert all(record.action.dtype == np.float32 for record in records)
        # The identity model passes the commands observation through: the
        # declared default gain is what the policy saw every step.
        assert [float(record.action[0]) for record in records] == [1.0] * 5
        assert np.isfinite(run.physics.data.qpos).all()

    # Teardown restores the caller's process state and clears the runtime.
    assert Path().resolve() == original_cwd
    import botlab_host

    with pytest.raises(BotLabError, match="offline packager never steps"):
        botlab_host.observe("Robot")


def test_headless_preserves_panels_without_changing_actions(pendulum_project: Path):
    controller = pendulum_project / "controller.py"
    controller.write_text(
        controller.read_text(encoding="utf-8").replace(
            'project("Headless Duck",',
            'project("Headless Duck", panels={"watch": {"watch": ["qpos:0"]}},',
        ),
        encoding="utf-8",
    )
    with open_headless(pendulum_project) as run:
        assert run.manifest["panels"]["watch"] == ["qpos:0"]
        assert [float(record.action[0]) for record in run.steps(5)] == [1.0] * 5


def test_set_parameter_takes_effect_from_the_next_step(pendulum_project: Path):
    with open_headless(pendulum_project) as run:
        first = run.step()
        assert float(first.action[0]) == 1.0

        run.set_parameter("gain", 2.0)
        second = run.step()
        assert float(second.action[0]) == 2.0

        # Range-checked like the declaration, through the same surface.
        with pytest.raises(BotLabError, match="outside its range"):
            run.set_parameter("gain", 3.0)
        with pytest.raises(BotLabError, match="not declared"):
            run.set_parameter("heading", 0.5)


def test_reset_restarts_the_rollout_with_overrides_intact(pendulum_project: Path):
    with open_headless(pendulum_project) as run:
        run.steps(3)
        run.set_parameter("gain", 0.5)
        run.reset()
        record = run.step()
        assert record.frame.index == 0
        assert float(record.action[0]) == 0.5


def test_open_headless_requires_a_project_directory(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        open_headless(tmp_path / "missing")


def test_step_after_close_is_rejected(pendulum_project: Path):
    run = open_headless(pendulum_project)
    run.close()
    with pytest.raises(RuntimeError, match="closed"):
        run.step()
    run.close()  # idempotent


def test_load_motion_reads_both_layouts(tmp_path: Path):
    write_motion_npz(tmp_path / "walk.npz")
    npz = load_motion(tmp_path / "walk.npz")
    assert npz["frame_count"] == 4
    assert npz["joint_names"] == ["joint_0", "joint_1", "joint_2"]

    write_motion_folder(tmp_path / "folder")
    folder = load_motion(tmp_path / "folder")
    assert folder["frame_count"] == npz["frame_count"]
    assert folder["dof_count"] == npz["dof_count"]
    assert folder["fps"] == npz["fps"] == 50.0
    assert "joint_names" not in folder and "body_names" not in folder


def test_load_motion_folder_keeps_metadata_names(tmp_path: Path):
    folder = tmp_path / "clip"
    write_motion_folder(folder, frames=4, bodies=2, dofs=3)
    metadata = {
        "joint_names": ["hip", "knee", "ankle"],
        "body_names": ["pelvis", "foot"],
    }
    (folder / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    motion = load_motion(folder)
    assert motion["joint_names"] == metadata["joint_names"]
    assert motion["body_names"] == metadata["body_names"]
    assert motion["frame_count"] == 4
    np = pytest.importorskip("numpy")
    assert motion["joint_position"].dtype == np.dtype(np.float32)
    assert motion["joint_position"].shape == (4 * 3,)

    # A single declared name field is allowed; the other stays absent.
    (folder / "metadata.json").write_text(
        json.dumps({"joint_names": metadata["joint_names"]}), encoding="utf-8"
    )
    motion = load_motion(folder)
    assert motion["joint_names"] == metadata["joint_names"]
    assert "body_names" not in motion

    (folder / "metadata.json").write_text(
        json.dumps({"body_names": metadata["body_names"]}), encoding="utf-8"
    )
    motion = load_motion(folder)
    assert motion["body_names"] == metadata["body_names"]
    assert "joint_names" not in motion


def test_motion_folder_metadata_is_shared_by_headless_and_physics(tmp_path: Path):
    np = pytest.importorskip("numpy")
    project = _pendulum_project(tmp_path / "proj", IDENTITY_ONNX)
    folder = project / "assets" / "clip"
    write_motion_folder(folder, frames=4, bodies=2, dofs=3)
    metadata = {
        "joint_names": ["hip", "knee", "ankle"],
        "body_names": ["pelvis", "foot"],
    }
    (folder / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    with open_headless(project) as run:
        direct = load_motion(folder)
        via_run = run.load_motion("assets/clip")
        via_physics = run.physics.load_motion(str(folder))
        for motion in (direct, via_run, via_physics):
            assert motion["joint_names"] == metadata["joint_names"]
            assert motion["body_names"] == metadata["body_names"]
            assert motion["frame_count"] == 4
            np.testing.assert_array_equal(motion["joint_position"], direct["joint_position"])
            np.testing.assert_array_equal(motion["body_position"], direct["body_position"])


def _named_motion_controller(source, channel, name, pick=""):
    """The pendulum project driven by one motion sample selected by name."""
    text = CONTROLLER.replace(
        "from botlab import Model, PolicyController, Robot, concat, project",
        "from botlab import Motion, PolicyController, Robot, clock, project",
    ).replace('actor = Model("assets/policy.onnx")', f'clip = Motion("{source}")').replace(
        "    observation = concat([robot.commands(\"gain\")])\n"
        "    action = actor(observation).action()\n"
        "    control = robot.default_angles + robot.action_scale * action[robot.motor_order]\n",
        f'    time = clock(unit="steps") * 0.02\n'
        f'    values = clip.sample(time, channel="{channel}", indices=["{name}"])\n'
        f"    control = values{pick}.action()\n",
    )
    assert "clip.sample" in text and "actor(" not in text
    return text


@pytest.mark.parametrize(
    ("channel", "name", "pick", "flat_index"),
    [
        # The third joint, alone.
        ("joint_position", "ankle", "", lambda step: step * 3 + 2),
        # The z of the second body, alone (one value for the one actuator).
        ("body_position", "foot", "[[2]]", lambda step: (step * 2 + 1) * 3 + 2),
    ],
    ids=["joint", "body"],
)
def test_motion_folder_metadata_resolves_names_inside_a_native_plan(
    tmp_path: Path, channel, name, pick, flat_index
):
    """#55's symptom, end to end: a plan that selects a joint or a body by
    name from a .bin folder. The web resolves the name from metadata.json;
    the native runtime must read the same file and agree with an .npz twin
    that declares the same names."""
    np = pytest.importorskip("numpy")
    project = _pendulum_project(tmp_path / "proj", IDENTITY_ONNX)
    folder = project / "assets" / "clip"
    write_motion_folder(folder, frames=4, bodies=2, dofs=3)
    names = {"joint_names": ["hip", "knee", "ankle"], "body_names": ["pelvis", "foot"]}
    metadata = folder / "metadata.json"
    (project / "controller.py").write_text(
        _named_motion_controller("assets/clip", channel, name, pick), encoding="utf-8"
    )

    def controls():
        with open_headless(project) as run:
            return run.physics.load_motion("assets/clip"), [
                float(run.step().control[0]) for _ in range(4)
            ]

    # Only the field the plan uses has to be declared.
    field = "joint_names" if channel.startswith("joint") else "body_names"
    metadata.write_text(json.dumps({field: names[field]}), encoding="utf-8")
    data, from_folder = controls()
    np.testing.assert_allclose(
        from_folder, [data[channel][flat_index(step)] for step in range(4)], atol=1e-6
    )

    # The single-file twin with the same frames and names: the same controls.
    metadata.write_text(json.dumps(names), encoding="utf-8")
    twin = load_motion(folder)
    np.savez(
        project / "assets" / "clip.npz",
        joint_pos=twin["joint_position"].reshape(4, 3),
        joint_vel=twin["joint_velocity"].reshape(4, 3),
        body_pos_w=twin["body_position"].reshape(4, 2, 3),
        body_quat_w=twin["body_quaternion"].reshape(4, 2, 4),
        body_lin_vel_w=twin["body_linear_velocity"].reshape(4, 2, 3),
        body_ang_vel_w=twin["body_angular_velocity"].reshape(4, 2, 3),
        fps=np.int64(50),
        dof_names=np.array(names["joint_names"]),
        body_names=np.array(names["body_names"]),
    )
    (project / "controller.py").write_text(
        _named_motion_controller("assets/clip.npz", channel, name, pick), encoding="utf-8"
    )
    _data, from_npz = controls()
    np.testing.assert_allclose(from_npz, from_folder, atol=1e-6)

    # Without the metadata a name has nothing to resolve against, and the
    # error says so when the plan is registered (the seven files alone still
    # load, by index).
    (project / "controller.py").write_text(
        _named_motion_controller("assets/clip", channel, name, pick), encoding="utf-8"
    )
    metadata.unlink()
    assert "joint_names" not in load_motion(folder)
    with pytest.raises(
        ValueError, match=f"named {channel} selection requires explicit motion name metadata"
    ):
        with open_headless(project):
            pass


def _assert_motions_equal(actual, expected):
    np = pytest.importorskip("numpy")
    assert set(actual) == set(expected)
    for key in ("frame_count", "body_count", "dof_count", "fps"):
        assert actual[key] == expected[key], key
    for key in (
        "joint_position", "joint_velocity", "body_position",
        "body_quaternion", "body_linear_velocity", "body_angular_velocity",
    ):
        assert actual[key].dtype == expected[key].dtype == np.dtype(np.float32)
        assert actual[key].ndim == 1
        np.testing.assert_array_equal(actual[key], expected[key], key)


def test_motion_load_await_matches_sync_interfaces(tmp_path: Path):
    project = _pendulum_project(tmp_path / "proj", IDENTITY_ONNX)
    write_motion_npz(project / "assets" / "clip.npz")
    write_motion_folder(project / "assets" / "clip_bin")
    controller = project / "controller.py"
    controller.write_text(
        controller.read_text(encoding="utf-8")
        + '\nfrom botlab import Motion\n'
        + 'clip_npz = Motion("assets/clip.npz")\n'
        + 'clip_bin = Motion("assets/clip_bin")\n',
        encoding="utf-8",
    )
    with open_headless(project) as run:
        import importlib

        module = importlib.import_module("controller")
        assert inspect.iscoroutinefunction(run.session.loadMotion)
        assert not inspect.iscoroutinefunction(run.physics.load_motion)
        for attribute, source in (
            ("clip_npz", "assets/clip.npz"),
            ("clip_bin", "assets/clip_bin"),
        ):
            botlab_sync = load_motion(source, project=project)
            headless_sync = run.load_motion(source)
            physics_sync = run.physics.load_motion(str(project / source))
            assert not inspect.isawaitable(botlab_sync)
            assert not inspect.isawaitable(headless_sync)
            assert not inspect.isawaitable(physics_sync)
            loaded = asyncio.run(getattr(module, attribute).load())
            for expected in (botlab_sync, headless_sync, physics_sync):
                _assert_motions_equal(loaded, expected)


def test_motion_load_error_surfaces_on_the_coroutines_first_step(tmp_path: Path):
    """#56: without a runtime session the offline host reports the missing
    runtime as soon as the coroutine starts — no suspension point before the
    error, and nothing is left pending."""
    from botlab import Motion, _host

    _host.set_runtime_session(None)
    motion = Motion._from_id("assets/clip.npz")
    pending = motion.load()
    with pytest.raises(BotLabError, match="Motion.load\\(\\) requires the live simulation runtime"):
        pending.send(None)


def test_controller_loads_a_motion_at_initialization_through_the_sdk(tmp_path: Path):
    """#56's use case: create_controller (or Controller.reset) loads the clip
    once through the SDK before the first step, and the data is the sync
    interfaces'."""
    project = _pendulum_project(tmp_path / "proj", IDENTITY_ONNX)
    write_motion_npz(project / "assets" / "clip.npz")
    write_motion_folder(project / "assets" / "clip_bin", frames=4, bodies=2, dofs=1)
    controller = project / "controller.py"
    controller.write_text(
        CONTROLLER.replace(
            "def create_controller(sim):\n",
            "import asyncio\n"
            "from botlab import Motion\n"
            'clip = Motion("assets/clip.npz")\n'
            'folder = Motion("assets/clip_bin")\n'
            "\n"
            "def create_controller(sim):\n"
            "    loaded = asyncio.run(clip.load())\n"
            "    from_folder = asyncio.run(folder.load())\n"
            "    assert loaded[\"joint_names\"] == [\"joint_0\", \"joint_1\", \"joint_2\"]\n"
            "    assert \"joint_names\" not in from_folder\n"
            "    global LOADED\n"
            "    LOADED = (loaded, from_folder)\n",
            1,
        ),
        encoding="utf-8",
    )
    with open_headless(project) as run:
        import importlib

        assert len(run.steps(2)) == 2
        loaded, from_folder = importlib.import_module("controller").LOADED
        _assert_motions_equal(loaded, load_motion("assets/clip.npz", project=project))
        _assert_motions_equal(from_folder, run.load_motion("assets/clip_bin"))


def test_await_motion_load_inside_an_async_step_runs_on_the_session_loop(tmp_path: Path):
    """The other way #56 bites: a custom controller's async step awaits the
    load on the session's own event loop, once per step."""
    project = _pendulum_project(tmp_path / "proj", IDENTITY_ONNX)
    write_motion_folder(project / "assets" / "clip_bin", dofs=1)
    path = project / "controller.py"
    declarations = path.read_text(encoding="utf-8").partition("def create_controller(sim):")[0]
    path.write_text(
        declarations.replace(
            "from botlab import Model, PolicyController, Robot, concat, project",
            "from botlab import Controller, Motion, Robot, project",
        ).replace('actor = Model("assets/policy.onnx")', 'clip = Motion("assets/clip_bin")')
        + "class Load(Controller):\n"
        "    loads = []\n"
        "\n"
        "    async def step(self, observation, frame):\n"
        "        data = await clip.load()\n"
        "        self.loads.append((data['frame_count'], data['fps'], len(data['joint_position'])))\n"
        "        return [0.0]\n"
        "\n"
        "def create_controller(sim):\n"
        "    return Load(robot)\n",
        encoding="utf-8",
    )
    with open_headless(project) as run:
        assert len(run.steps(3)) == 3
        import importlib

        loads = importlib.import_module("controller").Load.loads
        # One completed load per step, the whole clip each time.
        assert loads == [(4, 50.0, 4)] * 3
        assert run.physics.data.time == pytest.approx(3 * 0.02)


def test_motion_load_without_session_and_corrupt_resource_keep_errors(tmp_path: Path):
    from botlab import Motion, _host

    _host.set_runtime_session(None)
    motion = Motion._from_id("assets/clip.npz")
    with pytest.raises(BotLabError, match="requires the live simulation runtime"):
        asyncio.run(motion.load())

    project = _pendulum_project(tmp_path / "proj", IDENTITY_ONNX)
    clip = project / "assets" / "clip.npz"
    write_motion_npz(clip)
    folder = project / "assets" / "clip_bin"
    write_motion_folder(folder)
    controller = project / "controller.py"
    controller.write_text(
        controller.read_text(encoding="utf-8")
        + '\nfrom botlab import Motion\n'
        + 'clip_npz = Motion("assets/clip.npz")\n'
        + 'clip_bin = Motion("assets/clip_bin")\n',
        encoding="utf-8",
    )
    with open_headless(project) as run:
        import importlib

        module = importlib.import_module("controller")
        clip.write_bytes(b"not an npz archive")
        with pytest.raises(ValueError, match="not a valid NPZ archive"):
            run.load_motion("assets/clip.npz")
        with pytest.raises(ValueError, match="not a valid NPZ archive"):
            asyncio.run(module.clip_npz.load())

        (folder / "joint_pos.bin").write_bytes(b"not-a-valid-motion-bin" + b"\x00" * 8)
        with pytest.raises(ValueError, match="invalid NPZ magic"):
            run.load_motion("assets/clip_bin")
        with pytest.raises(ValueError, match="invalid NPZ magic"):
            asyncio.run(module.clip_bin.load())


def test_close_evicts_cached_model_sessions(tmp_path: Path):
    """The session pool keys by resource id, not file contents — a run that
    closes must leave nothing behind, or the next project with the same
    resource id silently re-runs the previous model."""
    project_a = _pendulum_project(tmp_path / "a", IDENTITY_ONNX)
    project_b = _pendulum_project(tmp_path / "b", NEGATE_ONNX)

    with open_headless(project_a) as run:
        assert float(run.step().action[0]) == 1.0  # identity: passes gain through
    with open_headless(project_b) as run:
        assert float(run.step().action[0]) == -1.0  # negate: stale session would say +1.0


def test_close_evicts_sessions_for_a_reexported_model(tmp_path: Path):
    project = _pendulum_project(tmp_path / "proj", IDENTITY_ONNX)
    with open_headless(project) as run:
        assert float(run.step().action[0]) == 1.0
    (project / "assets/policy.onnx").write_bytes(NEGATE_ONNX)
    with open_headless(project) as run:
        assert float(run.step().action[0]) == -1.0


def test_load_motion_resolves_against_project_directory(tmp_path: Path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    write_motion_npz(project / "walk.npz")
    monkeypatch.chdir(tmp_path)  # CWD has no motions anywhere

    data = load_motion("walk.npz", project=project)
    assert data["frame_count"] == 4


def test_load_motion_errors_name_what_is_missing(tmp_path: Path):
    empty = tmp_path / "folder"
    empty.mkdir()
    with pytest.raises(BotLabError, match=r"missing required file\(s\).*body_pos_w\.bin"):
        load_motion(empty)

    with pytest.raises(BotLabError, match=r"was not found \(tried"):
        load_motion(tmp_path / "nope.npz")


def test_run_load_motion_works_after_close_and_cwd_moves(tmp_path: Path, monkeypatch):
    project = _pendulum_project(tmp_path / "proj", IDENTITY_ONNX)
    write_motion_npz(project / "walk.npz")
    run = open_headless(project)
    run.close()
    monkeypatch.chdir(tmp_path)  # away from the project directory

    assert run.load_motion("walk.npz")["frame_count"] == 4


def test_close_warns_when_pool_cleanup_fails(tmp_path, monkeypatch):
    from botlab._runtime._processors import _model

    class _Pool:
        def clear(self):
            raise RuntimeError("pool boom")

    monkeypatch.setattr(_model, "shared_session_pool", lambda: _Pool())
    run = HeadlessRun.__new__(HeadlessRun)
    run._closed = False
    run._directory = tmp_path
    run._original_directory = str(Path.cwd())
    run._original_path = list(sys.path)

    class _Session:
        def close(self):
            pass

    run.session = _Session()
    with pytest.warns(UserWarning, match="pool cleanup failed"):
        run.close()


def test_option_switch_reset_discards_old_history_and_restarts_clock(pendulum_project):
    import numpy as np

    path = pendulum_project / "controller.py"
    text = path.read_text().replace('concat, project', 'concat, project, clock, history')
    text = text.replace('{"default": 1.0, "range": [0.0, 2.0]}',
                        '{"default": 0, "options": [{"label": "A", "value": 0}, {"label": "B", "value": 2}]}')
    text = text.replace('    observation = concat([robot.commands("gain")])', '''    selected = 0
    def modify(action, frame):
        nonlocal selected
        value = sim.parameters.get("gain")
        if value != selected:
            selected = value
            sim.request_reset("changed mode")
        return action
    observation = history(clock(unit="steps") + robot.commands("gain"), 2)[[0]]''')
    text = text.replace('.action()', '.action(modify=modify)')
    path.write_text(text)
    with open_headless(pendulum_project) as run:
        run.steps(7)
        run.set_parameter("gain", 2)
        first = run.step()
        assert first.frame.index == 0
        assert first.frame.time == 0
        np.testing.assert_allclose(first.action, [2])
        assert run.step().frame.index == 1
        run.set_parameter("gain", 0)
        assert run.step().frame.index == 0
        run.reset()
        assert run.step().frame.index == 0


@pytest.mark.parametrize("edit", ["action[0] += 0.25", "action[:] = [x + 0.25 for x in action]"])
def test_a_modify_hook_may_edit_the_action_in_place_and_return_it(pendulum_project, edit):
    path = pendulum_project / "controller.py"
    text = path.read_text().replace(
        "def create_controller(sim):",
        f"def modify(action, frame):\n    {edit}\n    return action\n\n\ndef create_controller(sim):")
    plain = path.read_text()
    with open_headless(pendulum_project) as run:
        expected = run.step().action.copy()
    path.write_text(text.replace(".action()", ".action(modify=modify)"))
    assert path.read_text() != plain
    with open_headless(pendulum_project) as run:
        assert run.step().action.tolist() == (expected + 0.25).tolist()


@pytest.mark.parametrize("limited", [False, True])
def test_compiled_motion_reset_switch_replays_fresh_run(pendulum_project, limited):
    import numpy as np

    from botlab._project import load_project

    path = pendulum_project / "controller.py"
    source = path.read_text().replace('concat, project', 'concat, project, Motion, clock, history')
    source = source.replace('{"default": 1.0, "range": [0.0, 2.0]}',
                            '{"default": 0, "options": [{"label": "A", "value": 0}, {"label": "B", "value": 2}]}')
    source = source.replace('def create_controller(sim):', 'motions = {0: Motion("assets/a.npz"), 2: Motion("assets/b.npz")}\n\ndef create_controller(sim):')
    source = source.replace('concat([robot.commands("gain")])', 'history(clock(unit="steps") + robot.commands("gain"), 2)[[0]]')
    source = source.replace('PolicyController(robot, control=control)', 'PolicyController(robot, control=control, reset_on_change={"parameter": "gain", "motions": motions})')
    if limited:
        source = source.replace('reset_on_change={', 'end_after_steps={"parameter": "gain", "steps": {0: 7, 2: 12}}, reset_on_change={')
    path.write_text(source)
    write_motion_npz(pendulum_project / 'assets/a.npz', dofs=1)
    write_motion_npz(pendulum_project / 'assets/b.npz', dofs=1)
    assert not load_project(pendulum_project).plan_has_modifier
    with open_headless(pendulum_project) as run:
        run.set_parameter('gain', 2)
        expected = [(record.action.copy(), run.physics.data.qpos.copy()) for record in [run.step()]]
        run.steps(9)
        run.set_parameter('gain', 0)
        run.steps(5)
        run.set_parameter('gain', 2)
        record = run.step()
        assert record.frame.index == 0
        np.testing.assert_array_equal(record.action, expected[0][0])
        np.testing.assert_array_equal(run.physics.data.qpos, expected[0][1])
        if limited:
            assert len(run.steps(100)) == 11
            assert run.completed
            run.reset()
            assert len(run.steps(100)) == 12
        # Even a reset after only frame zero must reapply the selected motion pose.
        for _ in range(2):
            run.reset()
            np.testing.assert_array_equal(run.step().action, expected[0][0])
            np.testing.assert_array_equal(run.physics.data.qpos, expected[0][1])


@pytest.mark.parametrize("limit", [1, 3, 8])
def test_end_after_steps_stops_physics_and_reset_replays(pendulum_project, limit):
    import numpy as np

    path = pendulum_project / "controller.py"
    path.write_text(path.read_text().replace(
        "PolicyController(robot, control=control)",
        f"PolicyController(robot, control=control, end_after_steps={limit})",
    ))
    with open_headless(pendulum_project) as run:
        states = []
        records = run.steps(limit + 10, on_step=lambda _: states.append(run.physics.data.qpos.copy()))
        assert len(records) == limit
        assert [r.frame.index for r in records] == list(range(limit))
        assert run.physics.data.time == pytest.approx(limit / run.control_hz)
        assert run.completed
        assert run.steps(2) == []
        with pytest.raises(RuntimeError, match="completed"):
            run.step()
        assert run.physics.data.time == pytest.approx(limit / run.control_hz)
        run.reset()
        assert not run.completed
        replay = []
        assert len(run.steps(limit + 1, on_step=lambda _: replay.append(run.physics.data.qpos.copy()))) == limit
        np.testing.assert_array_equal(replay, states)


def test_parameter_end_limit_is_sampled_on_reset_and_native_run_stops(pendulum_project):
    path = pendulum_project / "controller.py"
    source = path.read_text().replace(
        '{"default": 1.0, "range": [0.0, 2.0]}',
        '{"default": 0, "options": [{"label": "A", "value": 0}, {"label": "B", "value": 2}]}',
    ).replace("PolicyController(robot, control=control)",
              'PolicyController(robot, control=control, end_after_steps={"parameter": "gain", "steps": {0: 3, 2: 5}})')
    path.write_text(source)
    with open_headless(pendulum_project) as run:
        run.step()
        run.set_parameter("gain", 2)
        assert len(run.steps(20)) == 2  # this run retains its original budget
        run.reset()
        assert len(run.steps(20)) == 5
        run.set_parameter("gain", 0)
        assert run.session.run() == 3  # the CLI uses this same loop
        assert run.completed


@pytest.mark.parametrize("limit", [0, -1, True, 1.2, 2**53, {"steps": {0: 2}},
    {"parameter": "gain", "steps": {0: 0}}])
def test_end_after_steps_rejects_invalid_declarations(pendulum_project, limit):
    path = pendulum_project / "controller.py"
    path.write_text(path.read_text().replace(
        "PolicyController(robot, control=control)",
        f"PolicyController(robot, control=control, end_after_steps={limit!r})",
    ))
    with pytest.raises(ValueError, match="end_after_steps"):
        with open_headless(pendulum_project):
            pass


PASSIVE_MJCF = PENDULUM_MJCF.replace(
    '  <actuator>\n    <position joint="hinge" ctrlrange="-1 1"/>\n  </actuator>\n', ""
)
PASSIVE_CONTROLLER = '''\
from botlab import Controller, Robot, project

project("Passive Prop", control_hz=50, physics_hz=200)
robot = Robot("assets/robot.xml", config={
    "actionDimension": 0,
    "jointQposOffset": 0,
    "jointQvelOffset": 0,
    "defaultJointPositions": [],
    "actionScale": 1.0,
})


class Watch(Controller):
    """A passive robot still runs: the controller observes and returns no action."""

    def reset(self):
        pass

    def step(self, observation, frame):
        # The passive robot is still observed: its (empty) joint slice comes through.
        assert observation["joint_position"] == [] and observation["qvel"] == [0.0]
        return []


def create_controller(sim):
    return Watch(robot)
'''


def test_passive_robot_runs_with_an_empty_action(tmp_path: Path):
    project = _pendulum_project(tmp_path / "passive", IDENTITY_ONNX)
    (project / "assets" / "robot.xml").write_text(PASSIVE_MJCF, encoding="utf-8")
    (project / "controller.py").write_text(PASSIVE_CONTROLLER, encoding="utf-8")
    with open_headless(project) as run:
        assert run.physics.model.nu == 0
        run.step()
        run.step()
        assert run.physics.data.time == pytest.approx(0.04)
        assert run.physics.data.ctrl.shape == (0,)


def test_passive_robot_rejects_a_non_empty_action(tmp_path: Path):
    project = _pendulum_project(tmp_path / "passive", IDENTITY_ONNX)
    (project / "assets" / "robot.xml").write_text(PASSIVE_MJCF, encoding="utf-8")
    (project / "controller.py").write_text(
        PASSIVE_CONTROLLER.replace("return []", "return [0.0]"), encoding="utf-8"
    )
    with open_headless(project) as run:
        with pytest.raises(ValueError, match="ctrl action must contain 0 values"):
            run.step()
