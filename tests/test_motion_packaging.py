"""Motion asset packaging: single-file .npz archives and .bin folders.

The native runtime accepts both motion layouts, but the packager only read
the seven-file .bin folder — an .npz project ran headless and then failed at
``botlab build`` with a misleading "demos.npz/body_pos_w.bin does not exist"
error. The engine's restore path has accepted a single packaged .npz entry
all along (it re-registers the archive under a "<prefix>.npz" registry key
and keeps the dof/body names the folder layout drops), so these tests pin
the writer to that contract.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from botlab import load_motion
from botlab._host import BotLabError
from botlab._project import load_project
from botlab._release import _is_npz_motion_source, create_project_archive, create_release_zip
from botlab._runtime._motion import MOTION_REQUIRED_FILES, load_motion_npz
from tests.conftest import unpack_project_archive, write_motion_folder, write_motion_npz

IDENTITY_ONNX = (Path(__file__).parent / "assets" / "identity.onnx").read_bytes()

MOTION_CONTROLLER = '''
from botlab import Model, Motion, PolicyController, Robot, concat, project

project("Motion Duck", control_hz=50, physics_hz=200)
robot = Robot("assets/robot/scene.xml", preset="robot.preset.yaml")
actor = Model("assets/models/policy.onnx")
motion = Motion("{source}")

def create_controller(sim):
    observation = concat([
        robot.projected_gravity(),
        robot.joint_position(default=robot.default_angles),
    ])
    action = actor(observation).action()
    control = robot.default_angles + robot.action_scale * action[robot.motor_order]
    return PolicyController(robot, control=control)
'''


def _motion_project(tmp_path: Path, source: str) -> Path:
    from tests.conftest import MAIN, PRESET

    (tmp_path / "controller.py").write_text(
        MOTION_CONTROLLER.format(source=source), encoding="utf-8"
    )
    (tmp_path / "main.py").write_text(MAIN, encoding="utf-8")
    (tmp_path / "robot.preset.yaml").write_text(PRESET, encoding="utf-8")
    robot_dir = tmp_path / "assets" / "robot"
    robot_dir.mkdir(parents=True)
    (robot_dir / "scene.xml").write_text("<mujoco/>", encoding="utf-8")
    model_dir = tmp_path / "assets" / "models"
    model_dir.mkdir(parents=True)
    (model_dir / "policy.onnx").write_bytes(IDENTITY_ONNX)
    return tmp_path


def test_npz_motion_packages_as_one_asset(tmp_path: Path):
    motion_dir = tmp_path / "assets" / "motions"
    motion_dir.mkdir(parents=True)
    write_motion_npz(motion_dir / "demos.npz")
    project = load_project(_motion_project(tmp_path, "assets/motions/demos.npz"))

    release = unpack_project_archive(create_project_archive(project))
    motion_entries = [a for a in release["workspace"]["assets"] if a["role"] == "motion"]
    assert len(motion_entries) == 1
    entry = motion_entries[0]
    assert entry["name"] == "demos.npz"
    assert entry["source"] == entry["path"] == "assets/motions/demos.npz"
    data = release["entries"][entry["path"]]
    assert data == (motion_dir / "demos.npz").read_bytes()
    # The packaged bytes stay a loadable motion archive with its names.
    motion = load_motion_npz(data, "release:demos.npz")
    assert motion["frame_count"] == 4
    assert motion["dof_count"] == 3
    assert motion["joint_names"] == ["joint_0", "joint_1", "joint_2"]


def test_bin_folder_motion_still_packages_seven_files(tmp_path: Path):
    folder = tmp_path / "assets" / "motions" / "demos"
    folder.mkdir(parents=True)
    for name in MOTION_REQUIRED_FILES:
        (folder / name).write_bytes(b"\x00" * 24)
    (folder / ".DS_Store").write_bytes(b"finder noise")
    (folder / "notes.txt").write_text("not part of the layout")
    project = load_project(_motion_project(tmp_path, "assets/motions/demos"))

    release = unpack_project_archive(create_project_archive(project))
    motion_entries = [a for a in release["workspace"]["assets"] if a["role"] == "motion"]
    assert {a["path"] for a in motion_entries} == {f"assets/motions/demos/{name}" for name in MOTION_REQUIRED_FILES}
    # One declared entry per file of the layout, each under the motion resource.
    assert {(a["resourceId"], a["source"], a["role"]) for a in motion_entries} == {
        ("assets/motions/demos", "assets/motions/demos", "motion")
    }
    # OS junk never archives. A file of the folder outside the layout is not part
    # of the motion, but it is a file of the project tree: it travels as an
    # inventory entry, the way the editor's folder import lists it.
    assert "assets/motions/demos/.DS_Store" not in release["entries"]
    assert next(a for a in release["workspace"]["assets"] if a["path"] == "assets/motions/demos/notes.txt") == {
        "resourceId": "workspace-asset-assets-motions-demos-notes.txt",
        "source": "assets/motions/demos/notes.txt",
        "path": "assets/motions/demos/notes.txt",
        "name": "notes.txt",
        "mimeType": "application/octet-stream",
        "role": "mesh",
    }


def test_missing_folder_files_error_mentions_npz(tmp_path: Path):
    (tmp_path / "assets" / "motions" / "demos").mkdir(parents=True)
    project = load_project(_motion_project(tmp_path, "assets/motions/demos"))

    with pytest.raises(BotLabError, match=r"single \.npz archive"):
        create_project_archive(project)


def test_bin_folder_metadata_survives_packaging_and_loading(tmp_path: Path):
    folder = tmp_path / "assets" / "motions" / "demos"
    write_motion_folder(folder, frames=4, bodies=2, dofs=3)
    metadata = {
        "joint_names": ["hip", "knee", "ankle"],
        "body_names": ["pelvis", "foot"],
    }
    metadata_bytes = json.dumps(metadata).encode("utf-8")
    (folder / "metadata.json").write_bytes(metadata_bytes)
    project = load_project(_motion_project(tmp_path, "assets/motions/demos"))

    original = load_motion(folder)
    assert original["joint_names"] == metadata["joint_names"]
    assert original["body_names"] == metadata["body_names"]

    release = unpack_project_archive(create_project_archive(project))
    metadata_path = "assets/motions/demos/metadata.json"
    assert release["entries"][metadata_path] == metadata_bytes
    motion_entries = {
        entry["path"]
        for entry in release["workspace"]["assets"]
        if entry["role"] == "motion"
    }
    assert motion_entries == {
        *(f"assets/motions/demos/{name}" for name in MOTION_REQUIRED_FILES),
        metadata_path,
    }

    # Reading the packaged tree gives the same names and array payloads.
    extracted = tmp_path / "extracted"
    for path, data in release["entries"].items():
        target = extracted / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    packaged = load_motion(extracted / "assets" / "motions" / "demos")
    assert packaged["joint_names"] == metadata["joint_names"]
    assert packaged["body_names"] == metadata["body_names"]
    assert set(packaged) == set(original)
    for key in (
        "body_position", "body_quaternion", "joint_position", "joint_velocity",
        "body_linear_velocity", "body_angular_velocity",
    ):
        assert packaged[key].dtype == original[key].dtype
        assert packaged[key].tolist() == original[key].tolist()


def _unpack(release: dict, root: Path) -> Path:
    for path, data in release["entries"].items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return root


def _physics_reading(tmp_path, metadata: bytes | None):
    """A .bin motion folder (with the given metadata.json, if any) packaged,
    unpacked, and read the way a native run reads it: through the physics
    adapter resolving the resource source. Returns ``(real, unpacked)``."""
    mujoco = pytest.importorskip("mujoco")
    from botlab._runtime._physics import MujocoPhysics

    project = tmp_path / "project"
    project.mkdir()
    _motion_project(project, "assets/motions/demos")
    folder = project / "assets" / "motions" / "demos"
    write_motion_folder(folder, frames=4, bodies=2, dofs=3)
    if metadata is not None:
        (folder / "metadata.json").write_bytes(metadata)
    release = unpack_project_archive(create_project_archive(load_project(project)))
    unpacked = _unpack(release, tmp_path / "unpacked")
    assert ("assets/motions/demos/metadata.json" in release["entries"]) is (metadata is not None)

    model = mujoco.MjModel.from_xml_string("<mujoco/>")

    def physics(root):
        return MujocoPhysics(
            model, mujoco.MjData(model), mujoco,
            path_resolver=lambda source: str(root / source),
        )

    return physics(project), physics(unpacked)


NAMES = {"joint_names": ["hip", "knee", "ankle"], "body_names": ["pelvis", "foot"]}


@pytest.mark.parametrize("with_metadata", [True, False])
def test_packaged_motion_folder_loads_through_the_physics_runtime(tmp_path, with_metadata):
    """#55: from the real folder and from the unpacked tree alike, the native
    runtime's own loader keeps the names of a .bin folder — and the
    seven-file layout without them loads exactly as before."""
    np = pytest.importorskip("numpy")
    metadata = json.dumps(NAMES).encode("utf-8") if with_metadata else None
    real, unpacked = _physics_reading(tmp_path, metadata)
    source = "assets/motions/demos"
    expected = load_motion(tmp_path / "project" / source)
    for motion in (real.load_motion(source), unpacked.load_motion(source),
                   load_motion(tmp_path / "unpacked" / source)):
        assert set(motion) == set(expected)
        assert (motion["frame_count"], motion["body_count"], motion["dof_count"]) == (4, 2, 3)
        assert motion["fps"] == 50.0
        for key in ("joint_names", "body_names"):
            assert motion.get(key) == (NAMES[key] if with_metadata else None)
        for key in (
            "body_position", "body_quaternion", "joint_position", "joint_velocity",
            "body_linear_velocity", "body_angular_velocity",
        ):
            assert motion[key].dtype == np.dtype(np.float32)
            assert motion[key].tolist() == expected[key].tolist()


def test_packaged_broken_metadata_names_its_field_when_loaded(tmp_path):
    """A bad metadata.json travels with the package like a good one; loading
    it (real or unpacked) fails naming the field, as the web does."""
    broken = json.dumps({"joint_names": ["hip", "knee"], "body_names": ["pelvis", "foot"]}).encode()
    real, unpacked = _physics_reading(tmp_path, broken)
    for physics in (real, unpacked):
        with pytest.raises(ValueError, match=r"metadata.json field joint_names must contain 3"):
            physics.load_motion("assets/motions/demos")


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("assets/motions/demos.npz", True),
        ("assets/motions/DEMOS.NPZ", True),
        ("assets/motions/demos.npz?raw=1", True),
        # A trailing slash means folder — same as the engine's isNpzMotionSource
        # (URL pathname keeps the slash) and physics.load_motion (isdir).
        ("assets/motions/demos.npz/", False),
        ("https://example.com/motions/walk.npz", True),
        ("registry://release-abc/demos.npz", True),
        ("assets/motions/demos", False),
        ("assets/motions/demos.bin", False),
        ("https://example.com/motions/walk.npz.zip", False),
    ],
)
def test_is_npz_motion_source(source: str, expected: bool):
    assert _is_npz_motion_source(source) is expected


@pytest.mark.parametrize(('keyword', 'expected'), [('', False), (', preview=False', False), (', preview=True', True)])
def test_motion_preview_survives_compile_and_release(tmp_path: Path, keyword: str, expected: bool):
    """Offline plans must use the editor's explicit preview contract, not legacy fallback."""
    motion_dir = tmp_path / 'assets/motions'
    motion_dir.mkdir(parents=True)
    write_motion_npz(motion_dir / 'demos.npz')
    project_dir = _motion_project(tmp_path, 'assets/motions/demos.npz')
    source = (project_dir / 'controller.py').read_text()
    source = source.replace('Robot, concat, project', 'Robot, concat, project, clock')
    source = source.replace(
        'control = robot.default_angles + robot.action_scale * action[robot.motor_order]',
        "control = motion.sample(clock(), channel='joint_position', indices=[0, 1, 2]" + keyword + ').action()',
    )
    (project_dir / 'controller.py').write_text(source)
    release = unpack_project_archive(create_release_zip(load_project(project_dir)))
    plan = release['compiled']['compiledController']['plan']
    samples = [node for node in plan['nodes'] if node['type'] == 'proc-motion-sample']
    assert len(samples) == 1
    assert samples[0]['data']['preview'] is expected


def test_motion_preview_rejects_non_boolean():
    from botlab import Motion, clock

    motion = Motion._from_id('reference.npz')
    with pytest.raises(TypeError, match='preview must be a boolean'):
        motion.sample(clock(), channel='joint_position', indices=[0], preview=1)
