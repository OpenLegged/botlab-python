"""Rendered semantic and thermal cameras against an independent analytic ray cast.

Every label frame is compared pixel by pixel with ``camera_reference.cast``:
away from object edges (where two rasterisers legitimately disagree about a
pixel centre) the class ids must be exact, and every mismatch must sit in
that one-pixel edge band. Depth is held to the error budget the browser's
own capture shows against the same ray cast.

Needs MuJoCo offscreen rendering (``MUJOCO_GL=egl``); the module is skipped,
with the reason, where no context can be opened.
"""

import math
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from botlab._runtime import _observations as obs
from botlab._runtime._observations import _camera as camera
from tests.runtime import camera_reference as ref

SEMANTIC = {"outputMode": "semantic", "semanticClasses": ref.SEMANTIC_CLASSES}
THERMAL = {"outputMode": "thermal", **ref.THERMAL}
DEPTH = {"outputMode": "depth", "depthScale": 12.0}
PINHOLE = {"width": 64, "height": 48, "fov": 65}
# fx = 24 / tan(32.5 deg): the vertical field of view of PINHOLE, restated in pixels.
CALIBRATED = {"width": 64, "height": 48, "fx": 24 / np.tan(np.radians(32.5)), "fy": 24 / np.tan(np.radians(32.5)),
              "cx": 32, "cy": 24}
OFF_AXIS = {"width": 64, "height": 48, "fx": 45, "fy": 38, "cx": 25, "cy": 30}

# What a depth buffer errs against the ray cast, as a share of the range: the
# browser's GPU capture of this scene shows up to 3.7e-4 (1.1 mm at 3 m) away
# from object edges, the native readback up to 3.7e-4 (2.1 mm at 5.6 m).
DEPTH_RELATIVE_ERROR = 6e-4


@pytest.fixture(scope="module", autouse=True)
def require_gl():
    if not ref.gl_available():
        pytest.skip("MuJoCo offscreen rendering is unavailable here; set MUJOCO_GL=egl")


@pytest.fixture()
def scene():
    model = mujoco.MjModel.from_xml_string(ref.SCENE_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    yield model, data
    obs.dispose_camera_renderers()


def render(scene, spec, node="cam", mount=None, **extra):
    """The frames of one camera, each reshaped to its image (rgb keeps 3 channels)."""
    model, data = scene
    frames = obs.camera_frames(model, data, dict(ref.MOUNT if mount is None else mount, **spec, nodeId=node, **extra))
    shape = (spec["height"], spec["width"])
    return [frame.reshape(*shape, 3) if frame.size == spec["height"] * spec["width"] * 3 else frame.reshape(*shape)
            for frame in frames]


def rays_of(lens):
    if "fov" in lens:
        return ref.fov_rays(lens["width"], lens["height"], lens["fov"])
    return ref.pinhole_rays(lens["width"], lens["height"], lens["fx"], lens["fy"], lens["cx"], lens["cy"])


def assert_labels_match(frame, expected, what):
    """Exact away from the edges; a mismatch may only sit in their one-pixel band."""
    assert frame.dtype == np.float32
    away = ~ref.edge_band(expected)
    wrong = int((frame[away] != expected[away]).sum())
    assert wrong == 0, f"{what}: {wrong} pixels away from object edges carry another label than the ray cast"


# ---------------------------------------------------------------------------
# semantic and thermal through a pinhole
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lens", [PINHOLE, CALIBRATED, OFF_AXIS], ids=["fov", "centred-intrinsics", "off-axis"])
def test_semantic_frame_is_the_ray_cast(scene, lens):
    (frame,) = render(scene, dict(SEMANTIC, **lens))
    expected, _depth = ref.cast(rays_of(lens))
    assert_labels_match(frame, expected, "semantic")
    # Class ids are published as written and unnormalised: 1, 2, 3, 4 are the preset's.
    assert set(np.unique(frame)) == {0, 1, 2, 3, 4}


def test_semantic_frame_sees_the_robot_from_behind(scene):
    (frame,) = render(scene, dict(SEMANTIC, **PINHOLE), mount=ref.REAR_MOUNT)
    expected, _depth = ref.cast(rays_of(PINHOLE), axes=ref.REAR_AXES)
    assert_labels_match(frame, expected, "semantic from behind")
    assert {0, 4, ref.ROBOT_CLASS} == set(np.unique(frame))


def test_semantic_output_is_one_flat_float32_frame(scene):
    model, data = scene
    frames = obs.camera_frames(model, data, dict(ref.MOUNT, **SEMANTIC, **PINHOLE, nodeId="cam"))
    assert len(frames) == 1
    assert (frames[0].shape, frames[0].dtype) == ((64 * 48,), np.float32)


def test_thermal_frame_is_background_ambient_and_source_temperatures(scene):
    (frame,) = render(scene, dict(THERMAL, **PINHOLE))
    expected, _depth = ref.cast(rays_of(PINHOLE))
    temperatures = np.select(
        [expected == 0, expected == 2, expected == ref.ROBOT_CLASS],
        [ref.THERMAL["thermalBackground"], 75.0, 36.5],
        default=ref.THERMAL["thermalAmbient"],
    )
    assert_labels_match(frame, temperatures, "thermal")
    # Degrees Celsius travel as declared, below zero and all; nothing normalises them.
    assert set(np.unique(frame)) == {-20.0, 22.0, 75.0}

    # From behind, the robot tree reads its own declared temperature.
    (frame,) = render(scene, dict(THERMAL, **PINHOLE), mount=ref.REAR_MOUNT)
    expected, _depth = ref.cast(rays_of(PINHOLE), axes=ref.REAR_AXES)
    temperatures = np.select(
        [expected == 0, expected == 4], [ref.THERMAL["thermalBackground"], ref.THERMAL["thermalAmbient"]],
        default=36.5,
    )
    assert_labels_match(frame, temperatures, "thermal from behind")
    assert set(np.unique(frame)) == {-20.0, 22.0, 36.5}


@pytest.mark.parametrize("lens", [PINHOLE, OFF_AXIS], ids=["fov", "off-axis"])
def test_depth_is_the_ray_cast_within_the_browser_error(scene, lens):
    (frame,) = render(scene, dict(DEPTH, **lens))
    expected, expected_depth = ref.cast(rays_of(lens))
    errors = ref.interior_errors(frame * DEPTH["depthScale"], expected_depth, expected)
    assert np.median(errors) <= 1e-4          # most floor pixels are exact to a tenth of a mm
    assert np.all(errors <= DEPTH_RELATIVE_ERROR * ref.interior_values(expected_depth, expected))


def test_rgbd_is_rgb_then_depth_of_the_same_view(scene):
    rgb, depth = render(scene, dict(DEPTH, outputMode="rgbd", **PINHOLE))
    assert rgb.shape == (48, 64, 3) and depth.shape == (48, 64)
    assert rgb.min() >= 0.0 and rgb.max() <= 1.0
    # The green marker fills the centre of the view, in colour and in range.
    centre = rgb[24, 32]
    assert centre[1] > centre[0] and centre[1] > centre[2]
    expected, expected_depth = ref.cast(rays_of(PINHOLE))
    assert abs(depth[24, 32] * 12.0 - expected_depth[24, 32]) <= DEPTH_RELATIVE_ERROR * expected_depth[24, 32]


# ---------------------------------------------------------------------------
# the gimbal
# ---------------------------------------------------------------------------


GIMBAL = {
    "pan": {"parameter": "pan", "range": [-170, 170], "maxRate": 120},
    "tilt": {"parameter": "tilt", "range": [-30, 60], "maxRate": 90},
    "stabilize": True,
}


def gimbal_frames(scene, spec, values, steps):
    """Render ``steps`` control steps of 20 ms so the stages settle on ``values``."""
    model, data = scene
    obs.reset_camera_observation_state("cam")
    frames = None
    for step in range(steps + 1):
        frames = obs.camera_frames(
            model, data, dict(ref.MOUNT, **spec, gimbal=GIMBAL, nodeId="cam", includeGimbalAngles=True),
            parameters=values.get, sim_time=step * 0.02,
        )
    return frames


def test_a_gimbal_frame_is_the_ray_cast_through_the_turned_camera(scene):
    values = {"pan": -25.0, "tilt": 10.0}
    frames = gimbal_frames(scene, dict(SEMANTIC, **PINHOLE), values, steps=50)
    np.testing.assert_allclose(frames[1], [np.radians(values["pan"]), np.radians(values["tilt"])], atol=1e-6)
    expected, _depth = ref.cast(ref.gimbal_rays(rays_of(PINHOLE), values["pan"], values["tilt"]))
    assert_labels_match(frames[0].reshape(48, 64), expected, "gimbal")


def test_positive_pan_looks_left(scene):
    # The red marker stands 0.8 m to the left (+Y) of the view axis, 1.82 m
    # ahead, the blue one 0.8 m to the right: panning left by that bearing
    # brings the red marker to the centre of the image, panning right the blue.
    bearing = math.degrees(math.atan2(0.8, 2 - 0.18))
    for pan, centre in ((bearing, 2), (-bearing, 3)):
        frames = gimbal_frames(scene, dict(SEMANTIC, **PINHOLE), {"pan": pan, "tilt": 0.0}, steps=50)
        frame = frames[0].reshape(48, 64)
        expected, _depth = ref.cast(ref.gimbal_rays(rays_of(PINHOLE), pan, 0.0))
        assert_labels_match(frame, expected, "panned")
        assert frame[24, 32] == centre


def test_positive_tilt_looks_up(scene):
    # The markers top out 0.48 m above the camera, 1.82 m ahead: about 15
    # degrees up. Tilting 20 degrees up clears them; 20 degrees down hits floor.
    for tilt, centre in ((20.0, 0), (-20.0, 4)):
        frames = gimbal_frames(scene, dict(SEMANTIC, **PINHOLE), {"pan": 0.0, "tilt": tilt}, steps=50)
        frame = frames[0].reshape(48, 64)
        expected, _depth = ref.cast(ref.gimbal_rays(rays_of(PINHOLE), 0.0, tilt))
        assert_labels_match(frame, expected, "tilted")
        assert frame[24, 32] == centre


# ---------------------------------------------------------------------------
# exclusions, for every mode
# ---------------------------------------------------------------------------


def test_exclude_body_trees_hides_the_whole_robot(scene):
    (frame,) = render(scene, dict(SEMANTIC, **PINHOLE, excludeBodyTrees=["base"]), mount=ref.REAR_MOUNT)
    expected, _depth = ref.cast(rays_of(PINHOLE), axes=ref.REAR_AXES, skip_classes={ref.ROBOT_CLASS})
    assert_labels_match(frame, expected, "semantic with the robot tree excluded")
    assert ref.ROBOT_CLASS not in frame


def test_exclude_bodies_stays_on_the_named_body_and_exclude_geoms_on_the_geom(scene):
    # Only the probe: the base plate underneath stays; the red marker goes by name.
    (frame,) = render(scene, dict(SEMANTIC, **PINHOLE, excludeBodies=["probe"], excludeGeoms=["red_marker"]),
                      mount=ref.REAR_MOUNT)
    kept = tuple(box for box in ref.BOXES if box[1] != (-0.15, -0.1, 0.34) and box[0] != 2)
    expected, _depth = ref.cast(rays_of(PINHOLE), axes=ref.REAR_AXES, boxes=kept)
    assert_labels_match(frame, expected, "selective exclusions")
    assert ref.ROBOT_CLASS in frame   # the base plate is still there
    assert 2 not in frame             # the red marker is not


def test_exclusions_apply_to_depth_and_rgb_too(scene):
    (depth,) = render(scene, dict(DEPTH, **PINHOLE), mount=ref.REAR_MOUNT)
    (depth_clear,) = render(scene, dict(DEPTH, **PINHOLE, excludeBodyTrees=["base"]), mount=ref.REAR_MOUNT)
    expected, expected_depth = ref.cast(rays_of(PINHOLE), axes=ref.REAR_AXES)
    cleared, clear_depth = ref.cast(rays_of(PINHOLE), axes=ref.REAR_AXES, skip_classes={ref.ROBOT_CLASS})
    band = ref.edge_band(expected) | ref.edge_band(cleared)
    np.testing.assert_allclose(depth[~band] * 12.0, expected_depth[~band], rtol=DEPTH_RELATIVE_ERROR, atol=1e-6)
    np.testing.assert_allclose(depth_clear[~band] * 12.0, clear_depth[~band], rtol=DEPTH_RELATIVE_ERROR, atol=1e-6)
    # Where the robot stood, the excluded camera now sees the floor further away.
    robot = expected == ref.ROBOT_CLASS
    assert robot.sum() > 100
    assert np.all(depth_clear[robot] * 12.0 > expected_depth[robot] + 0.3)

    (rgb,) = render(scene, dict(outputMode="rgb", **PINHOLE), mount=ref.REAR_MOUNT)
    (rgb_clear,) = render(scene, dict(outputMode="rgb", **PINHOLE, excludeBodyTrees=["base"]), mount=ref.REAR_MOUNT)
    assert np.abs(rgb[robot] - rgb_clear[robot]).max() > 0.05


def test_unknown_excluded_names_fail_before_anything_is_drawn(scene):
    model, data = scene
    for field, value, message in (
        ("excludeBodyTrees", ["ghost"], 'body "ghost" not found in the model'),
        ("excludeGeoms", ["nope"], 'geom "nope" not found in the model'),
        ("excludeBodies", ["nope"], 'body "nope" not found in the model'),
    ):
        with pytest.raises(ValueError, match=message):
            obs.camera_frames(model, data, dict(ref.MOUNT, **SEMANTIC, **PINHOLE, nodeId="cam", **{field: value}))


def test_the_model_is_untouched_by_exclusions_and_restored_when_a_render_fails(scene):
    model, data = scene
    before = model.geom_rgba.copy()
    render(scene, dict(SEMANTIC, **PINHOLE, excludeBodyTrees=["base"], excludeGeoms=["red_marker"]),
           mount=ref.REAR_MOUNT)
    np.testing.assert_array_equal(model.geom_rgba, before)
    # A label preset that fails after the scene was built leaves the alpha map as it was.
    broken = dict(ref.REAR_MOUNT, **PINHOLE, nodeId="cam", excludeBodyTrees=["base"],
                  outputMode="semantic", semanticClasses=[{"id": 1, "name": "ghost", "geoms": ["missing"]}])
    with pytest.raises(ValueError, match='geom "missing" not found in the model'):
        obs.camera_frames(model, data, broken)
    np.testing.assert_array_equal(model.geom_rgba, before)
    # And the next camera without exclusions sees the robot again.
    (frame,) = render(scene, dict(SEMANTIC, **PINHOLE), mount=ref.REAR_MOUNT)
    assert ref.ROBOT_CLASS in frame


def test_exclusions_also_hide_geoms_whose_look_comes_from_a_material():
    # A geom may take its colour from a material (MuJoCo then ignores the geom's
    # default rgba) or be translucent: the exclusion has to hide those too.
    xml = """<mujoco>
      <asset>
        <texture name="grid" type="2d" builtin="checker" rgb1="0.8 0.8 0.8" rgb2="0.3 0.3 0.3"
                 width="64" height="64"/>
        <material name="checked" texture="grid" rgba="1 0 0 1" texrepeat="2 2"/>
        <material name="glass" rgba="0 1 0 0.3"/>
      </asset>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1"/>
        <geom name="checked_box" type="box" pos="1.5 -0.6 0.5" size="0.3 0.3 0.5" material="checked"/>
        <geom name="glass_box" type="box" pos="1.5 0.6 0.5" size="0.3 0.3 0.5" material="glass"/>
        <geom name="plain_box" type="box" pos="1.5 0 0.5" size="0.3 0.3 0.5" rgba="0 0 1 1"/>
        <body name="cam" pos="0 0 0.5"><geom name="cam_body" type="box" size="0.02 0.02 0.02" rgba="0 0 0 0"/></body>
      </worldbody>
    </mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    mount = dict(ref.MOUNT, target="cam", cameraOffset=[0.1, 0, 0])
    classes = [{"id": 3, "name": "box", "geoms": ["checked_box", "glass_box", "plain_box"]}]
    try:
        before = model.geom_rgba.copy()
        (plain,) = render((model, data), dict(SEMANTIC, semanticClasses=classes, **PINHOLE), mount=mount)
        (hidden,) = render((model, data), dict(SEMANTIC, semanticClasses=classes, **PINHOLE,
                                               excludeGeoms=["checked_box", "glass_box"]), mount=mount)
        # Column 16 looks at -Y (the checked box), column 48 at +Y (the glass box).
        assert plain[24, 16] == 3 and plain[24, 48] == 3 and plain[24, 32] == 3
        assert hidden[24, 16] == 0 and hidden[24, 48] == 0     # sky behind them
        assert hidden[24, 32] == 3                             # the plain box stays
        np.testing.assert_array_equal(model.geom_rgba, before)
    finally:
        obs.dispose_camera_renderers()


def test_exclusions_and_the_geom_group_filter_combine(scene):
    # Everything sits in MuJoCo's default group 0; hiding it leaves an empty frame.
    (frame,) = render(scene, dict(SEMANTIC, **PINHOLE, raycastGeomGroups=[3]))
    assert not frame.any()
    (frame,) = render(scene, dict(SEMANTIC, **PINHOLE, raycastGeomGroups=[0], excludeGeoms=["green_marker"]))
    expected, _depth = ref.cast(rays_of(PINHOLE), skip_classes={1})
    assert_labels_match(frame, expected, "geom filter with an exclusion")


# ---------------------------------------------------------------------------
# how the native render differs from MuJoCo's viewer
# ---------------------------------------------------------------------------


def test_the_offscreen_buffer_has_no_multisampling_and_the_model_keeps_its_setting(scene):
    model, _data = scene
    declared = int(model.vis.quality.offsamples)
    assert declared == 4   # MuJoCo's default: a viewer setting, not a camera one
    renderer = camera._create_renderer(model, 8, 8)
    try:
        assert int(renderer._mjr_context.offSamples) == 0
    finally:
        renderer.close()
    assert int(model.vis.quality.offsamples) == declared


def test_viewer_aids_are_never_drawn_into_a_camera():
    # A tendon over the floor, two site markers in front of the camera and a
    # rangefinder: viewer aids, which the browser scene does not draw either.
    xml = ref.SCENE_XML.replace(
        "</worldbody>",
        '<site name="a" pos="0.6 -0.2 0.45" size="0.03" rgba="1 0 1 1"/>'
        '<site name="b" pos="0.6 0.2 0.45" size="0.03" rgba="1 0 1 1"/>'
        "</worldbody>",
    ).replace(
        "</mujoco>",
        '<tendon><spatial name="string"><site site="a"/><site site="b"/></spatial></tendon>'
        '<sensor><rangefinder name="range" site="a"/></sensor></mujoco>',
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    try:
        frame = obs.camera_frames(model, data, dict(ref.MOUNT, **SEMANTIC, **PINHOLE, nodeId="cam"))[0]
        option = camera._camera_scene_option([])
        assert option.flags[mujoco.mjtVisFlag.mjVIS_TENDON] == 0
        assert option.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] == 0
        assert not any(option.sitegroup)
        expected, _depth = ref.cast(rays_of(PINHOLE))
        assert_labels_match(frame.reshape(48, 64), expected, "camera with viewer aids in the model")
    finally:
        obs.dispose_camera_renderers()


def test_a_rejected_projection_never_draws(scene):
    model, data = scene
    # The preset is read in the browser's order: a crop, a field of view, the
    # face size, the depth format of a depth camera, then the lens of the model.
    for extra, message in (
        ({"projection": "fisheye", "fov": 65}, "fov cannot be given: projection fisheye takes its field of view"),
        ({"projection": "fisheye"}, "projection fisheye needs projectionFaceSize"),
        ({"projection": "fisheye", "projectionFaceSize": 128}, "projection fisheye needs fisheyeFov"),
        ({"projection": "fisheye", "projectionFaceSize": 128, "fisheyeFov": 361}, "fisheyeFov must be in"),
    ):
        with pytest.raises(ValueError, match=message):
            obs.camera_frames(model, data, dict(ref.MOUNT, target="probe", width=64, height=48,
                                                outputMode="rgb", nodeId="cam", **extra))


# ---------------------------------------------------------------------------
# against the browser's own GPU frames, when its capture is at hand
# ---------------------------------------------------------------------------


def browser_capture():
    """The browser's real GPU output for this scene (an untracked capture of the engine repo)."""
    repository = os.environ.get("BOTLAB_ENGINE_REPO", "").strip()
    capture = Path(repository) / "tmp" / "camera-e2e" / "frames.npz" if repository else None
    return np.load(capture) if capture is not None and capture.is_file() else None


def test_direct_frames_agree_with_the_browser_capture(scene):
    """Same scene, same presets: native and browser may differ only on object
    edges, where the two rasterisers cover pixel centres differently."""
    capture = browser_capture()
    if capture is None:
        pytest.skip("browser camera capture not found (set BOTLAB_ENGINE_REPO to the engine repo)")
    for name, lens in (("pin_sem", PINHOLE), ("k_sem", CALIBRATED), ("koff_sem", OFF_AXIS)):
        (frame,) = render(scene, dict(SEMANTIC, **lens), node=name)
        browser = capture[name].reshape(frame.shape)
        away = ~(ref.edge_band(frame) | ref.edge_band(browser))
        assert not (frame[away] != browser[away]).any(), name
    for name, lens in (("pin_dep", PINHOLE), ("koff_dep", OFF_AXIS)):
        (frame,) = render(scene, dict(DEPTH, depthReadbackFormat="linear-float32", **lens), node=name)
        browser = capture[name].reshape(frame.shape)
        expected, _depth = ref.cast(rays_of(lens))
        away = ~ref.edge_band(expected)
        assert np.abs(frame[away] * 12.0 - browser[away] * 12.0).max() <= 0.006, name
