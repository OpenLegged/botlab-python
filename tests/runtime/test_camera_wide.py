"""Rendered fisheye, equirectangular and distorted-pinhole cameras against an
independent analytic ray cast.

The wide cameras are resampled from coarse source faces (the browser's
projector), so depth carries a sampling error the direct pinhole has not: it
is held to the error budget the browser's own GPU capture shows against the
same ray cast (p99 0.15 m, max 0.30 m away from object edges), while labels
must still be exact away from the edges. Needs MuJoCo offscreen rendering
(``MUJOCO_GL=egl``); skipped, with the reason, where none can be opened.
"""

import mujoco
import numpy as np
import pytest

from botlab._runtime import _observations as obs
from botlab._runtime._observations import _camera as camera
from tests.runtime import camera_reference as ref
from tests.runtime.test_camera_render import (
    DEPTH,
    SEMANTIC,
    THERMAL,
    assert_labels_match,
    browser_capture,
    render,
)

FISHEYE = {"width": 64, "height": 64, "projection": "fisheye", "fisheyeFov": 200, "projectionFaceSize": 128}
FISHEYE_DISTORTION = {"k1": -0.04, "k2": 0.01, "k3": 0.002, "k4": 0}
PANORAMA = {"width": 96, "height": 48, "projection": "equirectangular", "projectionFaceSize": 128}
BROWN = {"k1": -0.2, "k2": 0.05, "k3": 0, "p1": 0.001, "p2": -0.002}
DISTORTED = {"width": 64, "height": 48, "fx": 45, "fy": 38, "cx": 25, "cy": 30, "distortion": BROWN,
             "projectionFaceSize": 256}

# The browser capture's resampled depth against the ray cast: p99 0.104 m, max 0.242 m.
RESAMPLED_DEPTH_P99 = 0.15
RESAMPLED_DEPTH_MAX = 0.30

# (preset, rays, whether depth is the range along the ray)
CASES = {
    "fisheye": (FISHEYE, lambda: ref.fisheye_rays(64, 64, 200), True),
    "fisheye_distorted": (dict(FISHEYE, fisheyeDistortion=FISHEYE_DISTORTION),
                          lambda: ref.fisheye_rays(64, 64, 200, tuple(FISHEYE_DISTORTION.values())), True),
    "panorama": (PANORAMA, lambda: (ref.equirect_rays(96, 48), np.ones((48, 96), dtype=bool)), True),
    "distorted_pinhole": (
        DISTORTED,
        lambda: (ref.brown_rays(64, 48, 45, 38, 25, 30, *BROWN.values()), np.ones((48, 64), dtype=bool)),
        False,
    ),
}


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


def expected_of(case):
    preset, rays_of, by_distance = CASES[case]
    rays, inside = rays_of()
    label, depth = ref.cast(rays, distance=by_distance)
    outside = ~inside
    label[outside] = 0
    depth[outside] = 12.0
    return preset, label, depth, outside


# ---------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", list(CASES))
def test_semantic_frame_is_the_ray_cast(scene, case):
    preset, expected, _depth, outside = expected_of(case)
    (frame,) = render(scene, dict(SEMANTIC, **preset), node=case)
    assert_labels_match(frame, expected, case)
    # Pixels without a direction carry label id 0, like anything that hits nothing.
    assert not frame[outside].any()
    assert frame.shape == (preset["height"], preset["width"])


def test_a_panorama_sees_the_robot_it_is_mounted_on_all_round(scene):
    (frame,) = render(scene, dict(SEMANTIC, **PANORAMA), node="panorama")
    assert ref.ROBOT_CLASS in frame
    # Image centre is the camera's forward axis: the green marker is straight ahead.
    assert frame[24, 48] == 1
    # The top of the image looks up at the sky, the bottom straight down at the
    # base plate the camera is mounted over (the image is not flipped).
    assert not frame[0].any() and frame[-1, 48] == ref.ROBOT_CLASS


def test_a_distorted_pinhole_is_not_upside_down(scene):
    (frame,) = render(scene, dict(SEMANTIC, **DISTORTED), node="distorted_pinhole")
    _preset, expected, _depth, _outside = expected_of("distorted_pinhole")
    assert_labels_match(frame, expected, "distorted pinhole")
    sky = np.argwhere(frame == 0)
    floor = np.argwhere(frame == 4)
    assert sky[:, 0].mean() < floor[:, 0].mean()      # sky above the floor in image rows
    red = np.argwhere(frame == 2)
    blue = np.argwhere(frame == 3)
    assert red[:, 1].mean() < blue[:, 1].mean()       # red to the left of blue in image columns


def test_thermal_outside_the_fisheye_circle_is_the_background(scene):
    (frame,) = render(scene, dict(THERMAL, **FISHEYE), node="thermal_fisheye")
    _preset, expected, _depth, outside = expected_of("fisheye")
    temperatures = np.select(
        [expected == 0, expected == 2, expected == ref.ROBOT_CLASS],
        [ref.THERMAL["thermalBackground"], 75.0, 36.5], default=ref.THERMAL["thermalAmbient"],
    )
    assert_labels_match(frame, temperatures, "thermal fisheye")
    assert (frame[outside] == ref.THERMAL["thermalBackground"]).all()
    assert set(np.unique(frame)) <= {-20.0, 22.0, 36.5, 75.0}


# ---------------------------------------------------------------------------
# depth
# ---------------------------------------------------------------------------


def assert_depth_within_browser_budget(metres, expected, label, what):
    errors = ref.interior_errors(metres, expected, label)
    assert np.median(errors) <= 0.002, what
    assert np.percentile(errors, 99) <= RESAMPLED_DEPTH_P99, what
    assert errors.max() <= RESAMPLED_DEPTH_MAX, what


@pytest.mark.parametrize("case", list(CASES))
def test_depth_is_the_ray_cast_within_the_browser_budget(scene, case):
    preset, _label, expected_depth, outside = expected_of(case)
    (frame,) = render(scene, dict(DEPTH, depthReadbackFormat="linear-float32", **preset), node=case)
    assert frame.dtype == np.float32
    metres = frame * DEPTH["depthScale"]
    assert_depth_within_browser_budget(metres, expected_depth, _label, case)
    # Outside the fisheye circle the depth is the far plane, whatever the source faces show.
    assert (frame[outside] == 1.0).all()


def test_a_fisheye_depth_is_the_range_along_the_ray_and_a_pinhole_keeps_z(scene):
    # Near the bottom of a 200 degree fisheye the floor is seen at a steep
    # angle: there the range along the ray is far shorter than a view-Z reading.
    _preset, label, expected_depth, _outside = expected_of("fisheye")
    (fisheye,) = render(scene, dict(DEPTH, depthReadbackFormat="linear-float32", **FISHEYE), node="f")
    column = 32
    row = int(np.flatnonzero(label[:, column] == 4)[-2])   # the last floor pixels but one
    metres = fisheye[row, column] * 12.0
    assert abs(metres - expected_depth[row, column]) <= RESAMPLED_DEPTH_MAX
    ray = ref.fisheye_rays(64, 64, 200)[0][row, column]
    view_z = metres * (-ray[2])
    assert metres > 1.5 * view_z      # a steep ray: range and view-Z differ a lot

    # The distorted pinhole publishes view-Z: the green marker's front face is
    # a wall 1.62 m ahead of the camera, so every pixel on it reads 1.62 m.
    (pinhole,) = render(scene, dict(DEPTH, depthReadbackFormat="linear-float32", **DISTORTED), node="d")
    green = np.argwhere(expected_of("distorted_pinhole")[1] == 1)
    face = pinhole[green[:, 0], green[:, 1]]
    np.testing.assert_allclose(face * 12.0, 1.62, atol=RESAMPLED_DEPTH_MAX)


# ---------------------------------------------------------------------------
# colour and the rgbd pair
# ---------------------------------------------------------------------------


def test_rgb_outside_the_fisheye_circle_is_black_and_rgbd_pairs_the_channels(scene):
    rgb, depth = render(scene, dict(outputMode="rgbd", depthReadbackFormat="linear-float32", **FISHEYE), node="rgbd")
    _preset, _label, _depth, outside = expected_of("fisheye")
    assert rgb.shape == (64, 64, 3) and depth.shape == (64, 64)
    assert rgb.dtype == np.float32 and 0.0 <= rgb.min() and rgb.max() <= 1.0
    assert not rgb[outside].any()
    assert rgb[~outside].max() > 0.2                 # the scene is in the circle
    assert (depth[outside] == 1.0).all()


def test_a_fisheye_rgb_keeps_the_scene_upright(scene):
    (rgb,) = render(scene, dict(outputMode="rgb", **FISHEYE), node="rgb")
    outside = expected_of("fisheye")[3]
    # The green marker is straight ahead: it spans about 4.5 px around the circle centre.
    centre = rgb[30:34, 30:34]
    assert (centre[..., 1] > centre[..., 0] + 0.1).mean() >= 0.5
    # The sky renders black and the floor does not: the lower part of the circle
    # is the lit one, the upper part (above the markers, rows < 20) is sky.
    rows = np.arange(64)[:, None]
    brightness = rgb.mean(axis=-1)
    upper = brightness[(~outside) & (rows < 20)]
    lower = brightness[(~outside) & (rows > 40)]
    assert len(upper) > 500 and not upper.any()
    assert len(lower) > 500 and lower.mean() > 0.2


# ---------------------------------------------------------------------------
# the depth chain on a resampled frame
# ---------------------------------------------------------------------------


def test_the_depth_chain_runs_on_resampled_frames(scene):
    model, data = scene
    spec = dict(ref.MOUNT, **DEPTH, depthReadbackFormat="linear-float32", **PANORAMA,
                depthGaussianKernelSize=5, depthGaussianSigma=1.2, depthNoiseStd=0.02, nodeId="chain")
    obs.reset_camera_observation_state()
    first = obs.camera_frames(model, data, spec)[0]
    second = obs.camera_frames(model, data, spec)[0]
    assert not np.array_equal(first, second)        # the noise stream advances per frame
    obs.reset_camera_observation_state()
    assert np.array_equal(obs.camera_frames(model, data, spec)[0], first)
    assert first.min() >= 0.0 and first.max() <= 1.0


# ---------------------------------------------------------------------------
# exclusions, the projector cache and its limits
# ---------------------------------------------------------------------------


def test_exclusions_reach_a_resampled_camera(scene):
    (frame,) = render(scene, dict(SEMANTIC, **PANORAMA, excludeBodyTrees=["base"]), node="excl")
    expected = expected_of("panorama")[1]
    cleared, _depth = ref.cast(ref.equirect_rays(96, 48), distance=True, skip_classes={ref.ROBOT_CLASS})
    assert ref.ROBOT_CLASS in expected and ref.ROBOT_CLASS not in cleared
    assert_labels_match(frame, cleared, "panorama with the robot tree excluded")


def test_the_lookup_is_built_once_per_node_and_preset(scene):
    model, data = scene
    spec = dict(ref.MOUNT, **SEMANTIC, **PANORAMA, nodeId="lookup")
    obs.camera_frames(model, data, spec)
    first = camera._camera_projectors["lookup"]
    obs.camera_frames(model, data, spec)
    assert camera._camera_projectors["lookup"] is first
    assert [face["width"] for face in first["lookup"]["faces"]] == [128] * 6
    # Another projection on the same node builds a new lookup ...
    obs.camera_frames(model, data, dict(spec, **FISHEYE))
    second = camera._camera_projectors["lookup"]
    assert second is not first and second["lookup"] is not first["lookup"]
    # ... and a preset that cannot be built leaves the previous one in place.
    with pytest.raises(ValueError, match="Brown-Conrady undistortion did not converge"):
        obs.camera_frames(model, data, dict(
            ref.MOUNT, **SEMANTIC, nodeId="lookup",
            **dict(DISTORTED, distortion={"k1": -0.2, "k2": 0.01, "k3": 0, "p1": 0.001, "p2": -0.002}),
        ))
    assert camera._camera_projectors["lookup"] is second
    # The face size is the preset's word: every face is rendered at that size.
    obs.camera_frames(model, data, dict(spec, projectionFaceSize=16))
    assert {face["width"] for face in camera._camera_projectors["lookup"]["lookup"]["faces"]} == {16}


@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
def test_an_image_beyond_the_offscreen_buffer_fails_with_mujocos_own_reason(scene):
    """The size limit of MuJoCo's offscreen framebuffer (640 x 480 by default)
    is reported as the preset problem it is, not as a missing GL context, and
    leaves neither a half-built renderer nor the model's settings behind."""
    model, data = scene
    width = int(model.vis.global_.offwidth)
    height = int(model.vis.global_.offheight)
    with pytest.raises(ValueError, match=(
        rf"\[CameraObservation\] Image width {width + 1} > framebuffer width {width}\. "
        r"Either reduce the image width or specify a larger offscreen framebuffer"
    )):
        obs.camera_frames(model, data, dict(ref.MOUNT, **SEMANTIC, nodeId="too-big",
                                            **dict(PANORAMA, projectionFaceSize=width + 1)))
    # The same for a plain camera whose full sensor does not fit.
    with pytest.raises(ValueError, match=rf"Image height {height + 1} > framebuffer height {height}"):
        obs.camera_frames(model, data, dict(ref.MOUNT, **SEMANTIC, nodeId="too-tall",
                                            width=8, height=height + 1))
    assert int(model.vis.quality.offsamples) == 4
    # Nothing broken was cached: a fitting camera still renders.
    (frame,) = render(scene, dict(SEMANTIC, **dict(PANORAMA, projectionFaceSize=16)), node="fits")
    assert frame.shape == (48, 96)


# ---------------------------------------------------------------------------
# against the browser's own GPU frames, when its capture is at hand
# ---------------------------------------------------------------------------


def test_resampled_frames_agree_with_the_browser_capture(scene):
    """The browser's real GPU output (an untracked capture of the engine repo):
    the same labels away from the edges, the same depth within a couple of
    millimetres where both are away from object edges."""
    capture = browser_capture()
    if capture is None:
        pytest.skip("browser camera capture not found (set BOTLAB_ENGINE_REPO to the engine repo)")
    # Case -> (label frame, depth frame) of the capture; the distorted fisheye was
    # only captured as labels.
    keys = {
        "fisheye": ("fish_sem", "fish_dep"),
        "fisheye_distorted": ("fishd_sem", None),
        "panorama": ("pano_sem", "pano_dep"),
        "distorted_pinhole": ("dist_sem", "dist_dep"),
    }
    for case, (preset, _rays, _distance) in CASES.items():
        label_key, depth_key = keys[case]
        (frame,) = render(scene, dict(SEMANTIC, **preset), node=case)
        browser = capture[label_key].reshape(frame.shape)
        away = ~(ref.edge_band(frame) | ref.edge_band(browser))
        assert not (frame[away] != browser[away]).any(), case
        if depth_key is None:
            continue
        (depth,) = render(scene, dict(DEPTH, depthReadbackFormat="linear-float32", **preset), node=case)
        browser_depth = capture[depth_key].reshape(depth.shape)
        label = expected_of(case)[1]
        away = ~_band(label, 2)       # resampled edges are coarser than a pixel
        assert np.abs(depth[away] - browser_depth[away]).max() * 12.0 <= 0.01, case


def _band(label, width):
    """Pixels within ``width`` of a label change."""
    band = np.zeros(label.shape, dtype=bool)
    for row in range(-width, width + 1):
        for column in range(-width, width + 1):
            band |= np.roll(label, (row, column), (0, 1)) != label
    return band
