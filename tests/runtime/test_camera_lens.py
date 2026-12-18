"""Camera lens models and the ``projection`` preset fields.

Ports ``cameraObservationProjection.test.ts`` (which preset fields select
which render path, and every way they can contradict each other) and
``cameraWideGeometry.test.ts`` (pixel <-> ray geometry and the lookup every
output pixel reads).

The reference rays come from ``camera_reference`` — written from the lens
definitions, not from the package — and the cube-face layout is restated
here from its specification (major axis, u to the right, v up).
"""

import math

import numpy as np
import pytest

from botlab._runtime._observations import _camera_config as camera_config
from botlab._runtime._observations import _camera_projection as lens
from tests.runtime import camera_reference as ref

# rgb by default: it is the one output mode a resampled camera may read back as bytes.
SIZE = {"target": "1", "width": 64, "height": 32, "outputMode": "rgb"}
FLOAT_DEPTH = {"depthReadbackFormat": "linear-float32"}
DISTORTION = {"k1": -0.2, "k2": 0.01, "k3": 0, "p1": 0.001, "p2": -0.002}
# Barrel distortion whose image still covers a 64 x 48 frame calibrated at
# fx 45, fy 38, cx 25, cy 30 (the browser capture's preset).
COVERING_DISTORTION = {"k1": -0.2, "k2": 0.05, "k3": 0, "p1": 0.001, "p2": -0.002}
FISHEYE_DISTORTION = {"k1": -0.04, "k2": 0.01, "k3": 0.002, "k4": 0}
INTRINSICS = {"fx": 40, "fy": 35, "cx": 30, "cy": 20}
FISHEYE = {"projection": "fisheye", "fisheyeFov": 180, "projectionFaceSize": 128}
EQUIRECTANGULAR = {"projection": "equirectangular", "projectionFaceSize": 64}
ONLY_FOR_RESAMPLED = (
    "projectionFaceSize is only for a resampled camera: "
    "a non-pinhole projection, or a pinhole with distortion"
)

# Cube face layout: (normal, right, up) in camera axes; faces in +X, -X, +Y, -Y, +Z, -Z order.
FACES = (
    ((1, 0, 0), (0, 0, 1), (0, 1, 0)),
    ((-1, 0, 0), (0, 0, -1), (0, 1, 0)),
    ((0, 1, 0), (1, 0, 0), (0, 0, 1)),
    ((0, -1, 0), (1, 0, 0), (0, 0, -1)),
    ((0, 0, 1), (-1, 0, 0), (0, 1, 0)),
    ((0, 0, -1), (1, 0, 0), (0, 1, 0)),
)


def projection_of(node_data):
    return camera_config.read_camera_config({**SIZE, **node_data})["projection"]


def cube_face(direction):
    """(face, u, v) of a camera-frame direction by the cube-face definition."""
    direction = np.asarray(direction, dtype=np.float64)
    major = int(np.argmax(np.abs(direction)))
    face = major * 2 + (0 if direction[major] > 0 else 1)
    normal, right, up = (np.asarray(axis, dtype=np.float64) for axis in FACES[face])
    depth = float(direction @ normal)
    return face, 0.5 * (1 + direction @ right / depth), 0.5 * (1 + direction @ up / depth)


def close(actual, expected, tolerance=1e-9):
    return abs(float(actual) - float(expected)) <= tolerance


def random_directions(count, seed):
    rng = np.random.default_rng(seed)
    z = 1 - 2 * rng.random(count)
    angle = 2 * math.pi * rng.random(count)
    radius = np.sqrt(1 - z * z)
    return np.stack([radius * np.cos(angle), radius * np.sin(angle), z], -1)


# ---------------------------------------------------------------------------
# which preset fields select which render path (cameraObservationProjection.ts)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("node_data", [{}, {"projection": "pinhole"}, {"projection": None}])
def test_the_fov_pinhole_keeps_the_historical_path(node_data):
    config = camera_config.read_camera_config({**SIZE, **node_data})
    assert config["projection"] is None
    assert lens.camera_resamples(config) is False
    assert config["gimbal"] is None


def test_a_fisheye_and_a_panorama_are_resampled():
    assert projection_of(FISHEYE) == {
        "model": "fisheye",
        "lens": {"model": "fisheye", "lens": lens.create_fisheye_lens(180, lens.NO_FISHEYE_DISTORTION)},
        "resampled": True,
        "faceSize": 128,
    }
    distorted = projection_of({**FISHEYE, "fisheyeFov": 210, "fisheyeDistortion": FISHEYE_DISTORTION})
    assert (distorted["model"], distorted["resampled"], distorted["faceSize"]) == ("fisheye", True, 128)
    assert distorted["lens"]["lens"]["fovDeg"] == 210
    assert distorted["lens"]["lens"]["distortion"] == FISHEYE_DISTORTION
    assert projection_of(EQUIRECTANGULAR) == {
        "model": "equirectangular",
        "lens": {"model": "equirectangular"},
        "resampled": True,
        "faceSize": 64,
    }


def test_a_distorted_pinhole_from_its_field_of_view_or_from_intrinsics():
    from_fov = projection_of({
        "projection": "pinhole", "fov": 90, "distortion": DISTORTION, "projectionFaceSize": 64,
    })
    assert (from_fov["model"], from_fov["resampled"], from_fov["faceSize"]) == ("pinhole", True, 64)
    intrinsics = from_fov["lens"]["intrinsics"]
    # fy from the vertical field of view of the full sensor, square pixels, centred.
    assert intrinsics["fx"] == pytest.approx(16, abs=1e-12)
    assert intrinsics["fx"] == intrinsics["fy"]
    assert (intrinsics["cx"], intrinsics["cy"]) == (32.0, 16.0)
    assert intrinsics["distortion"] == DISTORTION

    calibrated = projection_of({
        "projection": "pinhole", **INTRINSICS, "distortion": DISTORTION, "projectionFaceSize": 64,
    })
    assert calibrated["lens"]["intrinsics"] == {**INTRINSICS, "distortion": DISTORTION}
    assert (calibrated["model"], calibrated["resampled"]) == ("pinhole", True)
    # Declaring the pinhole model is optional; the distortion alone selects the projector.
    alone = projection_of({"distortion": DISTORTION, "projectionFaceSize": 64})
    assert (alone["model"], alone["resampled"]) == ("pinhole", True)


def test_an_undistorted_intrinsics_pinhole_renders_directly():
    config = camera_config.read_camera_config({**SIZE, "projection": "pinhole", **INTRINSICS})
    assert config["projection"] == {
        "model": "pinhole",
        "lens": {
            "model": "pinhole",
            "intrinsics": {**INTRINSICS, "distortion": lens.NO_PINHOLE_DISTORTION},
        },
        "resampled": False,
        "faceSize": None,
    }
    assert lens.camera_resamples(config) is False


@pytest.mark.parametrize(
    "node_data, message",
    [
        ({"projection": "pinhole", "fisheyeFov": 180, "projectionFaceSize": 64},
         "fisheyeFov needs projection fisheye, not projection pinhole"),
        ({**EQUIRECTANGULAR, "fisheyeDistortion": {"k1": 0, "k2": 0, "k3": 0, "k4": 0}},
         "fisheyeDistortion needs projection fisheye, not projection equirectangular"),
        ({**FISHEYE, **INTRINSICS}, "fx needs projection pinhole, not projection fisheye"),
        ({**EQUIRECTANGULAR, "distortion": DISTORTION},
         "distortion needs projection pinhole, not projection equirectangular"),
        ({"projection": "cubemap"}, "projection must be pinhole, fisheye or equirectangular"),
        ({"fx": 40}, "fx, fy, cx and cy are given together (fx given)"),
        ({**INTRINSICS, "cy": None}, "fx, fy, cx and cy are given together (fx, fy, cx given)"),
        ({"projection": "fisheye"}, "projection fisheye needs projectionFaceSize"),
        ({"distortion": DISTORTION}, "a pinhole with distortion needs projectionFaceSize"),
        ({"projectionFaceSize": 64}, ONLY_FOR_RESAMPLED),
        ({**INTRINSICS, "projectionFaceSize": 64}, ONLY_FOR_RESAMPLED),
        ({**FISHEYE, "fov": 60},
         "fov cannot be given: projection fisheye takes its field of view from its model"),
        ({**EQUIRECTANGULAR, "fov": 60},
         "fov cannot be given: projection equirectangular takes its field of view from its model"),
        ({**FISHEYE, "horizontalFov": 120},
         "horizontalFov cannot be given: projection fisheye takes its field of view from its model"),
        ({**FISHEYE, "fullWidth": 128},
         "fullWidth cannot be given: projection fisheye resamples the whole sensor"),
        ({**FISHEYE, "fullHeight": 64},
         "fullHeight cannot be given: projection fisheye resamples the whole sensor"),
        ({"projection": "pinhole", "fov": 90, "distortion": DISTORTION, "projectionFaceSize": 64,
          "fullWidth": 128},
         "fullWidth cannot be given: a pinhole with distortion resamples the whole sensor"),
        ({"fov": 60, **INTRINSICS}, "fov cannot be given: fx, fy, cx and cy are the calibration"),
        ({"horizontalFov": 90, **INTRINSICS},
         "horizontalFov cannot be given: fx, fy, cx and cy are the calibration"),
        ({"fullWidth": 128, **INTRINSICS},
         "fullWidth cannot be given: fx, fy, cx and cy are the calibration"),
        ({"fullHeight": 64, **INTRINSICS},
         "fullHeight cannot be given: fx, fy, cx and cy are the calibration"),
        # The crop window is read first, and a resampled camera has no larger sensor to crop.
        ({"projection": "pinhole", "fov": 90, "distortion": DISTORTION, "projectionFaceSize": 64,
          "cropX": 2}, "cropX (2) + width (64) exceeds fullWidth (64)"),
        ({**FISHEYE, "projectionFaceSize": 0}, "projectionFaceSize must be a positive integer"),
        ({**FISHEYE, "projectionFaceSize": 64.5}, "projectionFaceSize must be a positive integer"),
        ({**FISHEYE, "fisheyeDistortion": {"k1": 0, "k2": 0, "k3": 0}},
         "fisheyeDistortion.k4 is required"),
        ({**FISHEYE, "fisheyeDistortion": {"k1": 0, "k2": 0, "k3": 0, "k4": 0, "k5": 1}},
         'fisheyeDistortion has unknown keys ["k5"]'),
        ({**FISHEYE, "fisheyeDistortion": [0, 0, 0, 0]}, "fisheyeDistortion must be a mapping"),
        ({"distortion": {"k1": "a", "k2": 0, "k3": 0, "p1": 0, "p2": 0}, "projectionFaceSize": 64},
         "distortion.k1 must be a finite number"),
        ({**FISHEYE, "fisheyeFov": "180"}, "fisheyeFov must be a finite number"),
    ],
)
def test_projection_fields_that_contradict_each_other(node_data, message):
    with pytest.raises(ValueError) as ctx:
        projection_of(node_data)
    assert str(ctx.value) == f"[CameraObservation] {message}"


@pytest.mark.parametrize(
    "node_data, message",
    [
        ({**FISHEYE, "fisheyeFov": 361}, "fisheyeFov must be in (0, 360] degrees, got 361"),
        ({"fx": 40, "fy": -35, "cx": 30, "cy": 20}, "fy must be greater than 0"),
        ({"fx": 0, "fy": 35, "cx": 30, "cy": 20}, "fx must be greater than 0"),
        ({**FISHEYE, "fisheyeDistortion": {"k1": -1, "k2": 0, "k3": 0, "k4": 0}},
         "fisheyeDistortion must be strictly increasing over the field of view: "
         "θd(θ) = θ·(1 + k1θ² + k2θ⁴ + k3θ⁶ + k4θ⁸) up to θ = 90 degrees"),
    ],
)
def test_lens_numbers_the_lens_itself_rejects(node_data, message):
    # These come from the lens model, whose errors carry the projector's tag.
    with pytest.raises(ValueError) as ctx:
        projection_of(node_data)
    assert str(ctx.value) == f"[CameraWideProjection] {message}"


def test_a_malformed_gimbal_is_reported_by_the_gimbal_reader():
    with pytest.raises(ValueError) as ctx:
        projection_of({"gimbal": {}})
    assert str(ctx.value) == "[CameraGimbal] gimbal needs pan or tilt"
    with pytest.raises(ValueError) as ctx:
        projection_of({"gimbal": {"tilt": {"parameter": "t", "range": [-1, 1]}}})
    assert str(ctx.value) == "[CameraGimbal] gimbal.tilt.maxRate must be a finite number (got undefined)"


def test_a_resampled_depth_camera_is_read_only_as_float_metres():
    for output_mode in ("depth", "rgbd"):
        for node_data in (FISHEYE, EQUIRECTANGULAR):
            with pytest.raises(ValueError) as ctx:
                camera_config.read_camera_config({**SIZE, "outputMode": output_mode, **node_data})
            assert str(ctx.value) == (
                "[CameraObservation] "
                f"outputMode {output_mode} with projection {node_data['projection']} "
                "needs depthReadbackFormat linear-float32"
            )
            assert camera_config.read_camera_config(
                {**SIZE, "outputMode": output_mode, **FLOAT_DEPTH, **node_data}
            )["projection"]["resampled"] is True
    # rgb, semantic and thermal frames are bytes either way.
    extras = {
        "rgb": {},
        "semantic": {"semanticClasses": [{"id": 1, "name": "robot", "geoms": ["torso"]}]},
        "thermal": {"thermalBackground": -5, "thermalAmbient": 20, "thermalSources": []},
    }
    for output_mode, extra in extras.items():
        config = camera_config.read_camera_config({**SIZE, "outputMode": output_mode, **FISHEYE, **extra})
        assert config["projection"]["resampled"] is True


def test_a_gimbal_sits_next_to_any_projection():
    gimbal = {"pan": {"parameter": "camera_pan", "range": [-170, 170], "maxRate": 120}, "stabilize": True}
    for node_data in ({}, FISHEYE, INTRINSICS):
        config = camera_config.read_camera_config({**SIZE, **node_data, "gimbal": gimbal})
        assert config["gimbal"] == {
            "pan": {"parameter": "camera_pan", "range": [-170.0, 170.0], "maxRate": 120.0},
            "tilt": None,
            "stabilize": True,
        }


def test_a_legacy_camera_keeps_every_number_it_had():
    config = camera_config.read_camera_config({"target": "1"})
    assert {key: config[key] for key in (
        "outputMode", "fov", "horizontalFov", "fullWidth", "fullHeight", "cropX", "cropY", "near", "far",
        "depthScale", "depthReadbackFormat", "projection", "gimbal", "semanticClasses", "thermal",
        "thermalDisplay", "excludeGeoms", "excludeBodies", "excludeBodyTrees",
    )} == {
        "outputMode": "rgbd", "fov": 60.0, "horizontalFov": None, "fullWidth": 64, "fullHeight": 64,
        "cropX": 0, "cropY": 0, "near": 0.02, "far": 10.0, "depthScale": 10.0,
        "depthReadbackFormat": "packed-rgba8", "projection": None, "gimbal": None, "semanticClasses": [],
        "thermal": None, "thermalDisplay": None, "excludeGeoms": [], "excludeBodies": [],
        "excludeBodyTrees": [],
    }


# ---------------------------------------------------------------------------
# fisheye geometry (cameraWideGeometry.ts)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fov", [0, -90, 361, math.nan, math.inf])
def test_fisheye_field_of_view_must_be_within_0_360(fov):
    with pytest.raises(ValueError, match="fisheyeFov"):
        lens.create_fisheye_lens(fov, lens.NO_FISHEYE_DISTORTION)


def test_fisheye_lens_extremes_and_coefficients():
    assert close(lens.create_fisheye_lens(360, lens.NO_FISHEYE_DISTORTION)["thetaMax"], math.pi, 1e-12)
    assert close(lens.create_fisheye_lens(180.5, lens.NO_FISHEYE_DISTORTION)["thetaMax"], 1.575, 1e-3)
    with pytest.raises(ValueError, match="fisheyeDistortion.k1"):
        lens.create_fisheye_lens(180, {"k1": math.nan, "k2": 0, "k3": 0, "k4": 0})
    with pytest.raises(ValueError, match="fisheyeDistortion.k4"):
        lens.create_fisheye_lens(180, {"k1": 0, "k2": 0, "k3": 0})


def test_a_distortion_radius_that_folds_anywhere_is_refused():
    barrel = {"k1": -1, "k2": 0, "k3": 0, "k4": 0}
    with pytest.raises(ValueError, match="strictly increasing"):
        lens.create_fisheye_lens(180, barrel)
    # The same lens is fine when the field stops before the fold (60 degrees).
    assert lens.create_fisheye_lens(60, barrel)["fovDeg"] == 60
    # A fold placed anywhere on a grid is caught, also where the slope only touches zero.
    for index in range(0, 401, 10):
        theta_fold = 0.02 + (index / 400) * 1.73
        with pytest.raises(ValueError, match="strictly increasing"):
            lens.create_fisheye_lens(210, {"k1": -1 / (3 * theta_fold * theta_fold), "k2": 0, "k3": 0, "k4": 0})
    # Higher orders: slope 1 - 2 theta^4 (k2 = -0.4) folds at theta = 0.841 rad (48 degrees).
    with pytest.raises(ValueError, match="strictly increasing"):
        lens.create_fisheye_lens(180, {"k1": 0, "k2": -0.4, "k3": 0, "k4": 0})
    lens.create_fisheye_lens(80, {"k1": 0, "k2": -0.4, "k3": 0, "k4": 0})
    # A lens that is monotonic over its field is accepted with any sign pattern.
    lens.create_fisheye_lens(195, {"k1": 0.2, "k2": -0.1, "k3": 0.03, "k4": -0.004})


def test_fisheye_inverts_its_distortion_over_the_whole_field():
    lens_210 = lens.create_fisheye_lens(210, FISHEYE_DISTORTION)
    thetas = np.linspace(0, lens_210["thetaMax"], 2001)
    np.testing.assert_allclose(
        lens.fisheye_angle_from_distorted(lens_210, lens.fisheye_distorted_angle(lens_210["distortion"], thetas)),
        thetas, atol=1e-12, rtol=0,
    )
    with pytest.raises(ValueError, match="outside"):
        lens.fisheye_angle_from_distorted(lens_210, [-0.1])
    with pytest.raises(ValueError, match="outside"):
        lens.fisheye_angle_from_distorted(lens_210, [lens_210["thetaDMax"] * 1.001])


@pytest.mark.parametrize(
    "fov_deg, coefficients", [(180, (0, 0, 0, 0)), (200, (-0.04, 0.01, 0.002, 0)), (360, (0, 0, 0, 0))]
)
def test_fisheye_pixel_directions_agree_with_the_independent_reference(fov_deg, coefficients):
    width = height = 65
    fisheye = lens.create_fisheye_lens(fov_deg, dict(zip(("k1", "k2", "k3", "k4"), coefficients, strict=True)))
    columns, rows = np.meshgrid(np.arange(width), np.arange(height))
    directions, valid = lens.fisheye_pixel_directions(fisheye, columns, rows, width, height)
    expected, inside = ref.fisheye_rays(width, height, fov_deg, coefficients)
    assert np.array_equal(valid, inside)
    np.testing.assert_allclose(directions[inside], expected[inside], atol=1e-9, rtol=0)
    assert np.allclose(np.linalg.norm(directions[inside], axis=-1), 1, atol=1e-12)
    # The circle centre looks down -Z; image right is +X and image up is +Y.
    np.testing.assert_allclose(directions[height // 2, width // 2], [0, 0, -1], atol=1e-12)
    assert np.all(np.sign(directions[inside][..., 0]) == np.sign(columns[inside] + 0.5 - width / 2))
    assert np.all(np.sign(directions[inside][..., 1]) == np.sign(height / 2 - rows[inside] - 0.5))


def test_a_wide_fisheye_looks_behind_the_camera_near_its_edge():
    wide = lens.create_fisheye_lens(210, lens.NO_FISHEYE_DISTORTION)
    direction, valid = lens.fisheye_pixel_directions(wide, np.array([64]), np.array([32]), 65, 65)
    assert valid.item() and direction[0, 2] > 0
    # Column 64 sits 32 px of the 32.5 px radius out: theta_d = (64 / 65) * 105 degrees.
    assert close(math.acos(np.clip(-direction[0, 2], -1, 1)), (64 / 65) * math.radians(105), 1e-9)


def test_fisheye_has_no_direction_outside_its_circle():
    fisheye = lens.create_fisheye_lens(180, lens.NO_FISHEYE_DISTORTION)
    # A 65 x 65 image has its circle centre on a pixel centre (32.5, 32.5).
    direction, valid = lens.fisheye_pixel_directions(fisheye, np.array([0, 64]), np.array([0, 32]), 65, 65)
    assert valid.tolist() == [False, True]   # the corner is outside, the edge of the circle axis is not
    # Column 64 sits 32 px of the 32.5 px radius out: 64/65 of the 90 degree half field.
    assert close(math.acos(np.clip(-direction[1, 2], -1, 1)), (64 / 65) * math.radians(90), 1e-9)


# ---------------------------------------------------------------------------
# equirectangular geometry
# ---------------------------------------------------------------------------


def test_panorama_puts_forward_at_the_image_centre_with_the_axes_on_the_image_axes():
    direction = lens.equirectangular_pixel_directions(*np.meshgrid(np.arange(8), np.arange(4)), 8, 4)
    longitude, latitude = math.pi / 8, -math.pi / 8  # pixel (4, 2)
    np.testing.assert_allclose(
        direction[2, 4],
        [math.sin(longitude) * math.cos(latitude), math.sin(latitude), -math.cos(longitude) * math.cos(latitude)],
        atol=1e-12,
    )
    # (3, 1): left of centre is camera left, the top of the image is up.
    assert direction[1, 3, 0] < 0 and direction[1, 3, 1] > 0 and direction[1, 3, 2] < 0
    # The right edge of the image looks backwards (+Z).
    assert direction[1, 7, 0] > 0 and direction[1, 7, 2] > 0
    np.testing.assert_allclose(direction, ref.equirect_rays(8, 4), atol=1e-12, rtol=0)


def test_panorama_round_trips_directions_through_pixels():
    expected = random_directions(500, 11)
    x, y = lens.equirectangular_direction_to_pixel(expected.T, 400, 200)
    direction = lens.equirectangular_pixel_directions(x, y, 400, 200)
    np.testing.assert_allclose(direction, expected, atol=1e-9, rtol=0)


# ---------------------------------------------------------------------------
# pinhole with Brown-Conrady distortion
# ---------------------------------------------------------------------------


def test_an_undistorted_pinhole_is_the_perspective_projection_of_its_calibration():
    width, height, fov = 320, 240, 60
    for intrinsics in (
        lens.pinhole_intrinsics_from_fov(width, height, fov, lens.NO_PINHOLE_DISTORTION),
        lens.create_pinhole_intrinsics(207.06, 173.37, 160, 120, lens.NO_PINHOLE_DISTORTION),
    ):
        columns, rows = np.meshgrid(np.arange(0, width, 29), np.arange(0, height, 23))
        direction = lens.pinhole_pixel_directions(intrinsics, columns, rows)
        # Project the ray with the pinhole definition; image rows are counted
        # from the top while the ray's y points up.
        px = intrinsics["fx"] * direction[..., 0] / -direction[..., 2] + intrinsics["cx"] - 0.5
        py = -intrinsics["fy"] * direction[..., 1] / -direction[..., 2] + intrinsics["cy"] - 0.5
        np.testing.assert_allclose(px, columns, atol=1e-9, rtol=0)
        np.testing.assert_allclose(py, rows, atol=1e-9, rtol=0)
    focal = height / 2 / math.tan(math.radians(fov) / 2)
    by_fov = lens.pinhole_intrinsics_from_fov(width, height, fov, lens.NO_PINHOLE_DISTORTION)
    assert (by_fov["fx"], by_fov["fy"], by_fov["cx"], by_fov["cy"]) == (focal, focal, width / 2, height / 2)


def test_an_undistorted_pinhole_matches_the_reference_and_the_aspect_rule():
    width, height, fov = 320, 240, 45
    intrinsics = lens.pinhole_intrinsics_from_fov(width, height, fov, lens.NO_PINHOLE_DISTORTION)
    columns, rows = np.meshgrid(np.arange(width), np.arange(height))
    np.testing.assert_allclose(
        lens.pinhole_pixel_directions(intrinsics, columns, rows),
        ref.fov_rays(width, height, fov), atol=1e-9, rtol=0,
    )
    # An independent horizontal field of view sets fx, the way the pose resolver overrides aspect.
    stretched = lens.pinhole_intrinsics_from_fov(
        width, height, fov, lens.NO_PINHOLE_DISTORTION, horizontal_fov_deg=80
    )
    assert stretched["fx"] == width / 2 / math.tan(math.radians(80) / 2)
    np.testing.assert_allclose(
        lens.pinhole_pixel_directions(stretched, columns, rows),
        ref.pinhole_rays(width, height, stretched["fx"], stretched["fy"], width / 2, height / 2),
        atol=1e-9, rtol=0,
    )


def test_pinhole_intrinsics_are_validated():
    with pytest.raises(ValueError, match="fx"):
        lens.create_pinhole_intrinsics(0, 100, 10, 10, lens.NO_PINHOLE_DISTORTION)
    with pytest.raises(ValueError, match="fy"):
        lens.create_pinhole_intrinsics(100, -1, 10, 10, lens.NO_PINHOLE_DISTORTION)
    with pytest.raises(ValueError, match="distortion.p1"):
        lens.create_pinhole_intrinsics(100, 100, 10, 10, {"k1": 0, "k2": 0, "k3": 0, "p1": math.nan, "p2": 0})
    with pytest.raises(ValueError, match="fov must be in"):
        lens.pinhole_intrinsics_from_fov(320, 240, 180, lens.NO_PINHOLE_DISTORTION)
    with pytest.raises(ValueError, match="horizontalFov must be in"):
        lens.pinhole_intrinsics_from_fov(320, 240, 60, lens.NO_PINHOLE_DISTORTION, horizontal_fov_deg=0)


def test_undistortion_inverts_the_forward_model_everywhere():
    intrinsics = lens.create_pinhole_intrinsics(300, 290, 150, 125, {
        "k1": -0.18, "k2": 0.04, "k3": -0.005, "p1": 0.0015, "p2": -0.0007,
    })
    rng = np.random.default_rng(23)
    xu = (rng.random(1000) * 2 - 1) * 0.7
    yu = (rng.random(1000) * 2 - 1) * 0.7
    xd, yd = lens.distort_pinhole_point(intrinsics["distortion"], xu, yu)
    # Pixel centres sit at +0.5, so add a half pixel after the forward model.
    rx, ry = lens.undistort_pinhole_pixel(
        intrinsics, xd * intrinsics["fx"] + intrinsics["cx"] - 0.5,
        yd * intrinsics["fy"] + intrinsics["cy"] - 0.5,
    )
    np.testing.assert_allclose(rx, xu, atol=1e-9, rtol=0)
    np.testing.assert_allclose(ry, yu, atol=1e-9, rtol=0)


def test_a_distorted_pinhole_matches_the_independent_reference():
    intrinsics = lens.create_pinhole_intrinsics(45, 38, 25, 30, COVERING_DISTORTION)
    columns, rows = np.meshgrid(np.arange(64), np.arange(48))
    expected = ref.brown_rays(64, 48, 45, 38, 25, 30, *COVERING_DISTORTION.values())
    np.testing.assert_allclose(
        lens.pinhole_pixel_directions(intrinsics, columns, rows), expected, atol=1e-9, rtol=0
    )


def test_a_pinhole_looks_down_its_axis_through_the_principal_point():
    intrinsics = lens.create_pinhole_intrinsics(200, 100, 160, 120, lens.NO_PINHOLE_DISTORTION)
    np.testing.assert_allclose(
        lens.pinhole_pixel_directions(intrinsics, np.array([159.5]), np.array([119.5]))[0],
        [0, 0, -1], atol=1e-12,
    )
    # One focal length (fx = 200, fy = 100) off the principal point: 45 degrees off the axis.
    assert close(lens.pinhole_pixel_directions(intrinsics, np.array([359.5]), np.array([119.5]))[0, 0], math.sqrt(0.5), 1e-12)
    assert close(lens.pinhole_pixel_directions(intrinsics, np.array([159.5]), np.array([19.5]))[0, 1], math.sqrt(0.5), 1e-12)


def test_undistortion_fails_loudly_when_the_iteration_does_not_converge():
    # radial = 1 - 100 r^2 flips sign inside the image: the fixed point oscillates.
    intrinsics = lens.create_pinhole_intrinsics(40, 40, 20, 20, {"k1": -100, "k2": 0, "k3": 0, "p1": 0, "p2": 0})
    with pytest.raises(ValueError, match=r"did not converge.*\(39, 20\)"):
        lens.undistort_pinhole_pixel(intrinsics, np.array([[39]]), np.array([[20]]))
    # A corner the lens model does not reach (a weak barrel field) fails the same way.
    intrinsics = lens.create_pinhole_intrinsics(45, 38, 25, 30, DISTORTION)
    with pytest.raises(ValueError, match=r"did not converge at pixel \(0, 0\)"):
        lens.undistort_pinhole_pixel(intrinsics, np.array([[0]]), np.array([[0]]))


# ---------------------------------------------------------------------------
# cube faces and the lookup (cameraWideGeometry.ts)
# ---------------------------------------------------------------------------


def test_axis_directions_land_on_the_face_centres():
    axes = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    for face, axis in enumerate(axes):
        found, u, v = (value[0] for value in lens.direction_to_cube_face(np.array([axis], dtype=np.float64)))
        assert (int(found), float(u), float(v)) == (face, 0.5, 0.5)
    assert int(lens.direction_to_cube_face(np.array([[0.1, -0.2, -0.9]]))[0][0]) == 5


def test_each_face_is_laid_out_like_the_camera_that_renders_it():
    def sample(direction):
        unit = np.asarray(direction, dtype=np.float64) / np.linalg.norm(direction)
        return tuple(float(value[0]) for value in lens.direction_to_cube_face(unit[None]))

    # Forward face: towards +X is right, towards +Y is up.
    assert sample([0.5, 0, -1])[0] == 5 and sample([0.5, 0, -1])[1] > 0.5
    assert close(sample([0.5, 0, -1])[2], 0.5, 0)
    assert close(sample([0, 0.5, -1])[1], 0.5, 0) and sample([0, 0.5, -1])[2] > 0.5
    # Right face (+X): right is +Z, up is +Y.
    assert sample([1, 0, 0.5])[0] == 0 and sample([1, 0, 0.5])[1] > 0.5
    assert sample([1, 0.5, 0])[2] > 0.5
    # Up face (+Y): looking up with the camera tilted back, right stays +X, up is +Z.
    assert sample([0.5, 1, 0])[0] == 2 and sample([0.5, 1, 0])[1] > 0.5
    assert sample([0, 1, 0.5])[2] > 0.5
    # Back face (+Z): turned round, right is -X.
    assert sample([-0.5, 0, 1])[0] == 4 and sample([-0.5, 0, 1])[1] > 0.5


def test_faces_follow_the_major_axis_and_reconstruct_every_direction():
    rays = random_directions(4000, 31)
    face, u, v = lens.direction_to_cube_face(rays)
    for index, (normal, right, up) in enumerate(FACES):
        chosen = face == index
        reconstructed = (
            np.asarray(normal) + (2 * u[chosen] - 1)[:, None] * np.asarray(right)
            + (2 * v[chosen] - 1)[:, None] * np.asarray(up)
        )
        np.testing.assert_allclose(
            reconstructed / np.linalg.norm(reconstructed, axis=-1, keepdims=True),
            rays[chosen], atol=1e-12, rtol=0,
        )
    assert np.all((u >= 0) & (u <= 1) & (v >= 0) & (v <= 1))
    with pytest.raises(ValueError, match="has no cube face"):
        lens.direction_to_cube_face(np.array([[0.0, 0.0, 0.0]]))


def assert_lookup_matches_the_definition(projection, width, height, face_size):
    """Every lookup entry is recomputed from the reference rays and the face definition."""
    lookup = lens.build_projection_lookup(projection, width, height, face_size)
    face_ids = [face["cubeFace"] for face in lookup["faces"]]
    assert face_ids == sorted(face_ids)
    if projection["model"] == "equirectangular":
        rays, inside = ref.equirect_rays(width, height), np.ones((height, width), dtype=bool)
    else:
        model = projection["lens"]
        rays, inside = ref.fisheye_rays(
            width, height, model["fovDeg"], tuple(model["distortion"][key] for key in ("k1", "k2", "k3", "k4"))
        )
    inset = 0.5 / face_size
    invalid = 0
    for row in range(height):
        for column in range(width):
            if not inside[row, column]:
                assert lookup["slot"][row, column] == -1
                invalid += 1
                continue
            face, u, v = cube_face(rays[row, column])
            assert lookup["slot"][row, column] == face_ids.index(face)
            assert close(lookup["u"][row, column], min(max(u, inset), 1 - inset), 1e-6)
            assert close(lookup["v"][row, column], min(max(v, inset), 1 - inset), 1e-6)
    assert lookup["invalidPixelCount"] == invalid
    return lookup


@pytest.mark.parametrize(
    "projection, size, face_size",
    [
        ({"model": "fisheye", "lens": lens.create_fisheye_lens(180, lens.NO_FISHEYE_DISTORTION)}, (16, 16), 5),
        ({"model": "fisheye", "lens": lens.create_fisheye_lens(360, lens.NO_FISHEYE_DISTORTION)}, (24, 24), 5),
        ({"model": "equirectangular"}, (8, 4), 64),
    ],
)
def test_lookup_matches_an_independent_recomputation(projection, size, face_size):
    assert_lookup_matches_the_definition(projection, *size, face_size)


def test_lookup_renders_only_the_faces_a_pixel_looks_at():
    def fisheye(fov_deg):
        return {"model": "fisheye", "lens": lens.create_fisheye_lens(fov_deg, lens.NO_FISHEYE_DISTORTION)}

    assert [face["cubeFace"] for face in lens.build_projection_lookup(fisheye(90), 16, 16, 4)["faces"]] == [5]
    assert [face["cubeFace"] for face in lens.build_projection_lookup(fisheye(180), 24, 24, 4)["faces"]] == [
        0, 1, 2, 3, 5,
    ]
    full = lens.build_projection_lookup(fisheye(360), 24, 24, 4)
    assert [face["cubeFace"] for face in full["faces"]] == [0, 1, 2, 3, 4, 5]
    # A 360 degree fisheye is still a circle: the image corners stay outside it.
    assert full["invalidPixelCount"] > 0


def test_cube_faces_are_90_degree_squares_of_the_face_size():
    lookup = lens.build_projection_lookup({"model": "equirectangular"}, 8, 4, 64)
    assert len(lookup["faces"]) == 6
    for face in lookup["faces"]:
        assert face == {
            "cubeFace": face["cubeFace"], "tanHalfX": 1.0, "tanHalfY": 1.0, "width": 64, "height": 64,
        }
    assert lookup["invalidPixelCount"] == 0


def test_lookup_marks_the_pixels_outside_the_fisheye_circle():
    lookup = lens.build_projection_lookup(
        {"model": "fisheye", "lens": lens.create_fisheye_lens(180, lens.NO_FISHEYE_DISTORTION)}, 16, 16, 4
    )
    _, inside = ref.fisheye_rays(16, 16, 180)
    # Row 0 of the arrays is the top image row, whose corners lie outside the circle.
    assert (lookup["slot"] < 0).tolist() == (~inside).tolist()
    assert lookup["invalidPixelCount"] == int((~inside).sum()) > 0
    assert lookup["slot"][0, 0] == -1


def test_lookup_stores_the_top_image_row_first():
    lookup = lens.build_projection_lookup({"model": "equirectangular"}, 8, 4, 8)

    def face_of(row):
        return lookup["faces"][lookup["slot"][row, 0]]["cubeFace"]

    assert face_of(0) == 2   # the top row looks up
    assert face_of(3) == 3   # the bottom row looks down
    rays = ref.equirect_rays(8, 4)
    assert [face_of(row) for row in range(4)] == [cube_face(rays[row, 0])[0] for row in range(4)]


def test_a_pinhole_gets_one_face_covering_the_frustum_of_its_undistorted_pixels():
    width, height, face_size = 24, 18, 5
    coefficients = {"k1": -0.15, "k2": 0.03, "k3": 0, "p1": 0.002, "p2": -0.001}
    intrinsics = lens.create_pinhole_intrinsics(20, 19, 11, 8, coefficients)
    lookup = lens.build_projection_lookup({"model": "pinhole", "intrinsics": intrinsics}, width, height, face_size)
    (face,) = lookup["faces"]
    rays = ref.brown_rays(width, height, 20, 19, 11, 8, *coefficients.values())
    undistorted_x = rays[..., 0] / -rays[..., 2]
    undistorted_y = -rays[..., 1] / -rays[..., 2]
    assert face["cubeFace"] == -1
    # The source face takes its size from the preset, not from the 24 x 18 output.
    assert (face["width"], face["height"]) == (face_size, face_size)
    assert close(face["tanHalfX"], np.abs(undistorted_x).max(), 1e-12)
    assert close(face["tanHalfY"], np.abs(undistorted_y).max(), 1e-12)
    assert lookup["invalidPixelCount"] == 0
    inset = 0.5 / face_size
    np.testing.assert_allclose(
        lookup["u"], np.clip(0.5 * (1 + undistorted_x / face["tanHalfX"]), inset, 1 - inset),
        atol=1e-6, rtol=0,
    )
    # Undistorted y points down the image while the face's v points up: no upside-down frame.
    np.testing.assert_allclose(
        lookup["v"], np.clip(0.5 * (1 - undistorted_y / face["tanHalfY"]), inset, 1 - inset),
        atol=1e-6, rtol=0,
    )
    # A larger face samples the same frustum more finely: the same bounding half tangents.
    fine = lens.build_projection_lookup({"model": "pinhole", "intrinsics": intrinsics}, width, height, 48)
    assert (fine["faces"][0]["tanHalfX"], fine["faces"][0]["tanHalfY"]) == (face["tanHalfX"], face["tanHalfY"])
    # An undistorted pinhole with square pixels is bounded by its outermost pixel centres.
    square = lens.build_projection_lookup(
        {"model": "pinhole", "intrinsics": lens.pinhole_intrinsics_from_fov(32, 32, 90, lens.NO_PINHOLE_DISTORTION)},
        32, 32, 4,
    )
    assert close(square["faces"][0]["tanHalfX"], 15.5 / 16, 1e-12)
    assert close(square["faces"][0]["tanHalfY"], 15.5 / 16, 1e-12)


@pytest.mark.parametrize("size", [(0, 4, 4), (4, 2.5, 4), (4, 4, 0), (4, 4, -1), (4, 4, 2.5)])
def test_lookup_validates_the_frame_and_face_sizes(size):
    with pytest.raises(ValueError, match="must be a positive integer"):
        lens.build_projection_lookup({"model": "equirectangular"}, *size)
