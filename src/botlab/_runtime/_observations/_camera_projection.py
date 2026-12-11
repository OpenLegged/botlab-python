"""Lens geometry of the wide camera projections (cameraWideGeometry.ts +
cameraObservationProjection.ts mirrors).

Pure pixel <-> ray geometry, no renderer: the resampling camera
(``_camera_wide.py``) and its tests share these functions, and the lookup
each output pixel reads from is computed here, once per configuration.

Camera frame is the three.js camera convention: the camera looks down -Z, +Y
is up, +X is right. Image pixels are addressed top-down like the published
frames: ``x`` is the column counted from the left, ``y`` the row counted from
the top, and the centre of pixel (x, y) sits at (x + 0.5, y + 0.5).

``projection`` in a camera config is ``None`` for the historical pinhole
calibrated by ``fov`` alone, which renders straight through the perspective
camera. A pinhole with ``fx/fy/cx/cy`` and no distortion also renders
directly, through an off-axis frustum. Everything else (fisheye,
equirectangular, a pinhole with Brown-Conrady ``distortion``) is resampled
through the source faces built here.
"""

import math

import numpy as np

from ._camera_labels import _is_number, _is_written, js_number, js_string_array
from ._values import _error

ERROR_PREFIX = "CameraWideProjection"

PROJECTION_MODELS = ("pinhole", "fisheye", "equirectangular")
INTRINSIC_FIELDS = ("fx", "fy", "cx", "cy")
CROP_FIELDS = ("fullWidth", "fullHeight", "cropX", "cropY")
FISHEYE_KEYS = ("k1", "k2", "k3", "k4")
PINHOLE_KEYS = ("k1", "k2", "k3", "p1", "p2")

NO_FISHEYE_DISTORTION = {"k1": 0.0, "k2": 0.0, "k3": 0.0, "k4": 0.0}
NO_PINHOLE_DISTORTION = {"k1": 0.0, "k2": 0.0, "k3": 0.0, "p1": 0.0, "p2": 0.0}


def _require_finite(value, label):
    if not _is_number(value) or not math.isfinite(float(value)):
        raise _error(ERROR_PREFIX, f"{label} must be a finite number")
    return float(value)


def _require_positive_integer(value, label):
    if (
        not _is_number(value)
        or not float(value).is_integer()
        or float(value) <= 0
    ):
        raise _error(ERROR_PREFIX, f"{label} must be a positive integer")
    return int(value)


def _deg_to_rad(degrees):
    return (degrees * math.pi) / 180


# ------------------------------------------------------------------------------------------------
# Fisheye: equidistant r = f*theta with a Kannala-Brandt polynomial on theta.
# ------------------------------------------------------------------------------------------------


def fisheye_distorted_angle(distortion, theta):
    """theta_d(theta): the distorted angle a direction ``theta`` off the axis lands at."""
    k1, k2, k3, k4 = (distortion[key] for key in FISHEYE_KEYS)
    s = theta * theta
    return theta * (1 + s * (k1 + s * (k2 + s * (k3 + s * k4))))


def _fisheye_slope(distortion, s):
    """d theta_d / d theta as a polynomial in s = theta^2."""
    k1, k2, k3, k4 = (distortion[key] for key in FISHEYE_KEYS)
    return 1 + s * (3 * k1 + s * (5 * k2 + s * (7 * k3 + s * 9 * k4)))


def _fisheye_radius_is_strictly_increasing(distortion, theta_max):
    """True only when d theta_d/d theta > 0 can be proven on [0, theta_max].

    The slope sampled at a point, together with a Lipschitz bound of its
    derivative, certifies the interval around it; intervals that stay
    uncertain (slope touching zero, absurd coefficients) are not monotonic.
    """
    k1, k2, k3, k4 = (distortion[key] for key in FISHEYE_KEYS)
    s_max = theta_max * theta_max
    s_max2 = s_max * s_max
    # |d/ds (d theta_d/d theta)| stays below this bound on [0, s_max].
    lipschitz = (
        3 * abs(k1) + 10 * abs(k2) * s_max + 21 * abs(k3) * s_max2
        + 36 * abs(k4) * s_max2 * s_max
    )

    def certified(s0, s1, depth):
        middle = (s0 + s1) / 2
        slope = _fisheye_slope(distortion, middle)
        if not slope > 0:
            return False
        # The slope cannot drop below `slope - lipschitz * halfWidth` inside the interval.
        if slope - (lipschitz * (s1 - s0)) / 4 > 0:
            return True
        if depth == 0:
            return False
        return certified(s0, middle, depth - 1) and certified(middle, s1, depth - 1)

    segments = 16
    for index in range(segments):
        low = (s_max * index) / segments
        high = (s_max * (index + 1)) / segments
        if not certified(low, high, 50):
            return False
    return True


def create_fisheye_lens(fov_deg, distortion):
    """The image is a circle of diameter ``width`` centred on the image, so the circle edge is
    ``fov_deg / 2`` off the optical axis. ``fov_deg`` may exceed 180 (up to 360).

    Raises when the distortion radius is not strictly increasing over the field of view.
    """
    fov_deg = _require_finite(fov_deg, "fisheyeFov")
    if fov_deg <= 0 or fov_deg > 360:
        raise _error(
            ERROR_PREFIX, f"fisheyeFov must be in (0, 360] degrees, got {js_number(fov_deg)}"
        )
    for key in FISHEYE_KEYS:
        _require_finite(distortion.get(key), f"fisheyeDistortion.{key}")

    theta_max = _deg_to_rad(fov_deg) / 2
    # Checked first: a radius that is not increasing off zero cannot stay positive either.
    if not _fisheye_radius_is_strictly_increasing(distortion, theta_max):
        raise _error(
            ERROR_PREFIX,
            "fisheyeDistortion must be strictly increasing over the field of view: "
            + "θd(θ) = θ·(1 + k1θ² + k2θ⁴ + k3θ⁶ + k4θ⁸) up to θ = "
            + f"{js_number(fov_deg / 2)} degrees",
        )
    theta_d_max = fisheye_distorted_angle(distortion, theta_max)
    return {
        "fovDeg": fov_deg,
        "distortion": {key: float(distortion[key]) for key in FISHEYE_KEYS},
        "thetaMax": theta_max,
        "thetaDMax": theta_d_max,
    }


def fisheye_angle_from_distorted(lens, theta_d):
    """Inverse of ``fisheye_distorted_angle`` for an array of distorted angles.

    Newton on a bracketed interval: the radius is strictly increasing, so a
    step that leaves the bracket falls back to bisection and the iteration
    cannot escape. Raises outside [0, thetaDMax] or when the solve fails.
    """
    values = np.asarray(theta_d, dtype=np.float64)
    theta_max, theta_d_max = lens["thetaMax"], lens["thetaDMax"]
    outside = ~np.isfinite(values) | (values < 0) | (values > theta_d_max)
    if outside.any():
        first = int(np.argmax(outside.reshape(-1)))
        raise _error(
            ERROR_PREFIX,
            f"fisheye distorted angle {js_number(float(values.reshape(-1)[first]))} "
            f"is outside [0, {js_number(theta_d_max)}]",
        )
    tolerance = 1e-15 * max(1, theta_max)
    low = np.zeros(values.shape, dtype=np.float64)
    high = np.full(values.shape, theta_max, dtype=np.float64)
    theta = (values * theta_max) / theta_d_max
    running = np.ones(values.shape, dtype=bool)
    for _ in range(64):
        value = fisheye_distorted_angle(lens["distortion"], theta) - values
        high = np.where(running & (value > 0), theta, high)
        low = np.where(running & ~(value > 0), theta, low)
        slope = _fisheye_slope(lens["distortion"], theta * theta)
        with np.errstate(divide="ignore", invalid="ignore"):
            newton = theta - value / slope
        step = np.where(slope > 0, newton, np.nan)
        inside = running & (step > low) & (step < high)
        step = np.where(inside, step, (low + high) / 2)
        settled = running & (np.abs(step - theta) <= tolerance)
        theta = np.where(running, step, theta)
        running = running & ~settled
        if not running.any():
            break
    residual = np.abs(fisheye_distorted_angle(lens["distortion"], theta) - values)
    if not np.all(residual <= 1e-12 * max(1, theta_d_max)):
        worst = int(np.argmax(residual))
        raise _error(
            ERROR_PREFIX,
            "fisheyeDistortion inversion did not converge at θd = "
            f"{js_number(float(values.reshape(-1)[worst]))}",
        )
    return theta


def fisheye_normalized_radius(x, y, width, height):
    """Distance from the fisheye circle centre as a fraction of the image width (edge = 0.5)."""
    return math.hypot(x + 0.5 - width / 2, y + 0.5 - height / 2) / width


def fisheye_pixel_directions(lens, x, y, width, height):
    """(directions, valid): camera-frame unit direction seen by pixel (x, y).

    ``x``/``y`` are integer arrays; a pixel outside the fisheye circle is
    ``valid == False`` and its direction is 0.
    """
    offset_x = x + 0.5 - width / 2
    offset_y = y + 0.5 - height / 2
    radius = np.hypot(offset_x, offset_y) / width
    valid = radius <= 0.5
    # A pixel outside the circle has no direction: it is masked out below, so
    # solve it at the centre rather than outside the lens.
    safe_radius = np.where(valid, radius, 0.0)
    theta = fisheye_angle_from_distorted(lens, 2 * safe_radius * lens["thetaDMax"])
    sin_theta = np.sin(theta)
    scale = np.where(radius == 0, 0.0, sin_theta / (np.where(radius == 0, 1.0, radius) * width))
    return np.stack([scale * offset_x, -scale * offset_y, -np.cos(theta)], axis=-1), valid


# ------------------------------------------------------------------------------------------------
# Equirectangular: 360 x 180 degrees, image centre = camera forward, image left = camera left.
# ------------------------------------------------------------------------------------------------


def equirectangular_pixel_directions(x, y, width, height):
    """Camera-frame unit direction seen by pixel (x, y). Every pixel is valid."""
    longitude = ((x + 0.5) / width - 0.5) * 2 * math.pi
    latitude = (0.5 - (y + 0.5) / height) * math.pi
    cos_latitude = np.cos(latitude)
    return np.stack(
        [
            np.sin(longitude) * cos_latitude,
            np.sin(latitude),
            -np.cos(longitude) * cos_latitude,
        ],
        axis=-1,
    )


def equirectangular_direction_to_pixel(direction, width, height):
    """Inverse of ``equirectangular_pixel_directions``: the pixel a direction falls on."""
    dx, dy, dz = (np.asarray(axis, dtype=np.float64) for axis in direction)
    longitude = np.arctan2(dx, -dz)
    latitude = np.arctan2(dy, np.hypot(dx, dz))
    return (
        (longitude / (2 * math.pi) + 0.5) * width - 0.5,
        (0.5 - latitude / math.pi) * height - 0.5,
    )


# ------------------------------------------------------------------------------------------------
# Pinhole with Brown-Conrady distortion.
# ------------------------------------------------------------------------------------------------


def create_pinhole_intrinsics(fx, fy, cx, cy, distortion):
    """Pixel-space intrinsics of the distorted image."""
    for label, value in (("fx", fx), ("fy", fy)):
        value = _require_finite(value, label)
        if value <= 0:
            raise _error(ERROR_PREFIX, f"{label} must be greater than 0")
    _require_finite(cx, "cx")
    _require_finite(cy, "cy")
    for key in PINHOLE_KEYS:
        _require_finite(distortion.get(key), f"distortion.{key}")
    return {
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "distortion": {key: float(distortion[key]) for key in PINHOLE_KEYS},
    }


def pinhole_intrinsics_from_fov(width, height, fov_deg, distortion, horizontal_fov_deg=None):
    """Intrinsics of an undistorted pinhole from its field of view.

    ``fov_deg`` is the vertical field of view of the full sensor and pixels
    are square (fx = fy), the principal point is the image centre, and
    ``horizontal_fov_deg`` (when given) sets ``fx`` independently, the same
    way the pose resolver overrides the aspect.
    """
    _require_positive_integer(width, "width")
    _require_positive_integer(height, "height")
    fov_deg = _require_finite(fov_deg, "fov")
    if fov_deg <= 0 or fov_deg >= 180:
        raise _error(ERROR_PREFIX, f"fov must be in (0, 180) degrees, got {js_number(fov_deg)}")
    if horizontal_fov_deg is not None:
        horizontal_fov_deg = _require_finite(horizontal_fov_deg, "horizontalFov")
        if horizontal_fov_deg <= 0 or horizontal_fov_deg >= 180:
            raise _error(
                ERROR_PREFIX,
                f"horizontalFov must be in (0, 180) degrees, got {js_number(horizontal_fov_deg)}",
            )
    fy = height / 2 / math.tan(_deg_to_rad(fov_deg) / 2)
    fx = fy if horizontal_fov_deg is None else width / 2 / math.tan(_deg_to_rad(horizontal_fov_deg) / 2)
    return create_pinhole_intrinsics(fx, fy, width / 2, height / 2, distortion)


def distort_pinhole_point(distortion, xu, yu):
    """Forward model: the distorted point an undistorted point (xu, yu) on the z = -1 plane
    is displayed at. The axes follow the image: +x right, +y down."""
    k1, k2, k3, p1, p2 = (distortion[key] for key in PINHOLE_KEYS)
    r2 = xu * xu + yu * yu
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    return (
        xu * radial + 2 * p1 * xu * yu + p2 * (r2 + 2 * xu * xu),
        yu * radial + p1 * (r2 + 2 * yu * yu) + 2 * p2 * xu * yu,
    )


UNDISTORT_ITERATIONS = 100
UNDISTORT_TOLERANCE = 1e-12


def undistort_pinhole_pixel(intrinsics, x, y):
    """Inverse of ``distort_pinhole_point`` for pixels (x, y): the undistorted coordinates on
    the z = -1 plane, image axes (+x right, +y down).

    Fixed-point iteration with the previous estimate on the right-hand side.
    Raises naming the first pixel (scanned from the bottom row) whose iteration
    did not converge, instead of returning a wrong ray.
    """
    fx, fy, cx, cy = (intrinsics[key] for key in INTRINSIC_FIELDS)
    k1, k2, k3, p1, p2 = (intrinsics["distortion"][key] for key in PINHOLE_KEYS)
    xd = (np.asarray(x, dtype=np.float64) + 0.5 - cx) / fx
    yd = (np.asarray(y, dtype=np.float64) + 0.5 - cy) / fy
    tolerance = UNDISTORT_TOLERANCE * (1 + np.abs(xd) + np.abs(yd))
    xu = xd.copy()
    yu = yd.copy()
    settled = np.zeros(xd.shape, dtype=bool)
    running = ~settled
    for _ in range(UNDISTORT_ITERATIONS):
        r2 = xu * xu + yu * yu
        radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        tangential_x = 2 * p1 * xu * yu + p2 * (r2 + 2 * xu * xu)
        tangential_y = p1 * (r2 + 2 * yu * yu) + 2 * p2 * xu * yu
        with np.errstate(divide="ignore", invalid="ignore"):
            next_x = (xd - tangential_x) / radial
            next_y = (yd - tangential_y) / radial
        done = running & (
            (np.abs(next_x - xu) <= tolerance) & (np.abs(next_y - yu) <= tolerance)
        )
        xu = np.where(running, next_x, xu)
        yu = np.where(running, next_y, yu)
        settled |= done
        running = running & ~done & np.isfinite(next_x) & np.isfinite(next_y)
        if not running.any():
            break
    failed = ~settled
    if failed.any():
        # The caller's scan order: the first failing entry of the array it passed.
        row, column = (int(index[0]) for index in np.nonzero(failed))
        raise _error(
            ERROR_PREFIX,
            "Brown-Conrady undistortion did not converge at pixel "
            f"({js_number(float(np.asarray(x)[row, column]))}, {js_number(float(np.asarray(y)[row, column]))})",
        )
    return xu, yu


def pinhole_pixel_directions(intrinsics, x, y):
    """Camera-frame unit direction seen by pixel (x, y). Every pixel is valid."""
    xu, yu = undistort_pinhole_pixel(intrinsics, x, y)
    inverse_length = 1 / np.sqrt(xu * xu + yu * yu + 1)
    return np.stack([xu * inverse_length, -yu * inverse_length, -inverse_length], axis=-1)


def projection_pixel_directions(projection, x, y, width, height):
    """(directions, valid) seen by pixels (x, y); False where a pixel has no direction."""
    if projection["model"] == "fisheye":
        return fisheye_pixel_directions(projection["lens"], x, y, width, height)
    if projection["model"] == "equirectangular":
        return (
            equirectangular_pixel_directions(x, y, width, height),
            np.ones(np.shape(x), dtype=bool),
        )
    return (
        pinhole_pixel_directions(projection["intrinsics"], x, y),
        np.ones(np.shape(x), dtype=bool),
    )


# ------------------------------------------------------------------------------------------------
# Source faces: the cube face a ray falls on, and its coordinates inside that face.
# ------------------------------------------------------------------------------------------------

# The six 90 degree faces of the cube around the camera, in +X, -X, +Y, -Y, +Z, -Z
# order. `right` and `up` are the image axes of the face: a 90 degree perspective
# camera that looks along `normal` with +Y up renders exactly this face.
CUBE_FACES = (
    ((1, 0, 0), (0, 0, 1), (0, 1, 0)),
    ((-1, 0, 0), (0, 0, -1), (0, 1, 0)),
    ((0, 1, 0), (1, 0, 0), (0, 0, 1)),
    ((0, -1, 0), (1, 0, 0), (0, 0, -1)),
    ((0, 0, 1), (-1, 0, 0), (0, 1, 0)),
    ((0, 0, -1), (1, 0, 0), (0, 1, 0)),
)

# Index of the face the camera looks straight at.
CUBE_FACE_FORWARD = 5

CUBE_FACE_NORMALS = np.asarray([face[0] for face in CUBE_FACES], dtype=np.float64)
CUBE_FACE_RIGHTS = np.asarray([face[1] for face in CUBE_FACES], dtype=np.float64)
CUBE_FACE_UPS = np.asarray([face[2] for face in CUBE_FACES], dtype=np.float64)


def direction_to_cube_face(direction):
    """(face, u, v): the cube face whose normal is closest to ``direction`` (its major axis)
    and where the direction pierces it, u and v in [0, 1] from the face's left/bottom edge."""
    dx, dy, dz = (np.asarray(axis, dtype=np.float64) for axis in (direction[..., 0], direction[..., 1], direction[..., 2]))
    ax, ay, az = np.abs(dx), np.abs(dy), np.abs(dz)
    face = np.where(
        (ax >= ay) & (ax >= az),
        np.where(dx > 0, 0, 1),
        np.where(ay >= az, np.where(dy > 0, 2, 3), np.where(dz > 0, 4, 5)),
    ).astype(np.int64)
    normal = CUBE_FACE_NORMALS[face]
    depth = dx * normal[..., 0] + dy * normal[..., 1] + dz * normal[..., 2]
    if not np.all(depth > 0):
        first = int(np.argmax((depth <= 0).reshape(-1)))
        raise _error(
            ERROR_PREFIX,
            "direction ["
            + ", ".join(js_number(float(axis.reshape(-1)[first])) for axis in (dx, dy, dz))
            + "] has no cube face",
        )
    right = CUBE_FACE_RIGHTS[face]
    up = CUBE_FACE_UPS[face]
    u = 0.5 * (1 + (dx * right[..., 0] + dy * right[..., 1] + dz * right[..., 2]) / depth)
    v = 0.5 * (1 + (dx * up[..., 0] + dy * up[..., 1] + dz * up[..., 2]) / depth)
    return face, u, v


# ------------------------------------------------------------------------------------------------
# The projection of one camera: pixel -> direction, and the precomputed lookup.
# ------------------------------------------------------------------------------------------------


def _clamp_to_face_texel(value, size):
    # Half a texel in from the edge: bilinear sampling then never reaches outside the face,
    # and nearest sampling never picks a texel of the neighbouring face.
    inset = 0.5 / size
    return np.minimum(np.maximum(value, inset), 1 - inset)


def _cube_lookup(projection, width, height, face_size):
    columns, rows = np.meshgrid(np.arange(width), np.arange(height))
    directions, valid = projection_pixel_directions(
        projection, columns, rows, width, height
    )
    face_of_pixel = np.full((height, width), -1, dtype=np.int64)
    u_of_pixel = np.zeros((height, width), dtype=np.float64)
    v_of_pixel = np.zeros((height, width), dtype=np.float64)
    # Only the faces some pixel looks up, in the order the atlas stores them.
    face, u, v = direction_to_cube_face(directions[valid])
    face_of_pixel[valid] = face
    u_of_pixel[valid] = u
    v_of_pixel[valid] = v
    used_faces = np.unique(face)
    slot_of_face = np.full(len(CUBE_FACES), -1, dtype=np.int64)
    slot_of_face[used_faces] = np.arange(len(used_faces))
    faces = [
        {
            "cubeFace": int(cube_face), "tanHalfX": 1.0, "tanHalfY": 1.0,
            "width": face_size, "height": face_size,
        }
        for cube_face in used_faces
    ]
    slot = np.full((height, width), -1, dtype=np.int64)
    slot[valid] = slot_of_face[face_of_pixel[valid]]
    u = np.where(valid, _clamp_to_face_texel(u_of_pixel, face_size), 0.0).astype(np.float32)
    v = np.where(valid, _clamp_to_face_texel(v_of_pixel, face_size), 0.0).astype(np.float32)
    return {"faces": faces, "slot": slot, "u": u, "v": v, "invalidPixelCount": int((~valid).sum())}


def _pinhole_lookup(intrinsics, width, height, face_size):
    columns, rows = np.meshgrid(np.arange(width), np.arange(height))
    # The browser undistorts from the bottom row up, so a pixel whose iteration
    # fails is reported in that scan order; the arrays are stored top-down.
    xu, yu = undistort_pinhole_pixel(intrinsics, columns, height - 1 - rows)
    xu, yu = xu[::-1], yu[::-1]
    tan_half_x = float(np.abs(xu).max())
    tan_half_y = float(np.abs(yu).max())
    if not (tan_half_x > 0) or not (tan_half_y > 0):
        raise _error(ERROR_PREFIX, "pinhole intrinsics cover an empty frustum")
    # The browser keeps the undistorted pixels in a float32 table and divides those.
    xu32 = xu.astype(np.float32).astype(np.float64)
    yu32 = yu.astype(np.float32).astype(np.float64)
    u = _clamp_to_face_texel(0.5 * (1 + xu32 / tan_half_x), face_size)
    # Undistorted y points down the image, face v points up.
    v = _clamp_to_face_texel(0.5 * (1 - yu32 / tan_half_y), face_size)
    return {
        "faces": [{
            "cubeFace": -1, "tanHalfX": tan_half_x, "tanHalfY": tan_half_y,
            "width": face_size, "height": face_size,
        }],
        "slot": np.zeros((height, width), dtype=np.int64),
        "u": u.astype(np.float32),
        "v": v.astype(np.float32),
        "invalidPixelCount": 0,
    }


def build_projection_lookup(projection, width, height, face_size):
    """Precomputes where every output pixel reads in the source faces.

    ``face_size`` is the edge length in pixels of one rendered source face: a
    90 degree cube face for a fisheye or equirectangular camera, or the single
    face covering the frustum of a pinhole (the preset's ``projectionFaceSize``).
    Arrays are indexed ``[row, column]`` top-down like the published frame;
    ``slot`` is -1 for a pixel without a direction.
    """
    width = _require_positive_integer(width, "width")
    height = _require_positive_integer(height, "height")
    face_size = _require_positive_integer(face_size, "projectionFaceSize")
    if projection["model"] == "pinhole":
        return _pinhole_lookup(projection["intrinsics"], width, height, face_size)
    return _cube_lookup(projection, width, height, face_size)


# ------------------------------------------------------------------------------------------------
# cameraObservationProjection.ts mirror: the ``projection`` fields of a camera preset
# ------------------------------------------------------------------------------------------------


def _parse_model(value):
    if value is None:
        return "pinhole"
    if isinstance(value, str) and value in PROJECTION_MODELS:
        return value
    raise _error("CameraObservation", "projection must be pinhole, fisheye or equirectangular")


def _parse_finite(value, field):
    if not _is_number(value) or not math.isfinite(float(value)):
        raise _error("CameraObservation", f"{field} must be a finite number")
    return float(value)


def _parse_face_size(value):
    if not _is_number(value) or not float(value).is_integer() or value <= 0:
        raise _error("CameraObservation", "projectionFaceSize must be a positive integer")
    return int(value)


def _parse_coefficients(value, keys, field):
    if not isinstance(value, dict):
        raise _error("CameraObservation", f"{field} must be a mapping")
    unknown = [key for key in value if key not in keys]
    if unknown:
        raise _error(
            "CameraObservation", f"{field} has unknown keys {js_string_array(unknown)}"
        )
    coefficients = {}
    for key in keys:
        if not _is_written(value, key):
            raise _error("CameraObservation", f"{field}.{key} is required")
        coefficients[key] = _parse_finite(value[key], f"{field}.{key}")
    return coefficients


def camera_resamples(config):
    """True when the frame of this camera is resampled through source faces."""
    projection = config.get("projection")
    return bool(projection) and projection.get("resampled") is True


def _reject_written(source, fields, reason):
    for field in fields:
        if _is_written(source, field):
            raise _error("CameraObservation", f"{field} cannot be given: {reason}")


def _reject_foreign_fields(source, declared):
    """Every projection field belongs to one model; a field under another model is a mistake."""
    owners = (
        (("fisheyeFov", "fisheyeDistortion"), "fisheye"),
        ((*INTRINSIC_FIELDS, "distortion"), "pinhole"),
    )
    for fields, owner in owners:
        for field in fields:
            if _is_written(source, field) and declared["model"] != owner:
                raise _error(
                    "CameraObservation",
                    f"{field} needs projection {owner}, not {declared['name']}",
                )
    intrinsic_fields = [field for field in INTRINSIC_FIELDS if _is_written(source, field)]
    if 0 < len(intrinsic_fields) < len(INTRINSIC_FIELDS):
        raise _error(
            "CameraObservation",
            f"fx, fy, cx and cy are given together ({', '.join(intrinsic_fields)} given)",
        )
    return len(intrinsic_fields) > 0


def _read_face_size(source, args, declared, resampled):
    """``projectionFaceSize`` as the preset gives it, or None when the frame is not resampled.

    A resampled camera needs it and takes its whole frame from the sensor: no
    crop, and no field of view next to the model's own.
    """
    face_size = _parse_face_size(source["projectionFaceSize"]) if _is_written(source, "projectionFaceSize") else None
    if not resampled:
        if face_size is not None:
            raise _error(
                "CameraObservation",
                "projectionFaceSize is only for a resampled camera: "
                "a non-pinhole projection, or a pinhole with distortion",
            )
        return None
    _reject_written(source, CROP_FIELDS, f"{declared['name']} resamples the whole sensor")
    # Only a distorted pinhole keeps its field of view; the other models take it from the model.
    fields_of_view = ("horizontalFov",) if declared["model"] == "pinhole" else ("fov", "horizontalFov")
    _reject_written(source, fields_of_view, f"{declared['name']} takes its field of view from its model")
    if face_size is None:
        raise _error("CameraObservation", f"{declared['name']} needs projectionFaceSize")
    if (
        args["outputMode"] in ("depth", "rgbd")
        and args["depthReadbackFormat"] != "linear-float32"
    ):
        raise _error(
            "CameraObservation",
            f"outputMode {args['outputMode']} with {declared['name']} needs "
            "depthReadbackFormat linear-float32",
        )
    return face_size


def _read_fisheye_lens(source):
    if not _is_written(source, "fisheyeFov"):
        raise _error("CameraObservation", "projection fisheye needs fisheyeFov")
    distortion = (
        _parse_coefficients(source["fisheyeDistortion"], FISHEYE_KEYS, "fisheyeDistortion")
        if _is_written(source, "fisheyeDistortion")
        else NO_FISHEYE_DISTORTION
    )
    return create_fisheye_lens(_parse_finite(source["fisheyeFov"], "fisheyeFov"), distortion)


def _read_pinhole_intrinsics(source, args, calibrated):
    """The declared ``fx/fy/cx/cy`` when given, else the ones of its vertical field of view.
    Both describe the distorted image, with ``distortion`` on top."""
    distortion = (
        _parse_coefficients(source["distortion"], PINHOLE_KEYS, "distortion")
        if _is_written(source, "distortion")
        else NO_PINHOLE_DISTORTION
    )
    if not calibrated:
        return pinhole_intrinsics_from_fov(args["width"], args["height"], args["fov"], distortion)
    # The calibration replaces the field of view, and there is nothing to crop from.
    _reject_written(
        source, ("fov", "horizontalFov", *CROP_FIELDS), "fx, fy, cx and cy are the calibration"
    )
    return create_pinhole_intrinsics(
        *(_parse_finite(source[field], field) for field in INTRINSIC_FIELDS),
        distortion,
    )


def read_projection_config(args):
    """``readProjectionConfig``: reads ``projection``, ``fisheyeFov``,
    ``fisheyeDistortion``, ``fx/fy/cx/cy``, ``distortion`` and
    ``projectionFaceSize``.

    ``args``: ``{"source", "outputMode", "depthReadbackFormat", "width",
    "height", "fov"}`` (the camera config's own values, defaults included).
    Returns None for a pinhole calibrated only by ``fov``, which renders the
    historical way; otherwise ``{"model", "lens", "resampled", "faceSize"}``.
    """
    source = args["source"]
    model = _parse_model(source.get("projection"))
    has_distortion = _is_written(source, "distortion")
    resampled = model != "pinhole" or has_distortion
    declared = {
        "model": model,
        "name": "a pinhole with distortion" if model == "pinhole" and has_distortion else f"projection {model}",
    }

    calibrated = _reject_foreign_fields(source, declared)
    face_size = _read_face_size(source, args, declared, resampled)
    # The fov-calibrated pinhole: the historical path renders it and nothing here applies.
    if not resampled and not calibrated:
        return None

    if model == "fisheye":
        return {
            "model": model,
            "lens": {"model": "fisheye", "lens": _read_fisheye_lens(source)},
            "resampled": resampled,
            "faceSize": face_size,
        }
    if model == "equirectangular":
        return {
            "model": model,
            "lens": {"model": "equirectangular"},
            "resampled": resampled,
            "faceSize": face_size,
        }
    return {
        "model": "pinhole",
        "lens": {
            "model": "pinhole",
            "intrinsics": _read_pinhole_intrinsics(
                source, {"width": args["width"], "height": args["height"], "fov": args["fov"]},
                calibrated,
            ),
        },
        "resampled": resampled,
        "faceSize": face_size,
    }
