"""Independent analytic reference for the camera tests.

Nothing here comes from the package under test: no renderer, no lens code,
no lookup. A pixel becomes a ray from the *definition* of its lens, written
from scratch and on purpose differently from the implementation:

- pinhole: the pixel centre sits at ((x + .5 - cx) / fx, -(y + .5 - cy) / fy)
  on the z = -1 plane (``fx = fy = h / 2 / tan(fov / 2)``, centred, for a
  camera calibrated by its vertical field of view);
- equirectangular: longitude across the width, latitude up the height;
- fisheye: equidistant in the distorted angle; the polynomial is inverted by
  interpolating a dense table, not by the implementation's Newton solve;
- Brown-Conrady: undone by iterating the *forward* model in a fixed point.

The scene is axis-aligned boxes over a ground plane, hit with the slab test.
Camera axes are three.js's: x right, y up, z back, so a camera ray is
(x, y, -1) and the world frame is given by the rows right / up / back.
"""

import functools
import math
import os
import subprocess
import sys

import numpy as np

SCENE_XML = """
<mujoco model="camera reference scene">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 0"/>
  <visual><headlight ambient="0.4 0.4 0.4" diffuse="0.7 0.7 0.7"/></visual>
  <worldbody>
    <light pos="0 0 4" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="8 8 0.1" rgba="0.18 0.20 0.24 1"/>
    <geom name="red_marker" type="box" pos="2 0.8 0.5" size="0.2 0.2 0.5" rgba="0.9 0.1 0.1 1"/>
    <geom name="green_marker" type="box" pos="2 0 0.5" size="0.2 0.2 0.5" rgba="0.1 0.9 0.1 1"/>
    <geom name="blue_marker" type="box" pos="2 -0.8 0.5" size="0.2 0.2 0.5" rgba="0.1 0.1 0.9 1"/>
    <body name="base" pos="0 0 0.4">
      <freejoint name="root"/>
      <geom name="base_body" type="box" pos="0 0 -0.1" size="0.2 0.15 0.03"
            mass="10" contype="0" conaffinity="0" rgba="0.3 0.35 0.4 1"/>
      <body name="probe">
        <joint name="forward" type="slide" axis="1 0 0" damping="1"/>
        <joint name="lateral" type="slide" axis="0 1 0" damping="1"/>
        <joint name="yaw" type="hinge" axis="0 0 1" damping="1"/>
        <geom name="probe_body" type="box" size="0.15 0.1 0.06" mass="1" rgba="0.95 0.7 0.1 1"/>
      </body>
    </body>
  </worldbody>
  <equality>
    <weld name="fixed_base" body1="base" body2="world"/>
  </equality>
  <actuator>
    <motor name="forward_motor" joint="forward" gear="1" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="lateral_motor" joint="lateral" gear="1" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="yaw_motor" joint="yaw" gear="1" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""

FLOOR_CLASS = 4
ROBOT_CLASS = 200
PLANE_HALF_SIZE = 8.0
# (class id, low corner, high corner); the two robot boxes share one class.
BOXES = (
    (ROBOT_CLASS, (-0.2, -0.15, 0.27), (0.2, 0.15, 0.33)),     # base_body
    (ROBOT_CLASS, (-0.15, -0.1, 0.34), (0.15, 0.1, 0.46)),      # probe_body
    (2, (1.8, 0.6, 0.0), (2.2, 1.0, 1.0)),                      # red_marker
    (1, (1.8, -0.2, 0.0), (2.2, 0.2, 1.0)),                     # green_marker
    (3, (1.8, -1.0, 0.0), (2.2, -0.6, 1.0)),                    # blue_marker
)

# The camera every reference case mounts on the probe: 0.18 m forward and
# 0.12 m up, looking along the body's +X with -Y to the right and +Z up.
MOUNT = {
    "targetKind": "body",
    "target": "probe",
    "cameraOffsetFrame": "body",
    "rayAlignment": "body",
    "near": 0.03,
    "far": 12.0,
    "cameraOffset": [0.18, 0, 0.12],
    "cameraRotationMode": "xyaxes",
    "cameraXyaxes": [0, -1, 0, 0, 0, 1],
}
ORIGIN = np.array([0.18, 0.0, 0.52])
# Rows: where the camera's right, up and back axes point in the world.
AXES = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])

# The same mount turned round: looking along the body's -X with +Y to the
# right and +Z up, so the robot's own two boxes are in view.
REAR_MOUNT = dict(MOUNT, cameraXyaxes=[0, 1, 0, 0, 0, 1])
REAR_AXES = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])

SEMANTIC_CLASSES = [
    {"id": 1, "name": "green", "geoms": ["green_marker"]},
    {"id": 2, "name": "red", "geoms": ["red_marker"]},
    {"id": 3, "name": "blue", "geoms": ["blue_marker"]},
    {"id": 4, "name": "floor", "geoms": ["floor"]},
    {"id": ROBOT_CLASS, "name": "robot", "bodyTrees": ["base"]},
]
THERMAL = {
    "thermalBackground": -20.0,
    "thermalAmbient": 22.0,
    "thermalSources": [
        {"temperature": 36.5, "bodyTrees": ["base"]},
        {"temperature": 75.0, "geoms": ["red_marker"]},
    ],
}


# ---------------------------------------------------------------------------
# Pixel -> ray, per lens definition
# ---------------------------------------------------------------------------


def pixel_grid(width, height):
    """(x + .5, y + .5) of every pixel centre, top-down rows."""
    columns, rows = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    return columns, rows


def pinhole_rays(width, height, fx, fy, cx, cy):
    """Camera-frame rays (x, y, -1) of a pinhole calibrated in pixels."""
    columns, rows = pixel_grid(width, height)
    rays = np.stack([(columns - cx) / fx, -(rows - cy) / fy, -np.ones_like(columns)], -1)
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


def fov_rays(width, height, fov_deg):
    """Rays of a pinhole calibrated by its vertical field of view, square pixels."""
    focal = height / 2 / math.tan(math.radians(fov_deg) / 2)
    return pinhole_rays(width, height, focal, focal, width / 2, height / 2)


def equirect_rays(width, height):
    """Rays of a 360 x 180 panorama whose centre looks down -Z."""
    columns, rows = pixel_grid(width, height)
    longitude = (columns / width - 0.5) * 2 * math.pi
    latitude = (0.5 - rows / height) * math.pi
    return np.stack(
        [
            np.cos(latitude) * np.sin(longitude),
            np.sin(latitude),
            -np.cos(latitude) * np.cos(longitude),
        ],
        -1,
    )


def fisheye_rays(width, height, fov_deg, coefficients=(0.0, 0.0, 0.0, 0.0)):
    """(rays, inside): an equidistant fisheye whose circle spans the image width.

    The distorted angle grows linearly with the distance to the circle centre
    and equals theta * (1 + k1 t^2 + k2 t^4 + k3 t^6 + k4 t^8); it is undone by
    interpolating a dense table of that polynomial.
    """
    columns, rows = pixel_grid(width, height)
    dx = columns - width / 2
    dy = rows - height / 2
    radius = np.hypot(dx, dy)
    inside = radius <= width / 2
    theta_max = math.radians(fov_deg) / 2
    k1, k2, k3, k4 = coefficients

    def distorted(theta):
        return theta * (1 + k1 * theta**2 + k2 * theta**4 + k3 * theta**6 + k4 * theta**8)

    table = np.linspace(0, theta_max, 200001)
    edge = distorted(theta_max)
    safe = np.where(inside, radius, 0.0)
    theta = np.interp(2 * safe / width * edge, distorted(table), table)
    direction_x = np.zeros_like(radius)
    direction_y = np.zeros_like(radius)
    on_axis = safe > 0
    direction_x[on_axis] = np.sin(theta[on_axis]) * dx[on_axis] / safe[on_axis]
    direction_y[on_axis] = -np.sin(theta[on_axis]) * dy[on_axis] / safe[on_axis]
    return np.stack([direction_x, direction_y, -np.cos(theta)], -1), inside


def brown_rays(width, height, fx, fy, cx, cy, k1, k2, k3, p1, p2):
    """Rays of a pinhole with Brown-Conrady distortion (radial + tangential).

    The distorted pixel is known; the undistorted point is the fixed point of
    the forward model, iterated from the distorted point.
    """
    columns, rows = pixel_grid(width, height)
    xd = (columns - cx) / fx
    yd = (rows - cy) / fy
    x, y = xd.copy(), yd.copy()
    for _ in range(300):
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        shift_x = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        shift_y = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x, y = (xd - shift_x) / radial, (yd - shift_y) / radial
    rays = np.stack([x, -y, -np.ones_like(x)], -1)
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


def rotate_rays(rays, axis, degrees):
    """Rays seen by a camera turned by ``degrees`` about one of its own axes ('x', 'y')."""
    angle = math.radians(degrees)
    cos, sin = math.cos(angle), math.sin(angle)
    x, y, z = rays[..., 0], rays[..., 1], rays[..., 2]
    if axis == "y":  # pan: about up; positive turns the view to the left
        return np.stack([cos * x + sin * z, y, -sin * x + cos * z], -1)
    if axis == "x":  # tilt: about right; positive turns the view up
        return np.stack([x, cos * y - sin * z, sin * y + cos * z], -1)
    raise ValueError(axis)


def gimbal_rays(rays, pan_deg, tilt_deg):
    """Rays of a camera first tilted about its right axis, then panned about up."""
    return rotate_rays(rotate_rays(rays, "x", tilt_deg), "y", pan_deg)


# ---------------------------------------------------------------------------
# Analytic ray casting: boxes and a plane
# ---------------------------------------------------------------------------


def cast(rays, *, distance=False, skip_classes=(), boxes=BOXES, origin=ORIGIN, axes=AXES, far=12.0):
    """(class id, depth) of every camera ray; depth is view-Z, or the range
    along the ray with ``distance``. A miss reads class 0 and ``far``.

    ``skip_classes`` drops every box of a class and ``boxes`` replaces the
    scene's boxes, which is how an excluded geom or body is left out here."""
    world = rays @ axes
    world = world / np.linalg.norm(world, axis=-1, keepdims=True)
    hit = np.full(world.shape[:-1], np.inf)
    label = np.zeros(world.shape[:-1], dtype=np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        # Ground plane z = 0: a finite 2 * PLANE_HALF_SIZE square.
        down = -origin[2] / world[..., 2]
        point = origin + down[..., None] * world
        on_plane = (
            (down > 0)
            & (np.abs(point[..., 0]) < PLANE_HALF_SIZE)
            & (np.abs(point[..., 1]) < PLANE_HALF_SIZE)
        )
        hit[on_plane] = down[on_plane]
        label[on_plane] = FLOOR_CLASS
        for class_id, low, high in boxes:
            if class_id in skip_classes:
                continue
            low, high = np.asarray(low), np.asarray(high)
            near = (low - origin) / world
            far_corner = (high - origin) / world
            enter = np.minimum(near, far_corner).max(-1)
            leave = np.maximum(near, far_corner).min(-1)
            seen = (enter < leave) & (enter > 0) & (enter < hit)
            hit[seen] = enter[seen]
            label[seen] = class_id
    depth = hit if distance else hit * (-rays[..., 2]) / np.linalg.norm(rays, axis=-1)
    missed = ~np.isfinite(depth) | (depth > far)
    label[missed] = 0
    return label, np.where(missed, far, depth)


def edge_band(label):
    """Pixels within one pixel of a label change (rasterisers disagree there)."""
    band = np.zeros(label.shape, dtype=bool)
    for row in (-1, 0, 1):
        for column in (-1, 0, 1):
            band |= np.roll(label, (row, column), (0, 1)) != label
    return band


def interior_values(frame, label):
    """The pixels of a frame away from the label edges."""
    return frame[~edge_band(label)]


def interior_errors(frame, expected, label):
    """Absolute errors of a depth frame away from the label edges."""
    return np.abs(frame - expected)[~edge_band(label)]


@functools.cache
def gl_available():
    """True when MuJoCo can open an offscreen OpenGL context here (set MUJOCO_GL=egl).

    ``BOTLAB_CAMERA_GL=0`` makes it answer False, to exercise the skip path on a
    machine that does have a context.
    """
    if os.environ.get("BOTLAB_CAMERA_GL") == "0":
        return False
    # Without a GL context the first failed renderer raises but the next one in
    # the same process aborts it, so the probe must not run inside pytest.
    probe = (
        "import mujoco\n"
        "from botlab._runtime._observations import _camera\n"
        "model = mujoco.MjModel.from_xml_string('<mujoco><worldbody>"
        "<geom type=\"plane\" size=\"1 1 .1\"/></worldbody></mujoco>')\n"
        "_camera._create_renderer(model, 4, 4).close()\n"
    )
    return subprocess.run([sys.executable, "-c", probe], capture_output=True).returncode == 0
