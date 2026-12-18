"""Camera pose, rendering and depth post-processing (cameraObservation*.ts mirror).

One camera observation is produced by ``camera_frames``:

- the pose (``cameraObservationPose.ts``): target body or site, the frame it
  is aligned to, the mount offset, the gimbal (``cameraGimbal.ts``) and the
  camera's rest rotation, mapped from the three.js camera axes into MuJoCo's
  z-up world;
- the objects (``cameraObservationObjects.ts``): the geom-group filter and
  the ``excludeGeoms`` / ``excludeBodies`` / ``excludeBodyTrees`` exclusions,
  which apply to every output mode;
- the lens (``cameraObservationProjection.ts``): a pinhole renders straight
  through MuJoCo with the frustum of its ``fov`` or of its ``fx/fy/cx/cy``;
  a fisheye, an equirectangular or a distorted pinhole is resampled from
  source faces (``_camera_wide.py``), the way ``cameraWideProjection.ts``
  resamples its atlas;
- the payloads: colour, z-depth in metres, and the geom-id segmentation that
  ``semantic`` / ``thermal`` map through their label table
  (``_camera_labels.py``);
- the depth post-processing chain (``cameraObservationRuntime.ts`` +
  ``cameraDepthCorruption.ts``).
"""

import contextlib
import json
import math

import mujoco
import numpy as np

from ..._compat import zip
from ._camera_config import (
    CAMERA_GIMBAL_ANGLES_WIDTH,
    DEFAULT_CAMERA_OBSERVATION,
    camera_output_channels,
    read_camera_config,
)
from ._camera_gimbal import CameraGimbalState, camera_gimbal_mount_matrix, yaw_only_matrix
from ._camera_labels import camera_label_table, resolve_camera_exclusions
from ._camera_projection import build_projection_lookup, camera_resamples
from ._camera_wide import face_clip_range, face_depth_to_range, face_views, resample_faces
from ._queries import _OBJ_TYPES
from ._values import _error, parse_number_list

# Payload of each output channel (TS CameraChannelSpec.readback): `semantic` and
# `thermal` share one geom-id render pass and differ only in their lookup table.
_PAYLOAD_OF = {
    "rgb": "rgb",
    "depth": "depth",
    "semantic": "label",
    "thermal": "label",
}

_RENDERER_UNAVAILABLE = (
    "[CameraObservation] MuJoCo GL renderer is unavailable on this "
    "machine ({}). Camera observations need an offscreen "
    "OpenGL context: set MUJOCO_GL=egl (or osmesa on headless "
    "machines) and retry; the local runtime fails loudly instead "
    "of returning empty frames."
)

# ---------------------------------------------------------------------------
# cameraObservation.ts + cameraObservationPose.ts mirror
# ---------------------------------------------------------------------------

_RENDERERS = {}

# three.js camera axes -> MuJoCo z-up axes, as a matrix (rows of ``_three_to_mujoco``).
_THREE_TO_MUJOCO = np.asarray([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def _three_to_mujoco(vector):
    """(x, y, z)_three -> (x, -z, y)_mujoco (three.js y-up vs MuJoCo z-up)."""
    return np.asarray([vector[0], -vector[2], vector[1]], dtype=np.float64)


def _mujoco_to_three(vector):
    """(x, y, z)_mujoco -> (x, z, -y)_three (inverse of ``_three_to_mujoco``)."""
    return np.asarray([vector[0], vector[2], -vector[1]], dtype=np.float64)


def _quat_to_matrix(quat):
    """wxyz quaternion -> row-major 3x3 matrix (mujoco convention)."""
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, np.asarray(quat, dtype=np.float64).reshape(-1))
    return rot.reshape(3, 3)


def _yaw_matrix(quat):
    """Yaw-only rotation about the world up axis: three.js ``Euler 'YXZ' .y``.

    Read off the rotation matrix the way ``Euler.setFromQuaternion(quaternion,
    'YXZ')`` does it in the y-up camera frame (the camera's +Y axis is
    MuJoCo's +Z): the world yaw of the yaw-pitch-roll split of the
    orientation, with the body's roll undone first.
    """
    return yaw_only_matrix(_quat_to_matrix(quat))


def _rotation_x(degrees):
    angle = math.radians(degrees)
    cos, sin = math.cos(angle), math.sin(angle)
    return np.asarray([[1, 0, 0], [0, cos, -sin], [0, sin, cos]], dtype=np.float64)


def _rotation_y(degrees):
    angle = math.radians(degrees)
    cos, sin = math.cos(angle), math.sin(angle)
    return np.asarray([[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]], dtype=np.float64)


def _rotation_z(degrees):
    angle = math.radians(degrees)
    cos, sin = math.cos(angle), math.sin(angle)
    return np.asarray([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]], dtype=np.float64)


def _camera_local_rotation_matrix(spec):
    """Local camera rotation in three.js axes: XYZ euler or xyaxes basis."""
    if spec.get("cameraRotationMode") == "xyaxes":
        raw = spec.get("cameraXyaxes")
        if raw is None or raw == "":
            raise _error(
                "CameraObservation",
                "cameraXyaxes is required when cameraRotationMode is xyaxes",
            )
        values = parse_number_list(raw, "cameraXyaxes")
        if not values or len(values) != 6:
            raise _error(
                "CameraObservation",
                "cameraXyaxes must contain 6 numbers (two 3-D axes)",
            )
        x = _mujoco_to_three(values[0:3])
        y = _mujoco_to_three(values[3:6])
        if np.dot(x, x) == 0 or np.dot(y, y) == 0:
            raise _error("CameraObservation", "cameraXyaxes axes must be non-zero")
        x = x / np.linalg.norm(x)
        y = y / np.linalg.norm(y)
        z = np.cross(x, y)
        if np.dot(z, z) == 0:
            raise _error("CameraObservation", "cameraXyaxes axes must not be parallel")
        z = z / np.linalg.norm(z)
        y = np.cross(z, x)
        y = y / np.linalg.norm(y)
        # Column-basis rotation matrix in three.js axes.
        return np.column_stack([x, y, z])

    euler = spec.get("cameraEulerDeg")
    values = parse_number_list(
        DEFAULT_CAMERA_OBSERVATION["cameraEulerDeg"] if euler is None else euler,
        "cameraEulerDeg",
    )
    if not values or len(values) != 3:
        raise _error("CameraObservation", "cameraEulerDeg must contain 3 numbers")
    ex, ey, ez = values
    # three.js Euler order 'XYZ' composes R = Rx * Ry * Rz.
    return _rotation_x(ex) @ _rotation_y(ey) @ _rotation_z(ez)


def _camera_target(model, data, spec):
    target_kind = "site" if spec.get("targetKind") == "site" else "body"
    target = str(
        spec.get("target") if spec.get("target") is not None else ""
    ).strip() or str(DEFAULT_CAMERA_OBSERVATION["target"])
    count = int(model.nsite if target_kind == "site" else model.nbody)
    if count <= 0:
        raise _error("CameraObservation", f"model has no {target_kind} targets")
    if target.isascii() and target.isdigit():
        index = int(target)
        if not 0 <= index < count:
            raise _error(
                "CameraObservation",
                f"{target_kind} index {index} is out of bounds for count {count}",
            )
    else:
        obj_type = _OBJ_TYPES[target_kind]
        index = -1
        for candidate in range(count):
            if (mujoco.mj_id2name(model, obj_type, candidate) or "") == target:
                index = candidate
                break
        if index < 0:
            sample = [
                mujoco.mj_id2name(model, obj_type, i) or f"#{i}"
                for i in range(min(count, 8))
            ]
            raise _error(
                "CameraObservation",
                f'{target_kind} target "{target}" not found. Available: '
                + ", ".join(sample),
            )

    if target_kind == "body":
        position = np.asarray(data.xpos[index], dtype=np.float64).copy()
        quat = np.asarray(data.xquat[index], dtype=np.float64).copy()
    else:
        position = np.asarray(data.site_xpos[index], dtype=np.float64).copy()
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.asarray(data.site_xmat[index], dtype=np.float64).reshape(-1))
    return position, quat


def _camera_mount(spec, frame_matrix, target_matrix, local_rotation, gimbal_angles):
    """The camera's mount rotation and the frame its offset is fixed to.

    Mirrors ``CameraObservationPoseResolver.update``: with a gimbal the mount
    is base * pan * tilt (``cameraGimbalFrameQuaternion``); ``stabilize``
    reduces the base to its world yaw first, exactly as ``rayAlignment: yaw``
    does, and the offset then stays fixed to that stabilised base instead of
    following the body. All matrices are MuJoCo z-up world rotations.
    """
    gimbal = spec.get("gimbal")
    stabilize = False
    mount = frame_matrix
    if gimbal_angles is not None and isinstance(gimbal, dict):
        stabilize = gimbal.get("stabilize") is True
        mount = camera_gimbal_mount_matrix(gimbal_angles, frame_matrix, local_rotation, stabilize)
    base = yaw_only_matrix(frame_matrix) if stabilize else frame_matrix
    if spec.get("cameraOffsetFrame") == "body" and not stabilize:
        offset_frame = target_matrix
    else:
        offset_frame = base
    return mount, offset_frame


def _camera_orientation(model, data, spec, gimbal_angles=None):
    """Camera position and orientation in MuJoCo world coordinates.

    Returns ``(position, basis)`` where the columns of ``basis`` are the
    images of the three.js camera axes (+X right, +Y up, +Z back), so the
    camera looks along ``-basis[:, 2]``.
    """
    position, quat = _camera_target(model, data, spec)

    if spec.get("rayAlignment") == "yaw":
        frame_matrix = _yaw_matrix(quat)
    else:
        frame_matrix = _quat_to_matrix(quat)
    target_matrix = _quat_to_matrix(quat)

    offset_raw = spec.get("cameraOffset")
    offset_values = parse_number_list(
        DEFAULT_CAMERA_OBSERVATION["cameraOffset"] if offset_raw is None else offset_raw,
        "cameraOffset",
    )
    if not offset_values or len(offset_values) != 3:
        raise _error("CameraObservation", "cameraOffset must contain 3 numbers")
    offset = np.asarray(offset_values, dtype=np.float64)

    # The rest rotation is defined in the three.js camera axes; conjugate it
    # into MuJoCo coordinates (P L P^T) so it composes with the world frames.
    local_three = _camera_local_rotation_matrix(spec)
    local_rotation = _THREE_TO_MUJOCO @ local_three @ _THREE_TO_MUJOCO.T
    mount, offset_frame = _camera_mount(
        spec, frame_matrix, target_matrix, local_rotation, gimbal_angles
    )
    camera_position = position + offset_frame @ offset
    # Column j is where the camera maps the j-th three.js axis (x, y, z).
    basis = mount @ local_rotation @ _THREE_TO_MUJOCO
    return camera_position, basis


def _camera_pose(model, data, spec, gimbal_angles=None):
    """Camera pos/forward/up in MuJoCo world coordinates.

    Mirrors ``CameraObservationPoseResolver.update``: frame quaternion from
    the target (body or yaw-only), offset in the ray or body frame, local
    rotation from euler/xyaxes in three.js camera axes (-Z forward, +Y up),
    conjugated back into MuJoCo z-up coordinates. ``gimbal_angles`` (radians,
    ``{"pan", "tilt"}``) turns the camera on its mount when the preset
    declares a ``gimbal``; it never turns the mount offset.
    """
    position, basis = _camera_orientation(model, data, spec, gimbal_angles)
    # three.js cameras look along local -Z with +Y up: map both into MuJoCo
    # coordinates and rotate them into the world by the frame quaternion.
    return position, -basis[:, 2], basis[:, 1]


def _create_renderer(model, width, height):
    """Renderer factory hook (tests substitute a fake here).

    The offscreen buffer is created without multisampling: the browser's
    camera render targets are not anti-aliased either, and a multisampled
    buffer hands back the depth or id of one sub-sample offset from the pixel
    centre, which both skews the depth and blends the ids of touching geoms
    along their edges.
    """
    samples = int(model.vis.quality.offsamples)
    model.vis.quality.offsamples = 0
    try:
        return mujoco.Renderer(model, height, width)
    finally:
        model.vis.quality.offsamples = samples


def _renderer_for(model, width, height):
    key = (id(model), width, height)
    renderer = _RENDERERS.get(key)
    if renderer is None:
        try:
            renderer = _create_renderer(model, width, height)
        except ValueError as error:
            # MuJoCo's own complaint about an image that does not fit its
            # offscreen framebuffer is a preset problem, not a missing GL
            # context: keep its wording, on one line.
            raise _error("CameraObservation", " ".join(str(error).split())) from error
        except Exception as error:
            raise RuntimeError(_RENDERER_UNAVAILABLE.format(error)) from error
        _RENDERERS[key] = renderer
    return renderer


# Per-node depth frame index (TS depthFrameIndexes): the noise stream is
# decorrelated per rendered frame and re-anchored on reset.
_camera_frame_counters = {}

# The browser keeps one CameraObservationRenderer per camera node; the state
# it carries per node lives here: the gimbal position (keyed by the gimbal
# preset) and the resampling lookup of the node's current projection.
_camera_gimbals = {}
_camera_projectors = {}
# Resolved semantic / thermal tables, each bound to the model it names.
_label_tables = []


def reset_camera_observation_state(node_id=None):
    """``resetOutput`` counterpart: drop one node's frame index and put its
    gimbal back to the zero position, or every node's."""
    if node_id is None:
        _camera_frame_counters.clear()
        for entry in _camera_gimbals.values():
            entry["state"].reset()
        return
    _camera_frame_counters.pop(node_id, None)
    entry = _camera_gimbals.get(node_id)
    if entry is not None:
        entry["state"].reset()


def dispose_camera_renderers():
    """Close cached renderers (owned by this module's cache only)."""
    errors = []
    while _RENDERERS:
        _, renderer = _RENDERERS.popitem()
        try:
            renderer.close()
        except Exception as error:  # pragma: no cover - defensive
            errors.append(error)
    _camera_frame_counters.clear()
    _camera_gimbals.clear()
    _camera_projectors.clear()
    _label_tables.clear()
    if errors:
        raise RuntimeError(
            "[CameraObservation] renderer cleanup failed: "
            + "; ".join(str(error) for error in errors)
        )


# MjvOption cache keyed by the selected geom-group tuple (render_scene passes
# raycastGeomGroups as the scene's geom-group visibility mask).
_SCENE_OPTIONS = {}


def _camera_scene_option(geom_groups):
    key = tuple(geom_groups)
    option = _SCENE_OPTIONS.get(key)
    if option is None:
        option = mujoco.MjvOption()
        if geom_groups:
            selected = set(geom_groups)
            # Groups beyond MuJoCo's 6 slots never enable, exactly like the
            # TS includes() filter that can never match them either.
            option.geomgroup[:] = [
                1 if group in selected else 0 for group in range(6)
            ]
        # MuJoCo's viewer aids are not scene geometry in the browser, whose
        # camera observation ignores tendons and debug layers and draws no
        # site markers: keep them out of every camera observation.
        for flag in ("mjVIS_TENDON", "mjVIS_RANGEFINDER", "mjVIS_PERTOBJ"):
            option.flags[getattr(mujoco.mjtVisFlag, flag)] = 0
        option.sitegroup[:] = 0
        _SCENE_OPTIONS[key] = option
    return option


def _update_camera_scene(renderer, model, data, config):
    """``mjv_updateScene`` with this camera's geom-group filter.

    The camera MuJoCo derives here is overwritten right after (the pose and
    frustum are written into ``scene.camera`` by hand).
    """
    # This mujoco build has no MjvCamera.fovy; the free-camera vertical fov
    # lives on the model's visual globals, so borrow it for the update and
    # restore it immediately (the frustum is already baked into scene.camera).
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    previous_fovy = float(model.vis.global_.fovy)
    model.vis.global_.fovy = config["fov"]
    try:
        renderer.update_scene(
            data,
            camera=camera,
            scene_option=_camera_scene_option(config["raycastGeomGroups"]),
        )
    finally:
        model.vis.global_.fovy = previous_fovy


def _excluded_geom_ids(model, exclusions):
    """The geoms a camera must not draw: the excluded ones and those of excluded bodies."""
    geom_ids = sorted(int(value) for value in exclusions["geom_ids"])
    body_ids = sorted(int(value) for value in exclusions["body_ids"])
    if body_ids:
        owned = np.flatnonzero(np.isin(np.asarray(model.geom_bodyid).reshape(-1), body_ids))
        geom_ids = sorted(set(geom_ids) | set(int(value) for value in owned))
    return np.asarray(geom_ids, dtype=np.int64)


@contextlib.contextmanager
def _camera_scene(renderer, model, data, config, exclusions):
    """The camera's view of the scene: viewer aids left out and the excluded
    geoms hidden for the scene MuJoCo builds here.

    An excluded geom is taken out by clearing its alpha while the scene is
    built (MuJoCo skips fully transparent geoms, the browser hides the
    object); the model field is put back as soon as the scene exists, also
    when the update raises, so nothing leaks into the main viewport or a later
    render.
    """
    hidden = _excluded_geom_ids(model, exclusions)
    saved = model.geom_rgba[hidden, 3].copy() if len(hidden) else None
    if saved is not None:
        model.geom_rgba[hidden, 3] = 0
    try:
        _update_camera_scene(renderer, model, data, config)
    finally:
        if saved is not None:
            model.geom_rgba[hidden, 3] = saved
    yield renderer.scene


def _write_view(scene, position, forward, up, near, far, half_width, half_top, half_bottom, center):
    for side in (0, 1):
        view = scene.camera[side]
        view.pos[:] = position
        view.forward[:] = forward
        view.up[:] = up
        view.frustum_near = near
        view.frustum_far = far
        view.frustum_bottom = half_bottom
        view.frustum_top = half_top
        view.frustum_center = center
        # 0 lets mjr_render derive the halfwidth from the viewport aspect
        # (the full-sensor aspect); a nonzero value pins it instead.
        view.frustum_width = half_width
        view.orthographic = 0


def _direct_pinhole_intrinsics(config):
    """The ``fx/fy/cx/cy`` of a pinhole that renders directly, else None.

    A pinhole with intrinsics and no distortion gets the off-axis frustum of
    its calibration; every other direct camera keeps the perspective
    projection of its ``fov``.
    """
    projection = config.get("projection")
    if projection is None or projection.get("resampled"):
        return None
    lens = projection.get("lens")
    if lens is None or lens.get("model") != "pinhole":
        return None
    return lens["intrinsics"]


def _write_camera_view(scene, config, position, basis):
    """Write the camera's view (pose and projection) into the scene cameras.

    ``basis`` comes from ``_camera_orientation`` (columns: right, up, back).
    """
    forward = -basis[:, 2]
    up = basis[:, 1]
    near, far = config["near"], config["far"]
    intrinsics = _direct_pinhole_intrinsics(config)
    if intrinsics is not None:
        width, height = config["width"], config["height"]
        fx, fy, cx, cy = (intrinsics[key] for key in ("fx", "fy", "cx", "cy"))
        # The frustum that puts the centre of pixel (x, y) at
        # ((x + 0.5 - cx) / fx, -(y + 0.5 - cy) / fy) on the z = -near plane.
        _write_view(
            scene, position, forward, up, near, far,
            near * width / (2 * fx), near * cy / fy, -near * (height - cy) / fy,
            near * (width - 2 * cx) / (2 * fx),
        )
        return
    half_height = near * math.tan(math.radians(config["fov"]) / 2)
    horizontal_fov = config["horizontalFov"]
    half_width = (0.0 if horizontal_fov is None else
                  near * math.tan(math.radians(horizontal_fov) / 2))
    _write_view(
        scene, position, forward, up, near, far, half_width, half_height, -half_height, 0.0
    )


def _camera_render(renderer, model, data, config, gimbal_angles=None):
    """Render the full sensor, with an optional independent horizontal FoV.

    A zero frustum_width preserves MuJoCo's viewport-derived horizontal view.
    Otherwise MuJoCo uses this field as the frustum *halfwidth*. Cropping is
    applied to the full frame later, matching the browser's setViewOffset.
    A pinhole with ``fx/fy/cx/cy`` gets the off-axis frustum of its
    calibration instead. Returns the camera's orientation (``basis``).
    """
    position, basis = _camera_orientation(model, data, config, gimbal_angles)
    _update_camera_scene(renderer, model, data, config)
    _write_camera_view(renderer.scene, config, position, basis)
    return basis


def _depth_meters(renderer, model, near, far):
    """Renderer depth readback in metres (view-Z, like the TS linear readback).

    ``mujoco.Renderer`` undoes the GL projection using
    ``model.vis.map.znear/zfar * stat.extent`` while the scene camera renders
    with the given near/far, so the model maps are borrowed for the read to
    keep the linearization exact (restored immediately).
    """
    extent = float(model.stat.extent)
    previous = (float(model.vis.map.znear), float(model.vis.map.zfar))
    model.vis.map.znear = near / extent
    model.vis.map.zfar = far / extent
    renderer.enable_depth_rendering()
    try:
        depth = np.asarray(renderer.render(), dtype=np.float32)
    finally:
        model.vis.map.znear, model.vis.map.zfar = previous
        renderer.disable_depth_rendering()
    return depth


def _render_depth_meters(renderer, model, config):
    """Full-sensor depth in metres (view-Z), linearized with the config's planes."""
    depth = _depth_meters(renderer, model, config["near"], config["far"])
    if depth.shape != (config["fullHeight"], config["fullWidth"]):
        raise _error(
            "CameraObservation",
            f"renderer produced depth {depth.shape[1]}x{depth.shape[0]}, "
            f'expected {config["fullWidth"]}x{config["fullHeight"]}',
        )
    return depth


def _render_label_ids(renderer, width, height):
    """Geom label ids of a frame through MuJoCo's segmentation rendering.

    One render pass writes the id of the geom each pixel centre hits
    (``geom id + 1``); a pixel that hits nothing, or a non-geom object that
    occludes, reads 0, the id the browser's label pass gives it too.
    """
    renderer.enable_segmentation_rendering()
    try:
        segmentation = np.asarray(renderer.render())
    finally:
        renderer.disable_segmentation_rendering()
    if segmentation.shape != (height, width, 2):
        raise _error(
            "CameraObservation",
            f"renderer produced labels {segmentation.shape}, "
            f"expected {width}x{height}x2",
        )
    is_geom = segmentation[..., 1] == mujoco.mjtObj.mjOBJ_GEOM.value
    return np.where(is_geom, segmentation[..., 0] + 1, 0).astype(np.int64)


# ---------------------------------------------------------------------------
# cameraObservationRuntime.ts + cameraDepthCorruption.ts depth post-processing
# ---------------------------------------------------------------------------

_GAUSSIAN_KERNELS = {}


def _gaussian_kernel(kernel_size, sigma):
    """1-D gaussian weights exp(-k^2 / 2 sigma^2) and their sum."""
    key = (kernel_size, sigma)
    cached = _GAUSSIAN_KERNELS.get(key)
    if cached is None:
        offsets = np.arange(-(kernel_size // 2), kernel_size // 2 + 1, dtype=np.float64)
        weights = np.exp(-(offsets * offsets) / (2.0 * sigma * sigma))
        cached = (weights, float(weights.sum()))
        _GAUSSIAN_KERNELS[key] = cached
    return cached


def _apply_gaussian_blur(frame, kernel_size, sigma):
    """``applyGaussianBlur``: separable 'same' convolution, edge replication.

    Horizontal pass into a scratch buffer, then vertical pass back, each
    normalized by the kernel weight sum — the exact TS pass order (scale and
    clip already happened; the caller applies them first).
    """
    weights, weight_sum = _gaussian_kernel(kernel_size, sigma)
    radius = kernel_size // 2
    height, width = frame.shape

    padded = np.pad(frame.astype(np.float64), ((0, 0), (radius, radius)), mode="edge")
    accumulator = np.zeros((height, width), dtype=np.float64)
    for k in range(kernel_size):
        accumulator += weights[k] * padded[:, k:k + width]
    scratch = (accumulator / weight_sum).astype(np.float32)

    padded = np.pad(scratch.astype(np.float64), ((radius, radius), (0, 0)), mode="edge")
    accumulator = np.zeros((height, width), dtype=np.float64)
    for k in range(kernel_size):
        accumulator += weights[k] * padded[k:k + height, :]
    frame[:] = (accumulator / weight_sum).astype(np.float32)


def _fnv1a_hash(text):
    """``hashString``: FNV-1a over UTF-16 code units."""
    value = 2166136261
    for char in str(text):
        value = ((value ^ ord(char)) * 16777619) & 0xFFFFFFFF
    return value


def _imul32(a, b):
    """``Math.imul``: 32-bit wrap-around multiply."""
    return (int(a) * int(b)) & 0xFFFFFFFF


def _mulberry32_uniforms(state, count):
    """The first ``count`` uniforms of ``seededRandom``'s mulberry32 stream.

    mulberry32 advances its state linearly (``state += 0x6d2b79f5``), so the
    whole draw sequence is the arithmetic progression of states scrambled in
    parallel — the same values the TS closure yields, consumed in order.
    """
    steps = np.arange(1, count + 1, dtype=np.uint64)
    value = (np.uint64(state & 0xFFFFFFFF) + steps * np.uint64(0x6D2B79F5)).astype(
        np.uint32
    )
    value = (value ^ (value >> np.uint32(15))) * (value | np.uint32(1))
    value = value ^ (value + (value ^ (value >> np.uint32(7))) * (value | np.uint32(61)))
    return (value ^ (value >> np.uint32(14))).astype(np.float64) / 4294967296.0


def _camera_depth_corruption_enabled(config):
    """``cameraDepthCorruptionEnabled``."""
    return (
        config["depthNoiseStd"] > 0
        or config["depthNoiseDistanceStd"] > 0
        or config["depthDropoutProbability"] > 0
        or config["depthDropoutPatchCount"] > 0
    )


def _corrupt_camera_depth(config, node_id, frame_index, frame):
    """``corruptCameraDepth`` on the cropped, scaled, blurred depth frame.

    The uniform stream is seeded ``seed ^ FNV1a(nodeId) ^ imul(frameIndex+1,
    0x9e3779b1)`` and consumed exactly like the TS closure: gaussian noise
    (two uniforms per active pixel, row-major), pixel dropout (one per pixel),
    then patch dropout (two per patch). Transcendental results may differ
    from the JS engine in the last ulp; the stream and ordering do not.
    """
    width, height = config["width"], config["height"]
    total = width * height
    flat = frame.reshape(-1)
    state = (
        int(config["depthNoiseSeed"])
        ^ _fnv1a_hash(node_id)
        ^ _imul32(frame_index + 1, 0x9E3779B1)
    ) & 0xFFFFFFFF
    miss_depth = min(max(config["far"] / config["depthScale"], 0.0), 1.0)
    offset = 0

    noise_std = config["depthNoiseStd"]
    distance_std = config["depthNoiseDistanceStd"]
    if noise_std > 0 or distance_std > 0:
        std = noise_std + flat.astype(np.float64) * distance_std
        active = np.flatnonzero(std > 0)
        if len(active):
            uniforms = _mulberry32_uniforms(state, offset + 2 * len(active))[offset:]
            offset += 2 * len(active)
            u1 = np.maximum(uniforms[0::2], 2.0**-52)
            u2 = uniforms[1::2]
            gaussian = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)
            flat[active] = np.clip(
                flat[active].astype(np.float64) + gaussian * std[active], 0.0, 1.0
            ).astype(np.float32)

    probability = config["depthDropoutProbability"]
    if probability > 0:
        uniforms = _mulberry32_uniforms(state, offset + total)[offset:]
        flat[uniforms < probability] = np.float32(miss_depth)

    patch_count = config["depthDropoutPatchCount"]
    radius = config["depthDropoutPatchRadius"]
    if patch_count > 0:
        uniforms = _mulberry32_uniforms(state, offset + 2 * patch_count)[offset:]
        radius_sq = radius * radius
        for patch in range(patch_count):
            center_x = int(math.floor(uniforms[2 * patch] * width))
            center_y = int(math.floor(uniforms[2 * patch + 1] * height))
            for y in range(max(center_y - radius, 0), min(center_y + radius, height - 1) + 1):
                for x in range(max(center_x - radius, 0), min(center_x + radius, width - 1) + 1):
                    dx = x - center_x
                    dy = y - center_y
                    if dx * dx + dy * dy <= radius_sq:
                        frame[y, x] = np.float32(miss_depth)


# ---------------------------------------------------------------------------
# cameraObservationRuntime.ts render(): pose, gimbal, exclusions, label table
# ---------------------------------------------------------------------------


def _is_step_number(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _gimbal_target(parameters, name, axis):
    value = parameters(name)
    if not _is_step_number(value) or not math.isfinite(float(value)):
        raise _error(
            "CameraObservation",
            f'gimbal.{axis} reads parameter "{name}", which has no value this control step',
        )
    return float(value)


def _advance_camera_gimbal(node_id, config, parameters, sim_time):
    """Move the gimbal to the targets of this control step; its actual angles in radians.

    The targets are the parameter values of this control step, read the way
    the controller of the same step reads them. Rendering the same control
    step again gives the same angles: the stages advance by simulation time
    and only move when that time has moved. ``None`` for a camera without a
    gimbal.
    """
    preset = config["gimbal"]
    if preset is None:
        _camera_gimbals.pop(node_id, None)
        return None
    if not callable(parameters):
        raise _error(
            "CameraObservation",
            "a camera on a gimbal needs the project parameter getter of this control step",
        )
    signature = json.dumps(preset, sort_keys=True)
    entry = _camera_gimbals.get(node_id)
    if entry is None or entry["signature"] != signature:
        entry = {"signature": signature, "state": CameraGimbalState(preset)}
        _camera_gimbals[node_id] = entry
    state = entry["state"]
    target = {
        axis: (
            _gimbal_target(parameters, preset[axis]["parameter"], axis)
            if preset[axis] is not None else 0.0
        )
        for axis in ("pan", "tilt")
    }
    return state.update(target, sim_time)


def _camera_label_table_for(model, config):
    """Resolve the semantic or thermal preset against the model, once per model and preset.

    Unknown names and two entries claiming one geom or body throw here.
    """
    signature = json.dumps(
        [config["outputMode"], config["semanticClasses"], config["thermal"]], sort_keys=True
    )
    for entry_model, entry_signature, table in _label_tables:
        if entry_model is model and entry_signature == signature:
            return table
    table = camera_label_table(model, config)
    _label_tables.append((model, signature, table))
    return table


def _projector_for(node_id, config):
    """Where every output pixel of this camera reads in its source faces, built once
    per projection; an invalid configuration throws and leaves the previous one."""
    projection = config["projection"]
    face_size = projection["faceSize"] if projection else None
    if projection is None or not projection["resampled"] or face_size is None:
        raise _error(
            "CameraObservation",
            "the projector needs a resampled camera with projectionFaceSize",
        )
    signature = json.dumps(
        [projection["lens"], face_size, config["width"], config["height"]], sort_keys=True
    )
    entry = _camera_projectors.get(node_id)
    if entry is None or entry["signature"] != signature:
        lookup = build_projection_lookup(
            projection["lens"], config["width"], config["height"], face_size
        )
        entry = {"signature": signature, "lookup": lookup}
        _camera_projectors[node_id] = entry
    return entry["lookup"]


def _label_frame(label_ids, table):
    """Label id per pixel -> class id or degrees Celsius, through the table."""
    if label_ids.size:
        highest = int(label_ids.max())
        if highest >= len(table):
            first = int(np.argmax((label_ids >= len(table)).reshape(-1)))
            raise _error(
                "CameraObservation",
                f"label pixel {first} decodes to id {int(label_ids.reshape(-1)[first])}, "
                f"but the model only has {len(table)} label ids",
            )
    return table[label_ids].astype(np.float32).reshape(-1)


def _render_direct(model, data, config, channels, gimbal_angles, exclusions, table):
    """Channels rendered straight through the perspective camera, at the full
    sensor resolution; the caller crops."""
    renderer = _renderer_for(model, config["fullWidth"], config["fullHeight"])
    scene = renderer.scene
    with _camera_scene(renderer, model, data, config, exclusions):
        position, basis = _camera_orientation(model, data, config, gimbal_angles)
        _write_camera_view(scene, config, position, basis)
        frames = {}
        for channel in channels:
            if channel == "rgb":
                renderer.disable_depth_rendering()
                rgb = np.asarray(renderer.render(), dtype=np.uint8)
                if rgb.shape != (config["fullHeight"], config["fullWidth"], 3):
                    raise _error(
                        "CameraObservation",
                        f"renderer produced RGB {rgb.shape[1]}x{rgb.shape[0]}, "
                        f'expected {config["fullWidth"]}x{config["fullHeight"]}',
                    )
                frames[channel] = rgb
            elif channel == "depth":
                frames[channel] = _render_depth_meters(renderer, model, config)
            else:
                frames[channel] = _render_label_ids(
                    renderer, config["fullWidth"], config["fullHeight"]
                )
    crop_y, crop_x, height, width = (
        config["cropY"], config["cropX"], config["height"], config["width"]
    )
    outputs = {}
    for channel, frame in frames.items():
        if channel == "rgb":
            outputs[channel] = (
                frame[crop_y : crop_y + height, crop_x : crop_x + width, :]
                .astype(np.float64) * (1.0 / 255.0)
            ).astype(np.float32)
        elif channel == "depth":
            outputs[channel] = frame[
                crop_y : crop_y + height, crop_x : crop_x + width
            ].astype(np.float64)
        else:
            outputs[channel] = _label_frame(
                frame[crop_y : crop_y + height, crop_x : crop_x + width], table
            )
    return outputs


def _render_resampled(model, data, config, node_id, channels, gimbal_angles, exclusions, table):
    """Channels of a fisheye, equirectangular or distorted-pinhole camera.

    The scene is drawn into the projection's source faces (each a perspective
    view of the same camera pose) and every output pixel takes the source
    texel its ray looks up: depth and label ids point-sampled, colour
    bilinear. A cube face reports the distance along its ray; the pinhole
    face keeps the z-depth. Pixels without a direction read opaque black,
    ``far`` metres, or label id 0.
    """
    lookup = _projector_for(node_id, config)
    faces = lookup["faces"]
    size = faces[0]["width"]
    near, far = config["near"], config["far"]
    renderer = _renderer_for(model, size, size)
    scene = renderer.scene
    images = {channel: [] for channel in channels}
    with _camera_scene(renderer, model, data, config, exclusions):
        position, basis = _camera_orientation(model, data, config, gimbal_angles)
        for face, view in zip(faces, face_views(basis, faces), strict=True):
            for channel in channels:
                payload = _PAYLOAD_OF[channel]
                face_near, face_far = face_clip_range(config, face, payload)
                half_height = face_near * view["tanHalfY"]
                _write_view(
                    scene, position, view["forward"], view["up"], face_near, face_far,
                    face_near * view["tanHalfX"], half_height, -half_height, 0.0,
                )
                if payload == "rgb":
                    renderer.disable_depth_rendering()
                    images[channel].append(np.asarray(renderer.render(), dtype=np.uint8))
                elif payload == "depth":
                    depth = _depth_meters(renderer, model, face_near, face_far)
                    images[channel].append(
                        face_depth_to_range(depth, face, near, far)
                    )
                else:
                    images[channel].append(_render_label_ids(renderer, size, size))
    valid = lookup["slot"] >= 0
    outputs = {}
    for channel in channels:
        payload = _PAYLOAD_OF[channel]
        frame = resample_faces(images[channel], lookup, linear=payload == "rgb")
        if payload == "rgb":
            outputs[channel] = (frame * (1.0 / 255.0)).astype(np.float32)
        elif payload == "depth":
            outputs[channel] = np.where(valid, frame, far)
        else:
            outputs[channel] = _label_frame(frame.astype(np.int64), table)
    return outputs


def _depth_channel(config, node_id, depth_meters):
    """The TS depth chain on a metres frame: ``clamp01(meters / depthScale)``
    -> separable gaussian blur -> seeded corruption."""
    frame_index = _camera_frame_counters.get(node_id, 0)
    _camera_frame_counters[node_id] = frame_index + 1
    depth = np.clip(
        np.asarray(depth_meters, dtype=np.float64) * (1.0 / config["depthScale"]), 0.0, 1.0
    ).astype(np.float32)
    if config["depthGaussianKernelSize"] > 1:
        _apply_gaussian_blur(
            depth, config["depthGaussianKernelSize"], config["depthGaussianSigma"]
        )
    if _camera_depth_corruption_enabled(config):
        _corrupt_camera_depth(config, node_id, frame_index, depth)
    return depth.reshape(-1)


def camera_frames(model, data, spec, parameters=None, sim_time=None):
    """Render one camera observation into a flat float32 frame list.

    Mirrors the browser pipeline end to end. The camera's pose (target,
    frame, mount offset, gimbal, rest rotation) is resolved first; a pinhole
    then renders the sensor's full resolution (``fullWidth`` x
    ``fullHeight``, vertical ``fov`` or the ``fx/fy/cx/cy`` off-axis frustum)
    and the ``cropX``/``cropY``/``width``/``height`` window is cropped out
    (TS does the same through ``setViewOffset`` while rendering at the crop
    size); a resampled camera (fisheye, equirectangular, pinhole with
    ``distortion``) takes its whole frame from ``width`` x ``height`` rays
    through ``projectionFaceSize`` source faces. The depth channel then runs
    the TS post-processing chain in order: ``clamp01(meters / depthScale)``
    -> separable gaussian blur -> seeded corruption (noise / pixel dropout /
    patch dropout). RGB is the render scaled to [0, 1]; ``semantic`` and
    ``thermal`` publish one value per pixel (class id, degrees Celsius) with
    no normalisation, blur or noise.

    Channel order follows ``cameraOutputChannels``: ``rgb`` -> [H*W*3],
    ``depth`` -> [H*W], ``semantic`` / ``thermal`` -> [H*W], ``rgbd`` ->
    [rgb, depth]; a zero frame-age slot follows when ``includeAgeSteps``
    (native rendering is synchronous, so the age is always 0 steps) and the
    ``[pan, tilt]`` gimbal angles of this frame, in radians, when
    ``includeGimbalAngles``.

    ``parameters`` is the project parameter getter of this control step
    (``name -> value``, None when undeclared) and ``sim_time`` the
    simulation time of that step; a gimbal advances by it. Exclusions
    (``excludeGeoms`` / ``excludeBodies`` / ``excludeBodyTrees``) hide their
    geoms from every mode for the duration of the render, and unknown names
    fail before anything is drawn.

    The noise stream keys on the node id (``fill_observation`` injects it) and
    a per-node frame counter that ``ObservationProcessor.reset`` /
    ``reset_camera_observation_state`` re-anchor, so replays with the same
    seed reproduce the same frames.

    Deliberate differences from the TS readback path: depth comes from the
    native float32 depth buffer instead of the packed-rgba8 24-bit encoding
    (no readback quantization), and the async readback cadence fields
    (``readbackMode``/``*ReadbackMs``/``readbackPipelineDepth``) are parsed
    and validated but inert — rendering is synchronous. MuJoCo's own viewer
    aids (tendon lines, site and rangefinder markers) are never drawn, which
    matches the browser scene. Label ids only ever name geoms natively: the
    body-owned visual meshes of OBJ models have no MuJoCo counterpart, so
    ``bodies`` / ``bodyTrees`` selectors reach exactly the geoms of those
    bodies.
    """
    spec = dict(spec or {})
    config = read_camera_config(spec)
    node_id = str(spec.get("nodeId") if spec.get("nodeId") is not None else "")
    include_age = spec.get("includeAgeSteps") is True
    include_gimbal = spec.get("includeGimbalAngles") is True
    if sim_time is None:
        sim_time = float(data.time)
    gimbal_angles = _advance_camera_gimbal(node_id, config, parameters, sim_time)
    if include_gimbal and gimbal_angles is None:
        raise _error(
            "botlab",
            f'Camera node "{node_id}" asks for gimbal angles, but sensor '
            f'"{spec.get("resourceId")}" has no gimbal in its preset',
        )
    exclusions = resolve_camera_exclusions(
        model, config["excludeGeoms"], config["excludeBodies"], config["excludeBodyTrees"]
    )
    channels = camera_output_channels(config["outputMode"])
    table = None
    if any(_PAYLOAD_OF[channel] == "label" for channel in channels):
        table = _camera_label_table_for(model, config)

    if camera_resamples(config):
        outputs = _render_resampled(
            model, data, config, node_id, channels, gimbal_angles, exclusions, table
        )
    else:
        outputs = _render_direct(model, data, config, channels, gimbal_angles, exclusions, table)

    frames = []
    for channel in channels:
        if channel == "rgb":
            frames.append(outputs[channel].reshape(-1))
        elif channel == "depth":
            frames.append(_depth_channel(config, node_id, outputs[channel]))
        else:
            frames.append(outputs[channel])
    if include_age:
        frames.append(np.zeros(1, dtype=np.float32))
    if include_gimbal:
        frames.append(
            np.asarray(
                [gimbal_angles["pan"], gimbal_angles["tilt"]], dtype=np.float32
            ).reshape(CAMERA_GIMBAL_ANGLES_WIDTH)
        )
    return frames
