"""Observation assembly for the native MuJoCo runtime — TypeScript mirror.

This module ports the "data extraction" half of the browser observation
pipeline to native ``mujoco`` + ``numpy``, one source file per counterpart:

- ``ObservationProcessor`` mirrors
  ``src/domain/runtime/engine/processors/ObservationProcessor.ts`` (passive
  buffer holder: ``init``/``set_data``/``set_data_all``, ``compute`` no-op)
  and ``REGISTRY`` maps every ``obs-*`` node type of SimulationEngine.ts's
  ``ProcessorRegistry`` to it.
- ``fill_observation`` mirrors the per-control-step binding loop of
  ``mujocoPolicyController.ts`` (L450-510): camera bindings get whole frame
  lists, height scans are validated against their declared dim, obs-commands
  receive the parameter injection, everything else flows through
  ``get_mujoco_observation`` into ``processor.set_data``. An obs-constant
  node is held after that fill while every reader of its buffer is a
  built-in processor that leaves its input alone.
- ``get_mujoco_observation`` mirrors ``mujocoObservations.ts``
  (qpos/qvel/dof slices, imu, projected gravity, base height and velocities,
  constants, commands, actions, mujoco queries) with the slice/transform
  chain of ``mujocoObservationTransforms.ts``.
- ``read_mujoco_access_query`` mirrors ``mujocoAccessRegistry.ts``; body
  velocities are derived exactly like ``mujocoWorkerSnapshots.ts``.
- ``height_scan`` mirrors ``heightScanObservation.ts`` +
  ``mujocoWorkerHeightScan.ts``.
- ``_ray_scan`` mirrors ``rayScanObservation.ts`` +
  ``mujocoWorkerRayScan.ts`` (``obs-ray-scan``) and ``_sensor_samples`` the
  model half of ``sensorSamplesObservation.ts`` +
  ``mujocoWorkerSensorSamples.ts`` (``obs-sensor-samples``); both nodes go
  through the same passive holder and are fed by ``fill_observation`` from
  the readings the physics adapter keeps (``_physics_scans.ScanRuntime``).
  Which cast ``_ray_scan`` uses — the worker's one ``mj_multiRay``, the same
  without its cutoff prune, or a ray at a time — is measured on the installed
  MuJoCo at the first cast and reported by ``ray_scan_cast_strategy()``.
- ``camera_frames`` mirrors the frame contract of ``cameraObservation.ts``
  and the pose algebra of ``cameraObservationPose.ts`` (Three.js camera
  conventions mapped back into MuJoCo world coordinates), rendering through
  ``mujoco.Renderer``. ``read_camera_config`` mirrors
  ``cameraObservationConfig.ts`` (including the sensor-resource-config merge
  that ``mujocoPolicyController.ts`` ``parseNode`` performs for obs-camera
  nodes) and the depth post-processing chain of
  ``cameraObservationRuntime.ts`` + ``cameraDepthCorruption.ts``: render the
  full pinhole sensor, crop the observation window, scale by ``depthScale``
  with a [0, 1] clamp, blur with the separable gaussian, then apply the
  seeded depth corruption. The label modes (``semantic`` / ``thermal``:
  ``cameraObservationLabel*.ts`` + ``cameraObservationLabels.ts`` +
  ``cameraObservationObjects.ts``) live in ``_camera_labels``, the lens
  geometry and ``projection`` preset (``cameraObservationProjection.ts`` +
  ``cameraWideGeometry.ts``) in ``_camera_projection``, the resampling of a
  fisheye / equirectangular / distorted pinhole (``cameraWideProjection.ts``)
  in ``_camera_wide`` and the rate-limited gimbal (``cameraGimbal.ts``) in
  ``_camera_gimbal``. Deliberate differences are documented on
  ``camera_frames``.
- ``_user_input`` mirrors ``userInput.ts`` (``obs-user-input``): the keys a
  ``user_input()`` node declares and the four gamepad slots, read from the
  same interactive input snapshot ``obs-commands`` reads.

Deliberate differences, all documented in place:

- ``obs-commands`` input is an explicit snapshot (``_command_input``): with no
  presentation page attached it is neutral, so axis modes keep parameter /
  project defaults, key-gated mappings are inactive and button modes emit the
  neutral command code 0 — the browser's no-input behavior. A display session
  feeds it the page's raw key / gamepad / touch state and ``_command_input``
  replays the browser pipeline (keyboard ramp, joymap pad binding and stick
  sampling, touch axes, button combos) at the control step; its own
  differences (rAF sampling cadence, unported script-store writers) are
  documented on the module.
- Contact timing / per-body contact force query fields are maintained by the
  physics layer (aggregation is task T6); the query registry keeps the full
  field-name contract and reads those fields from an optional snapshot
  mapping, failing explicitly when the physics layer has not published it.
- Native MjData exposes 2-D arrays (``xquat`` (nbody, 4), ``cvel`` (nbody, 6),
  ...); every slice flattens the view first so index arithmetic matches the
  flat TS arrays. Outputs are ``np.float32`` copies, never aliases into
  MjData.

Requires the runtime extras (``numpy``, ``mujoco``).
"""

import math
from collections.abc import Mapping
from operator import is_ as is_same

import numpy as np

try:
    import mujoco
except ImportError as _error:  # pragma: no cover - environment guard
    from .._deps import RUNTIME_INSTALL_HINT

    raise ImportError(f"The native observation layer requires mujoco. {RUNTIME_INSTALL_HINT}") from _error

# Names this package dispatches through, pulled from the submodules. The
# redundant ``as`` aliases are deliberate re-exports of names that other modules
# and the tests reach through ``botlab._runtime._observations``: ``_physics``,
# ``_host_runtime`` and ``_headless`` import the public ones lazily, and
# ``tests/runtime/test_observations.py`` / ``test_camera_projection.py`` call the
# private helpers directly.
from ._camera import _apply_gaussian_blur as _apply_gaussian_blur
from ._camera import _camera_depth_corruption_enabled as _camera_depth_corruption_enabled
from ._camera import _camera_pose as _camera_pose
from ._camera import _camera_render as _camera_render
from ._camera import _corrupt_camera_depth as _corrupt_camera_depth
from ._camera import _create_renderer as _create_renderer
from ._camera import _fnv1a_hash as _fnv1a_hash
from ._camera import _mulberry32_uniforms as _mulberry32_uniforms
from ._camera import _render_depth_meters as _render_depth_meters
from ._camera import camera_frames as camera_frames
from ._camera import dispose_camera_renderers as dispose_camera_renderers
from ._camera import reset_camera_observation_state
from ._camera_config import CAMERA_GIMBAL_ANGLES_WIDTH as CAMERA_GIMBAL_ANGLES_WIDTH
from ._camera_config import (
    CAMERA_OBSERVATION_NODE_TYPE,
    camera_channel_sizes,
)
from ._camera_config import camera_frame_size as camera_frame_size
from ._camera_config import camera_output_channels as camera_output_channels
from ._camera_config import camera_output_mode as camera_output_mode
from ._camera_config import read_camera_config as read_camera_config
from ._commands import DEFAULT_COMMAND_DIM as DEFAULT_COMMAND_DIM
from ._commands import _clamp as _clamp
from ._commands import _command_vector, _write_command_parameters
from ._commands import _mapped_command_vector as _mapped_command_vector
from ._commands import _object_command_vector as _object_command_vector
from ._commands import (
    _pose_velocity_command_vector as _pose_velocity_command_vector,
)
from ._commands import _pose_velocity_state_by_node as _pose_velocity_state_by_node
from ._commands import clear_injected_commands as clear_injected_commands
from ._commands import clear_pose_velocity_states as clear_pose_velocity_states
from ._commands import command_axis_config as command_axis_config
from ._commands import set_injected_command as set_injected_command
from ._kinematics import (
    _base_angular_velocity,
    _base_height,
    _base_linear_velocity,
    _projected_gravity_quaternion,
    _root_qpos_offset,
    _root_quaternion,
    _root_qvel_offset,
    projected_gravity_from_quaternion,
)
from ._queries import read_mujoco_access_query
from ._ray_scan import RAY_SCAN_NODE_TYPE as RAY_SCAN_NODE_TYPE

# Reported under a name of its own: the package also deals with height scans and cameras.
from ._ray_scan import cast_strategy as ray_scan_cast_strategy  # noqa: F401
from ._ray_scan import compute_ray_scan as compute_ray_scan
from ._ray_scan import compute_ray_scans as compute_ray_scans
from ._ray_scan import ray_scan_request as ray_scan_request
from ._ray_scan import scoped_body_index as scoped_body_index
from ._sensor_samples import SENSOR_SAMPLES_NODE_TYPE as SENSOR_SAMPLES_NODE_TYPE
from ._sensor_samples import prepare_sensor_sampler as prepare_sensor_sampler
from ._sensor_samples import sensor_sample_request as sensor_sample_request
from ._user_input import USER_INPUT_NODE_TYPE as USER_INPUT_NODE_TYPE
from ._user_input import user_input_vector as user_input_vector
from ._values import (
    _error,
    _finite_copy,
    _first_present,
    _flat,
    _float32_slice,
    _is_integer,
    _number,
    _positive_integer,
    configured_dim,
    constant_vector,
    parse_number_list,
    transform_vector,
    vector_from,
)

HEIGHT_SCAN_NODE_TYPE = "obs-height-scan"

# The vectors the physics layer samples outside the engine (mujocoPolicyController.ts
# SCAN_STEPS, the ray scan and sensor sample rows): where a step reads each and how
# its samples are named in errors.
_WORKER_SCANS = {
    RAY_SCAN_NODE_TYPE: {"read": "ray_scan", "samples": "ranges", "label": "Ray scan"},
    SENSOR_SAMPLES_NODE_TYPE: {
        "read": "sensor_samples", "samples": "rows", "label": "Sensor samples",
    },
}


# heightScanObservation.ts DEFAULT_HEIGHT_SCAN (config keys keep camelCase).
DEFAULT_HEIGHT_SCAN = {"frame": "yaw", "lift": 1.0, "maxDistance": 10.0}


# ---------------------------------------------------------------------------
# ObservationProcessor.ts mirror
# ---------------------------------------------------------------------------


class ObservationProcessor:
    """Passive source node: data is pushed in via ``set_data``/``set_data_all``.

    ``is_observation`` mirrors the TS engine's `instanceof
    ObservationProcessor` test: the executor collects these nodes into
    observation bindings the physics layer fills at each control step.
    """

    is_observation = True
    # ``compute`` does nothing, so an untraced step does not call it.
    passive = True
    #: Set by ``PlanExecutor`` on an obs-constant node of which every reader is a
    #: built-in processor that leaves its input alone. Only then does a fill
    #: leave the declared buffer in place (see ``fill_observation``).
    _constant_hold = False

    def __init__(self):
        self.output_buffers = [np.zeros(0, dtype=np.float32)]
        self._camera_node_id = None
        # obs-constant: the declared values, parsed once at the first fill.
        self._constant = None
        # The buffer holding them between fills, while ``_constant_hold`` says
        # so; None whenever the next fill has to hand out a fresh copy.
        self._constant_buffer = None

    def init(self, config, input_dims=None):
        config = config or {}
        self._camera_node_id = None
        self._constant = None
        self._constant_buffer = None
        output_dims = config.get("outputDims")
        if isinstance(output_dims, (list, tuple, np.ndarray)):
            buffers = []
            for index, dim in enumerate(output_dims):
                dim = _number(dim)
                if not _is_integer(dim) or dim <= 0:
                    raise _error(
                        "ObservationProcessor",
                        f"outputDims[{index}] must be a positive integer",
                    )
                buffers.append(np.zeros(int(dim), dtype=np.float32))
            self.output_buffers = buffers
            return

        if config.get("nodeType") == CAMERA_OBSERVATION_NODE_TYPE:
            # The executor's reset() re-anchors the camera noise stream per
            # run (TS resetOutput clears the depth frame indexes).
            self._camera_node_id = config.get("nodeId")
            # One buffer per channel of the output mode (rgb, depth, rgbd,
            # semantic, thermal), then the optional frame-age and gimbal-angle
            # slots: the slot order of ObservationProcessor.init in the browser.
            self.output_buffers = [
                np.zeros(size, dtype=np.float32) for size in camera_channel_sizes(config)
            ]
            return

        dim = config.get("dim")
        if dim is not None:
            value = _number(dim)
            if not math.isfinite(value) or value <= 0:
                raise _error(
                    "ObservationProcessor",
                    "dim must be a positive number when provided",
                )
            self.output_buffers[0] = np.zeros(int(math.floor(value)), dtype=np.float32)

    def set_data(self, data):
        self.set_output_data(0, data)

    def reset(self):
        """Controller reset hook: re-anchor the camera noise stream and fill a
        held constant again from its declaration."""
        if self._camera_node_id:
            reset_camera_observation_state(self._camera_node_id)
        self._constant_buffer = None

    def set_data_all(self, outputs):
        current = self.output_buffers
        if len(current) == len(outputs) and all(map(is_same, current, outputs)):
            return  # the same buffers are this node's outputs already: nothing to set again
        self.output_buffers = [None] * len(outputs)
        for slot, data in enumerate(outputs):
            self.set_output_data(slot, data)

    def compute(self, inputs=None):
        """Data is updated via set_data externally (no-op, like the TS class)."""

    def set_output_data(self, slot, data):
        """Write ``data`` into output slot ``slot`` (zero-copy for float32)."""
        array = np.asarray(data)
        if array.dtype == np.float32:
            # Keep the exact buffer object for the common 1-D case so
            # downstream zero-copy aliasing matches the TS reference swap.
            self.output_buffers[slot] = array if array.ndim == 1 else array.reshape(-1)
            return
        values = array.astype(np.float64).reshape(-1)
        if (
            slot >= len(self.output_buffers)
            or self.output_buffers[slot] is None
            or len(self.output_buffers[slot]) != len(values)
        ):
            while len(self.output_buffers) <= slot:
                self.output_buffers.append(None)
            self.output_buffers[slot] = np.zeros(len(values), dtype=np.float32)
        self.output_buffers[slot][:] = values
        # Written in place, over the buffer a held constant keeps: a replay's
        # own sample. The next fill restores the declared values.
        self._constant_buffer = None

    #: Internal alias kept for existing callers.
    _set_output_data = set_output_data


# The unwrapped accessors, captured before anyone installs wrapped class
# methods: a fast filler may keep the zero-copy float32 aliasing of set_data
# while checking that the processor still runs the original implementation.
_SET_DATA = ObservationProcessor.set_data
_SET_OUTPUT_DATA = ObservationProcessor.set_output_data
#: Public names of the unwrapped accessors for external fillers.
SET_DATA = _SET_DATA
SET_OUTPUT_DATA = _SET_OUTPUT_DATA


# Every obs-* node type of SimulationEngine.ts's ProcessorRegistry (the
# registry text is the source of truth; obs-camera, obs-height-scan,
# obs-ray-scan and obs-sensor-samples go through the same passive holder and
# are fed by fill_observation).
REGISTRY = {
    node_type: ObservationProcessor
    for node_type in (
        "obs-qpos",
        "obs-qvel",
        "obs-imu",
        "obs-constant",
        "obs-base-height",
        "obs-base-lin-vel",
        "obs-base-ang-vel",
        "obs-projected-gravity",
        "obs-commands",
        "obs-dof-pos",
        "obs-dof-vel",
        "obs-actions",
        CAMERA_OBSERVATION_NODE_TYPE,
        "obs-mujoco-query",
        HEIGHT_SCAN_NODE_TYPE,
        RAY_SCAN_NODE_TYPE,
        SENSOR_SAMPLES_NODE_TYPE,
        USER_INPUT_NODE_TYPE,
    )
}


def _dim_bounded_end(node_data, start, source, label):
    """Narrow an offset-based slice to the observation's declared dim."""
    raw = _first_present(node_data or {}, ("dim",))
    if raw is None or raw == "":
        return None
    dim = _number(raw)
    if not math.isfinite(dim) or dim <= 0:
        raise _error(
            "mujocoObservations",
            f"observation dimension must be positive, got {raw}",
        )
    end = start + int(math.floor(dim))
    if source is not None:
        length = len(_flat(source, label))
        if end > length:
            raise _error(
                "mujocoObservations",
                f"{label} slice {start}:{end} exceeds length {length}",
            )
    return end


def _raw_state_end(node_data, start, source, label):
    raw_indices = (node_data or {}).get("indices")
    if isinstance(raw_indices, (list, tuple)) and raw_indices and all(type(v) is int and v >= 0 for v in raw_indices):
        end = start + max(raw_indices) + 1
    else:
        indices = parse_number_list(raw_indices, "indices")
        if not indices:
            return _dim_bounded_end(node_data, start, source, label)
        if any(value < 0 or not _is_integer(value) for value in indices):
            raise _error("mujocoObservations", "indices must be non-negative integers")
        end = start + int(max(indices)) + 1
    if source is not None:
        length = len(_flat(source, label))
        if end > length:
            raise _error(
                "mujocoObservations",
                f"{label} slice {start}:{end} exceeds length {length}",
            )
    return end


def _imu_vector(context):
    quat = _root_quaternion(context)
    ang_vel = _base_angular_velocity(context)
    return np.concatenate([quat, ang_vel]).astype(np.float32)


def _actions_vector(context):
    node_data = context.get("nodeData") or {}
    model = context["model"]
    data = context["data"]
    raw = context.get("lastAction")
    raw_length = 0
    if raw is not None:
        try:
            raw_length = len(raw)
        except TypeError:
            raw_length = 0
    if raw_length > 0:
        fallback_dim = raw_length
    else:
        ctrl_length = 0
        try:
            ctrl_length = len(data.ctrl)
        except AttributeError:
            ctrl_length = 0
        fallback_dim = max(int(model.nu) or 0, ctrl_length or 0, 1)
    return transform_vector(
        vector_from(raw, configured_dim(node_data, fallback_dim), "obs-actions"),
        node_data,
    )


# ---------------------------------------------------------------------------
# Observation readers (mujocoObservations.ts OBSERVATION_READERS)
# ---------------------------------------------------------------------------


def _read_qpos(context):
    data, node_data = context["data"], context.get("nodeData")
    qpos_offset = context.get("qposOffset", 0)
    return transform_vector(
        _float32_slice(
            data.qpos,
            "data.qpos",
            qpos_offset,
            _raw_state_end(node_data, qpos_offset, data.qpos, "data.qpos"),
        ),
        node_data,
    )


def _read_qvel(context):
    data, node_data = context["data"], context.get("nodeData")
    qvel_offset = context.get("qvelOffset", 0)
    return transform_vector(
        _float32_slice(
            data.qvel,
            "data.qvel",
            qvel_offset,
            _raw_state_end(node_data, qvel_offset, data.qvel, "data.qvel"),
        ),
        node_data,
    )


def _read_dof_pos(context):
    model, data, node_data = context["model"], context["data"], context.get("nodeData")
    start = context.get("qposOffset", 0) + _root_qpos_offset(model, data, context)
    return transform_vector(
        _float32_slice(
            data.qpos,
            "data.qpos",
            start,
            _dim_bounded_end(node_data, start, data.qpos, "data.qpos"),
        ),
        node_data,
    )


def _read_dof_vel(context):
    model, data, node_data = context["model"], context["data"], context.get("nodeData")
    start = context.get("qvelOffset", 0) + _root_qvel_offset(model, data, context)
    return transform_vector(
        _float32_slice(
            data.qvel,
            "data.qvel",
            start,
            _dim_bounded_end(node_data, start, data.qvel, "data.qvel"),
        ),
        node_data,
    )


_OBSERVATION_READERS = {
    "obs-qpos": _read_qpos,
    "obs-qvel": _read_qvel,
    "obs-dof-pos": _read_dof_pos,
    "obs-dof-vel": _read_dof_vel,
    "obs-base-height": lambda context: transform_vector(
        _base_height(context), context.get("nodeData")
    ),
    "obs-base-lin-vel": lambda context: transform_vector(
        _base_linear_velocity(context), context.get("nodeData")
    ),
    "obs-base-ang-vel": lambda context: transform_vector(
        _base_angular_velocity(context), context.get("nodeData")
    ),
    "obs-projected-gravity": lambda context: transform_vector(
        projected_gravity_from_quaternion(_projected_gravity_quaternion(context)),
        context.get("nodeData"),
    ),
    "obs-imu": lambda context: transform_vector(
        _imu_vector(context), context.get("nodeData")
    ),
    "obs-constant": lambda context: constant_vector(context.get("nodeData")),
    "obs-commands": lambda context: _command_vector(
        context.get("nodeData"), context.get("nodeId"), context,
    ),
    "obs-actions": _actions_vector,
    "obs-mujoco-query": lambda context: transform_vector(
        read_mujoco_access_query(
            {
                "model": context["model"],
                "data": context["data"],
                "snapshot": context.get("snapshot"),
                **({"namePrefix": context["namePrefix"]} if context.get("namePrefix") else {}),
            },
            context.get("nodeData") or {},
        ),
        context.get("nodeData"),
    ),
    "obs-user-input": lambda context: user_input_vector(context.get("nodeData")),
}


def get_mujoco_observation(node_type, context):
    """``getMujocoObservation``: extract one observation vector.

    ``context``: ``{"nodeId"?, "model", "data", "nodeData"?, "lastAction"?,
    "qposOffset"?, "qvelOffset"?, "namePrefix"?, "snapshot"?}``.
    """
    if node_type == CAMERA_OBSERVATION_NODE_TYPE:
        raise _error(
            "mujocoObservations",
            "obs-camera requires renderer-backed camera observation",
        )
    reader = _OBSERVATION_READERS.get(node_type)
    if reader is None:
        raise _error(
            "mujocoObservations", f'unsupported observation type "{node_type}"'
        )
    return reader(context)


# ---------------------------------------------------------------------------
# heightScanObservation.ts + mujocoWorkerHeightScan.ts mirror
# ---------------------------------------------------------------------------


def _resolve_height_scan_body(model, spec, node_id):
    raw = spec.get("body")
    body = str(raw if raw is not None else "").strip()
    if not body:
        raise _error(
            "heightScan", f'node "{node_id}" needs the body it scans around'
        )
    if body.isascii() and body.isdigit():
        index = int(body)
        if 0 <= index < int(model.nbody):
            return index
        raise _error(
            "heightScan", f'node "{node_id}" body {index} is outside the model'
        )
    for index in range(int(model.nbody)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, index) or ""
        if name == body:
            return index
    raise _error("heightScan", f'node "{node_id}" body "{body}" was not found')


def height_scan(model, data, spec):
    """Terrain height under each sample point, in world coordinates.

    Mirrors ``computeHeightScan``: each sample casts a vertical ray from
    ``lift`` above the anchor body and reports ``origin_z - hit_distance``;
    a miss (or a hit beyond ``maxDistance``) reads as the full ``maxDistance``
    drop so the observation stays a fixed-width vector with a documented
    floor. ``mj_multiRay`` cannot batch this contract (the C API takes one
    shared origin while every sample point has its own origin; slanted rays
    would silently change hit semantics on non-flat terrain), so the port
    casts one ``mj_ray`` per point exactly like the TS worker, with the point
    rotation and clamping vectorized.
    """
    node_id = str(spec.get("nodeId") if spec.get("nodeId") is not None else "")
    points_raw = spec.get("points")
    if not isinstance(points_raw, (list, tuple, np.ndarray)) or len(points_raw) == 0:
        raise _error(
            "heightScan", f'node "{node_id}" needs a non-empty (x, y) point list'
        )
    points = np.asarray(points_raw, dtype=np.float64).reshape(-1)
    if len(points) % 2 != 0:
        raise _error(
            "heightScan", f'node "{node_id}" needs a non-empty (x, y) point list'
        )
    bad = np.flatnonzero(~np.isfinite(points))
    if len(bad):
        raise _error(
            "heightScan", f'node "{node_id}" point {int(bad[0]) // 2} is not finite'
        )

    lift = _number(DEFAULT_HEIGHT_SCAN["lift"] if spec.get("lift") is None else spec["lift"])
    if not math.isfinite(lift) or lift <= 0:
        raise _error("heightScan", f'node "{node_id}" lift must be a positive number')
    max_distance = _number(
        DEFAULT_HEIGHT_SCAN["maxDistance"]
        if spec.get("maxDistance") is None
        else spec["maxDistance"]
    )
    if not math.isfinite(max_distance) or max_distance <= 0:
        raise _error(
            "heightScan", f'node "{node_id}" maxDistance must be a positive number'
        )

    body_id = _resolve_height_scan_body(model, spec, node_id)
    xmat = _flat(data.xmat, "data.xmat")
    yaw = (
        0.0
        if spec.get("frame") == "world"
        else math.atan2(xmat[body_id * 9 + 3], xmat[body_id * 9 + 0])
    )
    cos, sin = math.cos(yaw), math.sin(yaw)
    origin = np.asarray(data.xpos[body_id], dtype=np.float64).copy()
    origin[2] += lift

    offsets = points.reshape(-1, 2)
    world_x = origin[0] + offsets[:, 0] * cos - offsets[:, 1] * sin
    world_y = origin[1] + offsets[:, 0] * sin + offsets[:, 1] * cos

    groups_raw = spec.get("geomGroups")
    if groups_raw is None:
        groups = np.ones(6, dtype=np.uint8)
    else:
        if not isinstance(groups_raw, (list, tuple, np.ndarray)) or len(groups_raw) != 6:
            raise _error("heightScan", f'node "{node_id}" geomGroups must contain 6 flags')
        groups = np.asarray(groups_raw, dtype=np.uint8)

    direction = np.array([0.0, 0.0, -1.0])
    distances = np.empty(len(offsets), dtype=np.float64)
    geom_id = np.zeros(1, dtype=np.int32)
    for index in range(len(offsets)):
        point = np.array([world_x[index], world_y[index], origin[2]])
        distances[index] = mujoco.mj_ray(
            model, data, point, direction, groups, True, body_id, geom_id
        )

    hits = np.where((distances >= 0) & (distances <= max_distance), distances, max_distance)
    return (origin[2] - hits).astype(np.float32)


# ---------------------------------------------------------------------------
# mujocoPolicyController.ts step-loop mirror
# ---------------------------------------------------------------------------


def fill_observation(binding, context):
    """Push one observation binding's data into its processor.

    ``binding``: ``{"nodeId", "type", "data", "processor", "qposOffset",
    "qvelOffset", "namePrefix"}`` (same shape as the engine's observation
    bindings; a controller group's also carry ``owner``, the robot whose plan
    compiled the node). ``context``: ``{"model", "data", "last_action",
    "parameters", "height_scan", "camera_frames", "ray_scan",
    "sensor_samples"}`` — ``last_action`` is one action, or ``{robot_id:
    action}`` for a group (an ``obs-actions`` node then reads its owner's) —
    ``height_scan``/``camera_frames`` are callables taking the node data spec
    (bind ``model``/``data`` with ``functools.partial``), invoked only for the
    matching node types; ``ray_scan``/``sensor_samples`` take the binding and
    return the vector the physics layer sampled for it, or None when this
    tick produced none. The last-action roll (controller writes its policy
    action back after the engine step) stays with the runtime loop; this
    layer only reads it.

    An obs-constant node is filled once and then held while every reader of
    its buffer is a built-in processor that leaves its input alone (the
    executor marks those nodes, ``PlanExecutor._hold_constants``); any other
    reader, a reset or a replay's ``set_data`` has the next fill hand out a
    fresh copy of the declared values again.
    """
    node_type = binding["type"]
    if node_type == "obs-constant":
        processor = binding["processor"]
        if isinstance(processor, ObservationProcessor):
            # The binding owns the values: parse the declaration once. A replay
            # may still replace them with its own sample through set_data.
            if processor._constant is None:
                processor._constant = constant_vector(binding["data"])
            buffer = processor._constant_buffer
            buffers = processor.output_buffers
            if buffer is not None and buffers and buffers[0] is buffer:
                # Held: the plan showed that nothing downstream writes into
                # this input, so one buffer serves every step. A replay's
                # set_data replaces it (another buffer, or the same one written
                # in place, which clears ``_constant_buffer``) and a reset drops
                # it: either way the next fill restores the declaration below.
                return
            # Downstream processors can retain or alias their input.
            value = processor._constant.copy()
            processor.set_data(value)
            if processor._constant_hold:
                processor._constant_buffer = value
            return

    node_id = binding["nodeId"]
    processor = binding["processor"]

    if node_type == CAMERA_OBSERVATION_NODE_TYPE:
        camera_frames = context.get("camera_frames")
        if not callable(camera_frames):
            raise _error(
                "botlab",
                f'Camera node "{node_id}" requires a camera_frames callable in '
                "the observation context",
            )
        spec = dict(binding.get("data") or {})
        # The depth noise stream keys on the node id, like the TS renderer's
        # per-nodeId depth frame index.
        spec.setdefault("nodeId", node_id)
        processor.set_data_all(camera_frames(spec))
        return

    if node_type == HEIGHT_SCAN_NODE_TYPE:
        height_scan = context.get("height_scan")
        if not callable(height_scan):
            raise _error(
                "botlab",
                f'Height scan node "{node_id}" requires a height_scan callable '
                "in the observation context",
            )
        spec = dict(binding.get("data") or {})
        spec.setdefault("nodeId", node_id)
        heights = height_scan(spec)
        expected = _positive_integer(
            (binding.get("data") or {}).get("dim"), f"{node_id}.dim"
        )
        if len(heights) != expected:
            raise _error(
                "botlab",
                f'Height scan "{node_id}" returned {len(heights)} samples, '
                f"expected {expected}",
            )
        processor.set_data(_finite_copy(heights, f"{node_id}.heights"))
        return

    if node_type in _WORKER_SCANS:
        # Ray scan ranges and physics-step sensor rows arrive the way terrain
        # heights do (mujocoPolicyController.ts SCAN_STEPS): the physics layer
        # sampled them with the previous tick's state and this reads one
        # vector per node. No index map, no scale: the vector is the observation.
        scan = _WORKER_SCANS[node_type]
        read = context.get(scan["read"])
        if not callable(read):
            raise _error(
                "botlab",
                f'{scan["label"]} node "{node_id}" requires a {scan["read"]} callable in '
                "the observation context",
            )
        values = read(binding)
        if values is None:
            # A tick that produced none hands over nothing; a declared node
            # that finds no reading fails when it is read, never reading zeros.
            raise _error("botlab", f'No {scan["label"].lower()} for node "{node_id}"')
        expected = _positive_integer(
            (binding.get("data") or {}).get("dim"), f"{node_id}.dim"
        )
        if len(values) != expected:
            raise _error(
                "botlab",
                f'{scan["label"]} "{node_id}" returned {len(values)} samples, '
                f"expected {expected}",
            )
        processor.set_data(_finite_copy(values, f"{node_id}.{scan['samples']}"))
        return

    if node_type == "obs-commands":
        _write_command_parameters(binding["data"], context)

    previous = context.get("last_action")
    if node_type == "obs-actions" and binding.get("owner") and isinstance(previous, Mapping):
        # A controller group's snapshot carries one action per robot: a node
        # reads the action of the robot whose plan compiled it.
        previous = previous[binding["owner"]]
    observation = {
        "nodeId": node_id,
        "model": context["model"],
        "data": context["data"],
        "nodeData": binding.get("data"),
        "lastAction": previous,
        "qposOffset": binding.get("qposOffset", 0),
        "qvelOffset": binding.get("qvelOffset", 0),
        "snapshot": context.get("snapshot"),
    }
    if "now_seconds" in context:
        observation["nowSeconds"] = context["now_seconds"]
    if binding.get("namePrefix"):
        observation["namePrefix"] = binding["namePrefix"]
    values = get_mujoco_observation(node_type, observation)
    processor.set_data(values)
    if node_type == "obs-commands":
        # The browser's reportCommand: the vector the policy is about to see,
        # by parameter name, for the presentation page's command readback.
        from .._command_input import report_command_readback

        report_command_readback(node_id, binding.get("data") or {}, values)
