"""Control-vector layout, scoped action composition and per-substep PD.

The pure functions build and validate a control payload or a robot's
observation from a layout and a state alone: no ``MujocoPhysics`` instance is
needed, so a caller that owns another physics (a device, a replay, a remote
simulator) composes the same bytes the local adapter would.
"""

import numpy as np


def ctrl_offset(total_length, ctrl_length, free_joint_prefix, field_name):
    if total_length == ctrl_length + free_joint_prefix:
        return free_joint_prefix
    if total_length == ctrl_length:
        return 0
    raise ValueError(
        f"[mujocoWorker] {field_name} length {total_length} is incompatible "
        f"with ctrl length {ctrl_length}"
    )


def mapped_index(indices, index, source_length, field_name):
    source_index = indices[index] if indices is not None else index
    if (
        not isinstance(source_index, (int, np.integer))
        or source_index < 0
        or source_index >= source_length
    ):
        raise ValueError(
            f"[mujocoWorker] substep PD {field_name} index {source_index} is "
            f"outside source length {source_length}"
        )
    return int(source_index)


def robot_observation(layout, data):
    """The fields of ``Robot.observe()`` for one robot, read off one state.

    ``qpos`` / ``qvel`` are the complete model vectors; the joint, torque and
    base fields are this robot's scope (``MujocoPhysics.robot_layout``).
    """
    dimension = layout["dimension"]
    actuator_start = layout["actuator_start"]
    qpos_start, qvel_start = layout["qpos_start"], layout["qvel_start"]
    joints, velocities = layout["qpos_offset"], layout["qvel_offset"]
    qpos = np.asarray(data.qpos, dtype=np.float64)
    qvel = np.asarray(data.qvel, dtype=np.float64)
    actuator_force = np.asarray(data.actuator_force, dtype=np.float64)
    scene_qpos, scene_qvel = qpos.tolist(), qvel.tolist()
    return {
        "qpos": scene_qpos,
        "qvel": scene_qvel,
        "scene_qpos": scene_qpos,
        "scene_qvel": scene_qvel,
        "robot_qpos": scene_qpos[qpos_start : joints + dimension],
        "robot_qvel": scene_qvel[qvel_start : velocities + dimension],
        "joint_position": qpos[joints : joints + dimension].tolist(),
        "joint_velocity": qvel[velocities : velocities + dimension].tolist(),
        "joint_torque": actuator_force[actuator_start : actuator_start + dimension].tolist(),
        "base_position": qpos[qpos_start : qpos_start + 3].tolist(),
        "base_quaternion": qpos[qpos_start + 3 : qpos_start + 7].tolist(),
        "base_velocity": qvel[qvel_start : qvel_start + 6].tolist(),
    }


def sensor_snapshot(spec, frames, sequence):
    """Package native or received camera slots as one ``Sensor.observe`` sample."""
    from ._observations import camera_output_channels, read_camera_config

    config = read_camera_config(spec)
    width, height = config["width"], config["height"]
    # The output mode owns the channel order (rgb, depth, semantic, thermal).
    snapshot = {}
    for name, values in zip(camera_output_channels(config["outputMode"]), frames):
        snapshot[name] = {
            "data": np.asarray(values, dtype=np.float32).tolist(),
            "shape": [height, width, 3] if name == "rgb" else [height, width],
            "sequence": sequence,
            "age_steps": 0,
        }
    return snapshot


def _actuator_joint_order(robot_id, raw, dimension):
    """Robot-local actuator ctrl indices (actuatorJointOrder preset)."""
    if raw is None:
        return np.arange(dimension, dtype=np.int64)
    if (
        not isinstance(raw, list)
        or len(raw) != dimension
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < 0
            or value >= dimension
            for value in raw
        )
    ):
        raise ValueError(
            f"[botlab] {robot_id}.actuatorJointOrder must contain "
            f"{dimension} robot-local ctrl indices"
        )
    if len(set(raw)) != dimension:
        raise ValueError(
            f"[botlab] {robot_id}.actuatorJointOrder must not contain duplicates"
        )
    return np.asarray(raw, dtype=np.int64)


def controller_action(robot_id, layout, action):
    """Validate one controller action and return its robot-local payload.

    The payload is ``("ctrl", values)`` or ``("pd", view)`` with robot-local
    indices; :func:`compose_scoped_actions` shifts it into the composed model.
    """
    dimension = layout["dimension"]
    if isinstance(action, dict) and action.get("kind") == "position-pd":
        values = {}
        for source, target in (
            ("target", "target"),
            ("kp", "kps"),
            ("kd", "kds"),
            ("effort_limit", "effort"),
        ):
            vector = np.asarray(action.get(source), dtype=np.float64)
            if vector.ndim != 1 or len(vector) != dimension:
                raise ValueError(
                    f"[botlab] position-pd.{source} must contain {dimension} values"
                )
            if not np.all(np.isfinite(vector)):
                bad = int(np.flatnonzero(~np.isfinite(vector))[0])
                raise ValueError(
                    f"[botlab] position-pd.{source}[{bad}] must be finite"
                )
            values[target] = vector
        if np.any(values["effort"] <= 0):
            raise ValueError(
                "[botlab] position-pd.effort_limit values must be positive"
            )
        indices = np.arange(dimension, dtype=np.int64)
        # Scope offsets are applied once, by compose_scoped_actions.
        return ("pd", {
            "target": values["target"],
            "kps": values["kps"],
            "kds": values["kds"],
            "effort_min": -values["effort"],
            "effort_max": values["effort"],
            "qpos_indices": indices,
            "qvel_indices": indices,
            "ctrl_indices": _actuator_joint_order(robot_id, layout.get("ctrl_order"), dimension),
        })

    vector = np.asarray(action, dtype=np.float64)
    if vector.ndim != 1 or len(vector) != dimension:
        raise ValueError(
            f"[botlab] ctrl action must contain {dimension} values"
        )
    if not np.all(np.isfinite(vector)):
        bad = int(np.flatnonzero(~np.isfinite(vector))[0])
        raise ValueError(f"[botlab] ctrl action[{bad}] must be finite")
    return ("ctrl", vector)


_PD_VALUES = ("target", "kps", "kds", "effort_min", "effort_max")
_PD_VALUES_FF = (*_PD_VALUES, "tau_ff")
_PD_OFFSETS = (
    ("qpos_indices", "qpos_offset"),
    ("qvel_indices", "qvel_offset"),
    ("ctrl_indices", "actuator_start"),
)


def _scoped_indices(robot_id, layout, view, cache=None):
    """The PD view's three index arrays shifted into the composed model."""
    dimension = layout["dimension"]
    indices = {}
    for key, offset in _PD_OFFSETS:
        base = layout[offset]
        local = view.get(key)
        if local is not None:
            # The plan's own index arrays are int64 vectors already: nothing is made of them.
            if type(local) is not np.ndarray or local.dtype != np.int64 or local.ndim != 1:
                local = np.asarray(local, dtype=np.int64).ravel()
            if local.size != dimension:
                raise ValueError(
                    f"[botlab] {robot_id} substep PD {key} must contain "
                    f"{dimension} values"
                )
        if cache is not None:
            # A processor may update an index array in place. Compare its
            # normalized contents and scope, never its object identity.
            snapshot = None if local is None else local.tobytes()
            signature = (dimension, base, snapshot)
            saved = cache.get(key)
            if saved is not None and saved[0] == signature:
                indices[key] = saved[1].copy()
                continue
            if snapshot is not None:
                local = np.frombuffer(snapshot, dtype=np.int64)
        if local is None:
            absolute = np.arange(base, base + dimension, dtype=np.int64)
        else:
            if np.any(local < 0) or np.any(local >= dimension):
                raise ValueError(
                    f"[botlab] {robot_id} substep PD {key} index is outside "
                    f"robot action dimension {dimension}"
                )
            absolute = np.asarray(base + local, dtype=np.int64)
        if cache is not None:
            cache[key] = (signature, absolute.copy())
        indices[key] = absolute
    return indices


_FRAME_COPIER = None


def _frame_copier():
    """The compiled column copy, resolved the first time a PD frame is made."""
    global _FRAME_COPIER
    if _FRAME_COPIER is None:
        from ._checks import pd_frame

        _FRAME_COPIER = pd_frame()
    return _FRAME_COPIER


def _pd_frame(view):
    """Snapshot the five PD columns and optional feedforward in one float64 frame."""
    names = _PD_VALUES_FF if "tau_ff" in view else _PD_VALUES
    columns = [view[name] for name in names]
    target = columns[0]
    if (type(target) is np.ndarray and target.ndim == 1 and target.dtype == np.float32
            and all(type(column) is np.ndarray and column.ndim == 1 and column.dtype == np.float32
                    and column.shape == target.shape for column in columns[1:])):
        frame = np.empty((len(names), target.shape[0]), dtype=np.float64, order="C")
        if "tau_ff" in view:
            frame[5] = columns.pop()
        _frame_copier()(*columns, frame)
        return {name: frame[k] for k, name in enumerate(names)}
    payload = {}
    for name, column in zip(names, columns):
        column = np.array(column, dtype=np.float64, order="C", copy=True)
        payload[name] = column if column.ndim == 1 else column.flatten()
    return payload


def single_pd_payload(robot_id, layout, view, index_cache):
    """One PD owner needs no ctrl buffer, overlap check or concatenation."""
    indices = _scoped_indices(robot_id, layout, view, index_cache)
    payload = _pd_frame(view)
    payload.update(indices)
    return payload


def compose_scoped_actions(layouts, actions, current_ctrl, index_cache=None):
    """Compose per-robot actions into one atomic (ctrl, substep_pd) payload.

    ``layouts``: ``{robot_id: {"dimension", "qpos_offset", "qvel_offset",
    "actuator_start"}}``（``MujocoPhysics.robot_layout``）；``actions``:
    ``{robot_id: ("ctrl", values) | ("pd", view)}``，PD view 的索引是机器人
    局部值，这里统一平移到组合模型的绝对下标。对照
    src/domain/python/pythonScopedActions.ts 的 composePythonRobotActions。
    """
    full_ctrl = None
    ranges = []
    pd_parts = []
    has_raw = False
    for robot_id, (kind, payload) in actions.items():
        layout = layouts[robot_id]
        dimension = layout["dimension"]
        actuator_start = layout["actuator_start"]
        actuator_end = actuator_start + dimension
        for prev_start, prev_end, prev_owner in ranges:
            if actuator_start < prev_end and prev_start < actuator_end:
                overlap = max(actuator_start, prev_start)
                raise RuntimeError(
                    f"[botlab] Robot actuator scopes overlap at ctrl index "
                    f"{overlap}: {prev_owner}, {robot_id}"
                )
        ranges.append((actuator_start, actuator_end, robot_id))
        if kind == "ctrl":
            if full_ctrl is None:
                full_ctrl = np.asarray(current_ctrl, dtype=np.float64).copy()
            vector = np.asarray(payload, dtype=np.float64).ravel()
            if vector.shape[0] != dimension:
                raise ValueError(
                    f"[botlab] {robot_id} ctrl action must contain {dimension} values"
                )
            if not np.all(np.isfinite(vector)):
                raise ValueError(f"[botlab] {robot_id} ctrl action must be finite")
            full_ctrl[actuator_start:actuator_end] = vector
            has_raw = True
        else:
            pd_parts.append((robot_id, layout, payload))

    ctrl = full_ctrl if has_raw else None
    if not pd_parts:
        return ctrl, None

    merged = {name: [] for name in _PD_VALUES}
    if any("tau_ff" in view for _, _, view in pd_parts):
        merged["tau_ff"] = []
    merged.update({key: [] for key, _ in _PD_OFFSETS})
    for robot_id, layout, view in pd_parts:
        for key, absolute in _scoped_indices(robot_id, layout, view, index_cache).items():
            merged[key].append(absolute)
        for name in _PD_VALUES:
            merged[name].append(np.asarray(view[name], dtype=np.float64).ravel())
        if "tau_ff" in merged:
            if "tau_ff" in view:
                merged["tau_ff"].append(_feedforward(view, layout["dimension"]))
            else:
                merged["tau_ff"].append(np.zeros(layout["dimension"], dtype=np.float64))

    return ctrl, {name: np.concatenate(parts) for name, parts in merged.items()}


def _feedforward(pd, count):
    values = np.asarray(pd["tau_ff"], dtype=np.float64)
    if values.shape != (count,) or not np.isfinite(values).all():
        raise ValueError(f"[mujocoWorker] substep PD tauFf must contain {count} finite values")
    return values


class PreparedSubstepPd:
    def __init__(self, pd, qpos, qvel, ctrl):
        target = np.asarray(pd["target"], dtype=np.float64)
        action_count = target.shape[0]
        if action_count <= 0:
            raise ValueError("[mujocoWorker] substep PD buffers must not be empty")

        kps = np.asarray(pd["kps"], dtype=np.float64)
        kds = np.asarray(pd["kds"], dtype=np.float64)
        effort_min = np.asarray(pd["effort_min"], dtype=np.float64)
        effort_max = np.asarray(pd["effort_max"], dtype=np.float64)
        for name, buffer in (
            ("kps", kps), ("kds", kds), ("effortMin", effort_min), ("effortMax", effort_max)
        ):
            if buffer.shape[0] != action_count:
                raise ValueError(
                    "[mujocoWorker] substep PD buffers must all match target length "
                    f"{action_count}"
                )

        qpos_indices = pd.get("qpos_indices")
        qvel_indices = pd.get("qvel_indices")
        ctrl_indices = pd.get("ctrl_indices")
        if qpos_indices is not None:
            qpos_indices = np.asarray(qpos_indices, dtype=np.int64)
        if qvel_indices is not None:
            qvel_indices = np.asarray(qvel_indices, dtype=np.int64)
        if ctrl_indices is not None:
            ctrl_indices = np.asarray(ctrl_indices, dtype=np.int64)
        for name, buffer in (
            ("qposIndices", qpos_indices), ("qvelIndices", qvel_indices),
            ("ctrlIndices", ctrl_indices),
        ):
            if buffer is not None and len(buffer) != action_count:
                raise ValueError(
                    "[mujocoWorker] substep PD buffers must all match target length "
                    f"{action_count}"
                )

        explicit_index_count = sum(
            buffer is not None for buffer in (qpos_indices, qvel_indices, ctrl_indices)
        )
        if explicit_index_count not in (0, 3):
            raise ValueError(
                "[mujocoWorker] substep PD absolute mapping requires qposIndices, "
                "qvelIndices, and ctrlIndices"
            )
        uses_absolute_indices = explicit_index_count == 3
        if not uses_absolute_indices and action_count != len(ctrl):
            raise ValueError(
                f"[mujocoWorker] legacy substep PD buffers must match ctrl length {len(ctrl)}"
            )

        qpos_offset = (
            0 if uses_absolute_indices
            else ctrl_offset(len(qpos), len(ctrl), 7, "qpos")
        )
        qvel_offset = (
            0 if uses_absolute_indices
            else ctrl_offset(len(qvel), len(ctrl), 6, "qvel")
        )
        qpos_source_length = len(qpos) - qpos_offset
        qvel_source_length = len(qvel) - qvel_offset
        for i in range(action_count):
            mapped_index(qpos_indices, i, qpos_source_length, "qpos")
            mapped_index(qvel_indices, i, qvel_source_length, "qvel")
            mapped_index(ctrl_indices, i, len(ctrl), "ctrl")

        self.target = target
        self.kps = kps
        self.kds = kds
        self.tau_ff = _feedforward(pd, action_count) if "tau_ff" in pd else None
        self.effort_min = effort_min
        self.effort_max = effort_max
        self.qpos_indices = qpos_indices
        self.qvel_indices = qvel_indices
        self.ctrl_indices = ctrl_indices
        self.qpos_offset = qpos_offset
        self.qvel_offset = qvel_offset

    def apply(self, qpos, qvel, ctrl):
        qpos_index = self.qpos_indices
        qvel_index = self.qvel_indices
        ctrl_index = self.ctrl_indices
        indices = np.arange(self.target.shape[0]) if qpos_index is None else qpos_index
        vel_indices = indices if qvel_index is None else qvel_index
        out_indices = indices if ctrl_index is None else ctrl_index
        tau = (self.target - qpos[self.qpos_offset + indices]) * self.kps - qvel[
            self.qvel_offset + vel_indices
        ] * self.kds
        if self.tau_ff is not None:
            tau += self.tau_ff
        if not np.all(np.isfinite(tau)):
            bad = int(np.flatnonzero(~np.isfinite(tau))[0])
            raise ValueError(f"[mujocoWorker] substep PD tau[{bad}] is not finite")
        np.clip(tau, self.effort_min, self.effort_max, out=tau)
        ctrl[out_indices] = tau
