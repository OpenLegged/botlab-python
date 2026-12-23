"""Bind named preset limits to MuJoCo slots once, then guard each control tick."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np

from ..sdk._limits import resolve_limits


def check_value(name, key, value, bounds):
    # Controller buffers use float32. An endpoint like 0.1 may have rounded
    # outwards on that wire. Accept only that representation, not a tolerance.
    if not math.isfinite(value):
        raise ValueError(f"{name}: {key} must be finite")
    if bounds is None:
        return
    low, high = bounds
    if (value < low and value != float(np.float32(low))) or (
        value > high and value != float(np.float32(high))
    ):
        raise ValueError(f"{name}: {value} outside limits.{key} [{low}, {high}]")


@dataclass(frozen=True)
class _Joint:
    name: str
    qpos: int
    qvel: int
    position: list | None
    velocity: list | None
    kp: list | None
    kd: list | None
    effort: list | None
    slew: float | None
    curve: dict | None
    check_position: bool
    mode: str
    scale: float

    def check_ctrl(self, value, check_position):
        # MuJoCo position and velocity actuators consume *actuator* length
        # and speed. A raw target must never be clipped as a torque.
        target = value * self.scale
        bounds = getattr(self, self.mode)
        if self.mode == "position" and not (self.check_position if check_position is None else check_position):
            bounds = None
        check_value(self.name, self.mode, target, bounds)
        return target

    def check_pd(self, pd, row, check_position):
        if self.mode != "effort" or self.scale != 1:
            raise ValueError(f"{self.name}: substep PD requires a direct unit torque motor, use control=")
        q = row + pd.qpos_offset if pd.qpos_indices is None else pd.qpos_indices[row]
        v = row + pd.qvel_offset if pd.qvel_indices is None else pd.qvel_indices[row]
        if q != self.qpos or v != self.qvel:
            raise ValueError(f"{self.name}: PD indices do not match the actuator joint")
        target = float(pd.target[row])
        enabled = self.check_position if check_position is None else check_position
        check_value(self.name, "position", target, self.position if enabled else None)
        # Position PD has no velocity reference on the wire, so dq_des is zero.
        check_value(self.name, "velocity", 0.0, self.velocity)
        check_value(self.name, "gains.kp", float(pd.kps[row]), self.kp)
        check_value(self.name, "gains.kd", float(pd.kds[row]), self.kd)
        if pd.kps[row] < 0 or pd.kds[row] < 0:
            raise ValueError(f"{self.name}: negative PD gain")
        check_value(self.name, "effort", float(pd.effort_min[row]), self.effort)
        check_value(self.name, "effort", float(pd.effort_max[row]), self.effort)
        if pd.effort_min[row] > pd.effort_max[row]:
            raise ValueError(f"{self.name}: inverted PD effort bounds")
        return target

    def clip(self, torque, velocity):
        low, high = self.effort if self.effort is not None else (-math.inf, math.inf)
        if self.curve:
            if not math.isfinite(velocity):
                raise ValueError(f"{self.name}: non-finite velocity for limits.torqueSpeed")
            peak = self.curve["max_effort"]
            rated, free = self.curve["rated_speed"], self.curve["no_load_speed"]
            drive = peak * min(1.0, max(0.0, (free - abs(velocity)) / (free - rated)))
            low = max(low, -drive if velocity < 0 else -peak)
            high = min(high, drive if velocity > 0 else peak)
        if low > high or not math.isfinite(torque):
            raise ValueError(f"{self.name}: invalid torque or incompatible limits")
        # An idle or externally disabled slot must never gain a nonzero
        # command from an asymmetric range that excludes zero.
        if torque == 0:
            return 0.0
        return min(max(torque, low), high)


def _control_units(model, mj, slot, version):
    """Return the command type and the scale from raw ctrl to joint units."""
    if (model.actuator_trntype[slot] == mj.mjtTrn.mjTRN_JOINT
            and model.actuator_dyntype[slot] == mj.mjtDyn.mjDYN_NONE
            and model.actuator_gaintype[slot] == mj.mjtGain.mjGAIN_FIXED):
        gear = float(model.actuator_gear[slot, 0])
        gain = float(model.actuator_gainprm[slot, 0])
        bias = model.actuator_biastype[slot]
        valid = bool(gear and gain and math.isfinite(gear * gain)) and (version == 2 or gear == 1)
        if valid and bias == mj.mjtBias.mjBIAS_NONE and (version == 2 or gain == 1):
            return "effort", gear * gain
        if valid and gain > 0 and bias == mj.mjtBias.mjBIAS_AFFINE:
            base, kp, kd = model.actuator_biasprm[slot, :3]
            if base == 0 and kp == -gain and kd <= 0:
                return "position", 1 / gear
            if base == kp == 0 and kd == -gain:
                return "velocity", 1 / gear
    raise ValueError("limits require direct unit torque motors or supported native servos")


def _bind(physics, mujoco, robot_id, config):
    """Name and transmission determine the joint. Actuator order may differ."""
    limits = resolve_limits(config)
    model, layout = physics.model, physics.robot_layout(robot_id)
    start = layout["actuator_start"]
    names = config["jointNames"]
    scalar = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    found = set()
    for slot in range(start, start + len(names)):
        version = config.get("presetVersion", 1)
        mode, scale = _control_units(model, mujoco, slot, version)
        if mode != "effort" and "torqueSpeed" in limits:
            warnings.warn(f"{robot_id}: native servos do not apply limits.torqueSpeed", stacklevel=2)
        joint = model.actuator_trnid[slot, 0]
        qpos, qvel = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
        index = qpos - layout["qpos_offset"]
        if (index in found or not 0 <= index < len(names)
                or qvel != layout["qvel_offset"] + index
                or int(model.jnt_type[joint]) not in scalar
                or mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint) != layout["name_prefix"] + names[index]):
            raise ValueError(f"{robot_id}: limits require jointNames in native order with one motor each")
        found.add(index)
        name = names[index]
        gains = limits.get("gains", {})
        yield slot, _Joint(
            f"{robot_id}.{name}", qpos, qvel,
            limits.get("position", {}).get(name), limits.get("velocity", {}).get(name),
            gains.get("kp", {}).get(name), gains.get("kd", {}).get(name),
            limits.get("effort", {}).get(name), limits.get("slew", {}).get(name),
            limits.get("torqueSpeed", {}).get(name),
            config.get("limitPdTargetToJointRange", version == 1 and "position" in limits),
            mode, scale,
        )


class PresetLimits:
    """Validate commands once per tick and bound actual drive torques every substep."""

    def __init__(self, physics, mujoco, robots):
        self.joints = {}
        self.previous = {}
        self.check_position = None
        for rid, resource in robots.items():
            config = resource.get("config") or {}
            if "limits" in config:
                for slot, joint in _bind(physics, mujoco, rid, config):
                    if slot in self.joints:
                        raise ValueError(f"{rid}: overlapping actuator scopes")
                    self.joints[slot] = joint

    def check(self, now, ctrl, pd):
        rows = {}
        if pd is not None:
            for row in range(len(pd.target)):
                slot = row if pd.ctrl_indices is None else int(pd.ctrl_indices[row])
                if slot in rows:
                    raise ValueError(f"duplicate PD command for actuator {slot}")
                rows[slot] = row
        updates = {}
        for slot, joint in self.joints.items():
            if slot in rows:
                target = joint.check_pd(pd, rows[slot], self.check_position)
                mode = "position"
            elif ctrl is not None:
                target = joint.check_ctrl(float(ctrl[slot]), self.check_position)
                mode = joint.mode
            else:
                continue
            if joint.slew is not None:
                if slot in self.previous:
                    previous_mode, value, stamp = self.previous[slot]
                    if previous_mode != mode:
                        raise ValueError(f"{joint.name}: reset before changing limits.slew units")
                    change = abs(target - value)
                    allowed = joint.slew * (now - stamp)
                    if change > allowed and not math.isclose(change, allowed, rel_tol=1e-12):
                        raise ValueError(f"{joint.name}: command exceeds limits.slew")
                updates[slot] = mode, target, now
        return updates

    def apply(self, data):
        for slot, joint in self.joints.items():
            if joint.mode == "effort":
                data.ctrl[slot] = joint.clip(data.ctrl[slot] * joint.scale, data.qvel[joint.qvel]) / joint.scale
