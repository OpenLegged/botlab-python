"""Bind named preset limits to MuJoCo slots once, then guard each control tick."""

from __future__ import annotations

import math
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

    def check_pd(self, pd, row, check_position):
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


def _bind(physics, mujoco, robot_id, config):
    """Name and transmission determine the joint. Actuator order may differ."""
    limits = resolve_limits(config)
    model, layout = physics.model, physics.robot_layout(robot_id)
    start = layout["actuator_start"]
    names = config["jointNames"]
    scalar = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    found = set()
    for slot in range(start, start + len(names)):
        if not (
            model.actuator_trntype[slot] == mujoco.mjtTrn.mjTRN_JOINT
            and model.actuator_dyntype[slot] == mujoco.mjtDyn.mjDYN_NONE
            and model.actuator_gaintype[slot] == mujoco.mjtGain.mjGAIN_FIXED
            and model.actuator_gainprm[slot, 0] == 1
            and model.actuator_biastype[slot] == mujoco.mjtBias.mjBIAS_NONE
            and model.actuator_gear[slot, 0] == 1
        ):
            raise ValueError(f"{robot_id}: limits require direct unit torque motors")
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
            limits.get("torqueSpeed", {}).get(name), config.get("limitPdTargetToJointRange", True),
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
                target, mode = float(ctrl[slot]), "effort"
                check_value(joint.name, mode, target, joint.effort)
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
            data.ctrl[slot] = joint.clip(data.ctrl[slot], data.qvel[joint.qvel])
