"""Resolve robot calibration once, without turning discovered data into control policy.

The config view retains explicit limits for processors. The effective view is
for SDK lookups, generation and deployment. Neither mutates the input mapping.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from .sdk._limits import resolve_limits

_LAYOUT = ("actionDimension", "jointNames", "jointQposOffset", "jointQvelOffset")
_LEGACY = {"effort": "effortLimit", "position": "jointPositionLimits", "torqueSpeed": "torqueSpeed"}


@dataclass(frozen=True)
class PresetResolution:
    config: dict
    effective: dict
    sources: dict[str, str]
    warnings: tuple[str, ...]


def _joint_effort(model, joint, slot):
    """Intersect *active* force bounds in joint coordinates, including signed gear."""
    import mujoco as mj

    gear = float(model.actuator_gear[slot, 0])
    ranges = []
    if model.jnt_actfrclimited[joint]:
        ranges.append(model.jnt_actfrcrange[joint].tolist())
    if model.actuator_forcelimited[slot] and gear:
        ranges.append(sorted(gear * float(x) for x in model.actuator_forcerange[slot]))
    # ctrlrange is a torque budget only for a stateless, unbiased direct drive.
    if (model.actuator_ctrllimited[slot] and gear
            and model.actuator_dyntype[slot] == mj.mjtDyn.mjDYN_NONE
            and model.actuator_gaintype[slot] == mj.mjtGain.mjGAIN_FIXED
            and model.actuator_biastype[slot] == mj.mjtBias.mjBIAS_NONE
            and model.actuator_gainprm[slot, 0] != 0):
        factor = gear * float(model.actuator_gainprm[slot, 0])
        ranges.append(sorted(factor * float(x) for x in model.actuator_ctrlrange[slot]))
    if not ranges:
        return None
    result = [max(pair[0] for pair in ranges), min(pair[1] for pair in ranges)]
    if result[0] > result[1] or not all(map(math.isfinite, result)):
        raise ValueError(f"limits.effort: incompatible MJCF limits for {model.joint(joint).name}")
    return result


def _inspect(model):
    """A robot model before scene composition, indexed in native state order."""
    import mujoco as mj

    if not model.nu:
        raise ValueError("MJCF: no actuators, declare actionDimension: 0 for a passive robot")
    slots = {}
    for u in range(model.nu):
        j = int(model.actuator_trnid[u, 0])
        if (model.actuator_trntype[u] != mj.mjtTrn.mjTRN_JOINT or j < 0
                or model.jnt_type[j] not in (int(mj.mjtJoint.mjJNT_SLIDE), int(mj.mjtJoint.mjJNT_HINGE))
                or j in slots):
            raise ValueError("MJCF: need one joint transmission per controlled hinge or slide")
        slots[j] = u
    ordered = sorted(slots, key=lambda j: model.jnt_qposadr[j])
    names = [model.joint(j).name for j in ordered]
    if not all(names) or len(set(names)) != len(ordered):
        raise ValueError("MJCF: cannot infer unique jointNames for unnamed or duplicate joints")
    layout = {"actionDimension": model.nu, "jointNames": names,
              "actuatorJointOrder": [slots[j] for j in ordered]}
    for field, addresses in (("jointQposOffset", model.jnt_qposadr), ("jointQvelOffset", model.jnt_dofadr)):
        offset = int(addresses[ordered[0]]) if ordered else 0
        if any(addresses[j] != offset + i for i, j in enumerate(ordered)):
            raise ValueError(f"MJCF: cannot infer {field} for non-contiguous controlled joints")
        layout[field] = offset
    position, effort = {}, {}
    for i, j in enumerate(ordered):
        position[names[i]] = model.jnt_range[j].tolist() if model.jnt_limited[j] else None
        bounds = _joint_effort(model, j, slots[j])
        if bounds is not None:
            effort[names[i]] = bounds
    return layout, {"position": position, "effort": effort}


def _legacy_budget(value, names):
    values = value if isinstance(value, list) else [value] * len(names)
    if len(values) != len(names) or not all(
        type(x) in (int, float) and math.isfinite(x) and x > 0 for x in values
    ):
        raise ValueError("effortLimit: expected a positive number or one per joint")
    return {name: [-values[i], values[i]] for i, name in enumerate(names)}


def _same(left, right):
    if left is None or right is None:
        return left is right
    return all(math.isclose(left[i], right[i], rel_tol=1e-8, abs_tol=1e-8) for i in (0, 1))


def resolve_preset(config, model=None, *, strict=True, runtime=None):
    """Resolve one robot. A partial resolution can be used for read-only inspection."""
    if not isinstance(config, dict):
        raise ValueError("robot preset: expected a mapping")
    raw = deepcopy(config)
    version = raw.get("presetVersion", 1)
    if type(version) is not int or version not in (1, 2):
        raise ValueError("presetVersion: expected 1 or 2")
    messages = []
    sources = {key: "preset" for key in raw if key not in (*_LEGACY.values(), "limits")}
    model_limits = {}
    layout = {}
    if model is not None and raw.get("actionDimension") != 0:
        try:
            layout, model_limits = _inspect(model)
        except ValueError as exc:
            if strict or "limits" in raw:
                raise
            messages.append(str(exc))
    for key in (*_LAYOUT, "actuatorJointOrder", "defaultJointPositions"):
        if key in raw:
            sources[key] = "preset"
            if key in layout and raw[key] != layout[key] and (strict or key != "actuatorJointOrder"):
                raise ValueError(f"{key}: does not match MJCF native joint layout")
        elif key in layout:
            if key == "actuatorJointOrder" and layout[key] == list(range(layout["actionDimension"])):
                continue
            raw[key] = layout[key]
            sources[key] = "mjcf"
    for key in ("actionDimension", "jointQposOffset", "jointQvelOffset"):
        if key in raw and (type(raw[key]) is not int or raw[key] < 0):
            raise ValueError(f"{key}: expected a non-negative integer")
    if "limitPdTargetToJointRange" in raw and type(raw["limitPdTargetToJointRange"]) is not bool:
        raise ValueError("limitPdTargetToJointRange: expected true or false")
    if raw.get("actionDimension") == 0:
        if "limits" in raw:
            resolve_limits(raw)
        for key in ("jointQposOffset", "jointQvelOffset"):
            if key not in raw:
                raw[key], sources[key] = 0, "default"
        return PresetResolution(raw, deepcopy(raw), sources, tuple(messages))
    names = raw.get("jointNames")
    if "jointNames" in raw and (
        not isinstance(names, list) or not names or len(names) != raw.get("actionDimension")
        or not all(isinstance(n, str) and n and n == n.strip() for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("jointNames: expected actionDimension unique native names")
    order = raw.get("actuatorJointOrder")
    if strict and "actuatorJointOrder" in raw and (
        not isinstance(order, list) or not all(type(i) is int for i in order)
        or sorted(order) != list(range(len(names or [])))
    ):
        raise ValueError("actuatorJointOrder: expected a permutation of the actuator slots")
    if strict:
        for key in _LAYOUT:
            if key not in raw or raw[key] is None:
                raise ValueError(f"{key}: required and unavailable from MJCF")
    explicit = raw.get("limits", {})
    if "limits" in raw and (not isinstance(explicit, dict) or not explicit):
        raise ValueError("limits: expected a non-empty mapping")
    flag = "limitPdTargetToJointRange"
    old_flag = "limit_pd_target_to_joint_range"
    if runtime and old_flag in runtime:
        messages.append(f"runtime.{old_flag} is deprecated, use preset {flag}")
        if version == 1 and flag not in raw:
            raw[flag], sources[flag] = runtime[old_flag], "legacy"
    check = raw.get(flag, version == 1 and "position" in explicit)
    if type(check) is not bool:
        raise ValueError(f"{flag}: expected true or false")
    if flag not in raw:
        sources[flag] = "legacy" if check else "default"
    if flag not in raw and check:
        messages.append(f"preserving legacy {flag}=true, set it explicitly when migrating")
    for key, old in _LEGACY.items():
        if key in explicit and old in raw:
            del raw[old]
            messages.append(f"limits.{key} overrides legacy {old}")
    gains = explicit.get("gains")
    if isinstance(gains, dict) and "safe_damping" in gains:
        if version == 2:
            raise ValueError("limits.gains.safe_damping: use lifecycle.on_stop in presetVersion 2")
        messages.append("limits.gains.safe_damping is obsolete, configure lifecycle.on_stop")
        del gains["safe_damping"]
        if not gains:
            del explicit["gains"]
        if not explicit:
            del raw["limits"]
    limits = resolve_limits(raw)
    for key in limits:
        sources["limits." + key] = "preset"
    effective = deepcopy(raw)
    effective[flag] = check
    if version == 1 and "defaultJointPositions" not in raw:
        qpos, offset, width = raw.get("initialQpos"), raw.get("jointQposOffset"), raw.get("actionDimension")
        if isinstance(qpos, list) and offset is not None and width and len(qpos) >= offset + width:
            pose = qpos[offset:offset + width]
            if all(type(value) in (float, int) and math.isfinite(value) for value in pose):
                effective["defaultJointPositions"], sources["defaultJointPositions"] = pose, "legacy"
    for key, old in _LEGACY.items():
        if old in raw and names:
            legacy = effective.pop(old)
            limits[key] = _legacy_budget(legacy, names) if key == "effort" else legacy
            sources["limits." + key] = "legacy"
            if version == 2 and old == "torqueSpeed":
                messages.append("legacy torqueSpeed is data only, use limits.torqueSpeed for automatic limiting")
            else:
                messages.append(f"using legacy {old} for limits.{key}")
    if names:
        for key in ("position", "effort"):
            values = model_limits.get(key, {})
            if key not in limits:
                if len(values) == len(names):
                    limits[key] = values
                    sources["limits." + key] = "mjcf"
                else:
                    detail = ", ".join(n for n in names if n not in values)
                    problem = f"limits.{key}: no reliable MJCF range for {detail}"
                    if strict:
                        raise ValueError(problem)
                    messages.append(problem)
    if limits:
        effective["limits"] = limits
        limits = effective["limits"] = resolve_limits(effective)
        for key, values in model_limits.items():
            if key in limits:
                different = [name for name, pair in values.items() if not _same(limits[key][name], pair)]
                if different:
                    messages.append(f"limits.{key} differs from MJCF for {', '.join(different)}, using preset. MJCF constraints still apply.")
        if check and "position" in limits and "position" not in explicit:
            raw.pop("jointPositionLimits", None)
            raw.setdefault("limits", {})["position"] = deepcopy(limits["position"])
    added = [k for k, source in sources.items() if source == "mjcf"]
    if added:
        messages.insert(0, "preset missing " + ", ".join(added) + ", filled from MJCF")
    return PresetResolution(raw, effective, sources, tuple(messages))


def _compile_model(config, path, root):
    """Compile the same robot, includes and automatic actuators as native simulation."""
    import mujoco

    from ._runtime._physics_xml import inject_auto_actuators
    from ._runtime.run import _load_model_with_transform

    return _load_model_with_transform(
        path, lambda xml: inject_auto_actuators(xml, config.get("autoActuators"), str(path)),
        mujoco, root=Path(root) if root is not None else None,
    )


def resolve_preset_path(config, path, *, strict=True, root=None, runtime=None):
    return resolve_preset(config, _compile_model(config, path, root), strict=strict, runtime=runtime)


def generate_preset(path, *, auto_actuators=False):
    """Generate only model-derived fields. Policy calibration stays with the project."""
    config = {"kind": "robot", "presetVersion": 2}
    if auto_actuators:
        config["autoActuators"] = auto_actuators
    return resolve_preset_path(config, path).effective
