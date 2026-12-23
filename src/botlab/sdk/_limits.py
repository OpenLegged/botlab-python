"""Robot preset limits shared by the declaration host, physics and device adapters.

The resource config stays as written. Consumers use native joint names here,
never the policy or actuator index as a substitute for a joint name.
"""

import math


def _mapping(value, keys, path):
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{path}: expected a non-empty mapping")
    for key in value:
        if key not in keys:
            raise ValueError(f"{path}: unknown field {key!r}")


def _number(value, path, *, positive=False):
    if type(value) in (int, float):
        try:
            value = float(value)
        except OverflowError:
            pass
        else:
            if math.isfinite(value) and (not positive or value > 0):
                return value
    kind = "positive finite" if positive else "finite"
    raise ValueError(f"{path}: expected a {kind} number")


def _positive(value, path):
    return _number(value, path, positive=True)


def _range(value, path):
    if value is None and path.startswith("limits.position."):
        return None  # A named continuous joint has no position bounds.
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{path}: expected [min, max]")
    low, high = (_number(v, f"{path}[{i}]") for i, v in enumerate(value))
    if low > high:
        raise ValueError(f"{path}: min exceeds max")
    if path.startswith("limits.gains.") and low < 0:
        raise ValueError(f"{path}: gain limits must be nonnegative")
    return [low, high]


def _curve(value, path):
    fields = ("max_effort", "rated_speed", "no_load_speed")
    _mapping(value, fields, path)
    if len(value) != len(fields):
        raise ValueError(f"{path}: expected max_effort, rated_speed and no_load_speed")
    curve = {k: _positive(value[k], f"{path}.{k}") for k in fields}
    if curve["rated_speed"] >= curve["no_load_speed"]:
        raise ValueError(f"{path}: rated_speed must be below no_load_speed")
    return curve


def _per_joint(names, value, path, parse):
    if isinstance(value, dict):
        if set(value) != set(names):
            raise ValueError(f"{path}: must cover exactly jointNames")
        return {name: parse(value[name], f"{path}.{name}") for name in names}
    if parse is _curve:
        raise ValueError(f"{path}: expected one curve per joint in jointNames")
    return {name: parse(value, path) for name in names}


def resolve_limits(preset):
    """Return validated, expanded limits by joint name, omitting unspecified keys."""
    if not isinstance(preset, dict):
        raise ValueError("robot preset: expected a mapping")
    if "limits" not in preset:
        return {}
    raw = preset["limits"]
    _mapping(raw, ("position", "velocity", "effort", "gains", "slew", "torqueSpeed"), "limits")
    for field, old in (
        ("position", "jointPositionLimits"),
        ("effort", "effortLimit"),
        ("torqueSpeed", "torqueSpeed"),
    ):
        if field in raw and old in preset:
            raise ValueError(f"limits.{field}: conflicts with {old}")
    names, dimension = preset.get("jointNames"), preset.get("actionDimension")
    if (type(dimension) is not int or dimension <= 0 or not isinstance(names, list)
            or len(names) != dimension
            or not all(isinstance(n, str) and n and n.strip() == n for n in names)
            or len(set(names)) != dimension):
        raise ValueError("limits: jointNames must contain actionDimension unique native joint names")
    if type(preset.get("limitPdTargetToJointRange", True)) is not bool:
        raise ValueError("limitPdTargetToJointRange: expected true or false")

    result = {}
    for key, parse in (("position", _range), ("velocity", _range), ("effort", _range),
                       ("slew", _positive), ("torqueSpeed", _curve)):
        if key in raw:
            result[key] = _per_joint(names, raw[key], f"limits.{key}", parse)
    if "gains" in raw:
        gains = raw["gains"]
        _mapping(gains, ("kp", "kd", "safe_damping"), "limits.gains")
        result["gains"] = {}
        for key in ("kp", "kd"):
            if key in gains:
                result["gains"][key] = _per_joint(names, gains[key], f"limits.gains.{key}", _range)
        if "safe_damping" in gains:
            result["gains"]["safe_damping"] = _positive(gains["safe_damping"], "limits.gains.safe_damping")
    for key in ("kp", "kd"):
        if key not in preset:
            continue
        values = preset[key]
        if not isinstance(values, list):
            values = [values] * dimension
        if len(values) != dimension:
            raise ValueError(f"{key}: expected a scalar or one value per joint in jointNames")
        bounds = result.get("gains", {}).get(key)
        for i, name in enumerate(names):
            gain = _number(values[i], f"{key}[{i}]")
            if gain < 0 or (bounds and not bounds[name][0] <= gain <= bounds[name][1]):
                raise ValueError(f"{key}[{i}]: invalid working gain for {name!r}, check limits.gains.{key}")
    return result


def config_field(config, field, default=None):
    """Resolve a resource field without injecting an ambiguous legacy key into the manifest."""
    if field in ("kp", "kd") and "limits" in config and type(config.get(field)) in (int, float):
        return [config[field]] * config["actionDimension"]
    if field == "effortLimit" and "effortLimit" not in config and "limits" in config:
        effort = resolve_limits(config).get("effort")
        if effort is not None:
            # The public PD reference is a symmetric per-joint budget. It must fit
            # both directions, including presets with asymmetric joint ranges.
            budgets = [min(-low, high) for low, high in effort.values()]
            if min(budgets) <= 0:
                raise ValueError("limits.effort: a symmetric PD budget requires min < 0 < max")
            return budgets
    return config.get(field, default)
