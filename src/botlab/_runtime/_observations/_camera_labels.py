"""Semantic / thermal camera labels and model names (cameraObservationLabel*.ts mirrors).

Ports three TypeScript modules of the browser camera:

- ``cameraObservationLabelConfig.ts``: the preset fields only a ``semantic`` or
  ``thermal`` camera carries, how they are validated and what the preview
  range of a thermal camera is;
- ``cameraObservationLabels.ts``: the lookup table that turns the geom id a
  render writes per pixel into a class id or a temperature;
- ``cameraObservationObjects.ts``: resolving geom / body / body-tree names
  against the model, which both the label selectors and the scene exclusions
  (``excludeGeoms`` / ``excludeBodies`` / ``excludeBodyTrees``) go through.

Label id space, shared by both output modes: ``0`` nothing hit or a non-geom
object that occludes, ``1 .. ngeom`` geom ``id - 1``, ``ngeom + 1 .. + nbody``
a visual mesh owned by that body but not backed by a geom. The native render
only ever produces the first two ranges (MuJoCo draws geoms); the body slots
stay in the table so its layout is the browser's.
"""

import json
import math

import mujoco
import numpy as np

from ._values import _error

PREFIX = "CameraObservation"

LABEL_SELECTOR_KEYS = ("geoms", "bodies", "bodyTrees")
SEMANTIC_CLASS_KEYS = ("id", "name", *LABEL_SELECTOR_KEYS)
THERMAL_SOURCE_KEYS = ("temperature", *LABEL_SELECTOR_KEYS)
SEMANTIC_ONLY_FIELDS = ("semanticClasses",)
THERMAL_ONLY_FIELDS = (
    "thermalBackground",
    "thermalAmbient",
    "thermalSources",
    "thermalDisplay",
)

_OBJ_TYPES = {"geom": mujoco.mjtObj.mjOBJ_GEOM, "body": mujoco.mjtObj.mjOBJ_BODY}


# ---------------------------------------------------------------------------
# JavaScript value rendering, for messages that quote a preset value
# ---------------------------------------------------------------------------


def js_number(value):
    """ECMAScript ``String(number)``: ``75`` for ``75.0``, ``-0``, ``1e+21``."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    value = float(value)
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    if value == 0:
        return "-0" if math.copysign(1.0, value) < 0 else "0"
    # CPython's repr and V8 both print the shortest round-trip digits; lay
    # them out the way ECMAScript does: plain within 1e-6 .. 1e21, else e+/-.
    mantissa, _, exponent = repr(value).partition("e")
    sign = "-" if mantissa.startswith("-") else ""
    whole, _, fraction = mantissa.lstrip("-").partition(".")
    fraction = fraction.rstrip("0")
    digits = whole + fraction
    places = (int(exponent) if exponent else 0) - len(fraction)  # value = digits * 10^places
    count = len(digits)
    position = places + count  # the decimal point sits after this many digits
    if count <= position <= 21:
        return sign + digits + "0" * (position - count)
    if 0 < position <= 21:
        return sign + digits[:position] + "." + digits[position:]
    if -6 < position <= 0:
        return sign + "0." + "0" * -position + digits
    lead, rest = digits[0], digits[1:]
    power = f"{position - 1:+d}"
    return f"{sign}{lead}.{rest}e{power}" if rest else f"{sign}{lead}e{power}"


def js_string(value):
    """ECMAScript ``String(value)`` for the value shapes a preset can hold."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        return js_number(value)
    if isinstance(value, (list, tuple)):
        return ",".join("" if item is None else js_string(item) for item in value)
    if isinstance(value, dict):
        return "[object Object]"
    return str(value)


# Stands for a key the caller left out, which shows as ``undefined`` in a message.
UNDEFINED = object()


def js_shown_value(value):
    """cameraGimbal.ts ``shown``: strings stay quoted so they read as the preset wrote them."""
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if value is UNDEFINED:
        return "undefined"
    return js_string(value)


def js_shown(record, key):
    """``shown(record.key)`` of cameraGimbal.ts: a missing key shows as ``undefined``."""
    if key not in record:
        return "undefined"
    return js_shown_value(record[key])


def js_string_array(values):
    """``JSON.stringify(['a', 'b'])``: no spaces after the commas."""
    return "[" + ",".join(json.dumps(item, ensure_ascii=False) for item in values) + "]"


def _is_number(value):
    """JS ``typeof value === 'number'``: bools and numeric strings are not numbers."""
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _is_written(source, field):
    """A preset field counts as written unless it is absent or null; null is an empty YAML key."""
    return source.get(field) is not None


def _mapping_record(value, field, prefix=PREFIX):
    if not isinstance(value, dict):
        raise _error(prefix, f"{field} must be a mapping")
    return value


def _assert_only_keys(record, allowed, field, prefix=PREFIX):
    unknown = [key for key in record if key not in allowed]
    if unknown:
        raise _error(prefix, f"{field} has unknown keys {js_string_array(unknown)}")


def _finite_number(value, field, prefix=PREFIX):
    if not _is_number(value) or not math.isfinite(float(value)):
        raise _error(prefix, f"{field} must be a finite number")
    return float(value)


# ---------------------------------------------------------------------------
# cameraObservationLabelConfig.ts mirror
# ---------------------------------------------------------------------------


def parse_name_list(value, field):
    """``parseOptionalNameList``: absent/null/'' is empty; otherwise trimmed names."""
    if value is None or value == "":
        return []
    if not isinstance(value, (list, tuple)) or any(
        not isinstance(item, str) for item in value
    ):
        raise _error(PREFIX, f"{field} must be a list of names")
    names = [item.strip() for item in value]
    if any(not name for name in names):
        raise _error(PREFIX, f"{field} must not contain empty names")
    return names


def _parse_label_selectors(record, field):
    selectors = {
        key: parse_name_list(record.get(key), f"{field}.{key}")
        for key in LABEL_SELECTOR_KEYS
    }
    if not any(selectors.values()):
        raise _error(PREFIX, f"{field} must list geoms, bodies or bodyTrees")
    return selectors


def _parse_class_id(value, field):
    if not _is_number(value) or not float(value).is_integer() or not 1 <= value <= 255:
        raise _error(PREFIX, f"{field} must be an integer between 1 and 255")
    return int(value)


def _parse_label(value, field):
    if not isinstance(value, str) or not value.strip():
        raise _error(PREFIX, f"{field} must be a non-empty string")
    return value.strip()


def _parse_semantic_classes(value):
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        raise _error(PREFIX, "semanticClasses must be a non-empty list")
    ids = set()
    names = set()
    classes = []
    for index, entry in enumerate(value):
        field = f"semanticClasses[{index}]"
        record = _mapping_record(entry, field)
        _assert_only_keys(record, SEMANTIC_CLASS_KEYS, field)
        class_id = _parse_class_id(record.get("id"), f"{field}.id")
        name = _parse_label(record.get("name"), f"{field}.name")
        if class_id in ids:
            raise _error(PREFIX, f"semanticClasses declares id {js_number(class_id)} twice")
        if name in names:
            raise _error(
                PREFIX, f'semanticClasses declares name {json.dumps(name, ensure_ascii=False)} twice'
            )
        ids.add(class_id)
        names.add(name)
        classes.append({"id": class_id, "name": name, **_parse_label_selectors(record, field)})
    return classes


def _parse_thermal_sources(value):
    if not isinstance(value, (list, tuple)):
        raise _error(PREFIX, "thermalSources must be a list")
    sources = []
    for index, entry in enumerate(value):
        field = f"thermalSources[{index}]"
        record = _mapping_record(entry, field)
        _assert_only_keys(record, THERMAL_SOURCE_KEYS, field)
        sources.append({
            "temperature": _finite_number(record.get("temperature"), f"{field}.temperature"),
            **_parse_label_selectors(record, field),
        })
    return sources


def _parse_thermal_display(value):
    record = _mapping_record(value, "thermalDisplay")
    _assert_only_keys(record, ("min", "max"), "thermalDisplay")
    low = _finite_number(record.get("min"), "thermalDisplay.min")
    high = _finite_number(record.get("max"), "thermalDisplay.max")
    if low >= high:
        raise _error(
            PREFIX, "thermalDisplay.min must be less than thermalDisplay.max"
        )
    return {"min": low, "max": high}


def read_label_config(source, output_mode):
    """``readLabelConfig``: the label fields a ``semantic`` / ``thermal`` preset carries."""
    for field in SEMANTIC_ONLY_FIELDS:
        if output_mode != "semantic" and _is_written(source, field):
            raise _error(PREFIX, f"{field} requires outputMode semantic")
    for field in THERMAL_ONLY_FIELDS:
        if output_mode != "thermal" and _is_written(source, field):
            raise _error(PREFIX, f"{field} requires outputMode thermal")
    if output_mode == "semantic":
        if not _is_written(source, "semanticClasses"):
            raise _error(PREFIX, "outputMode semantic requires semanticClasses")
        return {
            "semanticClasses": _parse_semantic_classes(source["semanticClasses"]),
            "thermal": None,
            "thermalDisplay": None,
        }
    if output_mode == "thermal":
        for field in ("thermalBackground", "thermalAmbient", "thermalSources"):
            if not _is_written(source, field):
                raise _error(PREFIX, f"outputMode thermal requires {field}")
        return {
            "semanticClasses": [],
            "thermal": {
                "background": _finite_number(
                    source["thermalBackground"], "thermalBackground"
                ),
                "ambient": _finite_number(source["thermalAmbient"], "thermalAmbient"),
                "sources": _parse_thermal_sources(source["thermalSources"]),
            },
            "thermalDisplay": (
                _parse_thermal_display(source["thermalDisplay"])
                if _is_written(source, "thermalDisplay")
                else None
            ),
        }
    return {"semanticClasses": [], "thermal": None, "thermalDisplay": None}


def camera_thermal_display_range(config):
    """``cameraThermalDisplayRange``: the preview range, in degrees Celsius.

    The declared ``thermalDisplay``, else the span of every declared
    temperature. Native runs have no preview; the range is exposed for hosts
    that draw one.
    """
    display = config["thermalDisplay"]
    if display is not None:
        return display["min"], display["max"]
    thermal = config["thermal"]
    if thermal is None:
        raise _error(PREFIX, "only a thermal camera has a display range")
    temperatures = [thermal["background"], thermal["ambient"]] + [
        source["temperature"] for source in thermal["sources"]
    ]
    low, high = min(temperatures), max(temperatures)
    # A scene with one declared temperature still needs a non-empty colour ramp.
    return (low, high) if low < high else (low, low + 1)


# ---------------------------------------------------------------------------
# cameraObservationObjects.ts mirror: names against the model
# ---------------------------------------------------------------------------


def _model_name(model, kind, index):
    return mujoco.mj_id2name(model, _OBJ_TYPES[kind], index) or ""


def resolve_camera_names(model, names, kind):
    """``resolveMujocoNames``: the ids of ``kind`` ('geom' | 'body') that carry ``names``."""
    count = int(model.ngeom if kind == "geom" else model.nbody)
    remaining = dict.fromkeys(names)  # a Set: unique, in the order first written
    ids = set()
    for index in range(count):
        if not remaining:
            break
        name = _model_name(model, kind, index)
        if name in remaining:
            del remaining[name]
            ids.add(index)
    if remaining:
        listed = ", ".join(json.dumps(name, ensure_ascii=False) for name in remaining)
        raise _error(PREFIX, f"{kind} {listed} not found in the model")
    return ids


def camera_mujoco_element_label(model, kind, index):
    """``<kind> #<index> "<name>"``, or just ``<kind> #<index>`` for an unnamed element."""
    name = _model_name(model, kind, index)
    base = f"{kind} #{index}"
    return f'{base} "{name}"' if name else base


def camera_body_tree_ids(model, roots):
    """``mujocoBodyTreeIds``: ``roots`` plus every descendant, walking ``body_parentid``.

    Returned in the insertion order of the browser's ``Set``: the roots, then
    the descendants as each pass over the bodies finds them.
    """
    tree = list(dict.fromkeys(roots))
    if not tree:
        return tree
    members = set(tree)
    parents = np.asarray(model.body_parentid, dtype=np.int64).reshape(-1)
    # MuJoCo numbers parents before children, so one pass normally suffices;
    # repeat until stable.
    while True:
        grew = False
        for body in range(len(parents)):
            if body not in members and int(parents[body]) in members:
                tree.append(body)
                members.add(body)
                grew = True
        if not grew:
            return tree


def resolve_camera_exclusions(model, exclude_geoms, exclude_bodies, exclude_body_trees):
    """``resolveCameraObservationExclusions``: the ids a camera must not draw.

    ``excludeBodies`` hides the named bodies only; their descendants stay
    visible unless a tree names them. Unknown names of any kind fail.
    """
    bodies = resolve_camera_names(model, exclude_bodies, "body")
    trees = camera_body_tree_ids(
        model, sorted(resolve_camera_names(model, exclude_body_trees, "body"))
    )
    geom_ids = resolve_camera_names(model, exclude_geoms, "geom")
    return {"geom_ids": geom_ids, "body_ids": bodies | set(trees)}


# ---------------------------------------------------------------------------
# cameraObservationLabels.ts mirror
# ---------------------------------------------------------------------------


def camera_label_body_offset(model):
    return int(model.ngeom) + 1


def camera_label_table_length(model):
    return int(model.ngeom) + 1 + int(model.nbody)


def _claim_label_targets(model, entries, field, describe_entry):
    geom_owner = np.full(int(model.ngeom), -1, dtype=np.int64)
    body_owner = np.full(int(model.nbody), -1, dtype=np.int64)
    geom_bodyid = np.asarray(model.geom_bodyid, dtype=np.int64).reshape(-1)

    def conflict(target, owner, index):
        return _error(
            PREFIX,
            f"{field}[{owner}] {describe_entry(owner)} and "
            f"{field}[{index}] {describe_entry(index)} both claim {target}",
        )

    def claim_geom(geom, index):
        owner = int(geom_owner[geom])
        # Two selectors of the same entry may overlap; two entries may not.
        if owner != -1 and owner != index:
            raise conflict(camera_mujoco_element_label(model, "geom", geom), owner, index)
        geom_owner[geom] = index

    def claim_body(body, index):
        owner = int(body_owner[body])
        if owner != -1 and owner != index:
            raise conflict(camera_mujoco_element_label(model, "body", body), owner, index)
        body_owner[body] = index
        for geom in np.flatnonzero(geom_bodyid == body):
            claim_geom(int(geom), index)

    for index, entry in enumerate(entries):
        for geom in sorted(resolve_camera_names(model, entry["geoms"], "geom")):
            claim_geom(geom, index)
        # The browser's Set: the named bodies in model order, then the trees.
        bodies = sorted(resolve_camera_names(model, entry["bodies"], "body"))
        trees = camera_body_tree_ids(
            model, sorted(resolve_camera_names(model, entry["bodyTrees"], "body"))
        )
        for body in bodies + [tree for tree in trees if tree not in bodies]:
            claim_body(body, index)
    return geom_owner, body_owner


def _fill_label_table(model, owners, *, nothing, unlisted, listed):
    geom_owner, body_owner = owners
    table = np.zeros(camera_label_table_length(model), dtype=np.float32)
    body_offset = camera_label_body_offset(model)
    table[0] = nothing

    def value_at(owner):
        return unlisted if owner == -1 else listed(int(owner))

    for geom in range(int(model.ngeom)):
        table[geom + 1] = value_at(int(geom_owner[geom]))
    for body in range(int(model.nbody)):
        table[body_offset + body] = value_at(int(body_owner[body]))
    return table


def camera_label_table(model, config):
    """Resolve a semantic or thermal preset against the model: one value per label id.

    Unknown names and two entries claiming one geom or body throw; unnamed
    elements simply stay unlabelled (class 0) or take the ambient temperature.
    """
    if config["outputMode"] == "semantic":
        classes = config["semanticClasses"]
        return _fill_label_table(
            model,
            _claim_label_targets(
                model,
                classes,
                "semanticClasses",
                lambda index: f'({json.dumps(classes[index]["name"], ensure_ascii=False)})',
            ),
            nothing=0,
            unlisted=0,
            listed=lambda owner: classes[owner]["id"],
        )
    thermal = config["thermal"]
    if config["outputMode"] != "thermal" or thermal is None:
        raise _error(PREFIX, "only a semantic or thermal camera has a label table")
    sources = thermal["sources"]
    return _fill_label_table(
        model,
        _claim_label_targets(
            model,
            sources,
            "thermalSources",
            lambda index: f"({js_number(sources[index]['temperature'])} °C)",
        ),
        nothing=thermal["background"],
        unlisted=thermal["ambient"],
        listed=lambda owner: sources[owner]["temperature"],
    )
