"""Ray-cast ranging for ``obs-ray-scan`` nodes — TypeScript mirror.

Two sources, one half each:

- ``ray_scan_request`` mirrors ``src/domain/mujoco/rayScanObservation.ts``:
  the plan-level check that turns one ``obs-ray-scan`` node into the request
  the physics casts rays for. Every field the SDK writes is required — a
  missing field, a wrong length or a direction that is not a unit vector is
  an error, never a default. The mount and the excluded tree are resolved by
  body NAME through ``scoped_body_index`` (``scopedBodyIndex`` of
  botlabBridge.ts: the robot's namespace first, then the scene-wide name).
- ``compute_ray_scan`` and its helpers mirror
  ``src/platform/workers/mujocoWorkerRayScan.ts``: one ``mj_multiRay`` per
  cast, from the body-frame mount offset along the body-frame unit
  directions, both rotated by the body's row-major ``xmat``; the mount
  body's own geoms are skipped, a named body tree is hidden for the cast
  alone (through the alpha MuJoCo's ray functions honor, material included), a
  miss or a hit beyond ``maxDistance`` reads as ``maxDistance``, and a scan
  spread over ``sweepSteps`` control steps casts every ray when its sweep
  starts and then one segment per call.

The sweep table and the body-tree cache are held by a ``RayScanSweeps``
object that the physics adapter owns together with its model, which is the
native form of the TS ``WeakMap`` keyed by the model handle: a model that is
replaced starts with no sweep and no cached tree.

Numbers follow the TS expressions operation for operation (same association,
no fused multiply-add), so a range is the same double on both sides.

The Python binding of ``mj_multiRay`` differs between the MuJoCo versions the
project supports; which arguments it takes is read off its signature once at
import and the call is made to match (``_multi_ray_call``). So does what the
function does: on older builds it is not ``mj_ray`` in a batch, so the first
cast measures the installed build and keeps the fastest of three casts that is
exact there (``cast_strategy``).

Requires the runtime extras (``numpy``, ``mujoco``).
"""

import math

import mujoco
import numpy as np

from ..._compat import zip
from ._values import _error, _number

RAY_SCAN_NODE_TYPE = "obs-ray-scan"

ALL_GEOM_GROUPS = (1, 1, 1, 1, 1, 1)

# |‖d‖ − 1| tolerance; the same bound the SDK's `Robot.ray_scan` holds directions to.
UNIT_VECTOR_TOLERANCE = 1e-6

# Rays one scan casts at most; the same ceiling the SDK's `Robot.ray_scan` holds `directions` to.
MAX_RAY_COUNT = 4096

_SAFE_INTEGER_MAX = 2 ** 53 - 1


# ---------------------------------------------------------------------------
# The mj_multiRay binding
# ---------------------------------------------------------------------------
#
# The C arguments of ``mj_multiRay`` in call order. Its Python binding is a
# pybind11 function without ``__text_signature__``, so ``inspect.signature``
# cannot read it; the binding's ``__doc__`` starts with the signature
# (``mj_multiRay(m: T, d: T, ...) -> None``), which is where the parameter
# names are read from.

_MULTI_RAY_ARGUMENTS = (
    "m", "d", "pnt", "vec", "geomgroup", "flg_static", "bodyexclude", "geomid",
    "dist", "nray", "cutoff",
)

_MULTI_RAY_MISSING = (
    "ray scan needs mj_multiRay, which this MuJoCo build does not provide; its rays "
    "are not cast one by one"
)


def _binding_parameters(function):
    """The parameter names of a pybind11 function: the names in the first line of
    its docstring (``name(a: T, b: T) -> R``), or None when that line is not a
    signature. The type annotations carry brackets and commas of their own, so
    the list is split only at the commas outside every bracket and quote; and
    every item has to be an identifier, which is what tells a signature from
    a prose line that merely contains a parenthesized list."""
    line = (getattr(function, "__doc__", None) or "").split("\n", 1)[0].strip()
    opening = line.find("(")
    if opening < 0:
        return None
    names = []
    current = []
    depth = 0
    quote = None
    for char in line[opening + 1 :]:
        if quote is not None:
            if char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            if depth == 0:
                break  # the signature's closing parenthesis
            depth -= 1
        elif char == "," and depth == 0:
            names.append("".join(current).split(":", 1)[0].strip())
            current = []
            continue
        current.append(char)
    names.append("".join(current).split(":", 1)[0].strip())
    if not all(name.isidentifier() for name in names):
        return None
    return tuple(names)


def _unusable_multi_ray(message):
    def call(*_args, **_kwargs):
        raise _error("mujocoWorker", message)

    return call


def _multi_ray_call(function):
    """``function`` — one build's ``mj_multiRay`` binding — behind the argument
    order the C function has always had, with no per-ray normals.

    MuJoCo 3.2 to 3.4 bind eleven arguments; 3.5 on binds a twelfth, the
    per-ray normals output, between ``dist`` and ``nray``. Which one a build has
    is read off the binding's signature once, when this module is imported, and
    the call is made to match it. Nothing is tried and caught per call, so a
    ``TypeError`` from a cast is a real one. A build without ``mj_multiRay``,
    or with a signature this scan does not know, gets a call that says so when
    it is made — where the TS worker makes its own check.
    """
    if function is None:
        return _unusable_multi_ray(_MULTI_RAY_MISSING)
    parameters = _binding_parameters(function)
    if parameters == _MULTI_RAY_ARGUMENTS:
        return function
    if parameters is not None and "normal" in parameters:
        index = parameters.index("normal")
        if parameters[:index] + parameters[index + 1 :] == _MULTI_RAY_ARGUMENTS:

            def call(*arguments):
                # The scan reads no normals: the binding gets None where its
                # signature declares that output, wherever that is.
                function(*arguments[:index], None, *arguments[index:])

            return call
    declared = "()" if not parameters else f"({', '.join(parameters)})"
    return _unusable_multi_ray(
        f"ray scan cannot call this MuJoCo build's mj_multiRay{declared}: it does not "
        "declare the arguments the scan passes"
    )


# Resolved once per import for the installed build; a cast calls this and
# never looks the module attribute up again. ``mj_ray`` is bound the same way:
# its binding did not change shape (3.2 declares the eight C arguments, later
# ones only add an optional normals output after them), so there is nothing to
# read off its signature — the per-ray cast passes those eight.
_MULTI_RAY = _multi_ray_call(getattr(mujoco, "mj_multiRay", None))
_RAY = getattr(mujoco, "mj_ray", None)


# ---------------------------------------------------------------------------
# How a range of rays is cast on this build
# ---------------------------------------------------------------------------
#
# ``mj_multiRay`` is ``mj_ray`` in a batch only on some MuJoCo versions, and
# neither its signature nor its number says which. Measured on thirteen
# published builds between 3.2.0 and 4.1.0:
#
# - 3.2 to 3.4 miss the hits that graze a box, entering it within about a degree
#   of an edge, with or without a cutoff;
# - up to 3.17 a plane is dropped under a cutoff shorter than the distance from
#   the ray origin to the plane's centre (a plane's bounding radius is 0),
#   however close the hit itself is; without that prune they are exact;
# - 4.0 on are exact, cutoff included: the build the browser ships, whose
#   ``mj_multiRay`` the TS tests hold to ``mj_ray``.
#
# So nothing is inferred from a version: the first cast measures the installed
# build on a small reference scene against ``mj_ray`` and keeps the fastest of
# three casts that is exact there. The browser's numbers are ``mj_ray``'s, so
# every one of the three reads the same as the browser.

BATCHED = "batched"
# One ``mj_multiRay`` per cast with the range as its cutoff: the TS worker's cast.
BATCHED_UNPRUNED = "batched-unpruned"
# One ``mj_multiRay`` per cast without the cutoff prune; the scan holds the ranges.
PER_RAY = "per-ray"
# One ``mj_ray`` per ray: the worker's cast before ``mj_multiRay`` existed.

# What stands in for "no cutoff" where the prune cannot be trusted.
_NO_PRUNE_CUTOFF = getattr(mujoco, "mjMAXVAL", None)

# The reference scene. The mount sits 5.1 m from the centre of the ground plane
# and 1 m above it, so any cutoff from 1 to 5 catches the plane prune while the
# hit is well inside it. A box face 1.5 m ahead takes the grazing rays, and a
# sphere 1.7 m up a hit on a curved surface.
_PROBE_SCENE = """<mujoco>
  <worldbody>
    <geom name="ground" type="plane" size="10 10 0.1"/>
    <body name="mount" pos="5 0 1">
      <geom name="shell" type="sphere" size="0.1"/>
    </body>
    <geom name="box" type="box" pos="7 0 1" size="0.5 0.5 0.5"/>
    <geom name="ball" type="sphere" pos="5 0 3" size="0.3"/>
  </worldbody>
</mujoco>"""

# Cutoffs the scan hands ``mj_multiRay`` on the reference scene.
_PROBE_CUTOFFS = (2.0, 1.2)


def _probe_directions():
    """Rays for the reference scene, as flat (x, y, z) triples: the six axes; a
    fan that enters the box within a degree of two of its edges, which is where
    the old builds miss; and points spread over the sphere."""
    directions = [
        [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0],
        [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
    ]
    # The box face is 1.5 m ahead of the mount and reaches 0.5 m above it: a ray
    # that climbs more than atan(1/3) over that face passes over the box.
    grazing = math.atan2(0.5, 1.5)
    for step in range(1, 51):
        angle = grazing - math.radians(0.02) * step
        cosine, sine = math.cos(angle), math.sin(angle)
        directions.append([cosine, 0.0, sine])
        directions.append([cosine, sine, 0.0])
    golden = math.pi * (3.0 - math.sqrt(5.0))
    count = 64
    for index in range(count):
        z = 1.0 - 2.0 * (index + 0.5) / count
        radius = math.sqrt(1.0 - z * z)
        azimuth = golden * index
        directions.append([radius * math.cos(azimuth), radius * math.sin(azimuth), z])
    return directions


def _probe_casts():
    """Measure the installed build on the reference scene against ``mj_ray``:
    ``(exact with the cutoffs the scan passes, exact without a prune)``.

    "Exact" is the same test the TS worker's cast is held to on the browser's
    build: ray for ray the same double, once both are held to the cutoff.
    """
    model = mujoco.MjModel.from_xml_string(_PROBE_SCENE)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    mount = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mount")
    origin = np.asarray(data.xpos[mount], dtype=np.float64)
    world = np.asarray(_probe_directions(), dtype=np.float64).reshape(-1)
    groups = np.ones(6, dtype=np.uint8)
    count = len(world) // 3

    def batched(cutoff):
        distances = np.zeros(count, dtype=np.float64)
        _MULTI_RAY(
            model, data, origin, world, groups, True, mount,
            np.zeros(count, dtype=np.int32), distances, count, cutoff,
        )
        return distances

    # The batch goes first: a build without mj_multiRay says so here, before
    # any ray is cast, where the TS worker makes its own check.
    with_cutoffs = [batched(cutoff) for cutoff in _PROBE_CUTOFFS]
    unpruned = None if _NO_PRUNE_CUTOFF is None else batched(_NO_PRUNE_CUTOFF)

    ray = np.zeros(3, dtype=np.float64)
    geom_id = np.zeros(1, dtype=np.int32)
    expected = np.zeros(count, dtype=np.float64)
    for index in range(count):
        ray[:] = world[3 * index : 3 * index + 3]
        expected[index] = _RAY(model, data, origin, ray, groups, True, mount, geom_id)

    def held(distances, cutoff):
        return np.where((distances >= 0) & (distances <= cutoff), distances, cutoff)

    with_cutoff = all(
        np.array_equal(held(distances, cutoff), held(expected, cutoff))
        for distances, cutoff in zip(with_cutoffs, _PROBE_CUTOFFS, strict=True)
    )
    without_prune = unpruned is not None and np.array_equal(unpruned, expected)
    return with_cutoff, without_prune


def _decide_cast():
    """The fastest of the three casts that is exact on the installed build."""
    with_cutoff, without_prune = _probe_casts()
    if with_cutoff:
        return BATCHED
    if without_prune:
        return BATCHED_UNPRUNED
    return PER_RAY


_cast = None


def cast_strategy():
    """Which of the three casts ranges use on this build; the first call
    measures it once (``_probe_casts``) and every cast after that reuses it."""
    global _cast
    if _cast is None:
        _cast = _decide_cast()
    return _cast


def _cast_per_ray(model, data, scan, origin, world, distances):
    """One ``mj_ray`` per ray, into ``distances``. The geom-id output is passed
    as the writeable int32 array every binding takes (3.2 and 3.3 do not let it
    be None); the optional normals output the later bindings add is left out."""
    groups = scan.groups
    body_id = scan.body_id
    ray = np.zeros(3, dtype=np.float64)
    geom_id = np.zeros(1, dtype=np.int32)
    for index in range(len(distances)):
        ray[:] = world[3 * index : 3 * index + 3]
        distances[index] = _RAY(model, data, origin, ray, groups, True, body_id, geom_id)


def _is_number(raw):
    """JS ``typeof value === 'number'``: strings and booleans are not numbers."""
    return isinstance(raw, (int, float, np.integer, np.floating)) and not isinstance(
        raw, bool
    )


def _is_integer(raw):
    """JS ``Number.isInteger`` on a raw value (no coercion)."""
    if not _is_number(raw):
        return False
    value = float(raw)
    return math.isfinite(value) and value.is_integer()


def _is_safe_integer(raw):
    """JS ``Number.isSafeInteger`` on a raw value (no coercion)."""
    return _is_integer(raw) and abs(float(raw)) <= _SAFE_INTEGER_MAX


def _number_text(raw):
    """A number the way a JS template literal prints it (``3``, not ``3.0``)."""
    value = float(raw)
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    if value.is_integer() and abs(value) < 1e21:
        return str(int(value))
    return repr(value)


def _unit_vector(x, y, z):
    return abs(math.sqrt(x * x + y * y + z * z) - 1.0) <= UNIT_VECTOR_TOLERANCE


# ---------------------------------------------------------------------------
# rayScanObservation.ts mirror
# ---------------------------------------------------------------------------


def _record(value, label):
    if not isinstance(value, dict):
        raise _error("rayScan", f"{label} must be a mapping")
    return value


def _finite_number(value, label):
    if not _is_number(value) or not math.isfinite(value):
        raise _error("rayScan", f"{label} must be a finite number")
    return float(value)


def _number_vector(value, length, label):
    """A flat vector of exactly ``length`` finite numbers; nothing coerced."""
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise _error("rayScan", f"{label} must contain exactly {length} numbers")
    return [_finite_number(item, f"{label}[{index}]") for index, item in enumerate(value)]


def _sweep_steps_of(data, node_id, dim):
    """The sweep layout as the SDK writes it: a positive integer, with a ray for every step."""
    sweep_steps = data.get("sweepSteps")
    if not _is_integer(sweep_steps) or sweep_steps < 1:
        raise _error("rayScan", f'node "{node_id}" sweepSteps must be a positive integer')
    if dim < sweep_steps:
        raise _error(
            "rayScan",
            f'node "{node_id}" has {_number_text(dim)} rays, fewer than its sweepSteps '
            f"{_number_text(sweep_steps)}",
        )
    return int(sweep_steps)


def _excluded_tree_body_id(data, node_id, body_index):
    """The root of the body tree the rays pass through, or None when the plan names none."""
    if "excludeTree" not in data:
        return None
    exclude_tree = data["excludeTree"]
    if not isinstance(exclude_tree, str) or not exclude_tree.strip():
        raise _error("rayScan", f'node "{node_id}" excludeTree must be a body name')
    name = exclude_tree.strip()
    body_id = body_index(name)
    # Every body is below the world body: hiding its tree hides the whole scene as well.
    if body_id == 0:
        raise _error(
            "rayScan",
            f'node "{node_id}" excludeTree "{name}" is the world body: its tree is every '
            "geom of the scene",
        )
    return body_id


def ray_scan_request(node_id, node_data, body_index):
    """``rayScanRequest``: turn one ``obs-ray-scan`` plan node into the request
    the physics casts rays for.

    ``body_index(name)`` resolves a body name to its index and raises for an
    unknown one (``scoped_body_index`` for a robot's namespace).
    """
    data = _record(node_data, f'node "{node_id}" data')
    dim = data.get("dim")
    if not _is_integer(dim) or dim < 1:
        raise _error("rayScan", f'node "{node_id}" dim must be a positive integer')
    # A plan can arrive without the SDK that wrote it, so the ceiling is held here too.
    if dim > MAX_RAY_COUNT:
        raise _error(
            "rayScan",
            f'node "{node_id}" casts {_number_text(dim)} rays, at most {MAX_RAY_COUNT} '
            "are supported",
        )
    directions = _number_vector(
        data.get("directions"), dim * 3, f'node "{node_id}" directions'
    )
    for index in range(dim):
        if not _unit_vector(
            directions[index * 3], directions[index * 3 + 1], directions[index * 3 + 2]
        ):
            raise _error("rayScan", f'node "{node_id}" direction {index} must be a unit vector')
    body = data["body"].strip() if isinstance(data.get("body"), str) else ""
    if not body:
        raise _error("rayScan", f'node "{node_id}" needs the body the rays are cast from')
    offset = _number_vector(data.get("offset"), 3, f'node "{node_id}" offset')
    max_distance = _finite_number(data.get("maxDistance"), f'node "{node_id}" maxDistance')
    if max_distance <= 0:
        raise _error("rayScan", f'node "{node_id}" maxDistance must be a positive number')
    geom_groups = None
    if "geomGroups" in data:
        raw_groups = data["geomGroups"]
        if (
            not isinstance(raw_groups, (list, tuple))
            or len(raw_groups) != 6
            or any(not _is_number(flag) or float(flag) not in (0.0, 1.0) for flag in raw_groups)
        ):
            raise _error(
                "rayScan", f'node "{node_id}" geomGroups must contain 6 flags of 0 or 1'
            )
        geom_groups = [float(flag) for flag in raw_groups]
    # The SDK always writes sweepSteps, so a plan without it did not come from ray_scan.
    sweep_steps = _sweep_steps_of(data, node_id, dim)
    # The scan skips the geoms of its mount body, and every static geom of the scene -- the
    # floor, the walls -- is on the world body. Mounted there it would read the robot and
    # nothing else, which looks like plausible ranges rather than like a mistake.
    body_id = body_index(body)
    if body_id == 0:
        raise _error(
            "rayScan",
            f'node "{node_id}" body "{body}" is the world body: a scan mounted on it '
            "excludes the whole static scene",
        )
    exclude_tree_body_id = _excluded_tree_body_id(data, node_id, body_index)
    request = {
        "id": node_id,
        "bodyId": body_id,
        "offset": list(offset),
        "directions": directions,
        "maxDistance": max_distance,
        "sweepSteps": sweep_steps,
    }
    if geom_groups is not None:
        request["geomGroups"] = geom_groups
    if exclude_tree_body_id is not None:
        request["excludeTreeBodyId"] = exclude_tree_body_id
    return request


def body_index_table(model):
    """``modelBodyIndices``: body name -> index, the last duplicate name winning."""
    table = {}
    for index in range(int(model.nbody)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, index) or ""
        table[name] = index
    return table


def scoped_body_index(model, name, name_prefix="", table=None):
    """``scopedBodyIndex``: a composed scene renames every body of an extra
    robot to ``<prefix><name>``, so the robot's own name wins and the
    scene-wide name stays an explicit escape."""
    if table is None:
        table = body_index_table(model)
    if name_prefix:
        scoped = table.get(f"{name_prefix}{name}")
        if scoped is not None:
            return scoped
    index = table.get(name)
    if index is None:
        raise _error("botlab", f'MuJoCo body "{name}" was not found')
    return index


# ---------------------------------------------------------------------------
# mujocoWorkerRayScan.ts mirror
# ---------------------------------------------------------------------------


def _positive_number(value, label):
    numeric = _number(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise _error("mujocoWorker", f"ray scan {label} must be a positive number")
    return numeric


def _worker_finite_number(value, label):
    numeric = _number(value)
    if not math.isfinite(numeric):
        raise _error("mujocoWorker", f"ray scan {label} is not finite")
    return numeric


def _geom_groups(request):
    """MuJoCo reads each flag as a byte without looking at its value: 2 and -1 let the
    group through, 0.5 and 256 hide it. Only 0 and 1 mean what the plan says."""
    groups = request.get("geomGroups")
    if groups is None:
        return np.asarray(ALL_GEOM_GROUPS, dtype=np.uint8)
    groups = list(groups)
    if len(groups) != len(ALL_GEOM_GROUPS):
        raise _error(
            "mujocoWorker",
            f"ray scan geomGroups must contain {len(ALL_GEOM_GROUPS)} flags",
        )
    for index, flag in enumerate(groups):
        if not _is_number(flag) or float(flag) not in (0.0, 1.0):
            raise _error("mujocoWorker", f"ray scan geomGroups[{index}] must be 0 or 1")
    return np.asarray(groups, dtype=np.uint8)


class _PreparedScan:
    """The scan with its request checked and its mount pose read."""

    __slots__ = (
        "body_id", "origin", "rotation", "directions", "ray_count",
        "max_distance", "groups", "sweep_steps", "hidden",
    )


def body_tree_geoms(model, root_body_id, cache):
    """Geoms that belong to ``root_body_id`` or to any body below it in the
    kinematic tree; resolved once per model and root."""
    cached = cache.get(root_body_id)
    if cached is not None:
        return cached

    geom_count = int(model.ngeom)
    geom_bodyid = getattr(model, "geom_bodyid", None)
    parent_body_id = getattr(model, "body_parentid", None)
    if (
        geom_bodyid is None
        or parent_body_id is None
        or len(geom_bodyid) < geom_count
        or len(parent_body_id) < int(model.nbody)
    ):
        raise _error(
            "mujocoWorker",
            "ray scan exclude_tree needs model.ngeom, model.geom_bodyid and model.body_parentid",
        )
    geoms = []
    for geom in range(geom_count):
        # Up from the geom's body: the chain ends at the root, which claims the geom, or at 0.
        body = int(geom_bodyid[geom])
        while body > 0:
            if body == root_body_id:
                geoms.append(geom)
                break
            body = int(parent_body_id[body])
    resolved = np.asarray(geoms, dtype=np.intp)
    cache[root_body_id] = resolved
    return resolved


def with_geoms_hidden_from_rays(model, geom_ids, cast):
    """Runs ``cast`` with ``geom_ids`` invisible to the ray functions, and to
    nothing else.

    Which alpha a ray reads depends on whether the geom has a material
    (``geom_matid`` of −1 or a material index): with a material it is the
    material's own alpha and the geom's counts for nothing, without one it is
    the geom's — so zeroing only the geom's alpha leaves every geom that names a
    material visible. In the window each geom is therefore stripped of its
    material and has its own alpha zeroed, and both are written back in
    ``finally``. ``mat_rgba`` is left alone: a material belongs to every geom
    that names it, inside the tree or not. The window holds the one cast and
    nothing else, so the physics, the snapshots and the height scans of the same
    step never see it. ``geom_rgba`` and ``geom_matid`` are display and
    ray-visibility data — nothing in the dynamics reads them — and they are
    float32 and int32, so a value read out is exactly the value written back.
    """
    alpha = getattr(model, "geom_rgba", None)
    if alpha is None:
        raise _error("mujocoWorker", "ray scan exclude_tree needs model.geom_rgba")
    material = getattr(model, "geom_matid", None)
    if material is None:
        raise _error("mujocoWorker", "ray scan exclude_tree needs model.geom_matid")
    alpha = alpha.reshape(-1)
    # A write past the end of an array would be dropped without a word: the
    # tree would stay visible while the scan looks filtered.
    if len(geom_ids) and int(geom_ids.max()) * 4 + 3 >= alpha.size:
        raise _error(
            "mujocoWorker", "ray scan exclude_tree names a geom outside model.geom_rgba"
        )
    if len(geom_ids) and int(geom_ids.max()) >= len(material):
        raise _error(
            "mujocoWorker", "ray scan exclude_tree names a geom outside model.geom_matid"
        )
    cells = geom_ids * 4 + 3
    saved_alpha = alpha[cells].copy()
    saved_material = material[geom_ids].copy()
    try:
        alpha[cells] = 0
        material[geom_ids] = -1
        return cast()
    finally:
        alpha[cells] = saved_alpha
        material[geom_ids] = saved_material


def prepare_scan(model, data, request, cache):
    directions = request.get("directions")
    if (
        not isinstance(directions, (list, tuple, np.ndarray))
        or len(directions) == 0
        or len(directions) % 3 != 0
    ):
        raise _error(
            "mujocoWorker", "ray scan directions must be a non-empty (x, y, z) list"
        )
    ray_count = len(directions) // 3
    max_distance = _positive_number(request.get("maxDistance"), "maxDistance")
    sweep_steps = _number(request.get("sweepSteps"))
    if not (math.isfinite(sweep_steps) and sweep_steps.is_integer()) or not (
        1 <= sweep_steps <= ray_count
    ):
        raise _error(
            "mujocoWorker",
            f"ray scan sweepSteps must be an integer from 1 to the ray count {ray_count}",
        )
    body_id = _number(request.get("bodyId"))
    if not hasattr(data, "xpos") or not hasattr(data, "xmat"):
        raise _error("mujocoWorker", "ray scan requires data.xpos and data.xmat")
    body_count = _number(model.nbody)
    if not (math.isfinite(body_id) and body_id.is_integer()) or not (
        0 <= body_id < body_count
    ):
        raise _error("mujocoWorker", f"ray scan body {_number_text(body_id)} is outside the model")
    body_id = int(body_id)
    # The scan skips the geoms of its mount body, and every static geom of the scene is on
    # the world body: mounted there the rays would see nothing but the robot.
    if body_id == 0:
        raise _error(
            "mujocoWorker",
            "ray scan body 0 is the world body: a scan mounted on it excludes the whole "
            "static scene",
        )
    offset = request.get("offset")
    if not isinstance(offset, (list, tuple)) or len(offset) != 3:
        raise _error("mujocoWorker", "ray scan offset must contain 3 numbers")
    offset_x, offset_y, offset_z = (
        _worker_finite_number(value, f"offset[{index}]") for index, value in enumerate(offset)
    )
    # xmat is the body's row-major rotation and maps body-frame vectors to world, for the
    # mount offset and the directions alike: world = R · body.
    xmat = np.asarray(data.xmat).reshape(-1)
    matrix = body_id * 9
    rotation = [float(value) for value in xmat[matrix : matrix + 9]]
    xpos = np.asarray(data.xpos).reshape(-1)
    position = body_id * 3
    body_position = [float(value) for value in xpos[position : position + 3]]
    origin = [
        body_position[0] + rotation[0] * offset_x + rotation[1] * offset_y + rotation[2] * offset_z,
        body_position[1] + rotation[3] * offset_x + rotation[4] * offset_y + rotation[5] * offset_z,
        body_position[2] + rotation[6] * offset_x + rotation[7] * offset_y + rotation[8] * offset_z,
    ]
    # mj_multiRay excludes one body, the mount. A whole tree needs the geoms hidden instead.
    exclude_tree_body_id = request.get("excludeTreeBodyId")
    hidden = None
    if exclude_tree_body_id is not None:
        root = _number(exclude_tree_body_id)
        if not (math.isfinite(root) and root.is_integer()) or not (
            0 <= root < body_count
        ):
            raise _error(
                "mujocoWorker",
                f"ray scan exclude_tree body {_number_text(root)} is outside the model",
            )
        if root == 0:
            raise _error(
                "mujocoWorker",
                "ray scan exclude_tree body 0 is the world body: its tree is every body of "
                "the scene",
            )
        hidden = body_tree_geoms(model, int(root), cache)

    scan = _PreparedScan()
    scan.body_id = body_id
    scan.origin = origin
    scan.rotation = rotation
    scan.directions = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
    scan.ray_count = ray_count
    scan.max_distance = max_distance
    scan.groups = _geom_groups(request)
    scan.sweep_steps = int(sweep_steps)
    scan.hidden = hidden
    return scan


def cast_range(model, data, scan, start, end, out):
    """Cast rays ``start`` up to ``end`` of the scan and write their ranges at
    the same offsets of ``out``. Each ray's direction is checked and turned
    into world axes on the way."""
    block = scan.directions[start:end]
    rotation = scan.rotation
    # A direction huge enough to overflow its own square is simply not a unit vector.
    with np.errstate(invalid="ignore", over="ignore"):
        finite = np.isfinite(block)
        non_finite = ~finite.all(axis=1)
        off_unit = (
            np.abs(
                np.sqrt(block[:, 0] * block[:, 0] + block[:, 1] * block[:, 1] + block[:, 2] * block[:, 2])
                - 1.0
            )
            > UNIT_VECTOR_TOLERANCE
        )
    failing = np.flatnonzero(non_finite | off_unit)
    if len(failing):
        index = int(failing[0])
        missing = np.flatnonzero(~finite[index])
        if len(missing):
            raise _error(
                "mujocoWorker",
                f"ray scan direction {start + index}[{int(missing[0])}] is not finite",
            )
        raise _error(
            "mujocoWorker", f"ray scan direction {start + index} must be a unit vector"
        )
    world = np.empty((end - start, 3), dtype=np.float64)
    world[:, 0] = rotation[0] * block[:, 0] + rotation[1] * block[:, 1] + rotation[2] * block[:, 2]
    world[:, 1] = rotation[3] * block[:, 0] + rotation[4] * block[:, 1] + rotation[5] * block[:, 2]
    world[:, 2] = rotation[6] * block[:, 0] + rotation[7] * block[:, 1] + rotation[8] * block[:, 2]
    count = end - start
    distances = np.zeros(count, dtype=np.float64)
    origin = np.asarray(scan.origin, dtype=np.float64)
    world = world.reshape(-1)
    # Decided by the first cast on any build (``cast_strategy``): which of the
    # three casts this build gets right. A build without mj_multiRay says so in
    # there, where the TS worker makes its own check.
    strategy = cast_strategy()

    def cast():
        if strategy == PER_RAY:
            _cast_per_ray(model, data, scan, origin, world, distances)
            return
        # The Python binding takes the geom-id output as a writeable array
        # rather than null; the scan reads none of it.
        cutoff = scan.max_distance if strategy == BATCHED else _NO_PRUNE_CUTOFF
        _MULTI_RAY(
            model, data, origin, world, scan.groups, True, scan.body_id,
            np.zeros(count, dtype=np.int32), distances, count, cutoff,
        )

    if scan.hidden is not None:
        with_geoms_hidden_from_rays(model, scan.hidden, cast)
    else:
        cast()
    max_distance = scan.max_distance
    out[start:end] = np.where((distances >= 0) & (distances <= max_distance), distances, max_distance)


class _Sweep:
    """The sweep a scan assembles over its steps, and the request it was started from."""

    __slots__ = ("definition", "values", "phase", "segment_times")

    def __init__(self, definition, values, phase, segment_times):
        # The request as it arrived when the sweep started; another definition starts over.
        self.definition = definition
        # One reading per ray: the segment cast last, and the older readings it holds.
        self.values = values
        # Segment cast last. A complete cast leaves it at 0, where segment 0 was cast too.
        self.phase = phase
        # Simulation time each segment was last cast at, one per segment in sweep order.
        self.segment_times = segment_times


class RayScanSweeps:
    """Sweeps in progress and body trees of one model.

    The TS worker keys both by the model handle (``WeakMap``); here the
    physics adapter owns one instance per model, so a model that is replaced
    starts with none.
    """

    def __init__(self):
        self.sweeps = {}
        self.trees = {}

    def reset(self):
        """Forget the sweeps in progress: the next cast of every scan is a complete one."""
        self.sweeps.clear()


def reset_ray_scan_sweeps(sweeps):
    sweeps.reset()


def _same_numbers(left, right):
    """``sameNumbers``: element for element the same number (JS ``!==``, so a NaN
    never equals itself). The same sequence object is the same numbers."""
    if left is right:
        return True
    if left is None or right is None or len(left) != len(right):
        return False
    try:
        return np.array_equal(
            np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
        )
    except (TypeError, ValueError):
        return False


def _js_string(value):
    return "undefined" if value is None else str(value)


def same_definition(left, right):
    """Whether two requests describe the same scan (the id is the key they are filed under)."""
    # The native physics files the very request object it built at registration,
    # so the sweep of a step compares against itself; the bridge compares a
    # fresh message against the one before it.
    if left is right:
        return True
    return (
        left.get("bodyId") == right.get("bodyId")
        and left.get("maxDistance") == right.get("maxDistance")
        and left.get("sweepSteps") == right.get("sweepSteps")
        and left.get("excludeTreeBodyId") == right.get("excludeTreeBodyId")
        and _same_numbers(left.get("offset"), right.get("offset"))
        and _same_numbers(left.get("geomGroups"), right.get("geomGroups"))
        and _same_numbers(left.get("directions"), right.get("directions"))
    )


def segment_start(ray_count, segments, segment):
    """First ray of segment ``segment`` of ``rayCount`` rays split into ``segments``
    contiguous segments in their order, as even as the count allows."""
    return -(-(segment * ray_count) // segments)


def compute_ray_scan(model, data, request, sweeps):
    """Distance to the first geom along each ray, in metres.

    Every ray starts at the body-frame ``offset`` — the sensor mount — and travels along its
    body-frame unit direction, both rotated into world coordinates by the body's row-major
    ``xmat``. The mount body's own geoms are skipped, and so is the geom tree of
    ``excludeTreeBodyId`` when the scan names one; everything else the group filter allows
    is hit. A ray that hits nothing within ``maxDistance`` reads as ``maxDistance``.

    ``maxDistance`` goes in as the cutoff so that no hit inside the range is dropped, and the
    distances are clamped to it all the same, because a hit can come back longer. That is
    the cast on builds whose ``mj_multiRay`` is exact (``cast_strategy``); the others cast
    the same rays in a way that reads the same (see ``cast_range``).

    A scan spread over ``sweepSteps`` control steps casts every ray when its sweep starts —
    first cast, after a reset (``sweeps.reset()``), or under a changed definition — and then
    one segment of the rays per call, in their order, while the other rays keep their last
    reading. Returns a fresh vector each call. With ``sweepSteps`` 1 every call casts every
    ray and nothing is kept between calls.
    """
    scan = prepare_scan(model, data, request, sweeps.trees)
    ray_count = scan.ray_count
    if scan.sweep_steps == 1:
        ranges = np.zeros(ray_count, dtype=np.float64)
        cast_range(model, data, scan, 0, ray_count, ranges)
        return ranges

    sweep = sweeps.sweeps.get(request["id"])
    if sweep is not None and not same_definition(sweep.definition, request):
        sweep = None
    if sweep is not None:
        segment = (sweep.phase + 1) % scan.sweep_steps
        cast_range(
            model, data, scan,
            segment_start(ray_count, scan.sweep_steps, segment),
            segment_start(ray_count, scan.sweep_steps, segment + 1),
            sweep.values,
        )
        sweep.phase = segment
        sweep.segment_times[segment] = _number(data.time)
    else:
        values = np.zeros(ray_count, dtype=np.float64)
        cast_range(model, data, scan, 0, ray_count, values)
        # A complete cast: every segment, the first included, was cast at this one instant.
        sweep = _Sweep(
            request, values, 0,
            np.full(scan.sweep_steps, _number(data.time), dtype=np.float64),
        )
        sweeps.sweeps[request["id"]] = sweep
    return sweep.values.copy()


def ray_scan_segment_times(data, request, sweeps):
    """Simulation time each segment of ``request`` was last cast at, one entry per
    segment in sweep order. Call it right after ``compute_ray_scan`` on the same
    state: a scan cast whole on every call reports the time of that call."""
    if _number(request.get("sweepSteps")) == 1:
        return [_number(data.time)]
    sweep = sweeps.sweeps.get(request["id"])
    if sweep is None:
        raise _error(
            "mujocoWorker",
            f'ray scan "{_js_string(request.get("id"))}" has no sweep in progress to read '
            "segment times from",
        )
    return sweep.segment_times.tolist()


def compute_ray_scan_segment_times(model, data, requests, sweeps):
    """``ray_scan_segment_times`` of every request, keyed by id; None when there is none."""
    if not requests:
        return None
    return {
        request["id"]: ray_scan_segment_times(data, request, sweeps) for request in requests
    }


def compute_ray_scans(model, data, requests, sweeps):
    """``computeRayScans``: ``{id: ranges}`` for every request, or None without requests."""
    if not requests:
        return None
    scans = {}
    for request in requests:
        if request["id"] in scans:
            raise _error("mujocoWorker", f'duplicate ray scan id "{request["id"]}"')
        scans[request["id"]] = compute_ray_scan(model, data, request, sweeps)
    return scans
