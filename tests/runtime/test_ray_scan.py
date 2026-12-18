"""Ray scan (``obs-ray-scan``) — numpy + MuJoCo tier.

Mirrors the TS cases of ``rayScanObservation.test.ts`` (the plan-level check),
``mujocoWorkerRayScan.test.ts`` (what the worker hands to ``mj_multiRay``,
through a traced stand-in) and ``mujocoWorkerRayScan.wasm.test.ts`` (what
MuJoCo then does with it, on the real native build). Expected ranges are
worked out by hand from the scene coordinates, never copied from a run.
"""

import math
import struct
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

import mujoco
import numpy as np

from botlab._runtime._observations import _ray_scan as rs

IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1]
# Row-major rotations of body 1: a quarter turn about z maps x -> +y and y -> -x, a
# quarter turn about x maps y -> +z and z -> -y.
TURN_Z = [0, -1, 0, 1, 0, 0, 0, 0, 1]
TURN_X = [1, 0, 0, 0, 0, -1, 0, 1, 0]
THREE_RAYS = [1, 0, 0, 0, 1, 0, 0, 0, 1]
MAX_DISTANCE = 10
ALL_GROUPS = [1, 1, 1, 1, 1, 1]

# wxyz: a quarter turn about z carries the body's +x axis onto world +y, and +y onto world -x.
QUARTER_TURN_ABOUT_Z = [math.sqrt(0.5), 0, 0, math.sqrt(0.5)]

REQUEST = {
    "id": "scan", "bodyId": 1, "offset": [0, 0, 0], "directions": [1, 0, 0],
    "maxDistance": 4, "sweepSteps": 1,
}

# The mount sits at (1, -2, 0.5) with the identity rotation, half a metre above the floor.
# Its own geoms are in group 1. Walls (group 0) have their inner faces 1.5 m out on x and
# 5.5 m out on y; crates (group 2) are 2.5 m out on y; the ball (group 3) has radius 0.3 and
# its centre 1.25 m from the mount along (0.6, 0.8, 0).
SCENE_XML = """<mujoco model="ray-scan-wasm">
  <worldbody>
    <geom name="floor" type="plane" size="40 40 0.1" group="0"/>
    <body name="scanner" pos="1 -2 0.5">
      <freejoint/>
      <geom name="shell" type="sphere" size="0.1" group="1"/>
      <geom name="bumper" type="box" pos="0.5 0 0" size="0.05 0.05 0.05" group="1"/>
    </body>
    <geom name="wall_px" type="box" pos="3 -2 0.5" size="0.5 2.5 0.5" group="0"/>
    <geom name="wall_nx" type="box" pos="-1 -2 0.5" size="0.5 2.5 0.5" group="0"/>
    <geom name="wall_py" type="box" pos="1 4 0.5" size="4 0.5 0.5" group="0"/>
    <geom name="wall_ny" type="box" pos="1 -8 0.5" size="4 0.5 0.5" group="0"/>
    <geom name="crate_py" type="box" pos="1 1 0.5" size="0.25 0.5 0.5" group="2"/>
    <geom name="crate_ny" type="box" pos="1 -5 0.5" size="0.25 0.5 0.5" group="2"/>
    <geom name="ball" type="sphere" pos="1.75 -1 0.5" size="0.3" group="3"/>
  </worldbody>
</mujoco>"""

# A mount whose one child link puts a geom 0.5 m ahead on the +x ray's path.
CHILD_LINK_XML = """<mujoco model="ray-scan-wasm-child-link">
  <worldbody>
    <geom name="floor" type="plane" size="10 10 0.1"/>
    <body name="mount" pos="0 0 0.5">
      <freejoint/>
      <geom name="mount_geom" type="sphere" size="0.1"/>
      <body name="head" pos="0.5 0 0">
        <geom name="head_geom" type="box" size="0.05 0.05 0.05" group="1"/>
      </body>
    </body>
    <geom name="wall" type="box" pos="3 0 0.5" size="0.5 3 0.5"/>
  </worldbody>
</mujoco>"""

# A robot whose mount carries a head link, an arm link and a mast with an antenna below it,
# on a scene with a static body of its own. The mount sits at the origin half a metre up,
# unrotated. The robot's geoms are group 1. Along the rays below, in their order: the head's
# box face 0.45 ahead on +x and the wall_px face 2.5 behind it; the arm's box face 0.45 on -y
# and wall_ny 2.5; the mast's box face 0.45 above, the antenna's 0.75 above that; the
# pillar's face 1.75 on +y and wall_py 4.0; on -x a box of fully transparent glass 1.25 out,
# then wall_nx 2.5.
TREE_XML = """<mujoco model="ray-scan-wasm-tree">
  <worldbody>
    <geom name="floor" type="plane" size="10 10 0.1"/>
    <body name="mount" pos="0 0 0.5">
      <freejoint/>
      <geom name="shell" type="sphere" size="0.1" group="1"/>
      <body name="head" pos="0.5 0 0">
        <geom name="head_geom" type="box" size="0.05 0.05 0.05" group="1"/>
      </body>
      <body name="arm" pos="0 -0.5 0">
        <geom name="arm_geom" type="box" size="0.05 0.05 0.05" group="1"/>
      </body>
      <body name="mast" pos="0 0 0.5">
        <geom name="mast_geom" type="box" size="0.05 0.05 0.05" group="1"/>
        <body name="antenna" pos="0 0 0.3">
          <geom name="antenna_geom" type="box" size="0.05 0.05 0.05" group="1"/>
        </body>
      </body>
    </body>
    <body name="pillar" pos="0 2 0.5">
      <geom name="pillar_geom" type="box" size="0.25 0.25 0.25"/>
    </body>
    <geom name="glass" type="box" pos="-1.5 0 0.5" size="0.25 0.25 0.25" rgba="0 1 1 0"/>
    <geom name="wall_px" type="box" pos="3 0 0.5" size="0.5 3 0.5"/>
    <geom name="wall_nx" type="box" pos="-3 0 0.5" size="0.5 3 0.5"/>
    <geom name="wall_py" type="box" pos="0 4.5 0.5" size="3 0.5 0.5"/>
    <geom name="wall_ny" type="box" pos="0 -3 0.5" size="3 0.5 0.5"/>
  </worldbody>
</mujoco>"""

# A free mount inside a closed room. With the mount at the origin, every wall face and the
# ceiling are 2.5 m away; the walls run from z -1.5 to 2.5, so the mount stays inside the
# room over the moves the cases make.
ROOM_XML = """<mujoco model="ray-scan-wasm-sweep">
  <worldbody>
    <geom name="floor" type="plane" size="10 10 0.1"/>
    <body name="mount" pos="0 0 0.5">
      <freejoint/>
      <geom name="shell" type="sphere" size="0.1"/>
    </body>
    <geom name="wall_px" type="box" pos="3 0 0.5" size="0.5 3 2"/>
    <geom name="wall_nx" type="box" pos="-3 0 0.5" size="0.5 3 2"/>
    <geom name="wall_py" type="box" pos="0 3 0.5" size="3 0.5 2"/>
    <geom name="wall_ny" type="box" pos="0 -3 0.5" size="3 0.5 2"/>
    <geom name="ceiling" type="box" pos="0 0 3.5" size="3 3 0.5"/>
  </worldbody>
</mujoco>"""

# +x, +y, -x, -y, +z. Every reading names the pose it was cast from: the walls are at
# x = +-2.5 and y = +-2.5, the ceiling at z = 3.
ROOM_RAYS = [1, 0, 0, 0, 1, 0, -1, 0, 0, 0, -1, 0, 0, 0, 1]
AT_ORIGIN = [2.5, 2.5, 2.5, 2.5, 2.5]
# At (0.1, 0.2, 0.8).
NEARER = [2.4, 2.3, 2.6, 2.7, 2.2]
# At (0.2, 0.4, 1.1).
NEAREST = [2.3, 2.1, 2.7, 2.9, 1.9]


def compile_scene(xml):
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    # mj_forward fills xpos / xmat from qpos; the worker's scan reads the same two fields.
    mujoco.mj_forward(model, data)
    return model, data


def body_id(model, name):
    index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if index < 0:
        raise AssertionError(f'body "{name}" is not in the scene')
    return index


def geom_id(model, name):
    index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    if index < 0:
        raise AssertionError(f'geom "{name}" is not in the scene')
    return index


def face(model, data, body, wxyz):
    """Pose the free-joint body through its joint — x y z qw qx qy qz — and run the kinematics."""
    joint = int(model.body_jntadr[body])
    start = int(model.jnt_qposadr[joint]) + 3
    data.qpos[start : start + 4] = wxyz
    mujoco.mj_forward(model, data)


def single_ray(model, data, point, direction, groups, body_exclude):
    """``mj_ray`` called straight on the module, the way it binds on every supported
    MuJoCo version: the geom-id output is a writeable int32 array (3.2 to 3.3 do not
    let it be None) and the optional normals output is left out."""
    geom_id = np.zeros(1, dtype=np.int32)
    return mujoco.mj_ray(
        model, data,
        np.asarray(point, dtype=np.float64), np.asarray(direction, dtype=np.float64),
        None if groups is None else np.asarray(groups, dtype=np.uint8),
        True, body_exclude, geom_id,
    )


def scan(model, data, body, directions, overrides=None, sweeps=None):
    sweeps = rs.RayScanSweeps() if sweeps is None else sweeps
    request = {
        "id": "scan", "bodyId": body, "offset": [0, 0, 0], "directions": list(directions),
        "maxDistance": MAX_DISTANCE, "sweepSteps": 1, **(overrides or {}),
    }
    return rs.compute_ray_scan(model, data, request, sweeps).tolist()


def expect_ranges(test, actual, expected):
    test.assertEqual(len(actual), len(expected))
    for value, target in zip(actual, expected, strict=True):
        test.assertAlmostEqual(value, target, places=9)


def steps_away(value, step):
    """The neighbour of ``value`` that is ``step`` doubles away."""
    bits = struct.unpack("<q", struct.pack("<d", value))[0]
    return struct.unpack("<d", struct.pack("<q", bits + step))[0]


def sphere_rays(count):
    """Unit directions spread over the whole sphere, from a fixed seed: the same rays every run."""
    state = 20261210
    directions = []

    def nxt():
        nonlocal state
        state = (state * 1664525 + 1013904223) % 2**32
        return state / 4294967296

    for _ in range(count):
        z = 2 * nxt() - 1
        azimuth = 2 * math.pi * nxt()
        radius = math.sqrt(1 - z * z)
        directions += [radius * math.cos(azimuth), radius * math.sin(azimuth), z]
    return directions


# ---------------------------------------------------------------------------
# rayScanObservation.ts
# ---------------------------------------------------------------------------

DIRECTIONS = [1, 0, 0, 0, 1, 0, 0, 0, 1]
NODE = {
    "dim": 3, "directions": DIRECTIONS, "body": "pelvis", "offset": [0.05, 0, 0.1],
    "maxDistance": 12, "sweepSteps": 1,
}


def node_without(*dropped):
    return {key: value for key, value in NODE.items() if key not in dropped}


def pelvis_body_index(name):
    index = {"world": 0, "pelvis": 1}.get(name)
    if index is None:
        raise ValueError(f'unknown body "{name}"')
    return index


class RayScanRequestTest(unittest.TestCase):
    def request(self, data, body_index=pelvis_body_index, node_id="lidar"):
        return rs.ray_scan_request(node_id, data, body_index)

    def test_turns_one_node_into_the_request_the_worker_casts_rays_for(self):
        self.assertEqual(
            self.request(NODE),
            {
                "id": "lidar", "bodyId": 1, "offset": [0.05, 0, 0.1], "directions": DIRECTIONS,
                "maxDistance": 12.0, "sweepSteps": 1,
            },
        )
        self.assertEqual(rs.RAY_SCAN_NODE_TYPE, "obs-ray-scan")

    def test_keeps_an_explicit_zero_offset_and_the_geom_group_filter(self):
        request = self.request({**NODE, "offset": [0, 0, 0], "geomGroups": [1, 0, 0, 0, 0, 0]})
        self.assertEqual(request["offset"], [0.0, 0.0, 0.0])
        self.assertEqual(request["geomGroups"], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    def test_requires_every_field_the_sdk_writes(self):
        for data, message in (
            (None, 'node "lidar" data must be a mapping'),
            ([1, 0, 0], 'node "lidar" data must be a mapping'),
            (node_without("dim"), 'node "lidar" dim must be a positive integer'),
            ({**node_without("dim"), "dim": 0}, 'node "lidar" dim must be a positive integer'),
            ({**node_without("dim"), "dim": 2.5}, 'node "lidar" dim must be a positive integer'),
            (node_without("directions"), 'node "lidar" directions must contain exactly 9 numbers'),
            ({**node_without("directions"), "directions": [1, 0, 0, 0]}, 'node "lidar" directions must contain exactly 9 numbers'),
            (node_without("body"), 'node "lidar" needs the body the rays are cast from'),
            ({**node_without("body"), "body": "  "}, 'node "lidar" needs the body the rays are cast from'),
            (node_without("offset"), 'node "lidar" offset must contain exactly 3 numbers'),
            ({**node_without("offset"), "offset": [0, 0]}, 'node "lidar" offset must contain exactly 3 numbers'),
            (node_without("maxDistance"), 'node "lidar" maxDistance must be a finite number'),
            ({**node_without("maxDistance"), "maxDistance": 0}, 'node "lidar" maxDistance must be a positive number'),
            ({**node_without("maxDistance"), "maxDistance": "12"}, 'node "lidar" maxDistance must be a finite number'),
            # The SDK always writes the sweep layout; a plan without it is not guessed to cast in one step.
            (node_without("sweepSteps"), 'node "lidar" sweepSteps must be a positive integer'),
        ):
            with self.subTest(data=data):
                with self.assertRaises(ValueError) as ctx:
                    self.request(data)
                self.assertEqual(str(ctx.exception), f"[rayScan] {message}")

    def test_takes_the_sweep_layout_as_written_with_a_ray_for_every_step(self):
        self.assertEqual(self.request({**NODE, "sweepSteps": 3})["sweepSteps"], 3)
        for sweep_steps in (0, 2.5, "1", None):
            with self.subTest(sweep_steps=sweep_steps):
                with self.assertRaises(ValueError) as ctx:
                    self.request({**NODE, "sweepSteps": sweep_steps})
                self.assertIn('node "lidar" sweepSteps must be a positive integer', str(ctx.exception))
        # Three rays cannot be spread over four steps; nothing is left to cast on the fourth.
        with self.assertRaises(ValueError) as ctx:
            self.request({**NODE, "sweepSteps": 4})
        self.assertIn('node "lidar" has 3 rays, fewer than its sweepSteps 4', str(ctx.exception))

    def test_resolves_exclude_tree_through_the_same_body_table_and_leaves_it_out_when_not_given(self):
        self.assertEqual(self.request({**NODE, "excludeTree": "pelvis"})["excludeTreeBodyId"], 1)
        self.assertEqual(self.request({**NODE, "excludeTree": " pelvis "})["excludeTreeBodyId"], 1)
        self.assertNotIn("excludeTreeBodyId", self.request(NODE))
        self.assertNotIn("geomGroups", self.request(NODE))

    def test_refuses_an_exclude_tree_that_is_not_a_body_name_or_is_the_world_body(self):
        for exclude_tree in ("", "  ", 7, None):
            with self.subTest(exclude_tree=exclude_tree):
                with self.assertRaises(ValueError) as ctx:
                    self.request({**NODE, "excludeTree": exclude_tree})
                self.assertIn('node "lidar" excludeTree must be a body name', str(ctx.exception))
        # Every body is below the world body: its tree is the whole scene.
        with self.assertRaises(ValueError) as ctx:
            self.request({**NODE, "excludeTree": "world"})
        self.assertIn('excludeTree "world" is the world body: its tree is every geom of the scene', str(ctx.exception))
        # A name that is no body fails at the resolver, as the mount body does.
        with self.assertRaisesRegex(ValueError, 'unknown body "torso"'):
            self.request({**NODE, "excludeTree": "torso"})

    def test_holds_a_scan_to_4096_rays_on_this_side_of_the_plan_too(self):
        at_limit = {
            **NODE, "dim": 4096,
            "directions": [component for _ in range(4096) for component in (1, 0, 0)],
        }
        self.assertEqual(len(self.request(at_limit)["directions"]), 4096 * 3)
        with self.assertRaises(ValueError) as ctx:
            self.request({**at_limit, "dim": 4097, "directions": at_limit["directions"] + [0, 1, 0]})
        self.assertIn("node \"lidar\" casts 4097 rays, at most 4096 are supported", str(ctx.exception))

    def test_rejects_directions_that_are_not_finite_unit_vectors(self):
        for directions, message in (
            ([2, 0, 0, 0, 1, 0, 0, 0, 1], "direction 0 must be a unit vector"),
            ([1, 0, 0, 0, 0, 0, 0, 0, 1], "direction 1 must be a unit vector"),
            ([1, float("nan"), 0, 0, 1, 0, 0, 0, 1], "directions[1] must be a finite number"),
            ([1, 0, 0, 0, "1", 0, 0, 0, 1], "directions[4] must be a finite number"),
        ):
            with self.subTest(directions=directions):
                with self.assertRaises(ValueError) as ctx:
                    self.request({**NODE, "directions": directions})
                self.assertIn(f"[rayScan] node \"lidar\" {message}", str(ctx.exception))
        with self.assertRaisesRegex(ValueError, r"offset\[2\] must be a finite number"):
            self.request({**NODE, "offset": [0, 0, float("inf")]})

    def test_takes_six_0_1_flags_as_the_geom_group_filter_and_nothing_else(self):
        for geom_groups in ([1, 0, 0], [1, 0, 0, 0, 0, 2], None, [1, 0, 0, 0, 0, "1"], [1, 0, 0, 0, 0, True]):
            with self.subTest(geom_groups=geom_groups):
                with self.assertRaises(ValueError) as ctx:
                    self.request({**NODE, "geomGroups": geom_groups})
                self.assertIn('node "lidar" geomGroups must contain 6 flags of 0 or 1', str(ctx.exception))

    def test_refuses_the_world_body_as_a_mount_whatever_name_it_was_resolved_through(self):
        with self.assertRaises(ValueError) as ctx:
            self.request({**NODE, "body": "world"})
        self.assertIn(
            'node "lidar" body "world" is the world body: a scan mounted on it excludes the '
            "whole static scene",
            str(ctx.exception),
        )
        # The decision is the index the resolver returns, not the spelling of the name.
        aliased = lambda name: 0 if name == "scene" else pelvis_body_index(name)  # noqa: E731
        with self.assertRaisesRegex(ValueError, 'node "lidar" body "scene" is the world body'):
            self.request({**NODE, "body": "scene"}, aliased)
        # A body that resolves to 0 only after trimming is still the world body.
        with self.assertRaisesRegex(ValueError, 'node "lidar" body "world" is the world body'):
            self.request({**NODE, "body": " world "})
        self.assertEqual(self.request(NODE)["bodyId"], 1)

    def test_lets_an_unknown_mount_body_fail_at_the_resolver(self):
        with self.assertRaisesRegex(ValueError, 'unknown body "torso"'):
            self.request({**NODE, "body": "torso"})


class ScopedBodyIndexTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A composed scene renames every body of an extra robot with its namespace.
        cls.model, _data = compile_scene(
            '<mujoco><worldbody>'
            '<body name="pelvis"><freejoint/><geom type="sphere" size="0.05"/></body>'
            '<body name="r1_pelvis" pos="1 0 0"><freejoint/><geom type="sphere" size="0.05"/></body>'
            '<body name="r1_frame"><geom type="sphere" size="0.05" pos="2 0 0"/></body>'
            "</worldbody></mujoco>"
        )

    def test_the_robot_namespace_wins_and_the_scene_name_stays_an_escape(self):
        self.assertEqual(rs.scoped_body_index(self.model, "pelvis"), body_id(self.model, "pelvis"))
        self.assertEqual(rs.scoped_body_index(self.model, "pelvis", "r1_"), body_id(self.model, "r1_pelvis"))
        # A name that does not exist in the namespace is still tried unprefixed.
        self.assertEqual(rs.scoped_body_index(self.model, "pelvis", "zz"), body_id(self.model, "pelvis"))
        self.assertEqual(rs.scoped_body_index(self.model, "frame", "r1_"), body_id(self.model, "r1_frame"))

    def test_an_unknown_body_is_named(self):
        with self.assertRaisesRegex(ValueError, 'MuJoCo body "torso" was not found'):
            rs.scoped_body_index(self.model, "torso", "r1_")


# ---------------------------------------------------------------------------
# mujocoWorkerRayScan.ts against a traced stand-in for mj_multiRay
# ---------------------------------------------------------------------------


def _seen_by_cast(model):
    """The ray-visibility data of a model as a cast finds it: every geom's own alpha
    and which material it names (None where the stand-in's model has no such table)."""
    rgba = getattr(model, "geom_rgba", None)
    material = getattr(model, "geom_matid", None)
    return {
        "alphas": None if rgba is None else [float(v) for v in np.asarray(rgba).reshape(-1, 4)[:, 3]],
        "matids": None if material is None else [int(v) for v in np.asarray(material).reshape(-1)],
    }


class TracedMultiRay:
    """Stands in for the scan's ``mj_multiRay`` call (``rs._MULTI_RAY``, the
    one resolved for the installed binding at import): records how it is
    called, in the C argument order the scan always passes.

    ``readings[call]`` is what that call writes for its rays, in order; a ray
    without a reading misses, and so does every call past the readings.
    """

    def __init__(self, readings=None):
        self.readings = [] if readings is None else readings
        self.calls = []

    def __call__(self, *args):
        (model, data, point, directions, groups, flg_static, bodyexclude, geomid,
         dist, nray, cutoff) = args
        self.calls.append({
            "args": args,
            "argc": len(args),
            "point": [float(value) for value in point],
            "directions": [float(value) for value in directions],
            "groups": [int(value) for value in groups],
            "include_static": flg_static,
            "exclude": bodyexclude,
            "geomid": geomid,
            "distances": dist,
            "ray_count": nray,
            "cutoff": cutoff,
            **_seen_by_cast(model),
        })
        call = len(self.calls) - 1
        written = self.readings[call] if call < len(self.readings) else []
        dist[:] = [written[index] if index < len(written) else -1 for index in range(nray)]


def stub_scene(rotation, model_fields=None):
    """Body 1 sits at (2, 3, 0.5) with the given rotation; body 0 keeps the identity."""
    model = SimpleNamespace(**{"nbody": 2, **(model_fields or {})})
    data = SimpleNamespace(
        xpos=np.array([0, 0, 0, 2, 3, 0.5], dtype=np.float64),
        xmat=np.array(IDENTITY + rotation, dtype=np.float64),
        time=0.0,
    )
    return model, data


class StubbedTest(unittest.TestCase):
    def setUp(self):
        self.traced = TracedMultiRay()
        self.ray = mock.Mock()
        # The scan calls the binding resolved at import, never the module
        # attribute; and the cast it uses is the one measured on the first cast.
        # These tests are about the TS worker's call, so they force that cast
        # whatever the installed build would have picked.
        patches = [
            mock.patch.object(rs, "_MULTI_RAY", self.traced),
            mock.patch.object(rs, "_cast", rs.BATCHED),
            mock.patch.object(rs, "_RAY", self.ray),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.sweeps = rs.RayScanSweeps()

    def compute(self, model, data, request, sweeps=None):
        return rs.compute_ray_scan(
            model, data, request, self.sweeps if sweeps is None else sweeps
        ).tolist()


class WorkerCastTest(StubbedTest):
    def test_casts_every_direction_from_the_mount_offset_in_one_call_through_a_body_rotation(self):
        self.traced.readings = [[1.25]]
        model, data = stub_scene(TURN_Z)

        ranges = self.compute(model, data, {
            **REQUEST, "offset": [0.2, 0, 0.1], "directions": [1, 0, 0, 0, 1, 0],
        })

        self.assertEqual(len(self.traced.calls), 1)
        call = self.traced.calls[0]
        # The body faces +y, so its x offset lands along world +y and 0.1 up in z.
        self.assertEqual(call["point"], [2, 3.2, 0.6])
        # Body +x travels along world +y; body +y travels along world -x.
        self.assertEqual(call["directions"], [0, 1, 0, -1, 0, 0])
        # One cast excludes the mount body, sees static geoms and carries every ray.
        self.assertEqual(call["exclude"], 1)
        self.assertTrue(call["include_static"])
        self.assertEqual(call["ray_count"], 2)
        self.assertEqual(call["cutoff"], 4)
        # A hit reports its distance; a miss the end of the range.
        self.assertEqual(ranges, [1.25, 4])

    def test_rotates_directions_and_the_offset_through_a_body_rotation_about_x(self):
        self.traced.readings = [[0.5, 2]]
        model, data = stub_scene(TURN_X)

        ranges = self.compute(model, data, {
            **REQUEST, "offset": [0, 0.3, 0.2], "directions": [0, 1, 0, 0, 0, 1],
        })

        # y moves up (+z) and z moves forward (-y): the mount sits at (2, 2.8, 0.8).
        self.assertEqual(self.traced.calls[0]["point"], [2, 2.8, 0.8])
        self.assertEqual(self.traced.calls[0]["directions"], [0, 0, 1, 0, -1, 0])
        self.assertEqual(ranges, [0.5, 2])

    def test_casts_from_the_body_origin_when_the_mount_offset_is_zero(self):
        self.traced.readings = [[3]]
        model, data = stub_scene(TURN_X)

        self.compute(model, data, REQUEST)

        self.assertEqual(self.traced.calls[0]["point"], [2, 3, 0.5])
        self.assertEqual(self.traced.calls[0]["directions"], [1, 0, 0])

    def test_reads_a_miss_and_a_hit_beyond_the_range_as_the_maximum_distance(self):
        self.traced.readings = [[-1, 4.5, 4]]
        model, data = stub_scene(IDENTITY)

        ranges = self.compute(model, data, {**REQUEST, "directions": THREE_RAYS})

        self.assertEqual(ranges, [4, 4, 4])

    def test_hands_the_range_to_mj_multi_ray_as_its_cutoff(self):
        self.traced.readings = [[1]]
        model, data = stub_scene(IDENTITY)

        self.compute(model, data, {**REQUEST, "maxDistance": 7.5})

        # The cutoff only drops geoms whose bounding sphere starts beyond it, so the range
        # is what keeps every hit inside it; a hit can still come back longer and is clamped.
        self.assertEqual(self.traced.calls[0]["cutoff"], 7.5)

    def test_passes_the_geom_group_filter_through_and_allows_every_group_by_default(self):
        self.traced.readings = [[1]]
        model, data = stub_scene(IDENTITY)
        self.compute(model, data, {**REQUEST, "geomGroups": [1, 0, 0, 0, 0, 0]})
        self.compute(model, data, REQUEST)

        self.assertEqual(self.traced.calls[0]["groups"], [1, 0, 0, 0, 0, 0])
        self.assertEqual(self.traced.calls[1]["groups"], ALL_GROUPS)

    def test_takes_one_result_buffer_per_cast_sized_to_the_ray_count_and_reads_nothing_else(self):
        self.traced.readings = [[1, 2, 3, 4]]
        model, data = stub_scene(IDENTITY)

        self.compute(model, data, {**REQUEST, "directions": THREE_RAYS})
        self.compute(model, data, REQUEST)

        # One double per ray, in the C argument order: eleven arguments, no normals
        # output among them; the scan reads no geom id out of the cast either.
        self.assertEqual([call["argc"] for call in self.traced.calls], [11, 11])
        self.assertEqual([len(call["distances"]) for call in self.traced.calls], [3, 1])
        self.assertEqual(len(self.traced.calls[0]["geomid"]), 3)
        self.assertIs(self.traced.calls[0]["args"][8], self.traced.calls[0]["distances"])
        self.assertEqual(self.traced.calls[0]["args"][9:], (3, 4.0))

    def test_accepts_directions_within_the_unit_tolerance_and_rejects_the_ones_outside_it(self):
        model, data = stub_scene(IDENTITY)
        self.traced.readings = [[1]]

        self.compute(model, data, {**REQUEST, "directions": [1 + 5e-7, 0, 0]})
        with self.assertRaisesRegex(ValueError, "direction 0 must be a unit vector"):
            self.compute(model, data, {**REQUEST, "directions": [1 + 5e-6, 0, 0]})

        self.assertEqual(len(self.traced.calls), 1)

    def test_refuses_to_mount_the_scan_on_the_world_body(self):
        model, data = stub_scene(IDENTITY)
        self.traced.readings = [[1]]

        with self.assertRaisesRegex(
            ValueError, "body 0 is the world body: a scan mounted on it excludes the whole static scene"
        ):
            self.compute(model, data, {**REQUEST, "bodyId": 0})
        self.assertEqual(self.traced.calls, [])

    def test_refuses_geom_group_flags_other_than_0_and_1(self):
        model, data = stub_scene(IDENTITY)
        self.traced.readings = [[1]]
        # MuJoCo reads each flag as a byte: 2 and -1 let the group through, 0.5 and 256 hide it.
        for flag in (2, -1, 256, 0.5, float("nan"), "1"):
            with self.subTest(flag=flag):
                with self.assertRaisesRegex(ValueError, "geomGroups\\[3\\] must be 0 or 1"):
                    self.compute(model, data, {**REQUEST, "geomGroups": [1, 1, 1, flag, 1, 1]})
        self.assertEqual(self.traced.calls, [])

    def test_rejects_malformed_scans_instead_of_casting_a_guessed_pattern(self):
        model, data = stub_scene(IDENTITY)
        cases = [
            ({**REQUEST, "directions": [1, 0]}, "directions must be a non-empty \\(x, y, z\\) list"),
            ({**REQUEST, "directions": []}, "directions must be a non-empty \\(x, y, z\\) list"),
            ({**REQUEST, "directions": [0, 0, 0]}, "direction 0 must be a unit vector"),
            ({**REQUEST, "directions": [1, float('nan'), 0]}, "direction 0\\[1\\] is not finite"),
            ({**REQUEST, "offset": [0, 0]}, "offset must contain 3 numbers"),
            ({**REQUEST, "offset": [0, float("inf"), 0]}, "offset\\[1\\] is not finite"),
            ({**REQUEST, "maxDistance": 0}, "maxDistance must be a positive number"),
            ({**REQUEST, "maxDistance": float("nan")}, "maxDistance must be a positive number"),
            ({**REQUEST, "bodyId": 7}, "body 7 is outside the model"),
            ({**REQUEST, "geomGroups": [1, 1]}, "geomGroups must contain 6 flags"),
        ]
        for request, message in cases:
            with self.subTest(request=request):
                with self.assertRaisesRegex(ValueError, message):
                    self.compute(model, data, request)
        # Nothing was cast for any of them, and no per-ray way round it either.
        self.assertEqual(self.traced.calls, [])
        self.ray.assert_not_called()
        # The first of a duplicated pair is cast before the second is found to repeat its id.
        with self.assertRaisesRegex(ValueError, "duplicate ray scan id \"scan\""):
            rs.compute_ray_scans(model, data, [REQUEST, REQUEST], self.sweeps)
        self.assertEqual(len(self.traced.calls), 1)
        self.assertIsNone(rs.compute_ray_scans(model, data, [], self.sweeps))
        self.assertIsNone(rs.compute_ray_scans(model, data, None, self.sweeps))

    def test_checks_sweep_steps_before_anything_is_cast(self):
        # A plan without the field, a zero, a fraction, or a sweep with a step left without a ray.
        for sweep_steps in (None, 0, 1.5, 3):
            with self.subTest(sweep_steps=sweep_steps):
                model, data = stub_scene(IDENTITY)
                with self.assertRaisesRegex(
                    ValueError, "sweepSteps must be an integer from 1 to the ray count 2"
                ):
                    self.compute(model, data, {
                        **REQUEST, "directions": [1, 0, 0, 0, 1, 0], "sweepSteps": sweep_steps,
                    })
        self.assertEqual(self.traced.calls, [])

    def test_fails_on_a_mujoco_build_without_mj_multi_ray_instead_of_casting_ray_by_ray(self):
        model, data = stub_scene(IDENTITY)
        # What a build without mj_multiRay resolves to at import, and no cast
        # decided yet: the first cast is what would measure such a build. The
        # patch's cleanup puts the traced stand-in back afterwards.
        with mock.patch.object(rs, "_MULTI_RAY", rs._multi_ray_call(None)):
            with mock.patch.object(rs, "_cast", None):
                with self.assertRaisesRegex(
                    ValueError, "needs mj_multiRay, which this MuJoCo build does not provide"
                ):
                    self.compute(model, data, REQUEST)
        # The build's mj_ray is there and is not used as a way round it.
        self.ray.assert_not_called()


FOUR_RAYS = [1, 0, 0, 0, 1, 0, 0, 0, 1, -1, 0, 0]


def swept(overrides=None):
    """A fresh request object every time, the way each control step's message arrives."""
    return {
        **REQUEST, "maxDistance": 100, "directions": FOUR_RAYS, "sweepSteps": 2, **(overrides or {}),
    }


class WorkerSweepTest(StubbedTest):
    def test_casts_every_ray_first_then_one_segment_per_call_in_the_order_of_the_directions(self):
        self.traced.readings = [[1, 2, 3, 4], [13, 14], [11, 12], [23, 24]]
        model, data = stub_scene(IDENTITY)

        # The sweep starts with the whole pattern.
        self.assertEqual(self.compute(model, data, swept()), [1, 2, 3, 4])
        # Segment 1 is the second half of the rays; the first half keeps its reading.
        self.assertEqual(self.compute(model, data, swept()), [1, 2, 13, 14])
        # Segment 0 follows, then the sweep wraps back to segment 1.
        self.assertEqual(self.compute(model, data, swept()), [11, 12, 13, 14])
        self.assertEqual(self.compute(model, data, swept()), [11, 12, 23, 24])

        calls = self.traced.calls
        self.assertEqual([call["ray_count"] for call in calls], [4, 2, 2, 2])
        self.assertEqual(calls[1]["directions"], [0, 0, 1, -1, 0, 0])
        self.assertEqual(calls[2]["directions"], [1, 0, 0, 0, 1, 0])
        # Each cast comes from the same mount, under the same range and exclusion.
        for call in calls:
            self.assertEqual(call["point"], [2, 3, 0.5])
            self.assertEqual(call["exclude"], 1)
            self.assertEqual(call["cutoff"], 100)

    def test_turns_the_directions_of_the_segment_it_casts_into_world_axes(self):
        self.traced.readings = [[1, 2, 3, 4], [13, 14]]
        model, data = stub_scene(TURN_Z)

        self.compute(model, data, swept())
        self.compute(model, data, swept())

        # Body +z is world +z; body -x is world -y for the quarter turn about z.
        self.assertEqual(self.traced.calls[1]["directions"], [0, 0, 1, 0, -1, 0])

    def test_splits_the_rays_into_neighbouring_segments_as_evenly_as_the_count_allows(self):
        # Five rays over two steps: three, then two.
        self.traced.readings = [[1, 2, 3, 4, 5], [14, 15], [11, 12, 13]]
        five_rays = [1, 0, 0, 0, 1, 0, 0, 0, 1, -1, 0, 0, 0, -1, 0]
        model, data = stub_scene(IDENTITY)
        five_sweeps = rs.RayScanSweeps()
        self.assertEqual(self.compute(model, data, swept({"directions": five_rays}), five_sweeps), [1, 2, 3, 4, 5])
        self.assertEqual(self.compute(model, data, swept({"directions": five_rays}), five_sweeps), [1, 2, 3, 14, 15])
        self.assertEqual(self.compute(model, data, swept({"directions": five_rays}), five_sweeps), [11, 12, 13, 14, 15])
        self.assertEqual([call["ray_count"] for call in self.traced.calls], [5, 2, 3])

        # Seven rays over three steps: three, two, two.
        self.traced.calls.clear()
        self.traced.readings = [[7, 7, 7, 7, 7, 7, 7], [1, 1], [2, 2], [3, 3, 3]]
        seven_rays = [component for _ in range(7) for component in (1, 0, 0)]
        seven_sweeps = rs.RayScanSweeps()
        results = [
            self.compute(model, data, swept({"directions": seven_rays, "sweepSteps": 3}), seven_sweeps)
            for _ in range(4)
        ]
        self.assertEqual(results, [
            [7, 7, 7, 7, 7, 7, 7],
            [7, 7, 7, 1, 1, 7, 7],
            [7, 7, 7, 1, 1, 2, 2],
            [3, 3, 3, 1, 1, 2, 2],
        ])
        self.assertEqual([call["ray_count"] for call in self.traced.calls], [7, 2, 2, 3])

    def test_returns_a_fresh_vector_on_every_call_and_leaves_the_ones_it_returned_alone(self):
        self.traced.readings = [[1, 2, 3, 4], [13, 14]]
        model, data = stub_scene(IDENTITY)

        first = rs.compute_ray_scan(model, data, swept(), self.sweeps)
        second = rs.compute_ray_scan(model, data, swept(), self.sweeps)

        self.assertEqual(first.tolist(), [1, 2, 3, 4])
        self.assertEqual(second.tolist(), [1, 2, 13, 14])
        self.assertIsNot(second, first)
        self.assertTrue(np.shares_memory(second, first) is False)

    def test_casts_the_whole_pattern_again_after_reset_as_if_the_sweep_had_not_run(self):
        self.traced.readings = [[1, 2, 3, 4], [13, 14], [21, 22, 23, 24], [31, 32]]
        model, data = stub_scene(IDENTITY)

        self.compute(model, data, swept())
        self.compute(model, data, swept())
        rs.reset_ray_scan_sweeps(self.sweeps)
        self.assertEqual(self.compute(model, data, swept()), [21, 22, 23, 24])
        self.assertEqual(self.compute(model, data, swept()), [21, 22, 31, 32])
        self.assertEqual([call["ray_count"] for call in self.traced.calls], [4, 2, 4, 2])

    def test_starts_over_when_the_scan_filed_under_the_same_id_is_defined_differently(self):
        for changed in (
            {"maxDistance": 200},
            {"sweepSteps": 4},
            {"offset": [0.1, 0, 0]},
            {"geomGroups": [1, 0, 0, 0, 0, 0]},
            {"directions": [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, -1, 0]},
        ):
            with self.subTest(changed=changed):
                self.traced.calls.clear()
                self.traced.readings = [[1, 2, 3, 4], [13, 14, 15, 16], [21, 22]]
                model, data = stub_scene(IDENTITY)
                sweeps = rs.RayScanSweeps()
                self.assertEqual(self.compute(model, data, swept(), sweeps), [1, 2, 3, 4])
                # The next cast carries the sweep on only when nothing about the scan changed.
                self.assertEqual(self.compute(model, data, swept(changed), sweeps), [13, 14, 15, 16])
                self.assertEqual(self.traced.calls[1]["ray_count"], 4)
                # From there the new definition sweeps as usual.
                self.compute(model, data, swept(changed), sweeps)
                self.assertLess(self.traced.calls[2]["ray_count"], 4)
        # The same fields in another object are the same definition: the sweep carries on.
        self.traced.calls.clear()
        self.traced.readings = [[1, 2, 3, 4], [13, 14]]
        model, data = stub_scene(IDENTITY)
        self.assertEqual(self.compute(model, data, swept()), [1, 2, 3, 4])
        self.assertEqual(self.compute(model, data, swept({"directions": list(FOUR_RAYS)})), [1, 2, 13, 14])

    def test_keeps_the_sweeps_of_two_scans_apart_by_id_and_of_two_models_apart(self):
        self.traced.readings = [[1, 1, 1, 1], [2, 2, 2, 2], [13, 14], [23, 24]]
        model, data = stub_scene(IDENTITY)

        # Two scans on one model, each with its own sweep.
        self.compute(model, data, swept())
        self.compute(model, data, swept({"id": "other"}))
        self.assertEqual(self.compute(model, data, swept()), [1, 1, 13, 14])
        self.assertEqual(self.compute(model, data, swept({"id": "other"})), [2, 2, 23, 24])

        # Another model: nothing carries over, the first cast there is the whole pattern.
        self.traced.readings = [[9, 9, 9, 9]]
        self.traced.calls.clear()
        self.assertEqual(self.compute(model, data, swept(), rs.RayScanSweeps()), [9, 9, 9, 9])
        self.assertEqual(self.traced.calls[0]["ray_count"], 4)

    def test_casts_every_ray_on_every_call_and_keeps_nothing_between_calls_when_sweep_steps_is_1(self):
        self.traced.readings = [[1, 2, 3, 4], [5, 6, 7, 8]]
        model, data = stub_scene(IDENTITY)

        self.assertEqual(self.compute(model, data, swept({"sweepSteps": 1})), [1, 2, 3, 4])
        self.assertEqual(self.compute(model, data, swept({"sweepSteps": 1})), [5, 6, 7, 8])
        self.assertEqual([call["ray_count"] for call in self.traced.calls], [4, 4])
        self.assertEqual(self.sweeps.sweeps, {})
        # Every ray still goes through the one cast: no per-ray way round it.
        self.ray.assert_not_called()

    def test_reads_a_miss_in_a_swept_segment_as_the_range_like_any_other_ray(self):
        self.traced.readings = [[1, 2, 3, 4], [-1, 101]]
        model, data = stub_scene(IDENTITY)

        self.assertEqual(self.compute(model, data, swept()), [1, 2, 3, 4])
        # A miss and a hit beyond the range: both read as the range, held like any reading.
        self.assertEqual(self.compute(model, data, swept()), [1, 2, 100, 100])

    def test_segment_times_name_when_each_segment_was_cast(self):
        self.traced.readings = [[1, 2, 3, 4], [13, 14], [11, 12]]
        model, data = stub_scene(IDENTITY)
        data.time = 0.5
        self.compute(model, data, swept())
        self.assertEqual(rs.ray_scan_segment_times(data, swept(), self.sweeps), [0.5, 0.5])
        data.time = 0.52
        self.compute(model, data, swept())
        self.assertEqual(rs.ray_scan_segment_times(data, swept(), self.sweeps), [0.5, 0.52])
        # A scan cast whole on every call reports the time of that call.
        self.assertEqual(rs.ray_scan_segment_times(data, swept({"sweepSteps": 1}), self.sweeps), [0.52])
        self.assertIsNone(rs.compute_ray_scan_segment_times(model, data, [], self.sweeps))
        with self.assertRaisesRegex(ValueError, 'ray scan "other" has no sweep in progress'):
            rs.ray_scan_segment_times(data, swept({"id": "other"}), self.sweeps)


class TracedSingleRay:
    """Stands in for the module's ``mj_ray``: records each call and answers
    ``readings[call]`` (a miss past the readings)."""

    def __init__(self, readings=()):
        self.readings = list(readings)
        self.calls = []

    def __call__(self, model, data, point, direction, groups, flg_static, bodyexclude, geomid):
        self.calls.append({
            "args": (model, data, point, direction, groups, flg_static, bodyexclude, geomid),
            "point": [float(value) for value in point],
            "direction": [float(value) for value in direction],
            "groups": [int(value) for value in groups],
            "include_static": flg_static,
            "exclude": bodyexclude,
            "geomid": geomid,
            **_seen_by_cast(model),
        })
        call = len(self.calls) - 1
        return self.readings[call] if call < len(self.readings) else -1.0


class OtherCastsTest(unittest.TestCase):
    """The two casts a build gets when the TS worker's own is not exact on it."""

    def setUp(self):
        self.multi_ray = TracedMultiRay()
        self.single_ray = TracedSingleRay()
        for patch in (
            mock.patch.object(rs, "_MULTI_RAY", self.multi_ray),
            mock.patch.object(rs, "_RAY", self.single_ray),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.sweeps = rs.RayScanSweeps()
        self.model, self.data = stub_scene(TURN_Z)

    def compute(self, overrides=None):
        return rs.compute_ray_scan(
            self.model, self.data, {**REQUEST, **(overrides or {})}, self.sweeps
        ).tolist()

    def test_the_unpruned_cast_is_one_call_whose_cutoff_never_drops_anything(self):
        with mock.patch.object(rs, "_cast", rs.BATCHED_UNPRUNED):
            self.multi_ray.readings = [[1.25, 9.0, -1.0]]
            ranges = self.compute({"directions": THREE_RAYS, "maxDistance": 4.0})

        # One call for the whole range, with everything the TS call passes except
        # the cutoff: no prune, so the scan holds the ranges itself.
        self.assertEqual(len(self.multi_ray.calls), 1)
        call = self.multi_ray.calls[0]
        self.assertEqual(call["cutoff"], rs._NO_PRUNE_CUTOFF)
        self.assertEqual((call["ray_count"], call["exclude"], call["include_static"]), (3, 1, True))
        self.assertEqual(call["point"], [2, 3, 0.5])
        self.assertEqual(
            call["directions"], [0, 1, 0, -1, 0, 0, 0, 0, 1]
        )  # body +x -> world +y, body +y -> world -x under the quarter turn about z
        # A hit inside the range is itself; a hit beyond it and a miss read as the range.
        self.assertEqual(ranges, [1.25, 4.0, 4.0])
        self.assertEqual(self.single_ray.calls, [])

    def test_the_per_ray_cast_is_one_mj_ray_per_ray_in_the_order_of_the_directions(self):
        self.single_ray.readings = [1.25, 9.0, -1.0]
        with mock.patch.object(rs, "_cast", rs.PER_RAY):
            ranges = self.compute({"directions": THREE_RAYS, "maxDistance": 4.0})

        self.assertEqual(self.multi_ray.calls, [])
        self.assertEqual([call["direction"] for call in self.single_ray.calls], [
            [0, 1, 0], [-1, 0, 0], [0, 0, 1],
        ])
        for call in self.single_ray.calls:
            self.assertEqual(call["point"], [2, 3, 0.5])
            self.assertEqual(call["groups"], ALL_GROUPS)
            self.assertTrue(call["include_static"])
            self.assertEqual(call["exclude"], 1)
            # The geom-id output is a writeable int32 array on every binding.
            self.assertEqual(call["geomid"].dtype, np.int32)
            self.assertEqual(call["geomid"].shape, (1,))
        # No mj_multiRay on a per-ray build, and the ranges are held the same way.
        self.assertEqual(ranges, [1.25, 4.0, 4.0])

    def test_a_swept_segment_is_cast_the_same_way(self):
        self.single_ray.readings = [1.0, 2.0, 13.0, 14.0]
        swept_request = {
            **REQUEST, "maxDistance": 100, "directions": FOUR_RAYS, "sweepSteps": 2,
        }
        with mock.patch.object(rs, "_cast", rs.PER_RAY):
            rs.compute_ray_scan(self.model, self.data, swept_request, self.sweeps)
            rs.compute_ray_scan(self.model, self.data, swept_request, self.sweeps)

        # The whole pattern, then the second segment only.
        self.assertEqual([call["direction"] for call in self.single_ray.calls], [
            [0, 1, 0], [-1, 0, 0], [0, 0, 1], [0, -1, 0], [0, 0, 1], [0, -1, 0],
        ])


class OtherCastsHideTreesTest(unittest.TestCase):
    """The two casts a build gets when the TS worker's own is not exact on it hide an
    excluded tree the same way, materials included."""

    def setUp(self):
        self.multi_ray = TracedMultiRay()
        self.single_ray = TracedSingleRay()
        for patch in (
            mock.patch.object(rs, "_MULTI_RAY", self.multi_ray),
            mock.patch.object(rs, "_RAY", self.single_ray),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.sweeps = rs.RayScanSweeps()

    def tree_scene(self):
        model = tree_model()
        return model, *stub_scene(IDENTITY, model_fields=vars(model))

    def tree_request(self, **overrides):
        return {**REQUEST, "directions": THREE_RAYS, **overrides}

    def test_the_unpruned_cast_strips_the_tree_of_its_materials_and_restores_them(self):
        model, scene, data = self.tree_scene()
        self.multi_ray.readings = [[1, 2, 3]]
        with mock.patch.object(rs, "_cast", rs.BATCHED_UNPRUNED):
            ranges = rs.compute_ray_scan(
                scene, data, self.tree_request(excludeTreeBodyId=1), self.sweeps
            ).tolist()

        self.assertEqual(ranges, [1, 2, 3])
        self.assertEqual(len(self.multi_ray.calls), 1)
        self.assertEqual(self.multi_ray.calls[0]["alphas"], [1, 0.25, 0, 0, 0])
        self.assertEqual(self.multi_ray.calls[0]["matids"], [-1, 0, -1, -1, -1])
        np.testing.assert_array_equal(model.geom_matid, tree_model().geom_matid)
        np.testing.assert_array_equal(model.geom_rgba, tree_model().geom_rgba)

    def test_the_per_ray_cast_hides_the_tree_from_every_single_ray_and_restores_it(self):
        model, scene, data = self.tree_scene()
        self.single_ray.readings = [1, 2, 3]
        with mock.patch.object(rs, "_cast", rs.PER_RAY):
            ranges = rs.compute_ray_scan(
                scene, data, self.tree_request(excludeTreeBodyId=1), self.sweeps
            ).tolist()

        self.assertEqual(ranges, [1, 2, 3])
        self.assertEqual(len(self.single_ray.calls), 3)
        for call in self.single_ray.calls:
            self.assertEqual(call["alphas"], [1, 0.25, 0, 0, 0])
            self.assertEqual(call["matids"], [-1, 0, -1, -1, -1])
        np.testing.assert_array_equal(model.geom_matid, tree_model().geom_matid)
        np.testing.assert_array_equal(model.geom_rgba, tree_model().geom_rgba)

    def test_both_are_restored_when_a_per_ray_cast_throws_midway(self):
        model, scene, data = self.tree_scene()
        seen = []
        real = TracedSingleRay(readings=[1, 2, 3])

        def failing(*args):
            seen.append(_seen_by_cast(args[0]))
            if len(seen) == 2:
                raise ValueError("MuJoCo Error: [mj_ray] not enough memory")
            return real(*args)

        with mock.patch.object(rs, "_cast", rs.PER_RAY):
            with mock.patch.object(rs, "_RAY", failing):
                with self.assertRaisesRegex(ValueError, "not enough memory"):
                    rs.compute_ray_scan(
                        scene, data, self.tree_request(excludeTreeBodyId=1), self.sweeps
                    )
        # Hidden for both rays that were cast, and nothing left changed afterwards.
        self.assertEqual([entry["matids"] for entry in seen], [[-1, 0, -1, -1, -1]] * 2)
        self.assertEqual(model.geom_matid.tolist(), [-1, 0, -1, 1, -1])
        self.assertEqual(model.geom_rgba[:, 3].tolist(), [1, 0.25, 1, 1, 1])


def tree_model(**fields):
    """Bodies: 0 the world, 1 the mount, 2 the head and 3 the arm below the mount. One geom
    on each of the three bodies and two on the world; the panel (geom 1) is a quarter
    transparent in its own right. The panel and the head's geom name a material (0 and
    1), the rest have none: a ray reads only the material's alpha for those two."""
    base = {
        "ngeom": 5,
        "geom_bodyid": np.array([0, 0, 1, 2, 3], dtype=np.int32),
        "body_parentid": np.array([0, 0, 1, 1], dtype=np.int32),
        "geom_rgba": np.array(
            [[geom / 10, 0, 0, 0.25 if geom == 1 else 1] for geom in range(5)], dtype=np.float32
        ),
        "geom_matid": np.array([-1, 0, -1, 1, -1], dtype=np.int32),
    }
    return SimpleNamespace(nbody=4, **{**base, **fields})


class WorkerExcludeTreeTest(StubbedTest):
    def tree_model(self, fields=None):
        """The four-body tree model, or ``fields`` alone when a case needs a model
        that lacks one of its tables."""
        return SimpleNamespace(**{"nbody": 4, **(vars(tree_model()) if fields is None else fields)})

    def tree_cast(self, request, readings=((1, 1, 1),), fields=None):
        """One cast of ``request`` on a fresh tree model through the stand-in; returns
        ``(ranges, model)``. A fresh model comes with fresh sweep and tree state,
        as it does in the worker (both are keyed by the model)."""
        self.traced.readings = [list(reading) for reading in readings]
        self.traced.calls.clear()
        model = self.tree_model(fields)
        scene, data = stub_scene(IDENTITY, model_fields=vars(model))
        return self.compute(scene, data, request, rs.RayScanSweeps()), model

    def tree_request(self, **overrides):
        return {**REQUEST, "directions": THREE_RAYS, **overrides}

    def test_hides_the_mount_body_and_every_body_below_it_from_the_cast_then_restores_them(self):
        ranges, model = self.tree_cast(self.tree_request(excludeTreeBodyId=1))

        self.assertEqual(ranges, [1, 1, 1])
        # The cast found the mount's, the head's and the arm's geoms at alpha 0, and the two
        # on the world body as declared.
        self.assertEqual(self.traced.calls[0]["alphas"], [1, 0.25, 0, 0, 0])
        # Stripped of their materials too — the head's geom names one, and a ray reads
        # only the material's alpha for such a geom — while the panel keeps its own.
        self.assertEqual(self.traced.calls[0]["matids"], [-1, 0, -1, -1, -1])
        # mj_multiRay still excludes the mount body on its own; the tree adds to that.
        self.assertEqual(self.traced.calls[0]["exclude"], 1)
        self.assertTrue(self.traced.calls[0]["include_static"])
        # Nothing of the model is left changed.
        np.testing.assert_array_equal(model.geom_rgba, tree_model().geom_rgba)
        np.testing.assert_array_equal(model.geom_matid, tree_model().geom_matid)

    def test_hides_only_the_tree_that_is_named(self):
        self.tree_cast(self.tree_request(excludeTreeBodyId=2))
        self.assertEqual(self.traced.calls[0]["alphas"], [1, 0.25, 1, 0, 1])
        self.assertEqual(self.traced.calls[0]["matids"], [-1, 0, -1, -1, -1])
        self.tree_cast(self.tree_request(excludeTreeBodyId=3))
        self.assertEqual(self.traced.calls[0]["alphas"], [1, 0.25, 1, 1, 0])
        self.assertEqual(self.traced.calls[0]["matids"], [-1, 0, -1, 1, -1])

    def test_leaves_the_model_alone_when_no_tree_is_named(self):
        self.tree_cast(self.tree_request())
        self.assertEqual(self.traced.calls[0]["alphas"], [1, 0.25, 1, 1, 1])
        self.assertEqual(self.traced.calls[0]["matids"], [-1, 0, -1, 1, -1])

    def test_casts_the_scan_as_the_same_one_mj_multi_ray_call_as_without_a_tree(self):
        ranges, _model = self.tree_cast(
            self.tree_request(excludeTreeBodyId=1), readings=((1, 2, 3),)
        )
        self.assertEqual(ranges, [1, 2, 3])
        self.assertEqual(len(self.traced.calls), 1)
        self.assertEqual(self.traced.calls[0]["ray_count"], 3)
        # The build's mj_ray is there and is not used: no ray-by-ray way round the tree.
        self.ray.assert_not_called()

    def test_resolves_a_tree_once_per_model_and_root_not_once_per_cast(self):
        class CountingModel:
            """The tree model, counting how often a resolution reads its geom count."""

            def __init__(self):
                self.__dict__.update(vars(tree_model()))
                self.ngeom_reads = 0

            @property
            def ngeom(self):
                self.ngeom_reads += 1
                return 5

        model = CountingModel()
        _scene, data = stub_scene(IDENTITY)
        whole = self.tree_request(excludeTreeBodyId=1)

        for _ in range(3):
            rs.compute_ray_scan(model, data, whole, self.sweeps)
        self.assertEqual(model.ngeom_reads, 1)

        rs.compute_ray_scan(model, data, {**whole, "excludeTreeBodyId": 2}, self.sweeps)
        self.assertEqual(model.ngeom_reads, 2)

    def test_restores_the_alphas_and_the_materials_when_the_cast_throws(self):
        model = self.tree_model()
        scene, data = stub_scene(IDENTITY, model_fields=vars(model))
        seen = {}

        def failing(*_args):
            # What the model looks like while the cast runs: the tree is hidden.
            seen.update(_seen_by_cast(model))
            raise ValueError("MuJoCo Error: [mj_multiRay] dist must have size 3, got 1024")

        with mock.patch.object(rs, "_MULTI_RAY", failing):
            with self.assertRaisesRegex(ValueError, "must have size 3, got 1024"):
                rs.compute_ray_scan(
                    scene, data, self.tree_request(excludeTreeBodyId=1), self.sweeps
                )
        self.assertEqual(seen["alphas"], [1, 0.25, 0, 0, 0])
        self.assertEqual(seen["matids"], [-1, 0, -1, -1, -1])
        self.assertEqual(model.geom_rgba[:, 3].tolist(), [1, 0.25, 1, 1, 1])
        self.assertEqual(model.geom_matid.tolist(), [-1, 0, -1, 1, -1])

    def test_hides_the_tree_for_the_segment_a_swept_step_casts_too(self):
        self.traced.readings = [[1, 2, 3], [1.3]]
        model = self.tree_model()
        scene, data = stub_scene(IDENTITY, model_fields=vars(model))
        request = self.tree_request(excludeTreeBodyId=1, maxDistance=100, sweepSteps=3)

        self.assertEqual(rs.compute_ray_scan(scene, data, request, self.sweeps).tolist(), [1, 2, 3])
        self.assertEqual(rs.compute_ray_scan(scene, data, request, self.sweeps).tolist(), [1, 1.3, 3])

        # Hidden for the complete cast and for the segment cast alike.
        self.assertEqual(
            [call["alphas"] for call in self.traced.calls], [[1, 0.25, 0, 0, 0]] * 2
        )
        self.assertEqual(
            [call["matids"] for call in self.traced.calls], [[-1, 0, -1, -1, -1]] * 2
        )

    def test_starts_a_sweep_over_when_a_tree_is_named_under_the_same_id_or_stops_being_named(self):
        self.traced.readings = [[1, 2, 3], [13, 14, 15], [21, 22, 23], [31, 32, 33]]
        model, data = stub_scene(IDENTITY, model_fields=vars(self.tree_model()))
        plain = self.tree_request(sweepSteps=3, maxDistance=100)
        with_tree = {**plain, "excludeTreeBodyId": 1}

        self.assertEqual(self.compute(model, data, plain), [1, 2, 3])
        # A sweep in progress, then the same scan with a tree: the next cast is the whole
        # pattern, and the one after it the second ray (three rays over three steps).
        self.assertEqual(self.compute(model, data, with_tree), [13, 14, 15])
        self.assertEqual(self.compute(model, data, with_tree), [13, 21, 15])
        # And back to the scan without a tree: it starts over the same way.
        self.assertEqual(self.compute(model, data, plain), [31, 32, 33])
        self.assertEqual([call["ray_count"] for call in self.traced.calls], [3, 3, 1, 3])

    def test_refuses_a_tree_root_that_is_not_a_body_of_the_model_and_the_world_body(self):
        for root, message in (
            (9, "exclude_tree body 9 is outside the model"),
            (1.5, "exclude_tree body 1.5 is outside the model"),
            (0, "exclude_tree body 0 is the world body: its tree is every body of the scene"),
        ):
            with self.subTest(root=root):
                with self.assertRaisesRegex(ValueError, message):
                    self.tree_cast(self.tree_request(excludeTreeBodyId=root))
                self.assertEqual(self.traced.calls, [])

    def test_refuses_a_model_that_cannot_say_which_geoms_a_tree_holds_or_how_they_are_seen(self):
        tree_tables = "exclude_tree needs model.ngeom, model.geom_bodyid and model.body_parentid"
        with self.assertRaisesRegex(ValueError, tree_tables):
            self.tree_cast(
                self.tree_request(excludeTreeBodyId=1),
                fields={"ngeom": 5, "geom_rgba": tree_model().geom_rgba},
            )
        with self.assertRaisesRegex(ValueError, "exclude_tree needs model.geom_rgba"):
            self.tree_cast(
                self.tree_request(excludeTreeBodyId=1),
                fields={key: value for key, value in vars(tree_model()).items() if key != "geom_rgba"},
            )
        # A body table that stops before the last geom would leave that geom's tree unknown.
        with self.assertRaisesRegex(ValueError, tree_tables):
            self.tree_cast(
                self.tree_request(excludeTreeBodyId=1),
                fields={"ngeom": 5, "geom_bodyid": np.array([0, 0, 1], dtype=np.int32), "geom_rgba": tree_model().geom_rgba},
            )
        # A tree that reaches past the alpha table would lose geoms without a word.
        with self.assertRaisesRegex(ValueError, "exclude_tree names a geom outside model.geom_rgba"):
            self.tree_cast(
                self.tree_request(excludeTreeBodyId=1),
                fields={**vars(tree_model()), "geom_rgba": np.zeros(12, dtype=np.float32)},
            )
        # Without the material table a geom with a material could not be hidden, and a
        # tree reaching past it would lose geoms the same way.
        with self.assertRaisesRegex(ValueError, "exclude_tree needs model.geom_matid"):
            self.tree_cast(
                self.tree_request(excludeTreeBodyId=1),
                fields={key: value for key, value in vars(tree_model()).items() if key != "geom_matid"},
            )
        with self.assertRaisesRegex(ValueError, "exclude_tree names a geom outside model.geom_matid"):
            self.tree_cast(
                self.tree_request(excludeTreeBodyId=1),
                fields={**vars(tree_model()), "geom_matid": np.array([-1, 0, -1], dtype=np.int32)},
            )
        self.assertEqual(self.traced.calls, [])


# ---------------------------------------------------------------------------
# mujocoWorkerRayScan.wasm.test.ts against the real native build
# ---------------------------------------------------------------------------


class RealRayScanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.data = compile_scene(SCENE_XML)
        cls.scanner = body_id(cls.model, "scanner")

    def scan(self, directions, overrides=None):
        return scan(self.model, self.data, self.scanner, directions, overrides)

    def ray_by_ray(self, offset, directions, geom_groups, max_distance, body=None):
        """The scan the way it was before it became one ``mj_multiRay``: a ``mj_ray`` per
        ray from the mount offset, along the direction turned into world axes, excluding the
        mount body and seeing static geoms, each distance held to the range."""
        body = self.scanner if body is None else body
        data = self.data
        rotation = [float(v) for v in np.asarray(data.xmat).reshape(-1)[body * 9 : body * 9 + 9]]
        origin = [
            float(data.xpos.reshape(-1)[body * 3 + row])
            + rotation[row * 3] * offset[0] + rotation[row * 3 + 1] * offset[1] + rotation[row * 3 + 2] * offset[2]
            for row in range(3)
        ]
        groups = np.asarray(geom_groups, dtype=np.uint8)
        ranges = []
        for index in range(len(directions) // 3):
            x, y, z = directions[3 * index : 3 * index + 3]
            direction = [
                rotation[0] * x + rotation[1] * y + rotation[2] * z,
                rotation[3] * x + rotation[4] * y + rotation[5] * z,
                rotation[6] * x + rotation[7] * y + rotation[8] * z,
            ]
            distance = single_ray(self.model, data, origin, direction, groups, body)
            ranges.append(distance if 0 <= distance <= max_distance else max_distance)
        return ranges

    def raw_ray(self, point, direction, body_exclude):
        return single_ray(
            self.model, self.data, point, direction, ALL_GROUPS, body_exclude
        )

    def test_reads_the_analytic_distance_to_the_first_box_face_the_floor_plane_and_a_sphere(self):
        # The scene is where every number below assumes: the mount is at (1, -2, 0.5), unrotated.
        np.testing.assert_array_equal(self.data.xpos[self.scanner], [1, -2, 0.5])

        ranges = self.scan([
            1, 0, 0,       # wall_px: 1.5 m ahead
            -1, 0, 0,      # wall_nx: 1.5 m behind
            0, 1, 0,       # crate_py: 2.5 m to the left
            0, -1, 0,      # crate_ny: 2.5 m to the right
            0, 0, -1,      # the floor: 0.5 m below
            0, 0.6, -0.8,  # the floor again: 0.5 / 0.8 down a 37-degree tilt
            0.6, 0.8, 0,   # the ball: centre 1.25 m out on this line, radius 0.3
        ])

        expect_ranges(self, ranges, [1.5, 1.5, 2.5, 2.5, 0.5, 0.625, 0.95])

    def test_reads_a_miss_and_a_hit_beyond_the_range_as_the_maximum_distance(self):
        # Straight up leaves the scene: nothing is above the mount.
        expect_ranges(self, self.scan([0, 0, 1]), [MAX_DISTANCE])
        # The walls are 1.5 m out, beyond a 1 m range; the floor and the ball are inside it.
        expect_ranges(
            self,
            self.scan([1, 0, 0, 0, 0, -1, 0.6, 0.8, 0, 0, 1, 0], {"maxDistance": 1}),
            [1, 0.5, 0.95, 1],
        )

    def test_reads_a_hit_exactly_at_the_end_of_the_range_as_the_range_itself(self):
        # The cutoff the scan hands mj_multiRay only drops a geom whose bounding sphere starts
        # beyond it. The wall face is 1.5 m out and its sphere holds the mount; the ball is its
        # own sphere, entered exactly where it is hit, at 1.25 - 0.3. Both survive at the limit.
        self.assertEqual(self.scan([1, 0, 0], {"maxDistance": 1.5}), [1.5])
        expect_ranges(self, self.scan([0.6, 0.8, 0], {"maxDistance": 0.95}), [0.95])
        # One more double down the range ends before the ball, and the ray reads exactly the range.
        just_short = steps_away(0.95, -2)
        self.assertEqual(self.scan([0.6, 0.8, 0], {"maxDistance": just_short}), [just_short])

    def test_casts_from_the_mount_offset_instead_of_the_body_origin(self):
        # A metre forward leaves 0.5 m to the wall ahead.
        expect_ranges(self, self.scan([1, 0, 0], {"offset": [1, 0, 0]}), [0.5])
        # 0.3 m up leaves 0.8 m down to the floor.
        expect_ranges(self, self.scan([0, 0, -1], {"offset": [0, 0, 0.3]}), [0.8])
        # 0.3 m to the left brings the left crate closer and moves the right one further away.
        expect_ranges(self, self.scan([0, 1, 0, 0, -1, 0], {"offset": [0, 0.3, 0]}), [2.2, 2.8])

    def test_after_the_mount_turns_a_quarter_about_z(self):
        face(self.model, self.data, self.scanner, QUARTER_TURN_ABOUT_Z)
        self.addCleanup(face, self.model, self.data, self.scanner, [1, 0, 0, 0])

        # Body +x now points along world +y and body +y along world -x, so each ray swaps
        # walls for crates: it reads 2.5 where it read 1.5 at rest, and the other way round.
        expect_ranges(
            self,
            self.scan([1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0]),
            [2.5, 2.5, 1.5, 1.5],
        )
        # 0.2 m along body +x now lands on world +y: that much closer to the crate there.
        expect_ranges(self, self.scan([1, 0, 0], {"offset": [0.2, 0, 0]}), [2.3])

    def test_skips_the_mount_bodys_own_geoms_which_sit_on_the_rays_path(self):
        # The shell is a sphere of radius 0.1 around the ray origin and the bumper's front face
        # is 0.45 m ahead of it. Cast without the exclusion, both are the first thing hit...
        self.assertAlmostEqual(self.raw_ray([1, -2, 0.5], [1, 0, 0], -1), 0.1, places=9)
        self.assertAlmostEqual(self.raw_ray([1.3, -2, 0.5], [1, 0, 0], -1), 0.15, places=9)
        # ...and the scan reads the wall behind them.
        expect_ranges(self, self.scan([1, 0, 0]), [1.5])
        expect_ranges(self, self.scan([1, 0, 0], {"offset": [0.3, 0, 0]}), [1.2])

    def test_refuses_a_scan_mounted_on_the_world_body(self):
        # Body 0 is the world, and every wall, crate, the floor and the ball are its geoms. A
        # cast that excludes that body, from the mount's position, reads only what is left --
        # the robot's own shell -- and never the wall 1.5 m ahead...
        self.assertAlmostEqual(self.raw_ray([1, -2, 0.5], [1, 0, 0], 0), 0.1, places=9)
        # ...so the scan is an error rather than ranges that only look plausible.
        with self.assertRaisesRegex(
            ValueError, "body 0 is the world body: a scan mounted on it excludes the whole static scene"
        ):
            self.scan([1, 0, 0], {"bodyId": 0})

    def test_lets_the_geom_group_filter_hide_a_groups_obstacles_from_the_rays(self):
        # Unfiltered, +y stops at a crate and the oblique ray at the ball.
        expect_ranges(self, self.scan([0, 1, 0, 0.6, 0.8, 0]), [2.5, 0.95])
        # Group 2 off: without the crates, both rays on y reach the walls 5.5 m out.
        expect_ranges(
            self,
            self.scan([0, 1, 0, 0, -1, 0], {"geomGroups": [1, 1, 0, 1, 1, 1]}),
            [5.5, 5.5],
        )
        # Group 0 off: without the walls and the floor, +x and straight down find nothing,
        # while the crates are still there.
        expect_ranges(
            self,
            self.scan([1, 0, 0, 0, 0, -1, 0, 1, 0], {"geomGroups": [0, 1, 1, 1, 1, 1]}),
            [MAX_DISTANCE, MAX_DISTANCE, 2.5],
        )
        # Group 3 off: without the ball, the oblique ray reaches the wall face it points at.
        expect_ranges(self, self.scan([0.6, 0.8, 0], {"geomGroups": [1, 1, 1, 0, 1, 1]}), [2.5])

    def test_reads_every_ray_as_a_miss_when_the_filter_leaves_no_group_in(self):
        expect_ranges(
            self,
            self.scan([1, 0, 0, 0, 0, -1], {"geomGroups": [0, 0, 0, 0, 0, 0]}),
            [MAX_DISTANCE, MAX_DISTANCE],
        )

    def test_refuses_a_geom_group_flag_that_is_not_0_or_1(self):
        # MuJoCo takes each flag as a byte without looking at its value. A 2 in the crates' slot
        # would let them through...
        self.assertAlmostEqual(
            single_ray(
                self.model, self.data, [1, -2, 0.5], [0, 1, 0], [1, 1, 2, 1, 1, 1], self.scanner
            ),
            2.5,
            places=9,
        )
        # ...so a plan that says anything else is wrong, not a filter to guess at.
        for flag in (2, -1, 256, 0.5, float("nan")):
            with self.subTest(flag=flag):
                with self.assertRaisesRegex(ValueError, "geomGroups\\[2\\] must be 0 or 1"):
                    self.scan([0, 1, 0], {"geomGroups": [1, 1, flag, 1, 1, 1]})

    def test_refuses_a_direction_that_is_not_a_unit_vector_because_the_distance_is_measured_along_it(self):
        # A vector of length 2 comes back as half the distance travelled.
        self.assertAlmostEqual(self.raw_ray([1, -2, 0.5], [2, 0, 0], self.scanner), 0.75, places=9)
        with self.assertRaisesRegex(ValueError, "direction 0 must be a unit vector"):
            self.scan([2, 0, 0])

    def test_still_hits_the_geom_of_a_child_link_which_only_the_group_filter_can_hide(self):
        model, data = compile_scene(CHILD_LINK_XML)
        mount = body_id(model, "mount")
        # The exclusion is by body: `head_geom` belongs to the child, not to the mount, so it
        # is the first thing the ray hits at 0.5 - 0.05.
        expect_ranges(self, scan(model, data, mount, [1, 0, 0]), [0.45])
        expect_ranges(self, scan(model, data, mount, [1, 0, 0], {"geomGroups": [1, 0, 1, 1, 1, 1]}), [2.5])

    def test_reads_the_far_surface_of_a_geom_the_ray_starts_inside(self):
        # The mount offset puts the ray origin at the centre of crate_py, a 0.5 x 1 x 1 m box.
        # Each way out, the first surface along the ray is the crate's own far face.
        expect_ranges(
            self,
            self.scan(
                [1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1], {"offset": [0, 3, 0]},
            ),
            [0.25, 0.25, 0.5, 0.5, 0.5, 0.5],
        )

    def test_reads_the_same_ranges_as_one_mj_ray_per_ray_at_the_end_of_the_range_included(self):
        # mj_multiRay is not mj_ray in a loop: it drops bounded geoms by their bounding sphere
        # against the cutoff. The ranges below put the end of the range one double on either
        # side of the scene's hit distances (0.5, 0.95, 1.5, 2.5, 5.5), where that could show.
        directions = sphere_rays(512)
        ranges = [steps_away(0.5, -1), 0.5, steps_away(0.95, 1), 1, 1.5, steps_away(1.5, 1), 2.5, 2.51, 5.5, 10]
        filters = [ALL_GROUPS, [1, 0, 1, 1, 1, 1]]
        poses = [[1, 0, 0, 0], QUARTER_TURN_ABOUT_Z, [0.8, 0.2, 0.4, -0.4]]
        mounts = [[0, 0, 0], [0.3, -0.2, 0.1]]
        casts = 0
        rays_read = 0
        try:
            for wxyz in poses:
                face(self.model, self.data, self.scanner, wxyz)
                for offset in mounts:
                    for max_distance in ranges:
                        for geom_groups in filters:
                            expected = self.ray_by_ray(offset, directions, geom_groups, max_distance)
                            actual = self.scan(directions, {"offset": offset, "maxDistance": max_distance, "geomGroups": geom_groups})
                            # Exact: every range the same double, not merely close.
                            self.assertEqual(
                                actual, expected,
                                f"{wxyz} offset {offset} range {max_distance} groups {geom_groups}",
                            )
                            casts += 1
                            rays_read += len(actual)
        finally:
            face(self.model, self.data, self.scanner, [1, 0, 0, 0])
        self.assertEqual(casts, len(poses) * len(mounts) * len(ranges) * len(filters))
        self.assertEqual(rays_read, casts * len(directions) // 3)


# +x, -y, +z, +y, -x, straight down: one ray on each obstacle line of TREE_XML.
TREE_RAYS = [1, 0, 0, 0, -1, 0, 0, 0, 1, 0, 1, 0, -1, 0, 0, 0, 0, -1]
TREE_RANGES = [0.45, 0.45, 0.45, 1.75, 2.5, 0.5]

# The same mount a metre up, with three links half a metre out: the head's box on +x and
# the mount's own shell name the material "paint", the arm's box on -y names "stripe", and
# the third link's box on +y has no material. A post above the scene names "paint" too but
# is not part of the tree; a wall face is 2.5 m out on +x. Which alpha a ray reads depends
# on the material: zeroing a geom's own alpha hides it only when it names no material.
MATERIAL_TREE_XML = """<mujoco model="ray-scan-wasm-material-tree">
  <asset>
    <material name="paint" rgba="0.2 0.3 0.4 1"/>
    <material name="stripe" rgba="0.1 0.6 0.1 1"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="10 10 0.1"/>
    <body name="mount" pos="0 0 1">
      <freejoint/>
      <geom name="shell" type="sphere" size="0.1" material="paint"/>
      <body name="head" pos="0.5 0 0">
        <geom name="head_geom" type="box" size="0.05 0.05 0.05" material="paint"/>
      </body>
      <body name="arm" pos="0 -0.5 0">
        <geom name="arm_geom" type="box" size="0.05 0.05 0.05" material="stripe"/>
      </body>
      <body name="probe_link" pos="0 0.5 0">
        <geom name="probe_geom" type="box" size="0.05 0.05 0.05"/>
      </body>
    </body>
    <geom name="post" type="box" pos="0 0 3" size="1 1 0.05" material="paint"/>
    <geom name="wall_px" type="box" pos="3 0 1.5" size="0.5 3 1.5"/>
  </worldbody>
</mujoco>"""

# +x, -y, +y, up, down: each link's box face 0.45 out, then the post's underside 1.95
# above and the floor 1 m below.
MATERIAL_RAYS = [1, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 1, 0, 0, -1]
MATERIAL_RANGES = [0.45, 0.45, 0.45, 1.95, 1.0]


class RealExcludeTreeTest(unittest.TestCase):
    def setUp(self):
        self.tree, self.data = compile_scene(TREE_XML)
        self.bodies = {
            name: body_id(self.tree, name)
            for name in ("mount", "head", "arm", "mast", "antenna", "pillar")
        }
        self.mount = self.bodies["mount"]

    def tree_scan(self, overrides=None):
        return scan(self.tree, self.data, self.mount, TREE_RAYS, overrides)

    def test_reads_the_robot_itself_when_no_tree_is_named_only_the_mount_body_is_skipped(self):
        expect_ranges(self, self.tree_scan(), TREE_RANGES)
        # The glass box on -x is fully transparent and MuJoCo skips such a geom on its own:
        # the ray reads the wall behind it. That alpha is the switch an excluded tree uses.
        self.assertAlmostEqual(self.tree_scan()[4], 2.5, places=9)

    def test_hides_the_geoms_of_the_named_body_and_of_every_body_below_it_and_nothing_else(self):
        expect_ranges(
            self, self.tree_scan({"excludeTreeBodyId": self.bodies["head"]}),
            [2.5, 0.45, 0.45, 1.75, 2.5, 0.5],
        )
        expect_ranges(
            self, self.tree_scan({"excludeTreeBodyId": self.bodies["arm"]}),
            [0.45, 2.5, 0.45, 1.75, 2.5, 0.5],
        )
        # The mast carries the antenna below it: hiding the mast hides both. Hiding the
        # antenna alone changes nothing the rays read, the mast's box is in front of it.
        expect_ranges(
            self, self.tree_scan({"excludeTreeBodyId": self.bodies["mast"]}),
            [0.45, 0.45, MAX_DISTANCE, 1.75, 2.5, 0.5],
        )
        self.assertEqual(self.tree_scan({"excludeTreeBodyId": self.bodies["antenna"]}), TREE_RANGES)

    def test_hides_the_whole_robot_when_the_mount_body_is_the_tree(self):
        by_tree = self.tree_scan({"excludeTreeBodyId": self.mount})
        expect_ranges(self, by_tree, [2.5, 2.5, MAX_DISTANCE, 1.75, 2.5, 0.5])
        # The robot's geoms are group 1 in this scene: the filter that hides that group reads
        # the same ranges, double for double.
        self.assertEqual(by_tree, self.tree_scan({"geomGroups": [1, 0, 1, 1, 1, 1]}))

    def test_hides_a_static_body_of_the_scene_as_well_and_adds_to_the_group_filter(self):
        expect_ranges(
            self, self.tree_scan({"excludeTreeBodyId": self.bodies["pillar"]}),
            [0.45, 0.45, 0.45, 4, 2.5, 0.5],
        )
        # The robot's tree hidden and group 0 filtered out together leaves nothing to hit.
        self.assertEqual(
            self.tree_scan({"excludeTreeBodyId": self.mount, "geomGroups": [0, 1, 1, 1, 1, 1]}),
            [MAX_DISTANCE] * 6,
        )

    def test_leaves_the_model_as_it_found_it(self):
        rgba = self.tree.geom_rgba.copy()
        geom_body_id = self.tree.geom_bodyid.copy()
        geom_group = self.tree.geom_group.copy()

        def down():
            # A height scan's ray, from above the robot straight down: the antenna's top, z 1.35.
            return single_ray(self.tree, self.data, [0, 0, 3], [0, 0, -1], ALL_GROUPS, -1)

        self.assertAlmostEqual(down(), 1.65, places=9)

        self.tree_scan({"excludeTreeBodyId": self.mount})
        self.tree_scan({"excludeTreeBodyId": self.bodies["head"]})

        np.testing.assert_array_equal(self.tree.geom_rgba, rgba)
        np.testing.assert_array_equal(self.tree.geom_bodyid, geom_body_id)
        np.testing.assert_array_equal(self.tree.geom_group, geom_group)
        # The same ray reads the same once the casts have returned.
        self.assertAlmostEqual(down(), 1.65, places=9)

    def test_leaves_the_physics_untouched(self):
        # The mount falls onto the floor. Sixty steps with a scan that hides the robot's tree
        # in the middle of them end on exactly the state sixty steps without it end on.
        def roll(cast_at_step):
            scene_model, scene_data = compile_scene(TREE_XML)
            mount = body_id(scene_model, "mount")
            for step in range(60):
                if step == cast_at_step:
                    scan(scene_model, scene_data, mount, TREE_RAYS, {"excludeTreeBodyId": mount})
                mujoco.mj_step(scene_model, scene_data)
            self.assertLess(scene_data.qpos[2], 0.49)
            return f"{scene_data.qpos.tolist()} {scene_data.qvel.tolist()}"

        clean = roll(None)
        self.assertEqual(roll(None), clean)
        self.assertEqual(roll(10), clean)
        self.assertEqual(roll(30), clean)

    def test_refuses_the_world_body_as_the_tree(self):
        with self.assertRaisesRegex(
            ValueError, "exclude_tree body 0 is the world body: its tree is every body of the scene"
        ):
            self.tree_scan({"excludeTreeBodyId": 0})


class RealMaterialTreeTest(unittest.TestCase):
    """An excluded tree is hidden on the real build whichever material its geoms name,
    while a geom outside the tree keeps a material it shares with the tree."""

    def setUp(self):
        self.tree, self.data = compile_scene(MATERIAL_TREE_XML)
        self.mount = body_id(self.tree, "mount")
        self.head = body_id(self.tree, "head")
        self.arm = body_id(self.tree, "arm")

    def material_scan(self, overrides=None):
        return scan(self.tree, self.data, self.mount, MATERIAL_RAYS, overrides)

    def snapshot(self):
        return (
            self.tree.geom_matid.copy(), self.tree.geom_rgba.copy(), self.tree.mat_rgba.copy(),
        )

    def assert_untouched(self, before):
        matid, rgba, material = before
        np.testing.assert_array_equal(self.tree.geom_matid, matid)
        np.testing.assert_array_equal(self.tree.geom_rgba, rgba)
        # The materials themselves are never written: they belong to every geom that names them.
        np.testing.assert_array_equal(self.tree.mat_rgba, material)

    def test_without_a_tree_every_link_is_hit_whatever_its_material(self):
        before = self.snapshot()
        expect_ranges(self, self.material_scan(), MATERIAL_RANGES)
        self.assert_untouched(before)

    def test_the_whole_tree_is_hidden_and_the_same_material_outside_it_stays_visible(self):
        before = self.snapshot()
        expect_ranges(
            self,
            self.material_scan({"excludeTreeBodyId": self.mount}),
            [2.5, MAX_DISTANCE, MAX_DISTANCE, 1.95, 1.0],
        )
        self.assert_untouched(before)
        # Once the casts have returned, the same rays read the links again.
        expect_ranges(self, self.material_scan(), MATERIAL_RANGES)

    def test_hiding_one_link_leaves_the_others_and_the_shared_material_alone(self):
        # The head names the same material as the post; only the head goes.
        expect_ranges(
            self,
            self.material_scan({"excludeTreeBodyId": self.head}),
            [2.5, 0.45, 0.45, 1.95, 1.0],
        )
        expect_ranges(
            self,
            self.material_scan({"excludeTreeBodyId": self.arm}),
            [0.45, MAX_DISTANCE, 0.45, 1.95, 1.0],
        )
        self.assert_untouched(self.snapshot())

    def test_a_swept_cast_hides_the_tree_on_every_call_and_restores_it_after_each(self):
        before = self.snapshot()
        sweeps = rs.RayScanSweeps()
        request = {
            "id": "sweep", "bodyId": self.mount, "offset": [0, 0, 0], "directions": MATERIAL_RAYS,
            "maxDistance": MAX_DISTANCE, "sweepSteps": 5, "excludeTreeBodyId": self.mount,
        }
        expected = [2.5, MAX_DISTANCE, MAX_DISTANCE, 1.95, 1.0]
        for _ in range(7):
            self.assertEqual(
                rs.compute_ray_scan(self.tree, self.data, request, sweeps).tolist(), expected
            )
            self.assert_untouched(before)

    def test_the_cast_leaves_the_physics_untouched(self):
        def roll(cast_at_step):
            scene_model, scene_data = compile_scene(MATERIAL_TREE_XML)
            mount = body_id(scene_model, "mount")
            for step in range(60):
                if step == cast_at_step:
                    scan(scene_model, scene_data, mount, MATERIAL_RAYS, {"excludeTreeBodyId": mount})
                mujoco.mj_step(scene_model, scene_data)
            return f"{scene_data.qpos.tolist()} {scene_data.qvel.tolist()}"

        clean = roll(None)
        self.assertEqual(roll(None), clean)
        self.assertEqual(roll(10), clean)


class RealSweepTest(unittest.TestCase):
    def setUp(self):
        self.room, self.data = compile_scene(ROOM_XML)
        self.mount = body_id(self.room, "mount")
        self.sweeps = rs.RayScanSweeps()

    def place(self, x, y, z):
        """Puts the mount at x y z, unrotated, and runs the kinematics."""
        joint = int(self.room.body_jntadr[self.mount])
        self.data.qpos[int(self.room.jnt_qposadr[joint]) : int(self.room.jnt_qposadr[joint]) + 7] = [x, y, z, 1, 0, 0, 0]
        mujoco.mj_forward(self.room, self.data)

    def swept(self, steps=2, overrides=None):
        return scan(
            self.room, self.data, self.mount, ROOM_RAYS,
            {"maxDistance": MAX_DISTANCE, "sweepSteps": steps, **(overrides or {})},
            self.sweeps,
        )

    def whole(self):
        return scan(self.room, self.data, self.mount, ROOM_RAYS)

    def test_casts_the_whole_pattern_first_then_one_segment_per_call(self):
        self.place(0, 0, 0.5)
        self.assertEqual(self.swept(), AT_ORIGIN)

        # Five rays over two steps split three and two. The second cast carries the last two
        # rays, read at the mount's new place; the first three keep the readings from the origin.
        self.place(0.1, 0.2, 0.8)
        self.assertEqual(self.whole(), NEARER)
        self.assertEqual(self.swept(), [2.5, 2.5, 2.5, 2.7, 2.2])

        # The third cast carries the first three rays, read after another move; the last two
        # now hold the readings from the place before. The fourth reads all five at one pose.
        self.place(0.2, 0.4, 1.1)
        self.assertEqual(self.whole(), NEAREST)
        self.assertEqual(self.swept(), [2.3, 2.1, 2.7, 2.7, 2.2])
        self.assertEqual(self.swept(), NEAREST)

    def test_walks_the_segments_from_the_first_to_the_last_before_it_wraps_round(self):
        # Five rays over three steps split two, two, one.
        self.place(0, 0, 0.5)
        self.assertEqual(self.swept(3), AT_ORIGIN)

        self.place(0.1, 0.2, 0.8)
        # Segment 1 is rays 2 and 3, segment 2 is ray 4; each is read at the mount's new place.
        self.assertEqual(self.swept(3), [2.5, 2.5, 2.6, 2.7, 2.5])
        self.assertEqual(self.swept(3), [2.5, 2.5, 2.6, 2.7, 2.2])

        # Then it wraps: segment 0 is rays 0 and 1, read after another move.
        self.place(0.2, 0.4, 1.1)
        self.assertEqual(self.swept(3), [2.3, 2.1, 2.6, 2.7, 2.2])

    def test_casts_the_whole_pattern_again_after_reset(self):
        self.place(0.2, 0.4, 1.1)
        # The sweep after a reset starts with the whole pattern; the next call carries two rays.
        self.sweeps.reset()
        self.assertEqual(self.swept(), NEAREST)
        self.assertEqual(self.swept(), NEAREST)

        # Reset again, then the mount moves: without the reset this call would carry two rays
        # and keep three readings from the place before. It reads the new place everywhere.
        self.sweeps.reset()
        self.place(0.1, 0.2, 0.8)
        self.assertEqual(self.swept(), NEARER)

    def test_reads_the_pose_of_every_call_when_the_scan_casts_in_one_step(self):
        self.place(0.1, 0.2, 0.8)
        self.assertEqual(self.whole(), NEARER)
        self.place(0.2, 0.4, 1.1)
        self.assertEqual(self.whole(), NEAREST)

    def test_turns_the_directions_of_the_segment_it_casts_with_the_mount(self):
        model, data = compile_scene(SCENE_XML)
        scanner = body_id(model, "scanner")
        sweeps = rs.RayScanSweeps()
        # Unrotated, body +x meets wall_px 1.5 out and body +y the crate 2.5 out.
        rays = [1, 0, 0, 0, 1, 0]

        def swept():
            return scan(model, data, scanner, rays, {"sweepSteps": 2}, sweeps)

        expect_ranges(self, swept(), [1.5, 2.5])

        # A quarter about z: body +x now meets the crate and body +y the wall behind it.
        face(model, data, scanner, QUARTER_TURN_ABOUT_Z)
        expect_ranges(self, swept(), [1.5, 1.5])
        expect_ranges(self, swept(), [2.5, 1.5])

    def test_hides_an_excluded_tree_on_every_call_of_a_sweep_and_restores_the_model_after_each(self):
        tree, data = compile_scene(TREE_XML)
        mount = body_id(tree, "mount")
        rgba = tree.geom_rgba.copy()
        sweeps = rs.RayScanSweeps()
        overrides = {"sweepSteps": 2, "excludeTreeBodyId": mount}
        expected = [2.5, 2.5, MAX_DISTANCE, 1.75, 2.5, 0.5]
        for _ in range(3):
            self.assertEqual(scan(tree, data, mount, TREE_RAYS, overrides, sweeps), expected)
            np.testing.assert_array_equal(tree.geom_rgba, rgba)


# The first line of mj_multiRay.__doc__ on the oldest and the newest MuJoCo the project
# is checked against, verbatim: the binding gained the per-ray normals output in between.
BINDING_3_2 = (
    "mj_multiRay(m: mujoco._structs.MjModel, d: mujoco._structs.MjData, "
    "pnt: numpy.ndarray[numpy.float64[3, 1]], vec: numpy.ndarray[numpy.float64[m, 1]], "
    "geomgroup: Optional[numpy.ndarray[numpy.uint8[6, 1]]], flg_static: int, bodyexclude: int, "
    "geomid: numpy.ndarray[numpy.int32[m, 1], flags.writeable], "
    "dist: numpy.ndarray[numpy.float64[m, 1], flags.writeable], nray: int, cutoff: float) -> None"
)
BINDING_4_1 = (
    "mj_multiRay(m: mujoco._structs.MjModel, d: mujoco._structs.MjData, "
    "pnt: typing.Annotated[numpy.typing.NDArray[numpy.float64], \"[3, 1]\"], "
    "vec: typing.Annotated[numpy.typing.NDArray[numpy.float64], \"[m, 1]\"], "
    "geomgroup: typing.Annotated[numpy.typing.NDArray[numpy.uint8], \"[6, 1]\"] | None, "
    "flg_static: bool, bodyexclude: typing.SupportsInt | typing.SupportsIndex, "
    "geomid: typing.Annotated[numpy.typing.NDArray[np.int32], \"[m, 1]\", \"flags.writeable\"], "
    "dist: typing.Annotated[numpy.typing.NDArray[numpy.float64], \"[m, 1]\", \"flags.writeable\"], "
    "normal: typing.Annotated[numpy.typing.NDArray[numpy.float64], \"[m, 1]\", \"flags.writeable\"] | None, "
    "nray: typing.SupportsInt | typing.SupportsIndex, cutoff: typing.SupportsFloat | typing.SupportsIndex) -> None"
)

CALL_ARGUMENTS = ("m", "d", "pnt", "vec", "geomgroup", "flg_static", "bodyexclude", "geomid", "dist", "nray", "cutoff")


class _FakeBinding:
    """A binding with a pybind11-style signature for a docstring and no body but a tape."""

    def __init__(self, doc):
        self.__doc__ = doc
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)


class MultiRayBindingTest(unittest.TestCase):
    """How the scan decides, once, which arguments this build's ``mj_multiRay`` takes."""

    def test_the_parameter_names_are_read_from_the_signature_line(self):
        # The annotations carry commas and brackets of their own; only the argument
        # list's own commas split it.
        self.assertEqual(rs._binding_parameters(_FakeBinding(BINDING_3_2)), tuple(CALL_ARGUMENTS))
        self.assertEqual(
            rs._binding_parameters(_FakeBinding(BINDING_4_1)),
            tuple(CALL_ARGUMENTS[:9]) + ("normal",) + tuple(CALL_ARGUMENTS[9:]),
        )
        # Not a signature: prose, no docstring at all, or an empty argument list.
        self.assertIsNone(rs._binding_parameters(_FakeBinding("Intersect ray (pnt+x*vec, x>=0) with geoms.")))
        self.assertIsNone(rs._binding_parameters(_FakeBinding(None)))
        self.assertIsNone(rs._binding_parameters(_FakeBinding("mj_multiRay() -> None")))

    def test_a_binding_without_normals_is_called_as_it_is(self):
        binding = _FakeBinding(BINDING_3_2)
        call = rs._multi_ray_call(binding)
        self.assertIs(call, binding)

        call(*CALL_ARGUMENTS)

        self.assertEqual(binding.calls, [CALL_ARGUMENTS])

    def test_a_binding_with_normals_gets_none_where_it_declares_them(self):
        binding = _FakeBinding(BINDING_4_1)
        call = rs._multi_ray_call(binding)

        call(*CALL_ARGUMENTS)

        self.assertEqual(
            binding.calls,
            [tuple(CALL_ARGUMENTS[:9]) + (None,) + tuple(CALL_ARGUMENTS[9:])],
        )

    def test_none_goes_where_the_binding_declares_its_normals(self):
        # The scan does not assume the position: it is wherever the signature says.
        elsewhere = BINDING_3_2.replace("nray: int,", "nray: int, normal: Optional[numpy.ndarray],")
        binding = _FakeBinding(elsewhere)
        call = rs._multi_ray_call(binding)

        call(*CALL_ARGUMENTS)

        self.assertEqual(
            binding.calls,
            [tuple(CALL_ARGUMENTS[:10]) + (None,) + tuple(CALL_ARGUMENTS[10:])],
        )

    def test_a_signature_the_scan_does_not_know_refuses_to_call(self):
        for doc, declared in (
            (BINDING_3_2.replace(", cutoff: float", ""), "(m, d, pnt, vec, geomgroup, flg_static, bodyexclude, geomid, dist, nray)"),
            (BINDING_3_2.replace("nray: int,", "nray: int, extra: float,"), "(m, d, pnt, vec, geomgroup, flg_static, bodyexclude, geomid, dist, nray, extra, cutoff)"),
            ("Intersect multiple rays emanating from a single point.", "()"),
        ):
            with self.subTest(declared=declared):
                binding = _FakeBinding(doc)
                call = rs._multi_ray_call(binding)
                with self.assertRaises(ValueError) as ctx:
                    call(*CALL_ARGUMENTS)
                self.assertEqual(
                    str(ctx.exception),
                    f"[mujocoWorker] ray scan cannot call this MuJoCo build's mj_multiRay{declared}: "
                    "it does not declare the arguments the scan passes",
                )
                # Nothing was tried against the binding: no call, and no TypeError to tell
                # a wrong argument from an unknown signature.
                self.assertEqual(binding.calls, [])

    def test_no_binding_at_all_says_so_where_the_worker_checks(self):
        call = rs._multi_ray_call(None)
        with self.assertRaisesRegex(
            ValueError,
            "ray scan needs mj_multiRay, which this MuJoCo build does not provide; its rays "
            "are not cast one by one",
        ):
            call(*CALL_ARGUMENTS)


class MissingMultiRayTest(unittest.TestCase):
    def test_a_build_without_mj_multi_ray_is_an_explicit_error_and_mj_ray_is_not_used(self):
        model, data = compile_scene(SCENE_XML)
        scanner = body_id(model, "scanner")
        ray = mock.Mock()
        # What a build without mj_multiRay resolves to at import, and no cast
        # decided: the first cast is what measures a build, and that is where
        # the TS worker makes its own check.
        with mock.patch.object(rs, "_MULTI_RAY", rs._multi_ray_call(None)):
            with mock.patch.object(rs, "_cast", None):
                with mock.patch.object(rs, "_RAY", ray):
                    with self.assertRaisesRegex(
                        ValueError,
                        "ray scan needs mj_multiRay, which this MuJoCo build does not provide; "
                        "its rays are not cast one by one",
                    ):
                        scan(model, data, scanner, [1, 0, 0])
        ray.assert_not_called()


def _build_like(plane_prune=False, grazing_miss=False):
    """A ``mj_multiRay`` with the faults of a MuJoCo version class, built on this
    build's own ``mj_ray`` so that the reference stays what ``mj_ray`` returns.

    ``plane_prune``: 3.2 to 3.17 — a plane is dropped when the cutoff is shorter
    than the distance from the ray origin to the plane's centre.
    ``grazing_miss``: 3.2 to 3.4 — a box is missed when the ray enters it within
    a few per cent of an edge.
    """

    def call(model, data, origin, world, groups, flg_static, bodyexclude, geomid, dist, nray, cutoff):
        rgba = model.geom_rgba
        saved = rgba.copy()
        geom_id = np.zeros(1, dtype=np.int32)
        ray = np.zeros(3, dtype=np.float64)
        origin = np.asarray(origin, dtype=np.float64)
        plane = int(mujoco.mjtGeom.mjGEOM_PLANE)
        box = int(mujoco.mjtGeom.mjGEOM_BOX)
        try:
            if plane_prune:
                for geom in range(model.ngeom):
                    if model.geom_type[geom] == plane and cutoff < np.linalg.norm(
                        origin - model.geom_pos[geom]
                    ):
                        rgba[geom, 3] = 0
            for index in range(nray):
                ray[:] = world[3 * index : 3 * index + 3]
                distance = _REAL_RAY(model, data, origin, ray, groups, flg_static, bodyexclude, geom_id)
                if distance >= 0 and grazing_miss and model.geom_type[geom_id[0]] == box:
                    hit = origin + distance * ray
                    w, qx, qy, qz = model.geom_quat[geom_id[0]]
                    v = hit - model.geom_pos[geom_id[0]]
                    # World to the box's frame: the inverse (conjugate) rotation, wxyz.
                    t = 2.0 * np.cross([qx, qy, qz], v)
                    local = v - w * t + np.cross([qx, qy, qz], t)
                    faces = np.abs(local) / model.geom_size[geom_id[0]]
                    # entered through the face it is closest to: near an edge when another face is within a few per cent too
                    entered = int(np.argmax(faces))
                    if any(
                        faces[axis] > 0.94 for axis in range(3) if axis != entered
                    ):
                        saved_alpha = rgba[geom_id[0], 3]
                        rgba[geom_id[0], 3] = 0
                        distance = _REAL_RAY(model, data, origin, ray, groups, flg_static, bodyexclude, geom_id)
                        rgba[geom_id[0], 3] = saved_alpha
                dist[index] = distance
        finally:
            rgba[:] = saved

    return call


_REAL_RAY = mujoco.mj_ray


class CastDecisionTest(unittest.TestCase):
    """Which cast a build gets is measured, not looked up: the three faults
    seen on the published builds each rule out the casts that would repeat them."""

    def decide_with(self, **faults):
        with mock.patch.object(rs, "_MULTI_RAY", _build_like(**faults)):
            return rs._decide_cast()

    def test_a_build_whose_batch_is_mj_ray_keeps_the_ts_cast(self):
        self.assertEqual(self.decide_with(), rs.BATCHED)

    def test_a_build_that_prunes_planes_under_a_cutoff_is_batched_without_the_prune(self):
        # 3.5 to 3.17: exact once nothing is pruned, so the scan keeps the batch
        # and hands the ranges itself.
        self.assertEqual(self.decide_with(plane_prune=True), rs.BATCHED_UNPRUNED)

    def test_a_build_that_misses_grazing_hits_casts_a_ray_at_a_time(self):
        # 3.2 to 3.4: with both faults, and with the grazing one alone.
        self.assertEqual(self.decide_with(plane_prune=True, grazing_miss=True), rs.PER_RAY)
        self.assertEqual(self.decide_with(grazing_miss=True), rs.PER_RAY)

    def test_the_measurement_tells_the_two_faults_apart(self):
        with mock.patch.object(rs, "_MULTI_RAY", _build_like()):
            self.assertEqual(rs._probe_casts(), (True, True))
        with mock.patch.object(rs, "_MULTI_RAY", _build_like(plane_prune=True)):
            self.assertEqual(rs._probe_casts(), (False, True))
        with mock.patch.object(rs, "_MULTI_RAY", _build_like(grazing_miss=True)):
            self.assertEqual(rs._probe_casts(), (False, False))
        with mock.patch.object(rs, "_MULTI_RAY", _build_like(plane_prune=True, grazing_miss=True)):
            self.assertEqual(rs._probe_casts(), (False, False))

    def test_without_a_no_prune_cutoff_a_plane_prune_leaves_the_per_ray_cast(self):
        with mock.patch.object(rs, "_MULTI_RAY", _build_like(plane_prune=True)):
            with mock.patch.object(rs, "_NO_PRUNE_CUTOFF", None):
                self.assertEqual(rs._decide_cast(), rs.PER_RAY)

    def test_the_probe_directions_are_what_the_faults_need(self):
        directions = np.asarray(rs._probe_directions(), dtype=np.float64)
        # Unit vectors, so that mj_ray and mj_multiRay read them the same.
        np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1.0, rtol=0, atol=1e-12)
        # The six axes, a fan over the last degree below the box's grazing limit
        # (toward its top and its side edge), and a sphere-spread set.
        self.assertEqual(len(directions), 6 + 2 * 50 + 64)
        grazing = math.atan2(0.5, 1.5)
        toward_top = directions[6:106:2]
        elevations = np.arctan2(toward_top[:, 2], toward_top[:, 0])
        self.assertLess(float(elevations.max()), grazing)
        self.assertGreater(float(elevations.min()), grazing - math.radians(1.01))
        self.assertTrue(np.all(elevations[:-1] > elevations[1:]))

    def test_the_reference_scene_puts_the_plane_prune_and_the_grazing_miss_in_reach(self):
        model = mujoco.MjModel.from_xml_string(rs._PROBE_SCENE)
        mount = body_id(model, "mount")
        ground = geom_id(model, "ground")
        box = geom_id(model, "box")
        # The mount is farther from the plane's centre than either probe cutoff, and
        # the hit is closer than either.
        origin = model.body_pos[mount]
        self.assertGreater(np.linalg.norm(origin - model.geom_pos[ground]), max(rs._PROBE_CUTOFFS))
        self.assertEqual(float(origin[2] - 0.0), 1.0)
        self.assertLess(1.0, min(rs._PROBE_CUTOFFS))
        # The box face is 1.5 m ahead and half a metre above the mount.
        self.assertAlmostEqual(float(model.geom_pos[box][0] - model.geom_size[box][0] - origin[0]), 1.5)
        self.assertAlmostEqual(float(model.geom_pos[box][2] + model.geom_size[box][2] - origin[2]), 0.5)


class InstalledCastTest(unittest.TestCase):
    """The binding and the cast of whichever MuJoCo runs this test."""

    @classmethod
    def setUpClass(cls):
        cls.model, cls.data = compile_scene(SCENE_XML)
        cls.scanner = body_id(cls.model, "scanner")

    def test_the_resolved_call_matches_the_signature_this_build_declares(self):
        parameters = rs._binding_parameters(mujoco.mj_multiRay)
        if "normal" not in parameters:
            self.assertEqual(parameters, tuple(CALL_ARGUMENTS))
            # Nothing to adapt: the scan calls the binding itself.
            self.assertIs(rs._MULTI_RAY, mujoco.mj_multiRay)
        else:
            self.assertEqual(
                parameters,
                tuple(CALL_ARGUMENTS[: parameters.index("normal")]) + ("normal",)
                + tuple(CALL_ARGUMENTS[parameters.index("normal") :]),
            )
            self.assertIsNot(rs._MULTI_RAY, mujoco.mj_multiRay)

    def test_the_cast_is_the_fastest_one_this_build_gets_right_and_it_is_measured_once(self):
        with_cutoff, without_prune = rs._probe_casts()
        expected = rs.BATCHED if with_cutoff else (rs.BATCHED_UNPRUNED if without_prune else rs.PER_RAY)
        with mock.patch.object(rs, "_cast", None):
            self.assertEqual(rs.cast_strategy(), expected)
            # Decided by the first call; the ones after it never measure again.
            with mock.patch.object(rs, "_probe_casts", mock.Mock(side_effect=AssertionError("measured again"))):
                self.assertEqual(rs.cast_strategy(), expected)

    def test_the_strategy_is_reported_through_the_observation_package(self):
        from botlab._runtime._observations import ray_scan_cast_strategy

        with_cutoff, without_prune = rs._probe_casts()
        expected = rs.BATCHED if with_cutoff else (rs.BATCHED_UNPRUNED if without_prune else rs.PER_RAY)
        self.assertIs(ray_scan_cast_strategy, rs.cast_strategy)
        self.assertEqual(ray_scan_cast_strategy(), expected)

    def test_a_build_that_keeps_a_plane_under_a_cutoff_is_held_to_the_ts_cast(self):
        with_cutoff, _without_prune = rs._probe_casts()
        model = mujoco.MjModel.from_xml_string(rs._PROBE_SCENE)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        mount = body_id(model, "mount")
        distances = np.zeros(1, dtype=np.float64)
        rs._MULTI_RAY(
            model, data, np.asarray(data.xpos[mount], dtype=np.float64),
            np.array([0.0, 0.0, -1.0]), np.ones(6, dtype=np.uint8), True, mount,
            np.zeros(1, dtype=np.int32), distances, 1, rs._PROBE_CUTOFFS[0],
        )
        # The ground is 1 m below the mount: a build that returns it under the
        # cutoff is one the TS cast is right on; one that drops it is not.
        if with_cutoff:
            self.assertEqual(float(distances[0]), 1.0)
        else:
            self.assertNotEqual(float(distances[0]), 1.0)

    def test_the_scan_uses_the_decided_cast_and_nothing_else(self):
        strategy = rs.cast_strategy()
        multi_ray = mock.Mock(wraps=rs._MULTI_RAY)
        single_ray = mock.Mock(wraps=rs._RAY)
        with mock.patch.object(rs, "_MULTI_RAY", multi_ray):
            with mock.patch.object(rs, "_RAY", single_ray):
                ranges = scan(self.model, self.data, self.scanner, THREE_RAYS)
        # Forward into the wall, left into the crate, and up out of the scene.
        self.assertEqual(ranges, [1.5, 2.5, 10.0])
        if strategy == rs.PER_RAY:
            self.assertEqual((multi_ray.call_count, single_ray.call_count), (0, 3))
        else:
            self.assertEqual((multi_ray.call_count, single_ray.call_count), (1, 0))
            self.assertEqual(
                multi_ray.call_args.args[10],
                10.0 if strategy == rs.BATCHED else rs._NO_PRUNE_CUTOFF,
            )

    def test_a_cast_never_looks_the_module_attributes_up_again(self):
        self.assertEqual(scan(self.model, self.data, self.scanner, [1, 0, 0]), [1.5])
        # Swapping the module attributes after the import changes nothing the scan calls.
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(mujoco, "mj_multiRay", mock.Mock(side_effect=AssertionError("called"))))
            stack.enter_context(mock.patch.object(mujoco, "mj_ray", mock.Mock(side_effect=AssertionError("called"))))
            self.assertEqual(scan(self.model, self.data, self.scanner, [1, 0, 0]), [1.5])


class EveryCastTheBuildGetsRightTest(unittest.TestCase):
    """Each cast the installed build gets right reads a scene like ``mj_ray``.

    The casts are forced, so that the CI run on a fast build — where only the
    TS cast is ever picked — still exercises the two a slower build would use.
    """

    @classmethod
    def setUpClass(cls):
        cls.model, cls.data = compile_scene(SCENE_XML)
        cls.scanner = body_id(cls.model, "scanner")
        with_cutoff, without_prune = rs._probe_casts()
        cls.right = [rs.PER_RAY]
        if without_prune:
            cls.right.append(rs.BATCHED_UNPRUNED)
        if with_cutoff:
            cls.right.append(rs.BATCHED)

    def cast(self, strategy, directions, overrides=None, model=None, data=None, body=None):
        model = self.model if model is None else model
        data = self.data if data is None else data
        with mock.patch.object(rs, "_cast", strategy):
            return scan(
                model, data, self.scanner if body is None else body, directions, overrides
            )

    def test_the_analytic_ranges(self):
        directions = [
            1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, -1, 0, 0.6, -0.8, 0.6, 0.8, 0,
        ]
        for strategy in self.right:
            with self.subTest(strategy=strategy):
                expect_ranges(
                    self, self.cast(strategy, directions), [1.5, 1.5, 2.5, 2.5, 0.5, 0.625, 0.95]
                )
                # A miss and a hit beyond the range read as the maximum distance.
                expect_ranges(
                    self,
                    self.cast(strategy, [1, 0, 0, 0, 0, -1, 0.6, 0.8, 0, 0, 1, 0], {"maxDistance": 1}),
                    [1, 0.5, 0.95, 1],
                )

    def test_an_excluded_tree_is_hidden_for_the_cast_and_the_model_restored(self):
        tree, data = compile_scene(TREE_XML)
        mount = body_id(tree, "mount")
        rgba = tree.geom_rgba.copy()
        for strategy in self.right:
            with self.subTest(strategy=strategy):
                expect_ranges(
                    self,
                    self.cast(strategy, TREE_RAYS, {"excludeTreeBodyId": mount}, tree, data, mount),
                    [2.5, 2.5, MAX_DISTANCE, 1.75, 2.5, 0.5],
                )
                np.testing.assert_array_equal(tree.geom_rgba, rgba)

    def test_a_tree_is_hidden_whatever_material_its_geoms_name(self):
        tree, data = compile_scene(MATERIAL_TREE_XML)
        mount = body_id(tree, "mount")
        head = body_id(tree, "head")
        matid, rgba, material = tree.geom_matid.copy(), tree.geom_rgba.copy(), tree.mat_rgba.copy()
        cases = (
            ({}, MATERIAL_RANGES),
            ({"excludeTreeBodyId": head}, [2.5, 0.45, 0.45, 1.95, 1.0]),
            ({"excludeTreeBodyId": mount}, [2.5, MAX_DISTANCE, MAX_DISTANCE, 1.95, 1.0]),
        )
        for strategy in self.right:
            for overrides, expected in cases:
                with self.subTest(strategy=strategy, overrides=overrides):
                    expect_ranges(
                        self, self.cast(strategy, MATERIAL_RAYS, overrides, tree, data, mount), expected
                    )
                    np.testing.assert_array_equal(tree.geom_matid, matid)
                    np.testing.assert_array_equal(tree.geom_rgba, rgba)
                    np.testing.assert_array_equal(tree.mat_rgba, material)

    def test_the_model_is_put_back_when_the_cast_throws_inside_the_window(self):
        tree, data = compile_scene(MATERIAL_TREE_XML)
        mount = body_id(tree, "mount")
        matid, rgba, material = tree.geom_matid.copy(), tree.geom_rgba.copy(), tree.mat_rgba.copy()
        tree_geoms = rs.body_tree_geoms(tree, mount, {})
        seen = {}

        def seen_inside():
            seen["matid"] = tree.geom_matid[tree_geoms].tolist()
            seen["alpha"] = tree.geom_rgba[tree_geoms, 3].tolist()

        def failing(*_args):
            seen_inside()
            raise ValueError("MuJoCo Error: cast failed inside the window")

        # The batched casts go through the resolved binding, the per-ray cast through mj_ray.
        for strategy, target in ((rs.BATCHED, "_MULTI_RAY"), (rs.PER_RAY, "_RAY")):
            with self.subTest(strategy=strategy):
                seen.clear()
                with mock.patch.object(rs, "_cast", strategy):
                    with mock.patch.object(rs, target, failing):
                        with self.assertRaisesRegex(ValueError, "cast failed inside the window"):
                            scan(tree, data, mount, MATERIAL_RAYS, {"excludeTreeBodyId": mount})
                # Hidden while the cast ran: no material and no alpha on any geom of the tree.
                self.assertEqual(seen["matid"], [-1] * len(tree_geoms))
                self.assertEqual(seen["alpha"], [0.0] * len(tree_geoms))
                # And as it was found, the materials included.
                np.testing.assert_array_equal(tree.geom_matid, matid)
                np.testing.assert_array_equal(tree.geom_rgba, rgba)
                np.testing.assert_array_equal(tree.mat_rgba, material)

    def test_every_range_is_the_one_mj_ray_returns_held_to_the_range(self):
        directions = sphere_rays(256)
        filters = [ALL_GROUPS, [1, 0, 1, 1, 1, 1]]
        for strategy in self.right:
            for max_distance in (0.5, 0.95, 1.5, 2.5, 10.0):
                for geom_groups in filters:
                    with self.subTest(strategy=strategy, max_distance=max_distance, groups=geom_groups):
                        origin = [float(value) for value in self.data.xpos[self.scanner]]
                        rotation = [
                            float(value)
                            for value in np.asarray(self.data.xmat).reshape(-1)[self.scanner * 9 : self.scanner * 9 + 9]
                        ]
                        expected = []
                        for index in range(len(directions) // 3):
                            x, y, z = directions[3 * index : 3 * index + 3]
                            direction = [
                                rotation[0] * x + rotation[1] * y + rotation[2] * z,
                                rotation[3] * x + rotation[4] * y + rotation[5] * z,
                                rotation[6] * x + rotation[7] * y + rotation[8] * z,
                            ]
                            distance = single_ray(self.model, self.data, origin, direction, geom_groups, self.scanner)
                            expected.append(distance if 0 <= distance <= max_distance else max_distance)
                        # Exact: every range the same double, not merely close.
                        self.assertEqual(
                            self.cast(strategy, directions, {"maxDistance": max_distance, "geomGroups": geom_groups}),
                            expected,
                        )


if __name__ == "__main__":
    unittest.main()
