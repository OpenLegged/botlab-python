"""The camera gimbal: its preset, its rate-limited state, the mount orientation
and how a plan node receives the angles.

Ports ``cameraGimbal.test.ts`` and the gimbal part of
``cameraObservationPose.test.ts``. The orientation vectors labelled
``three.js`` were produced by running the browser's own
``cameraGimbalFrameQuaternion`` (and ``Euler.setFromQuaternion(q, 'YXZ')``)
on these inputs in Node, so they are the browser's numbers, not ours.
"""

import math
import re
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from botlab import _host
from botlab._runtime import _observations as obs
from botlab._runtime._observations import _camera as camera
from botlab._runtime._observations import _camera_gimbal as gimbal

DEG = math.pi / 180
PAN_AXIS = {"parameter": "camera_pan", "range": [-170, 170], "maxRate": 30}
TILT_AXIS = {"parameter": "camera_tilt", "range": [-90, 45], "maxRate": 60}


def axis_config():
    return {"pan": PAN_AXIS, "tilt": TILT_AXIS, "stabilize": False}


def degrees(angles, pan, tilt):
    """Angles in radians, compared in degrees so a conversion rounding cannot fail."""
    assert angles["pan"] / DEG == pytest.approx(pan, abs=1e-10)
    assert angles["tilt"] / DEG == pytest.approx(tilt, abs=1e-10)


# ---------------------------------------------------------------------------
# readCameraGimbalConfig
# ---------------------------------------------------------------------------


def test_reads_both_stages_and_keeps_degrees_as_declared():
    config = gimbal.read_camera_gimbal_config({"pan": PAN_AXIS, "tilt": TILT_AXIS, "stabilize": True})
    assert config == {"pan": {"parameter": "camera_pan", "range": [-170.0, 170.0], "maxRate": 30.0},
                      "tilt": {"parameter": "camera_tilt", "range": [-90.0, 45.0], "maxRate": 60.0},
                      "stabilize": True}


def test_accepts_a_pan_only_or_a_tilt_only_gimbal():
    assert gimbal.read_camera_gimbal_config({"pan": PAN_AXIS, "stabilize": False}) == {
        "pan": {"parameter": "camera_pan", "range": [-170.0, 170.0], "maxRate": 30.0},
        "tilt": None, "stabilize": False,
    }
    assert gimbal.read_camera_gimbal_config({"tilt": TILT_AXIS, "stabilize": True})["pan"] is None


@pytest.mark.parametrize(
    "value, message",
    [
        ({**axis_config(), "maxRate": 1}, 'gimbal has unknown keys ["maxRate"]'),
        ({**axis_config(), "pan": {**PAN_AXIS, "speed": 1}}, 'gimbal.pan has unknown keys ["speed"]'),
        ({**axis_config(), "tilt": {**TILT_AXIS, "Pitch": 1}}, 'gimbal.tilt has unknown keys ["Pitch"]'),
    ],
)
def test_unknown_keys_at_both_levels(value, message):
    with pytest.raises(ValueError, match=message.replace('"', '\\"').replace("[", "\\[").replace("]", "\\]")):
        gimbal.read_camera_gimbal_config(value)


@pytest.mark.parametrize("field", ["parameter", "range", "maxRate"])
def test_a_stage_needs_parameter_range_and_max_rate(field):
    without = {key: value for key, value in PAN_AXIS.items() if key != field}
    with pytest.raises(ValueError, match=f"gimbal\\.pan\\.{field}"):
        gimbal.read_camera_gimbal_config({"pan": without, "stabilize": False})


@pytest.mark.parametrize(
    "value, message",
    [
        (None, "gimbal must be a mapping"),
        ([PAN_AXIS], "gimbal must be a mapping"),
        ({"pan": None, "stabilize": False}, "gimbal.pan must be a mapping"),
        ({"pan": 30, "stabilize": False}, "gimbal.pan must be a mapping"),
        ({"stabilize": True}, "gimbal needs pan or tilt"),
        ({"pan": {**PAN_AXIS, "parameter": "  "}, "stabilize": False},
         "gimbal.pan.parameter must be a non-empty string"),
        ({"pan": {**PAN_AXIS, "parameter": 1}, "stabilize": False},
         "gimbal.pan.parameter must be a non-empty string"),
        ({"pan": {**PAN_AXIS, "range": [170, -170]}, "stabilize": False},
         "gimbal.pan.range must satisfy min < max (got [170, -170])"),
        ({"tilt": {**TILT_AXIS, "range": [10, 10]}, "stabilize": False},
         "gimbal.tilt.range must satisfy min < max (got [10, 10])"),
        ({"pan": {**PAN_AXIS, "range": 170}, "stabilize": False}, "gimbal.pan.range must be [min, max]"),
        ({"pan": {**PAN_AXIS, "range": [-170]}, "stabilize": False}, "gimbal.pan.range must be [min, max]"),
        ({"pan": {**PAN_AXIS, "range": ["-170", 170]}, "stabilize": False},
         'gimbal.pan.range[0] must be a finite number (got "-170")'),
        ({"pan": {**PAN_AXIS, "range": [-170, math.nan]}, "stabilize": False},
         "gimbal.pan.range[1] must be a finite number (got NaN)"),
        ({"pan": PAN_AXIS}, "gimbal.stabilize must be a boolean (got undefined)"),
        ({"pan": PAN_AXIS, "stabilize": "true"}, 'gimbal.stabilize must be a boolean (got "true")'),
        ({"pan": PAN_AXIS, "stabilize": 1}, "gimbal.stabilize must be a boolean (got 1)"),
        ({"pan": PAN_AXIS, "stabilize": None}, "gimbal.stabilize must be a boolean (got null)"),
        ({"pan": PAN_AXIS, "tilt": {**TILT_AXIS, "parameter": "camera_pan"}, "stabilize": False},
         "gimbal.pan and gimbal.tilt must name distinct parameters"),
        ({"tilt": {"parameter": "t", "range": [-1, 1]}, "stabilize": True},
         "gimbal.tilt.maxRate must be a finite number (got undefined)"),
    ],
)
def test_malformed_gimbal_blocks(value, message):
    with pytest.raises(ValueError) as ctx:
        gimbal.read_camera_gimbal_config(value)
    assert str(ctx.value) == f"[CameraGimbal] {message}"


@pytest.mark.parametrize("max_rate", [0, -30, math.nan, math.inf, "30", None, True])
def test_max_rate_must_be_a_positive_number(max_rate):
    with pytest.raises(ValueError, match="gimbal.pan.maxRate"):
        gimbal.read_camera_gimbal_config({"pan": {**PAN_AXIS, "maxRate": max_rate}, "stabilize": False})


# ---------------------------------------------------------------------------
# CameraGimbalState
# ---------------------------------------------------------------------------


def test_starts_at_zero_and_does_not_move_on_the_first_call():
    state = gimbal.CameraGimbalState(gimbal.read_camera_gimbal_config(axis_config()))
    degrees(state.angles, 0, 0)
    degrees(state.update({"pan": 90, "tilt": -90}, 5), 0, 0)


def test_slews_each_stage_at_its_own_rate_per_second_of_simulation_time():
    state = gimbal.CameraGimbalState(gimbal.read_camera_gimbal_config(axis_config()))
    state.update({"pan": 90, "tilt": -90}, 0)
    degrees(state.update({"pan": 90, "tilt": -90}, 0.5), 15, -30)
    degrees(state.update({"pan": 90, "tilt": -90}, 1), 30, -60)
    # Tilt reaches its target at 1.5 s; pan keeps slewing.
    degrees(state.update({"pan": 90, "tilt": -90}, 2), 60, -90)


def test_reaches_the_target_exactly_and_returns_when_it_moves_back():
    state = gimbal.CameraGimbalState(gimbal.read_camera_gimbal_config(axis_config()))
    target = {"pan": 20, "tilt": 0}
    degrees(state.update(target, 0), 0, 0)
    degrees(state.update(target, 0.5), 15, 0)
    reached = state.update(target, 10)
    degrees(reached, 20, 0)
    assert state.update(target, 10.5) == reached
    assert state.update({"pan": -200, "tilt": 0}, 10.5) == reached
    # 0.5 s back towards the new target at 30 deg/s.
    degrees(state.update({"pan": -200, "tilt": 0}, 11), 5, 0)


def test_limits_the_target_and_the_travel_to_the_declared_range():
    state = gimbal.CameraGimbalState(gimbal.read_camera_gimbal_config(axis_config()))
    state.update({"pan": 400, "tilt": -400}, 0)
    reached = state.update({"pan": 400, "tilt": -400}, 100)
    degrees(reached, 170, -90)
    assert state.update({"pan": 400, "tilt": -400}, 1000) == reached
    other = gimbal.CameraGimbalState(gimbal.read_camera_gimbal_config(axis_config()))
    other.update({"pan": 0, "tilt": 0}, 0)
    degrees(other.update({"pan": 0, "tilt": 0.5}, 10), 0, 0.5)


def test_is_idempotent_for_a_repeated_simulation_time():
    state = gimbal.CameraGimbalState(gimbal.read_camera_gimbal_config(axis_config()))
    state.update({"pan": 90, "tilt": 90}, 0)
    once = state.update({"pan": 90, "tilt": 90}, 1)
    degrees(once, 30, 45)   # tilt is capped by its range at 45 degrees
    for _ in range(5):
        assert state.update({"pan": 90, "tilt": 90}, 1) == once
        assert state.angles == once
    # The repeated calls must not have consumed simulation time.
    degrees(state.update({"pan": 90, "tilt": 90}, 2), 60, 45)


def test_resets_to_zero_when_the_simulation_time_goes_backwards():
    state = gimbal.CameraGimbalState(gimbal.read_camera_gimbal_config(axis_config()))
    state.update({"pan": 90, "tilt": -90}, 0)
    degrees(state.update({"pan": 90, "tilt": -90}, 3), 90, -90)
    degrees(state.update({"pan": 90, "tilt": -90}, 0), 0, 0)
    degrees(state.update({"pan": 90, "tilt": -90}, 1), 30, -60)


def test_clamps_the_reset_position_into_a_range_that_excludes_zero():
    config = gimbal.read_camera_gimbal_config({
        "pan": {"parameter": "p", "range": [20, 80], "maxRate": 30},
        "tilt": {"parameter": "t", "range": [-60, -10], "maxRate": 30},
        "stabilize": False,
    })
    state = gimbal.CameraGimbalState(config)
    degrees(state.angles, 20, -10)
    state.update({"pan": 80, "tilt": -60}, 0)
    degrees(state.update({"pan": 80, "tilt": -60}, 10), 80, -60)
    degrees(state.update({"pan": 80, "tilt": -60}, -1), 20, -10)


def test_resets_explicitly_and_does_not_jump_on_the_next_call():
    state = gimbal.CameraGimbalState(gimbal.read_camera_gimbal_config(axis_config()))
    state.update({"pan": 90, "tilt": 0}, 0)
    degrees(state.update({"pan": 90, "tilt": 0}, 2), 60, 0)
    state.reset()
    degrees(state.angles, 0, 0)
    # Same clock value as before the reset: not "backwards", so the explicit reset is what matters.
    degrees(state.update({"pan": 90, "tilt": 0}, 2), 0, 0)
    degrees(state.update({"pan": 90, "tilt": 0}, 3), 30, 0)


def test_keeps_an_undeclared_stage_at_zero_and_ignores_its_target():
    tilt_only = gimbal.CameraGimbalState(gimbal.read_camera_gimbal_config({"tilt": TILT_AXIS, "stabilize": False}))
    tilt_only.update({"pan": 90, "tilt": 30}, 0)
    degrees(tilt_only.update({"pan": 90, "tilt": 30}, 1), 0, 30)


def test_rejects_a_non_finite_time_or_target_without_changing_state():
    state = gimbal.CameraGimbalState(gimbal.read_camera_gimbal_config(axis_config()))
    state.update({"pan": 90, "tilt": 0}, 0)
    before = state.update({"pan": 90, "tilt": 0}, 1)
    with pytest.raises(ValueError, match=r"simTime must be a finite number \(got NaN\)"):
        state.update({"pan": 0, "tilt": 0}, math.nan)
    with pytest.raises(ValueError, match="pan target must be a finite"):
        state.update({"pan": math.inf, "tilt": 0}, 2)
    assert state.angles == before
    degrees(state.update({"pan": 90, "tilt": 0}, 2), 60, 0)
    tilt_only = gimbal.CameraGimbalState(gimbal.read_camera_gimbal_config({"tilt": TILT_AXIS, "stabilize": False}))
    with pytest.raises(ValueError, match="tilt target must be a finite"):
        tilt_only.update({"pan": 0, "tilt": math.nan}, 0)


# ---------------------------------------------------------------------------
# cameraGimbalFrameQuaternion, in MuJoCo's z-up frame
# ---------------------------------------------------------------------------

IDENTITY = np.eye(3)


def directions(mount, local):
    basis = mount @ local @ camera._THREE_TO_MUJOCO
    return {"forward": -basis[:, 2], "up": basis[:, 1], "right": basis[:, 0]}


def local_from_euler(x, y, z):
    return camera._THREE_TO_MUJOCO @ (camera._rotation_x(x) @ camera._rotation_y(y) @ camera._rotation_z(z)) @ camera._THREE_TO_MUJOCO.T


def test_positive_pan_looks_left_and_positive_tilt_looks_up():
    turned = directions(
        gimbal.camera_gimbal_mount_matrix({"pan": 30 * DEG, "tilt": 0}, IDENTITY, IDENTITY, False), IDENTITY
    )
    # A right-handed turn about up by 30 degrees: three.js -X (left) is MuJoCo -Y.
    np.testing.assert_allclose(turned["forward"], [-0.5, math.cos(30 * DEG), 0], atol=1e-12)
    np.testing.assert_allclose(turned["up"], [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(turned["right"], [math.cos(30 * DEG), 0.5, 0], atol=1e-12)
    assert abs(turned["right"][2]) < 1e-12

    tilted = directions(
        gimbal.camera_gimbal_mount_matrix({"pan": 0, "tilt": 20 * DEG}, IDENTITY, IDENTITY, False), IDENTITY
    )
    np.testing.assert_allclose(tilted["forward"], [0, math.cos(20 * DEG), math.sin(20 * DEG)], atol=1e-12)
    np.testing.assert_allclose(tilted["right"], [1, 0, 0], atol=1e-12)


def test_negative_pan_looks_right_and_negative_tilt_looks_down():
    moved = directions(
        gimbal.camera_gimbal_mount_matrix({"pan": -30 * DEG, "tilt": -20 * DEG}, IDENTITY, IDENTITY, False),
        IDENTITY,
    )
    np.testing.assert_allclose(
        moved["forward"],
        [math.cos(20 * DEG) * 0.5, math.cos(20 * DEG) * math.cos(30 * DEG), -math.sin(20 * DEG)],
        atol=1e-12,
    )


def test_zero_angles_reproduce_the_base_orientation():
    base = _quat_to_matrix([math.cos(0.55), 0, math.sin(0.55), 0])  # a turn about the MuJoCo y axis
    zero = gimbal.camera_gimbal_mount_matrix({"pan": 0, "tilt": 0}, base, local_from_euler(0, -90, 0), False)
    np.testing.assert_allclose(zero, base, atol=1e-12)


def _quat_to_matrix(quat):
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, np.asarray(quat, dtype=np.float64))
    return rot.reshape(3, 3)


# (base quaternion wxyz, camera euler XYZ degrees, pan, tilt, stabilize) -> forward, up, right.
# Produced by the browser's cameraGimbalFrameQuaternion in three.js (Node), converted to z-up.
THREE_JS_MOUNT_VECTORS = [
    (
        [-0.719503266303128, 0.22194429087885034, 0.5848553736093088, -0.30166201863298925],
        [2.822858302, 31.458538386, -113.522276212], 0.071451834250833013, 0.38964816065040564, False,
        [-0.100807969607, 0.518315327979, -0.849227280559],
        [0.440540362732, 0.788589570502, 0.429011279688],
        [0.892054898573, -0.330871138176, -0.307834936052],
    ),
    (
        [0.351176810697426, 0.23584265217198716, 0.7630099030093102, 0.4887422418357047],
        [69.637853715, -164.923078907, 173.589631488], 2.788546686753401, 0.46176760060152144, False,
        [-0.534538276476, -0.772660594197, 0.342438953912],
        [0.28367459639, -0.545708807256, -0.788498967055],
        [0.796114033506, -0.324341646814, 0.510886427494],
    ),
    (
        [0.24403065745360347, 0.37147113613324767, -0.8815949360132799, -0.15889808695631616],
        [-111.525025393, -92.900515081, -169.170267879], -0.21639323266029287, -0.17840665003002965, False,
        [-0.549671418332, -0.76738528109, 0.330122950181],
        [0.20297598605, -0.506019377708, -0.838298955308],
        [0.810346889274, -0.39378194442, 0.433905173157],
    ),
    (
        [-0.6913431814227708, -0.08347417828487436, -0.7176876901921805, 0.0010229401350655518],
        [-15.361242624, -79.861356121, 179.156232167], 2.974149849937195, 1.0206466484785857, False,
        [-0.802982708995, 0.247822245313, 0.542035887911],
        [-0.473067420475, 0.288171079669, -0.832565099273],
        [-0.362527219309, -0.924954898128, -0.11415976388],
    ),
    (
        [-0.35257664027529406, 0.8108785714395114, -0.11342747970127173, 0.4531002780412086],
        [95.863639108, -35.856070229, 124.770103877], -0.68091880976439301, 1.3741271499594405, False,
        [0.593905998528, -0.147797217606, -0.790842365697],
        [-0.723281385862, -0.528567850913, -0.444387290375],
        [-0.35233464459, 0.835925839683, -0.420818593663],
    ),
    (
        [0.5200604682438016, 0.0017806630585978154, 0.7219446763746583, -0.4564316190442983],
        [172.929218823, -36.927220291, -153.70619622], 0.77672947340414478, 0.83553257602995235, True,
        [0.685993209976, -0.192902568895, 0.70157103331],
        [-0.283451077098, 0.817191238467, 0.501850542158],
        [-0.670125960367, -0.543127129396, 0.505909199912],
    ),
    (
        [1, 0, 0, 0], [0, -90, 0], 0.52359877559829882, 0, False,
        [0.866025403784, 0.5, 0], [0, 0, 1], [0.5, -0.866025403784, 0],
    ),
    (
        [1, 0, 0, 0], [0, -90, 0], 0, 0.3490658503988659, False,
        [0.939692620786, 0.0, 0.342020143326], [-0.342020143326, -0.0, 0.939692620786], [0.0, -1.0, -0.0],
    ),
]


@pytest.mark.parametrize("vector", THREE_JS_MOUNT_VECTORS, ids=range(len(THREE_JS_MOUNT_VECTORS)))
def test_mount_orientation_matches_the_browser_quaternion_math(vector):
    base_quat, euler, pan, tilt, stabilize, forward, up, right = vector
    mount = gimbal.camera_gimbal_mount_matrix(
        {"pan": pan, "tilt": tilt}, _quat_to_matrix(base_quat), local_from_euler(*euler), stabilize
    )
    moved = directions(mount, local_from_euler(*euler))
    np.testing.assert_allclose(moved["forward"], forward, atol=1e-9)
    np.testing.assert_allclose(moved["up"], up, atol=1e-9)
    np.testing.assert_allclose(moved["right"], right, atol=1e-9)


# Quaternions (wxyz) -> the yaw three.js reads off them with Euler order 'YXZ', in degrees.
THREE_JS_YAW_VECTORS = [
    ([-0.4063002618630706, -0.395725706846721, 0.230739533054577, -0.790620345068617], 124.325058643),
    ([-0.0568386374741977, -0.8943292314896331, 0.4364349997503468, 0.0804306284083006], 128.450697679),
    ([0.8877755538896028, -0.3300123014704516, 0.2606381640594005, -0.1871208011684687], -12.6788508693),
    ([-0.4897642329464875, 0.0963999233122956, -0.8339601875242126, -0.2352625268424668], 24.1955060064),
    ([0.2983704054116805, 0.0246411812107265, -0.1757373288102836, 0.9378082451256419], 143.219350963),
    ([0.0723467657205391, -0.729826475995737, 0.1984450843908048, -0.650183673208231], 167.880081508),
]


@pytest.mark.parametrize("quat, yaw", THREE_JS_YAW_VECTORS)
def test_yaw_only_frame_is_the_yaw_three_js_reads_off_the_orientation(quat, yaw):
    matrix = camera._yaw_matrix(quat)
    np.testing.assert_allclose(matrix[2], [0, 0, 1], atol=1e-12)
    assert math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])) == pytest.approx(yaw, abs=1e-7)


def test_yaw_only_frame_is_the_yxz_yaw_even_for_a_rolled_and_pitched_body():
    # Turned 20 and 30 degrees about two body axes and headed 90 degrees: three.js
    # reads 101.170230180 degrees off this quaternion with Euler order 'YXZ' (it
    # undoes the body's roll first, so it is not simply the forward-axis heading).
    quat = np.array([0.64085638, 0.29883624, 0.06162842, 0.70441603])
    yaw_only = camera._yaw_matrix(quat)
    yaw = math.radians(101.170230180)
    np.testing.assert_allclose(
        yaw_only, [[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]],
        atol=1e-8,
    )


def test_stabilize_keeps_only_the_world_yaw_of_the_base():
    half = math.radians(30) / 2
    base = _quat_to_matrix([math.cos(half), math.sin(half), 0, 0])  # pitched 30 degrees, level heading
    stabilized = directions(
        gimbal.camera_gimbal_mount_matrix({"pan": 0, "tilt": 0}, base, IDENTITY, True), IDENTITY
    )
    np.testing.assert_allclose(stabilized["up"], [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(stabilized["forward"], [0, 1, 0], atol=1e-12)
    following = directions(
        gimbal.camera_gimbal_mount_matrix({"pan": 0, "tilt": 0}, base, IDENTITY, False), IDENTITY
    )
    np.testing.assert_allclose(following["forward"], [0, math.cos(30 * DEG), math.sin(30 * DEG)], atol=1e-12)
    assert following["up"][2] < 0.9


def test_rejects_a_camera_whose_right_axis_is_the_up_axis():
    rolled = local_from_euler(0, 0, 90)
    with pytest.raises(ValueError, match="right axis must not be parallel to the up axis"):
        gimbal.camera_gimbal_mount_matrix({"pan": 0, "tilt": 0}, IDENTITY, rolled, False)


def test_mount_does_not_modify_its_inputs():
    base = _quat_to_matrix([math.cos(0.3), math.sin(0.3), 0, 0])
    local = local_from_euler(0, -90, 0)
    base_before, local_before = base.copy(), local.copy()
    gimbal.camera_gimbal_mount_matrix({"pan": 0.4, "tilt": -0.2}, base, local, True)
    np.testing.assert_array_equal(base, base_before)
    np.testing.assert_array_equal(local, local_before)


# ---------------------------------------------------------------------------
# the pose resolver with a gimbal (cameraObservationPose.ts)
# ---------------------------------------------------------------------------

POSE_XML = """
<mujoco>
  <worldbody>
    <body name="torso_link" pos="1 0 0">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.fixture()
def pose_model():
    model = mujoco.MjModel.from_xml_string(POSE_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def pitched(model, data, degrees_):
    half = math.radians(degrees_) / 2
    data.qpos[3:7] = [math.cos(half), math.sin(half), 0, 0]   # a turn about the MuJoCo x axis
    mujoco.mj_forward(model, data)
    return model, data


MOUNTED = {
    "outputMode": "rgb", "target": "torso_link", "width": 1, "height": 1,
    "cameraOffset": [1, 0, 0], "cameraOffsetFrame": "body", "cameraEulerDeg": [0, 0, 0],
    "gimbal": {"pan": PAN_AXIS, "stabilize": False},
}
ZERO = {"pan": 0.0, "tilt": 0.0}


def test_the_camera_turns_on_its_mount_while_the_offset_stays_fixed_to_the_base(pose_model):
    model, data = pose_model
    # The body sits at x = 1 and the offset is one metre further along the base's x.
    position, forward, _up = camera._camera_pose(model, data, MOUNTED, {"pan": math.pi / 2, "tilt": 0})
    np.testing.assert_allclose(position, [2, 0, 0], atol=1e-12)
    # Positive pan is a right-handed turn about up: the camera looks left, towards -X.
    np.testing.assert_allclose(forward, [-1, 0, 0], atol=1e-12)


def test_it_tilts_about_the_camera_right_axis_then_pans_about_the_base_up_axis(pose_model):
    model, data = pose_model
    position, forward, up = camera._camera_pose(model, data, MOUNTED, {"pan": 0, "tilt": math.pi / 2})
    np.testing.assert_allclose(forward, [0, 0, 1], atol=1e-12)      # straight up

    position, forward, up = camera._camera_pose(model, data, MOUNTED, {"pan": math.pi / 2, "tilt": math.pi / 4})
    # Panned left by 90 degrees, so the tilted forward points along -X and up.
    np.testing.assert_allclose(forward, [-math.sqrt(0.5), 0, math.sqrt(0.5)], atol=1e-12)

    # A camera looking along the target's +X tilts about that target's +Z, not about its +X.
    sideways = dict(MOUNTED, cameraEulerDeg=[0, -90, 0])
    position, forward, up = camera._camera_pose(model, data, sideways, {"pan": 0, "tilt": math.pi / 2})
    np.testing.assert_allclose(forward, [0, 0, 1], atol=1e-12)
    position, forward, up = camera._camera_pose(model, data, sideways, {"pan": math.pi / 2, "tilt": 0})
    np.testing.assert_allclose(forward, [0, 1, 0], atol=1e-12)      # left of +X is +Y here


def test_stabilize_keeps_only_the_world_yaw_of_the_base_in_the_pose(pose_model):
    model, data = pose_model
    model, data = pitched(model, data, 30)
    stabilize = {"pan": PAN_AXIS, "stabilize": True}
    following = dict(MOUNTED, cameraOffset=[0, 1, 0])
    position, forward, _up = camera._camera_pose(model, data, following, ZERO)
    # Following the body: the offset turns with the pitch and the camera looks 30 degrees up.
    np.testing.assert_allclose(position, [1, math.cos(math.radians(30)), 0.5], atol=1e-6)
    np.testing.assert_allclose(forward, [0, math.cos(math.radians(30)), 0.5], atol=1e-6)

    position, forward, _up = camera._camera_pose(
        model, data, dict(MOUNTED, gimbal=stabilize, cameraOffset=[0, 1, 0]), ZERO
    )
    # Stabilized: the mount is the yaw-only base (level, heading +X), so neither
    # the offset nor the camera pitches: the offset stays one metre along +Y.
    np.testing.assert_allclose(position, [1, 1, 0], atol=1e-12)
    np.testing.assert_allclose(forward, [0, 1, 0], atol=1e-12)


def test_without_a_gimbal_or_at_zero_angles_it_is_the_historical_camera(pose_model):
    model, data = pose_model
    config = dict(MOUNTED, cameraOffset=[0.2, 0.1, 0.3], cameraEulerDeg=[10, -80, 5])
    plain = camera._camera_pose(model, data, {key: value for key, value in config.items() if key != "gimbal"})
    resting = camera._camera_pose(model, data, config, ZERO)
    unnamed = camera._camera_pose(model, data, config)
    for left, right in zip(plain, resting, strict=True):
        np.testing.assert_array_equal(left, right)
    for left, right in zip(plain, unnamed, strict=True):
        np.testing.assert_array_equal(left, right)


def test_a_gimbal_camera_needs_a_horizontal_right_axis(pose_model):
    model, data = pose_model
    with pytest.raises(ValueError, match="right axis must not be parallel to the up axis"):
        camera._camera_pose(model, data, dict(MOUNTED, cameraEulerDeg=[0, 0, 90]), {"pan": 0.1, "tilt": 0})


# ---------------------------------------------------------------------------
# the node: slots, the targets of this control step, reset
# ---------------------------------------------------------------------------


class _View:
    def __init__(self):
        for name in ("pos", "forward", "up"):
            setattr(self, name, np.zeros(3))
        for name in ("frustum_near", "frustum_far", "frustum_bottom", "frustum_top", "frustum_center", "frustum_width"):
            setattr(self, name, 0.0)
        self.orthographic = 0


class _LabelRenderer:
    """Enough of a renderer for a semantic camera: a label pass that returns geom ids."""

    def __init__(self, model, width, height):
        self.scene = SimpleNamespace(camera=[_View(), _View()])
        self.mode = "rgb"

    def update_scene(self, data, camera=None, scene_option=None):
        self.option = scene_option

    def enable_depth_rendering(self):
        self.mode = "depth"

    def disable_depth_rendering(self):
        self.mode = "rgb"

    def enable_segmentation_rendering(self):
        self.mode = "label"

    def disable_segmentation_rendering(self):
        self.mode = "rgb"

    def render(self):
        if self.mode == "label":
            ids = np.zeros((4, 4, 2), dtype=np.int32)
            ids[..., 1] = mujoco.mjtObj.mjOBJ_GEOM.value
            return ids
        return np.zeros((4, 4, 3), dtype=np.uint8)

    def close(self):
        pass


SEMANTIC = {"outputMode": "semantic", "semanticClasses": [{"id": 5, "name": "floor", "geoms": ["floor"]}]}
GIMBAL = {
    "pan": {"parameter": "camera_pan", "range": [-170, 170], "maxRate": 120},
    "tilt": {"parameter": "camera_tilt", "range": [-30, 60], "maxRate": 90},
    "stabilize": True,
}
FLAT_XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <body name="base" pos="0 0 0.4">
      <freejoint/>
      <geom name="base_body" type="box" size="0.2 0.15 0.03"/>
      <body name="probe"><geom name="probe_body" type="box" size="0.15 0.1 0.06"/></body>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.fixture()
def flat():
    model = mujoco.MjModel.from_xml_string(FLAT_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    yield model, data
    obs.dispose_camera_renderers()


def frames_of(flat, spec, parameters, sim_time, **extra):
    model, data = flat
    renderer = _LabelRenderer(model, 4, 4)
    original = camera._create_renderer
    camera._create_renderer = lambda m, w, h: renderer
    try:
        return obs.camera_frames(model, data, dict(spec, **extra), parameters=parameters, sim_time=sim_time), renderer
    finally:
        camera._create_renderer = original


def test_processor_allocates_the_gimbal_slot_after_the_channels():
    state = _host.project_state()
    state.reset(None)
    _host.begin_project_declaration({})
    _host.declareResource("sensor", "cam-gimbal", "robot.xml", None, None,
                          dict(SEMANTIC, target="probe", width=8, height=6, gimbal=GIMBAL))
    _host.declareResource("sensor", "cam-plain", "robot.xml", None, None,
                          dict(SEMANTIC, target="probe", width=8, height=6))
    try:
        def buffers(config):
            processor = obs.ObservationProcessor()
            processor.init(dict(config, nodeType="obs-camera", nodeId="node"), [])
            return [len(buffer) for buffer in processor.output_buffers]

        assert buffers({"outputMode": "semantic", "width": 8, "height": 6}) == [48]
        assert buffers({"outputMode": "thermal", "width": 8, "height": 6}) == [48]
        assert buffers({"outputMode": "rgbd", "width": 8, "height": 6}) == [144, 48]
        assert buffers({"outputMode": "depth", "width": 8, "height": 6, "includeAgeSteps": True}) == [48, 1]
        # The angles are a slot of one camera node, after every image channel.
        assert buffers({
            "resourceId": "cam-gimbal", "outputMode": "rgbd", "width": 8, "height": 6,
            "includeGimbalAngles": True,
        }) == [144, 48, 2]
        assert buffers({
            "resourceId": "cam-gimbal", "outputMode": "depth", "width": 8, "height": 6,
            "includeAgeSteps": True, "includeGimbalAngles": True,
        }) == [48, 1, 2]
    finally:
        _host.end_project_declaration()


def test_node_publishes_the_angles_of_the_frame_in_radians(flat):
    spec = dict(SEMANTIC, target="probe", width=4, height=4, gimbal=GIMBAL)
    def parameters(name):
        return {"camera_pan": 90.0, "camera_tilt": -20.0}.get(name)

    frames, _renderer = frames_of(flat, spec, parameters, 0.0, nodeId="cam", includeGimbalAngles=True)
    # The first call only records the time: the stages start at their zero position.
    assert [frame.shape for frame in frames] == [(16,), (2,)]
    np.testing.assert_allclose(frames[1], [0, 0], atol=1e-12)
    # The fake label pass hits geom 0 (the floor) everywhere: class 5, unnormalised.
    np.testing.assert_array_equal(frames[0], np.full(16, 5.0))
    assert frames[0].dtype == np.float32

    frames, _renderer = frames_of(flat, spec, parameters, 1.0, nodeId="cam", includeGimbalAngles=True)
    # One second at 120 and 90 degrees per second reaches both targets.
    np.testing.assert_allclose(frames[1], [math.pi / 2, -math.radians(20)], atol=1e-6)
    assert frames[1].dtype == np.float32


def test_gimbal_targets_come_from_the_parameters_of_the_control_step(flat):
    spec = dict(SEMANTIC, target="probe", width=4, height=4, gimbal=GIMBAL)
    values = {"camera_pan": 10.0, "camera_tilt": 0.0}
    frames_of(flat, spec, values.get, 0.0, nodeId="cam", includeGimbalAngles=True)
    frames, _renderer = frames_of(flat, spec, values.get, 0.5, nodeId="cam", includeGimbalAngles=True)
    np.testing.assert_allclose(frames[1], [math.radians(10), 0], atol=1e-12)   # reached within 0.5 s


def test_gimbal_without_a_value_this_control_step_fails(flat):
    spec = dict(SEMANTIC, target="probe", width=4, height=4, gimbal=GIMBAL)
    with pytest.raises(ValueError, match=(
        'gimbal.pan reads parameter "camera_pan", which has no value this control step'
    )):
        frames_of(flat, spec, lambda name: None, 0.0, nodeId="cam")
    with pytest.raises(ValueError, match="needs the project parameter getter"):
        frames_of(flat, spec, None, 0.0, nodeId="cam")


def test_asking_for_gimbal_angles_from_a_camera_without_a_gimbal_fails(flat):
    # A sensor resource whose preset has no gimbal, as a plan node would reference it.
    state = _host.project_state()
    state.reset(None)
    _host.begin_project_declaration({})
    _host.declareResource("sensor", "cam-plain", "robot.xml", None, None,
                          dict(SEMANTIC, target="probe", width=4, height=4))
    try:
        message = ('Camera node "cam" asks for gimbal angles, but sensor "cam-plain" has no '
                   "gimbal in its preset")
        with pytest.raises(ValueError, match=re.escape(message)):
            frames_of(flat, {}, lambda name: None, 0.0, nodeId="cam",
                      includeGimbalAngles=True, resourceId="cam-plain")
        with pytest.raises(ValueError, match=re.escape(message)):
            obs.ObservationProcessor().init({
                "nodeType": "obs-camera", "resourceId": "cam-plain", "includeGimbalAngles": True,
                "nodeId": "cam",
            }, [])
    finally:
        _host.end_project_declaration()


def test_reset_puts_the_gimbal_back_and_a_new_preset_starts_over(flat):
    spec = dict(SEMANTIC, target="probe", width=4, height=4, gimbal=GIMBAL)
    parameters = {"camera_pan": 60.0, "camera_tilt": 30.0}.get
    frames_of(flat, spec, parameters, 0.0, nodeId="cam", includeGimbalAngles=True)
    frames, _renderer = frames_of(flat, spec, parameters, 1.0, nodeId="cam", includeGimbalAngles=True)
    np.testing.assert_allclose(frames[1], [math.radians(60), math.radians(30)], atol=1e-12)
    obs.reset_camera_observation_state("cam")
    frames, _renderer = frames_of(flat, spec, parameters, 1.5, nodeId="cam", includeGimbalAngles=True)
    # After the reset the next call only records the time again.
    np.testing.assert_allclose(frames[1], [0, 0], atol=1e-12)
    other = dict(spec, gimbal={**GIMBAL, "stabilize": False})
    frames_of(flat, other, parameters, 2.0, nodeId="cam", includeGimbalAngles=True)
    frames, _renderer = frames_of(flat, spec, parameters, 2.5, nodeId="cam", includeGimbalAngles=True)
    np.testing.assert_allclose(frames[1], [0, 0], atol=1e-12)   # back on the first preset: a fresh state


# ---------------------------------------------------------------------------
# registration: every stage names a declared parameter
# ---------------------------------------------------------------------------


def declared(*sensor_configs, parameters=None):
    state = _host.project_state()
    state.reset(None)
    _host.begin_project_declaration({})
    _host.declareResource("robot", "Robot", "robot.xml", None, None,
                          {"actionDimension": 1, "jointQposOffset": 0, "jointQvelOffset": 0})
    _host.declareProject("Gimbal", 50, 200, parameters or {})
    for index, config in enumerate(sensor_configs):
        _host.declareResource("sensor", f"Camera{index}", "robot.xml", None, None, config)
    return _host.ACTIVE


def camera_gimbal(parameter):
    return {"gimbal": {"pan": {"parameter": parameter, "range": [-170, 170], "maxRate": 120}, "stabilize": True}}


@pytest.mark.parametrize("register", ["policy", "reset", "step"])
def test_registration_refuses_a_gimbal_that_reads_an_undeclared_parameter(register):
    session = declared(camera_gimbal("camera_pan"), parameters={"tilt": {"default": 0.0}})
    with pytest.raises(_host.BotLabError, match=(
        r'\[botlab\] Camera "Camera0" gimbal.pan reads parameter "camera_pan", '
        r"which the project does not declare"
    )):
        if register == "policy":
            _host.registerPolicyController({"nodes": [], "edges": []})
        elif register == "reset":
            _host.registerReset(lambda: None)
        else:
            _host.registerStep(lambda: None, ["Robot"])
    # The rejected registration left nothing behind.
    assert session.policy_controller_plan is None
    assert session.has_custom_controller is False
    _host.end_project_declaration()


def test_registration_accepts_declared_parameters_and_leaves_malformed_gimbals_to_the_camera():
    declared(
        camera_gimbal("camera_pan"),
        {"gimbal": "not a mapping"},
        {"gimbal": {"tilt": "still not a stage", "stabilize": True}},
        parameters={"camera_pan": {"default": 0.0, "range": [-170.0, 170.0]}},
    )
    _host.registerPolicyController({"nodes": [], "edges": []})
    _host.end_project_declaration()
    session = declared(camera_gimbal("camera_pan"), parameters={"camera_pan": {"default": 0.0}})
    _host.registerStep(lambda: None, ["Robot"])
    assert session.has_custom_controller is True
    _host.end_project_declaration()
    session = declared(camera_gimbal("camera_pan"), parameters={"camera_pan": {"default": 0.0}})
    _host.registerReset(lambda: None)
    assert session.has_custom_controller is True
    _host.end_project_declaration()


def test_the_assertion_takes_resources_and_parameters_like_the_browser():
    resources = [{"id": "Robot", "kind": "robot", "config": camera_gimbal("pan")}]
    _host.assert_camera_gimbal_parameters(resources, {"pan": {}})        # robots are not cameras
    _host.assert_camera_gimbal_parameters(
        [{"id": "Cam", "kind": "sensor", "config": camera_gimbal("pan")}], {"pan": {}}
    )
    with pytest.raises(_host.BotLabError):
        _host.assert_camera_gimbal_parameters(
            [{"id": "Cam", "kind": "sensor", "config": camera_gimbal("pan")}], {}
        )
