"""obs-commands nodes without physical input run in the observation program with the bits
``fill_observation`` computes: the parameter baseline, the key mappings (values, one-hot, any or
all keys, root ranges, gamepad buttons), the pose tracking and its state across steps, the
injected vectors and the page's touch buttons (left to ``fill_observation`` for that step), the
readback, and a configuration refused at the same step by both."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from botlab._runtime import _observe
from botlab._runtime._command_input import _readback, set_gamepads, set_pressed_keys, set_touch
from botlab._runtime._observations import ObservationProcessor, fill_observation
from botlab._runtime._observations._commands import (
    _INJECTED_COMMANDS,
    _pose_velocity_state_by_node,
    clear_injected_commands,
    clear_pose_velocity_states,
)

pytest.importorskip("mujoco")
if _observe.kernel() is None:
    pytest.skip("the observation program needs Numba", allow_module_level=True)

MJCF = """<mujoco>
  <worldbody>
    <body name="base" pos="0 0 1">
      <freejoint/>
      <geom type="sphere" size="0.1"/>
      <body name="leg" pos="0 0 -0.1"><joint name="h1" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.03"/></body>
    </body>
  </worldbody>
  <actuator><position joint="h1"/></actuator>
</mujoco>"""


@pytest.fixture
def model():
    global MODEL
    import mujoco

    clear_pose_velocity_states()
    clear_injected_commands()
    set_pressed_keys(())
    set_gamepads(())
    set_touch(False, ())
    MODEL = mujoco.MjModel.from_xml_string(MJCF)
    yield MODEL
    clear_pose_velocity_states()
    clear_injected_commands()
    set_pressed_keys(())
    set_gamepads(())
    set_touch(False, ())


def make(config, dim, node="commands"):
    processor = ObservationProcessor()
    processor.init({"dim": dim})
    return {"type": "obs-commands", "nodeId": node, "data": config, "processor": processor,
            "qposOffset": 0, "qvelOffset": 0}


def yaw_quaternion(yaw):
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def pose(x, y, yaw):
    return np.array([x, y, 1.0, *yaw_quaternion(yaw), 0.3])


def context(qpos, parameters, now):
    return {"model": MODEL, "data": SimpleNamespace(qpos=qpos, qvel=np.zeros(MODEL.nv), ctrl=np.zeros(MODEL.nu), time=now),
            "parameters": parameters, "now_seconds": now, "last_action": None}


MODEL = None


def both(model, config, dim, steps, parameters, qposes, now=0.02):
    """Run ``fill_observation`` and the program over the same steps: their float32 bits."""
    old, new = make(config, dim, "cmd-old"), make(config, dim, "cmd")
    runner = _observe.ObservationRunner(model)
    program = runner.program([new], ())
    assert program.written == {0}, "the node is the program's"
    old_bits, new_bits = [], []
    bindings = [new]  # one list, as a filler owns one: the program is kept across steps
    for qpos in qposes:
        fill_observation(old, context(qpos, parameters, now))
        runner.fill(bindings, context(qpos, parameters, now))
        old_bits.append(old["processor"].output_buffers[0].tobytes())
        new_bits.append(new["processor"].output_buffers[0].tobytes())
    return old_bits, new_bits, new


def test_the_parameter_baseline_and_its_rounding(model):
    values = {"speed": 0.1, "yaw": -1e-9, "big": 3.0 + 1e-7, "extra": 7.0}
    config = {"dim": 3, "parameterNames": ["speed", "yaw", ""], "cmdMin": [0.0, 0.0, 0.0]}
    old_bits, new_bits, _new = both(model, config, 3, 1, values.__getitem__, [pose(0, 0, 0)])
    assert old_bits == new_bits == [np.array([0.1, -1e-9, 0.0], np.float32).tobytes()]
    assert _readback["cmd"] == {"speed": float(np.float32(0.1)), "yaw": float(np.float32(-1e-9))}
    assert _readback["cmd-old"] == _readback["cmd"]
    config = {"dim": 2, "parameterNames": ["", "", "extra"], "cmdMin": [0.25, -0.5, 9.0]}
    old_bits, new_bits, _new = both(model, config, 2, 1, values.__getitem__, [pose(0, 0, 0)])
    assert old_bits == new_bits == [np.array([0.25, -0.5], np.float32).tobytes()]
    # More places than parameters: the rest is zero, as vector_from leaves it.
    config = {"dim": 4, "parameterNames": ["speed"]}
    old_bits, new_bits, _new = both(model, config, 4, 1, values.__getitem__, [pose(0, 0, 0)])
    assert old_bits == new_bits == [np.array([0.1, 0, 0, 0], np.float32).tobytes()]


MAPPINGS = [
    {"key": "KeyW", "values": [1.0, 0.0, 0.0]},
    {"keys": ["KeyQ", "KeyW"], "values": [0.5, 1.0, 0.0]},
    {"anyKeys": ["KeyE", "KeyD"], "values": [0.0, -1.0, 0.0]},
    {"key": "Space", "index": 2, "value": -0.75},
    {"key": "ArrowUp", "values": 2.0},
]


def test_key_mappings_pick_the_first_active_one_bit_for_bit(model):
    config = {"dim": 3, "parameterNames": ["", "", ""], "cmdMin": [0.0, 0.0, 0.0], "commandEncoding": "mapped",
              "commandMappings": MAPPINGS}
    presses = [(), ("KeyA",), ("KeyW",), ("KeyW", "KeyQ"), ("KeyQ", "KeyW"), ("KeyE",), ("KeyD", "KeyW"),
               ("Space",), ("Space", "KeyW"), ("ArrowUp",), ("KeyE", "Space")]
    old_bits, new_bits, new = [], [], None
    for pressed in presses:
        set_pressed_keys(pressed)
        a, b, new = both(model, config, 3, 1, lambda name: 0.0, [pose(0, 0, 0)])
        old_bits += a
        new_bits += b
    assert old_bits == new_bits
    assert np.frombuffer(new_bits[presses.index(("ArrowUp",))], np.float32).tolist() == [2.0, 0.0, 0.0]
    assert np.frombuffer(new_bits[presses.index(("KeyE", "Space"))], np.float32).tolist() == [0, -1, 0]
    assert np.frombuffer(new_bits[presses.index(("Space",))], np.float32).tolist() == [0, 0, -0.75]


def test_root_ranges_and_gamepad_buttons_gate_a_mapping(model):
    config = {"dim": 1, "parameterNames": ["v"], "commandEncoding": "mapped", "commandMappings": [
        {"key": "KeyW", "values": [7.0], "rootXRange": [1.0, 2.0]},
        {"key": "KeyW", "values": [8.0], "rootXRanges": [[2.0, 3.0], [4.0, 5.0]]},
        {"button": "A", "values": [9.0]},
    ]}
    old_bits, new_bits = [], []
    for pressed, x, pads in [(("KeyW",), 1.5, ()), (("KeyW",), 2.5, ()), (("KeyW",), 3.5, ()), (("KeyW",), 5.0, ()),
                             ((), 0.0, ({"connected": True, "id": "p", "index": 0, "axes": [0.0],
                                         "buttons": [{"pressed": True, "value": 1.0}]},))]:
        set_pressed_keys(pressed)
        set_gamepads(pads)
        a, b, _new = both(model, config, 1, 1, {"v": 0.5}.__getitem__, [pose(x, 0, 0)])
        old_bits += a
        new_bits += b
    assert old_bits == new_bits
    assert [np.frombuffer(bits, np.float32)[0] for bits in new_bits] == [7.0, 8.0, 0.5, 8.0, 9.0]


def test_pose_tracking_keeps_its_state_and_follows_a_reset(model):
    config = {"dim": 3, "parameterNames": ["vx", "", "yaw"], "cmdMin": [0.0, -0.3, -1.0],
              "cmdMax": [0.5, 0.3, 1.0], "poseVelocityCommand": True, "yawMinForwardVelocity": 0.1,
              "targetLookahead": 1.5, "velocityControlStiffness": 1.2, "headingControlStiffness": 0.8,
              "targetDisThreshold": 0.2}
    rng = np.random.default_rng(5)
    parameters = {"vx": 0.4, "yaw": 0.0}
    poses = [pose(x, y, yaw) for x, y, yaw in zip(rng.uniform(-2, 4, 60), rng.uniform(-1, 1, 60), rng.uniform(-1, 1, 60))]
    poses[20] = pose(0.0, 0.0, 0.3)
    poses[40] = poses[41] = poses[42] = poses[43] = pose(0.0, 0.0, 0.0)  # no forward: the state restarts
    old, new = make(config, 3, "cmd-old"), make(config, 3, "cmd")
    runner = _observe.ObservationRunner(model)
    old_bits, new_bits = [], []
    bindings = [new]
    for index, qpos in enumerate(poses):
        parameters["yaw"] = 0.3 if index % 7 == 0 else 0.0  # yaw alone: the forward assist
        fill_observation(old, context(qpos, parameters.__getitem__, 0.02))
        runner.fill(bindings, context(qpos, parameters.__getitem__, 0.02))
        old_bits.append(old["processor"].output_buffers[0].tobytes())
        new_bits.append(new["processor"].output_buffers[0].tobytes())
        if index == 30:  # the waypoint restarts from the pose it is at, for both
            assert _pose_velocity_state_by_node["cmd-old"]["wasForwardActive"]
            clear_pose_velocity_states()
    assert old_bits == new_bits
    assert len({bits for bits in new_bits}) > 20


def test_an_injected_vector_and_the_touch_buttons_go_through_fill_observation(model):
    config = {"dim": 3, "parameterNames": ["v", "", ""], "cmdMin": [0.0, 0.0, 0.0], "commandEncoding": "mapped",
              "commandMappings": [{"key": "KeyW", "values": [1.0, 0.0, 0.0]}]}
    plain = {"dim": 3, "parameterNames": ["v", "", ""], "cmdMin": [0.0, 0.0, 0.0]}
    # What fill_observation answers: an injected vector covers a mapped node (only a mapped one,
    # as ``set_injected_command`` says); the page's touch buttons override a node that is not
    # mapped. The twin goes through fill_observation alone: the same bits.
    for data, injected, touch in ((config, (0.3, 0.2, 0.1), False), (plain, (0.3, 0.2, 0.1), False),
                                  (plain, None, True), (config, None, True)):
        new, twin = make(data, 3, "cmd"), make(data, 3, "twin")
        bindings = [new]
        runner = _observe.ObservationRunner(model)
        runner.fill(bindings, context(pose(0, 0, 0), {"v": 0.4}.__getitem__, 0.02))
        if injected is not None:
            _INJECTED_COMMANDS["cmd"] = _INJECTED_COMMANDS["twin"] = tuple(injected)
        if touch:
            set_touch(True, ("accelerator",))
        ctx = context(pose(0, 0, 0), {"v": 0.4}.__getitem__, 0.02)
        runner.fill(bindings, ctx)
        fill_observation(twin, ctx)
        view = new["processor"].output_buffers[0]
        program = runner._program
        assert view.base is program.values  # the program's buffer again
        assert view.tobytes() == twin["processor"].output_buffers[0].tobytes()
        assert program.skipped == ((0,) if (injected is not None and data is config) or (touch and data is plain) else ())
        _INJECTED_COMMANDS.pop("cmd", None)
        _INJECTED_COMMANDS.pop("twin", None)
        set_touch(False, ())
        runner.fill(bindings, ctx)
        assert program.skipped == () and not program.rowflags.any()
    set_pressed_keys(("KeyW",))
    _INJECTED_COMMANDS["cmd"] = (1.0, 0.0, float("nan"))
    with pytest.raises(ValueError, match="finite"):
        runner.fill(bindings, ctx)
    _INJECTED_COMMANDS.pop("cmd", None)
    set_pressed_keys(())


def test_a_refused_mapping_fails_the_step_that_first_reads_it(model):
    config = {"dim": 2, "parameterNames": ["", ""], "cmdMin": [0.0, 0.0], "commandEncoding": "mapped", "commandMappings": [
        {"key": "KeyW", "values": [1.0, 0.0]},
        {"key": "nonsense", "values": [0.0, 1.0]},
    ]}
    old, new = make(config, 2, "cmd-old"), make(config, 2, "cmd")
    runner = _observe.ObservationRunner(model)
    bindings = [new]
    set_pressed_keys(("KeyW",))
    runner.fill(bindings, context(pose(0, 0, 0), lambda name: 0.0, 0.02))  # the first mapping answers: nothing is read of the second
    set_pressed_keys(())
    with pytest.raises(ValueError, match="commandMappings\\[1\\].anyKeys\\[0\\]"):
        runner.fill(bindings, context(pose(0, 0, 0), lambda name: 0.0, 0.02))
    with pytest.raises(ValueError, match="commandMappings\\[1\\].anyKeys\\[0\\]"):
        fill_observation(old, context(pose(0, 0, 0), lambda name: 0.0, 0.02))
    config["commandMappings"][1] = {"key": "KeyS", "index": 5, "value": 1.0}
    runner.reset()
    runner.fill(bindings, context(pose(0, 0, 0), lambda name: 0.0, 0.02))
    set_pressed_keys(("KeyS",))
    with pytest.raises(ValueError, match="index must be an integer in"):
        runner.fill(bindings, context(pose(0, 0, 0), lambda name: 0.0, 0.02))


def test_physical_input_modes_and_keyboard_nodes_stay_with_fill_observation(model):
    for config in ({"dim": 3, "commandMode": "keyboard"}, {"dim": 1, "commandMode": "keyboard-buttons"},
                   {"dim": 3, "commandMode": "gamepad"}):
        binding = make(config, config["dim"])
        assert _observe._lower(binding, model, _observe._Scope(model.nq, model.nv), model.nq, model.nv) is None


def test_a_non_finite_parameter_is_refused_by_the_node(model):
    new = make({"dim": 1, "parameterNames": ["v"]}, 1, "cmd")
    runner = _observe.ObservationRunner(model)
    bindings = [new]
    with pytest.raises(ValueError, match=r"node cmd \(obs-commands\): value 0 is not finite"):
        runner.fill(bindings, context(pose(0, 0, 0), {"v": float("nan")}.__getitem__, 0.02))
    with pytest.raises(_observe.ObservationError, match="requires a parameters callable"):
        runner.fill(bindings, {"model": MODEL, "data": SimpleNamespace(qpos=pose(0, 0, 0), qvel=np.zeros(MODEL.nv), ctrl=np.zeros(MODEL.nu))})
