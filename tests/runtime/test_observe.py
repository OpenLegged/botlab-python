"""The observation program (``_observe``) writes the bits ``fill_observation`` writes.

Every supported binding is lowered next to its original reader and compared value for value as
float32 bits over random states and configurations, including -0.0 and the extremes; the
checks that moved into the compiled call (state entry, unit quaternions, results, actions) each
refuse what they must and name the place; and a program is built again when what it was built
from is replaced.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from botlab._runtime import _observe
from botlab._runtime._observations import ObservationProcessor, fill_observation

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
      <body name="arm" pos="0 0.1 0"><joint name="h2" type="hinge" axis="1 0 0"/>
        <joint name="h3" type="hinge" axis="0 0 1"/><geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.03"/></body>
    </body>
  </worldbody>
  <actuator><position joint="h1"/><position joint="h2"/><position joint="h3"/></actuator>
</mujoco>"""

KINDS = {
    "obs-dof-pos": (7, 10), "obs-dof-vel": (6, 9), "obs-base-height": (1, 1),
    "obs-base-lin-vel": (3, 3), "obs-base-ang-vel": (3, 3), "obs-projected-gravity": (3, 3),
    "obs-imu": (7, 7), "obs-actions": (3, 3),
}


@pytest.fixture
def model():
    import mujoco

    return mujoco.MjModel.from_xml_string(MJCF)


def _bits(values):
    return np.asarray(values, dtype=np.float32).view(np.uint32)


def _make(kind, config, number):
    processor = ObservationProcessor()
    processor.init({"nodeId": f"{kind}-{number}", "dim": KINDS[kind][1]})
    return {"nodeId": f"{kind}-{number}", "type": kind, "data": config, "processor": processor,
            "qposOffset": 0, "qvelOffset": 0, "namePrefix": ""}


def _config(rng, length):
    config = {}
    if rng.random() < 0.5:
        count = int(rng.integers(1, 2 * length + 1))
        config["indices"] = [int(rng.integers(0, length)) for _ in range(count)]
    for key in ("defaultAngles", "scale"):
        if rng.random() < 0.5:
            count = 1 if rng.random() < 0.3 else length  # a table covers the source, or is one scalar
            config[key] = [float(rng.normal()) for _ in range(count)]
    if rng.random() < 0.15:
        config["indices"] = None
    if rng.random() < 0.1:
        config["scale"] = [1.0, 2.0]  # shorter than the source: the parser refuses it
    return config


def _state(rng, unit=True):
    qpos = np.array([*rng.normal(0, 0.5, 3), 1.0, 0, 0, 0, *rng.normal(0, 0.5, 3)])
    qvel = rng.normal(0, 0.5, 9)
    if rng.random() < 0.3:  # -0.0 and the extremes, where rounding shows
        qpos[rng.choice([0, 1, 2, 7, 8, 9])] = rng.choice([-0.0, 1e-30, -1e-30, 1e30, -1e30, 3e38])
        qvel[rng.integers(0, 9)] = rng.choice([-0.0, 1e-30, 1e30, -1e30])
    return qpos, qvel


def _old(bindings, qpos, qvel, action):
    data = SimpleNamespace(qpos=qpos, qvel=qvel, ctrl=np.zeros(3))
    context = {"model": _MODEL, "data": data, "last_action": action}
    results = {}
    for binding in bindings:
        try:
            fill_observation(binding, context)
            results[binding["nodeId"]] = binding["processor"].output_buffers[0].copy()
        except ValueError as error:
            results[binding["nodeId"]] = error
    return results


_MODEL = None
VALID = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


# Replay the two streams that overflowed base height and joint position in CI.
# Python's hash(kind) changes between processes, even on the same interpreter.
@pytest.mark.parametrize("seed", [566, 899])
@pytest.mark.parametrize("kind", sorted(KINDS))
def test_every_supported_binding_matches_fill_observation_bit_for_bit(model, kind, seed):
    global _MODEL
    _MODEL = model
    rng = np.random.default_rng(seed)
    length = KINDS[kind][0]
    for _trial in range(60):
        config = _config(rng, length)
        if kind == "obs-actions":
            config["dim"] = 3  # the SDK declares it (robot.last_action())
        qpos, qvel = _state(rng)
        action = rng.normal(0, 1, 3).astype(np.float32) if kind == "obs-actions" else None
        if kind == "obs-actions" and rng.random() < 0.2:
            action[1] = rng.choice([math.nan, math.inf, -math.inf])
        # A finite 3e38 can overflow when the reference reader applies scale.
        with np.errstate(over="ignore"):
            old = _old([_make(kind, config, 0)], qpos, qvel, action)
        binding = _make(kind, config, 1)
        program = _observe.ObservationProgram([binding], model)
        expected = old[f"{kind}-0"]
        if program.rest:  # a configuration the parser refuses stays with fill_observation, and fails there
            assert isinstance(expected, ValueError) and program.rest[0][1] is binding
            with pytest.raises(ValueError):
                fill_observation(binding, {"model": model, "data": SimpleNamespace(
                    qpos=qpos, qvel=qvel, ctrl=np.zeros(3)), "last_action": action})
            continue
        if isinstance(expected, ValueError):
            with pytest.raises(ValueError):
                program.run(qpos, qvel, action, 1)
            continue
        # The compiled program also checks the result after float32 rounding.
        bad = np.flatnonzero(~np.isfinite(expected))
        if bad.size:
            message = rf"node {kind}-1 \({kind}\): value {bad[0]} is not finite"
            with pytest.raises(_observe.ObservationError, match=message):
                program.run(qpos, qvel, action, 1)
            continue
        program.run(qpos, qvel, action, 1)
        new = binding["processor"].output_buffers[0]
        np.testing.assert_array_equal(_bits(new), _bits(expected))
        assert binding["processor"].output_buffers[0].base is program.values


def test_state_entry_checks_name_the_place(model):
    program = _observe.ObservationProgram([_make("obs-dof-pos", {"dim": 3}, 0)], model)
    qpos, qvel = _state(np.random.default_rng(1))
    for place, value in ((4, math.nan), (9, math.inf), (2, -math.inf)):
        bad = qpos.copy()
        bad[place] = value
        with pytest.raises(ValueError, match=rf"qpos\[{place}\]"):
            program.run(bad, qvel, None, 1)
    for place, value in ((0, math.nan), (8, math.inf)):
        bad = qvel.copy()
        bad[place] = value
        with pytest.raises(ValueError, match=rf"qvel\[{place}\]"):
            program.run(qpos, bad, None, 1)
    bad = qpos.copy()
    bad[3:7] = [2.0, 0, 0, 0]
    with pytest.raises(ValueError, match="qpos\\[3:7\\] is not a unit quaternion"):
        program.run(bad, qvel, None, 1)
    edge = qpos.copy()
    edge[3:7] = qpos[3:7] * (1 + 5e-5)  # inside the tolerance, as omo.observations accepts it
    program.run(edge, qvel, None, 1)
    outside = qpos.copy()
    outside[3:7] = qpos[3:7] * (1 + 2e-4)
    with pytest.raises(ValueError, match="not a unit quaternion"):
        program.run(outside, qvel, None, 1)


def test_actions_and_results_are_checked_once(model):
    binding = _make("obs-actions", {"dim": 3}, 0)
    program = _observe.ObservationProgram([binding], model)
    qpos, qvel = _state(np.random.default_rng(2))
    for value in (math.nan, math.inf, -math.inf):
        action = np.array([1.0, value, -0.0], np.float32)
        with pytest.raises(ValueError, match=r"obs-actions.*last action value 1 must be finite"):
            program.run(qpos, qvel, action, 1)
    # A result that overflows float32 is refused and named by its index.
    huge = _make("obs-base-lin-vel", {"scale": [1e30]}, 1)
    program = _observe.ObservationProgram([huge], model)
    with pytest.raises(ValueError, match=r"obs-base-lin-vel.*value 0 is not finite"):
        program.run(qpos, qvel * 1e30, None, 1)
    program.run(qpos, qvel, None, 1)
    np.testing.assert_array_equal(binding["processor"].output_buffers[0], [0, 0, 0])


def test_a_measured_state_checks_each_slice(model):
    joints = [_make("obs-dof-pos", {"dim": 3}, 0), _make("obs-dof-vel", {"dim": 3}, 1)]
    program = _observe.ObservationProgram(joints, model)
    measured = np.full(10, math.nan)
    measured[7:10] = [0.25, -0.5, 1.0]
    velocity = np.full(9, math.nan)
    velocity[6:9] = [1.0, 2.0, 3.0]
    program.run(measured, velocity, None, 0)  # entry = 0: only the slices are checked
    np.testing.assert_array_equal(joints[0]["processor"].output_buffers[0], [0.25, -0.5, 1.0])
    np.testing.assert_array_equal(joints[1]["processor"].output_buffers[0], [1.0, 2.0, 3.0])
    bad = measured.copy()
    bad[8] = math.inf
    with pytest.raises(ValueError, match=r"obs-dof-pos.*data.qpos\[8\] must be finite"):
        program.run(bad, velocity, None, 0)
    with pytest.raises(ValueError, match="qpos\\[0\\]"):
        program.run(measured, velocity, None, 1)


def test_unsupported_bindings_stay_with_fill_observation_in_order(model):
    calls = []
    original = _observe.fill_observation
    _observe.fill_observation = lambda binding, context: calls.append(binding["nodeId"]) or original(binding, context)
    try:
        supported = _make("obs-dof-pos", {"dim": 3}, 0)
        command = {"nodeId": "cmd", "type": "obs-commands",
                   "data": {"dim": 3, "values": [0.0, 0.0, 0.0], "parameterNames": [],
                            "commandMode": "keyboard"},  # a physical-input mode: fill_observation's
                   "processor": ObservationProcessor(), "qposOffset": 0, "qvelOffset": 0}
        command["processor"].init({"nodeId": "cmd", "dim": 3})
        tail = _make("obs-dof-vel", {"dim": 3}, 1)
        runner = _observe.ObservationRunner(model)
        data = SimpleNamespace(qpos=VALID, qvel=np.zeros(9), ctrl=np.zeros(3))
        runner.fill([supported, command, tail], {"model": model, "data": data, "last_action": None,
                                                 "parameters": (lambda name: 0.0), "now_seconds": 0.0})
        assert calls == ["cmd"]
        assert supported["processor"].output_buffers[0].base is runner._program.values
    finally:
        _observe.fill_observation = original


def test_program_is_built_again_when_what_it_was_built_from_changes(model):
    runner = _observe.ObservationRunner(model)
    binding = _make("obs-dof-pos", {"dim": 3}, 0)
    bindings = [binding]
    data = SimpleNamespace(qpos=VALID.copy(), qvel=np.zeros(9), ctrl=np.zeros(3))
    data.qpos[7:10] = [0, 1, 2]
    context = {"model": model, "data": data, "last_action": None}
    runner.fill(bindings, context)
    first = runner._program
    runner.fill(bindings, context)
    assert runner._program is first
    binding["processor"].set_data(np.ones(3, np.float32))  # the buffer was replaced
    runner.fill(bindings, context)
    assert runner._program is not first
    second = runner._program
    bindings[:] = [_make("obs-dof-pos", {"dim": 3}, 1)]  # a binding was replaced
    runner.fill(bindings, context)
    assert runner._program is not second
    third = runner._program
    runner.reset()
    runner.fill(bindings, context)
    assert runner._program is not third
    np.testing.assert_array_equal(bindings[0]["processor"].output_buffers[0], [0, 1, 2])
