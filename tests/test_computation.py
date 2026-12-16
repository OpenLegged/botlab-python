"""The compute() node, user_input() and UserInput at the SDK boundary: the plan
node they declare, the once-per-control-step contract of ``run`` (shared by
every consumer, async runs included), the reset rule and the input layout.
The host calls are captured through a fake runtime session; stdlib only."""

import asyncio
import inspect

import pytest

from botlab import Robot, Signal, UserInput, _host, compute, constant, user_input
from botlab.sdk import _computation

ROBOT_CONFIG = {"actionDimension": 3, "jointQposOffset": 0, "jointQvelOffset": 0}


class RecordingSession:
    """What a runtime receives from compute(): the per-node callbacks by name."""

    def __init__(self):
        self.computations = {}

    def registerComputation(self, name, run, reset):
        self.computations[name] = (run, reset)


@pytest.fixture()
def session():
    session = RecordingSession()
    _host.set_runtime_session(session)
    _host.end_project_declaration()
    yield session
    _host.set_runtime_session(None)
    _host.end_project_declaration()


def echo(values, frame):
    return {"y": [values["a"][0] + frame.index]}


def test_compute_declares_one_node_with_named_inputs_and_fixed_outputs(session):
    tip = constant([1.0, 2.0])
    out = compute("sense", inputs={"tip": tip}, outputs={"mode": 1, "state": 2}, run=echo)

    # Every output is a slot of one node: the engine compiles it once.
    assert list(out) == ["mode", "state"]
    node = out["mode"]
    assert out["state"]._node is node
    assert (out["mode"]._output_slot, out["state"]._output_slot) == (0, 1)
    assert (node._type, node._label, node._node_id) == ("proc-python", "sense", "sense")
    assert node._inputs == (tip,)
    assert node._data == {
        "computation": "sense", "inputNames": ["tip"],
        "outputNames": ["mode", "state"], "outputDims": [1, 2],
    }
    assert set(session.computations) == {"sense"}
    assert callable(_computation.compute) and callable(session.computations["sense"][0])


def test_compute_refuses_bad_wiring(session):
    tip = constant([1.0])

    with pytest.raises(ValueError, match="compute requires named inputs"):
        compute("sense", inputs={}, outputs={"y": 1}, run=echo)
    with pytest.raises(ValueError, match="compute requires named inputs"):
        compute("sense", inputs={"a": tip}, outputs={}, run=echo)
    with pytest.raises(ValueError, match="compute requires named inputs"):
        compute("sense", inputs=[tip], outputs={"y": 1}, run=echo)
    with pytest.raises(TypeError, match="sense.a must be a BotLab Signal"):
        compute("sense", inputs={"a": 1}, outputs={"y": 1}, run=echo)
    with pytest.raises(TypeError, match="sense.a must be a BotLab Signal"):
        compute("sense", inputs={"a": None}, outputs={"y": 1}, run=echo)
    with pytest.raises(ValueError, match="sense.y must be a positive integer"):
        compute("sense", inputs={"a": tip}, outputs={"y": 0}, run=echo)
    with pytest.raises(ValueError, match="sense.y must be a positive integer"):
        compute("sense", inputs={"a": tip}, outputs={"y": 1.5}, run=echo)
    with pytest.raises(ValueError, match="compute output must be a non-empty string"):
        compute("sense", inputs={"a": tip}, outputs={"": 1}, run=echo)
    with pytest.raises(ValueError, match="compute input must be a non-empty string"):
        compute("sense", inputs={"": tip}, outputs={"y": 1}, run=echo)
    assert session.computations == {}


def test_compute_refuses_a_non_callable_run_or_reset(session):
    tip = constant([1.0])
    with pytest.raises(TypeError, match="compute requires a callable run"):
        compute("sense", inputs={"a": tip}, outputs={"y": 1}, run=42)
    with pytest.raises(TypeError, match="compute requires a callable run"):
        compute("sense", inputs={"a": tip}, outputs={"y": 1}, run=echo, reset=42)
    with pytest.raises(ValueError, match="compute name must be a non-empty string"):
        compute("", inputs={"a": tip}, outputs={"y": 1}, run=echo)
    assert session.computations == {}


def test_run_executes_once_per_control_step_and_every_consumer_shares_it(session):
    tip = constant([1.0, 2.0])
    seen = []

    def run(values, frame):
        seen.append((dict(values), frame.dt, frame.time, frame.index))
        return {"y": [sum(values["a"]) + frame.index]}

    compute("once", inputs={"a": tip}, outputs={"y": 1}, run=run)
    execute, _restart = session.computations["once"]

    assert execute([[1.0, 2.0]], 0.02, 0.0, 0) == [[3.0]]
    # The same step asked again — another branch of the graph: the shared
    # result, and run is not called a second time even with other inputs.
    assert execute([[100.0, 100.0]], 0.02, 0.0, 0) == [[3.0]]
    assert len(seen) == 1
    # run got plain copies of the vectors and the step's frame.
    assert seen == [({"a": [1.0, 2.0]}, 0.02, 0.0, 0)]
    # The next control step runs again.
    assert execute([[1.0, 2.0]], 0.02, 0.02, 1) == [[4.0]]
    assert len(seen) == 2
    with pytest.raises(ValueError, match="wrong input count for once"):
        execute([[1.0, 2.0], [0.0]], 0.02, 0.04, 2)
    assert len(seen) == 2


def test_run_outputs_must_match_the_declared_outputs(session):
    tip = constant([1.0])
    for outputs, message in (
        ({"other": [0.0]}, "must produce outputs \\['y'\\]"),
        ({"y": [0.0, 0.0]}, "bad.y must contain 1 values"),
        ({"y": [float("nan")]}, "bad.y contains non-finite values"),
        ([0.0], "must produce outputs \\['y'\\]"),
    ):
        compute("bad", inputs={"a": tip}, outputs={"y": 1}, run=lambda values, frame, o=outputs: o)
        execute, _restart = session.computations["bad"]
        with pytest.raises(ValueError, match=message):
            execute([[1.0]], 0.02, 0.0, 0)
        # Nothing was kept for that step: asking again runs again.
        with pytest.raises(ValueError, match=message):
            execute([[1.0]], 0.02, 0.0, 0)


def test_an_async_run_is_executed_once_for_the_consumers_of_the_same_step(session):
    """A run that is still pending when another consumer asks for the same
    control step: that consumer waits for the pending run instead of starting
    a second one."""
    tip = constant([1.0])
    calls = []
    gate = asyncio.Event()

    async def run(values, frame):
        calls.append(frame.index)
        await gate.wait()
        return {"y": [float(frame.index)]}

    compute("slow", inputs={"a": tip}, outputs={"y": 1}, run=run)
    execute, _restart = session.computations["slow"]

    async def scenario():
        first = execute([[0.0]], 0.02, 0.1, 5)
        assert inspect.isawaitable(first)
        pending = asyncio.ensure_future(first)
        await asyncio.sleep(0)  # the first consumer is now waiting on the gate
        assert calls == [5]
        second = execute([[0.0]], 0.02, 0.1, 5)
        assert inspect.isawaitable(second)
        gathered = asyncio.gather(pending, second)
        gate.set()
        return await gathered

    assert asyncio.run(scenario()) == [[[5.0]], [[5.0]]]
    assert calls == [5]
    # Finished: the step's result is the shared one from now on, without a run.
    assert execute([[0.0]], 0.02, 0.1, 5) == [[5.0]]
    assert calls == [5]


def test_an_async_run_failure_reaches_every_consumer_of_the_step(session):
    tip = constant([1.0])
    calls = []
    gate = asyncio.Event()

    async def run(values, frame):
        calls.append(frame.index)
        await gate.wait()
        raise RuntimeError("sensor dropped")

    compute("fails", inputs={"a": tip}, outputs={"y": 1}, run=run)
    execute, _restart = session.computations["fails"]

    async def scenario():
        pending = asyncio.ensure_future(execute([[0.0]], 0.02, 0.0, 0))
        await asyncio.sleep(0)
        second = execute([[0.0]], 0.02, 0.0, 0)
        gathered = asyncio.gather(pending, second, return_exceptions=True)
        gate.set()
        return await gathered

    results = asyncio.run(scenario())
    assert [type(result) for result in results] == [RuntimeError, RuntimeError]
    assert [str(result) for result in results] == ["sensor dropped"] * 2
    assert calls == [0]
    # The failed step left nothing behind: the next ask runs again.
    with pytest.raises(RuntimeError, match="sensor dropped"):
        asyncio.run(execute([[0.0]], 0.02, 0.0, 0))
    assert calls == [0, 0]


def test_reset_reaches_the_project_once_per_episode_and_must_be_sync(session):
    tip = constant([1.0])
    resets = []
    compute("stateful", inputs={"a": tip}, outputs={"y": 1}, run=echo, reset=lambda: resets.append(1))
    execute, restart = session.computations["stateful"]

    restart()
    assert resets == [1]
    # Nothing ran since the first reset: the state is still the episode's.
    restart()
    assert resets == [1]
    execute([[1.0]], 0.02, 0.0, 0)
    restart()
    assert resets == [1, 1]
    # A new episode forgets the last step's result.
    assert execute([[1.0]], 0.02, 0.0, 0) == [[1.0]]

    async def async_reset():
        return None

    compute("bad", inputs={"a": tip}, outputs={"y": 1}, run=echo, reset=async_reset)
    _execute, restart = session.computations["bad"]
    with pytest.raises(TypeError, match="bad reset must be synchronous"):
        restart()


def test_user_input_declares_the_keys_then_four_gamepad_slots():
    signal = user_input(["KeyW", "Space", "KeyW", "KeyF"])
    assert (signal._type, signal._label) == ("obs-user-input", "user-input")
    # Deduplicated in declaration order, then 4 slots x (4 axes + 17 buttons).
    assert signal._data == {"keys": ["KeyW", "Space", "KeyF"], "dim": 3 + 84}
    assert user_input([])._data == {"keys": [], "dim": 84}
    with pytest.raises(TypeError, match="user_input expects a list of keyboard codes"):
        user_input("KeyW")
    with pytest.raises(ValueError, match="keyboard code must be a non-empty string"):
        user_input(["KeyW", ""])


def test_user_input_reads_only_what_was_declared():
    keys = ["KeyW", "Space"]
    values = [0.0] * 86
    controls = UserInput(values, keys)
    assert controls.key_pressed("KeyW") is False
    assert controls.key_pressed("Space") is False
    with pytest.raises(ValueError, match="Key 'KeyF' is not connected to user_input"):
        controls.key_pressed("KeyF")
    with pytest.raises(ValueError, match="user_input must contain 86 values, got 85"):
        UserInput([0.0] * 85, keys)

    # Slot layout behind the keys: 4 axes then 17 buttons, 21 values a slot.
    values[1] = 1.0
    values[2 + 21 * 2 + 3] = -0.5
    values[2 + 21 * 1 + 4 + 16] = 1.0
    controls = UserInput(values, keys)
    assert controls.key_pressed("Space") is True
    assert controls.key_pressed("KeyW") is False
    assert controls.gamepad_axis(3, gamepad=2) == -0.5
    assert controls.gamepad_axis(0, gamepad=2) == 0.0
    assert controls.gamepad_pressed(16, gamepad=1) is True
    assert controls.gamepad_pressed(0, gamepad=0) is False
    # Half-pressed is not pressed.
    values[2 + 21 * 1 + 4 + 15] = 0.5
    assert UserInput(values, keys).gamepad_pressed(15, gamepad=1) is False
    with pytest.raises(ValueError, match="gamepad slot or input index out of range"):
        controls.gamepad_axis(0, gamepad=4)
    with pytest.raises(ValueError, match="gamepad slot or input index out of range"):
        controls.gamepad_pressed(17)
    with pytest.raises(ValueError, match="gamepad slot or input index out of range"):
        controls.gamepad_axis(4)


def test_a_plan_holds_as_many_compute_nodes_as_it_names_uniquely(session):
    from botlab import PolicyController

    _host.begin_project_declaration({})
    robot = Robot("robot.xml", name="Robot", config=ROBOT_CONFIG)
    tip = constant([1.0])
    first = compute("first", inputs={"a": tip}, outputs={"y": 1}, run=echo)
    second = compute("second", inputs={"a": first["y"]}, outputs={"y": 1}, run=echo)
    controller = PolicyController(robot, control=second["y"].action())
    nodes = {node["id"]: node for node in controller._plan_data["nodes"]}
    assert nodes["first"]["data"]["computation"] == "first"
    assert nodes["second"]["data"]["inputNames"] == ["a"]
    assert ("second", "first") in {(edge["target"], edge["source"]) for edge in controller._plan_data["edges"]}
    # One name, one node: two computes of the same name cannot share a plan.
    again = compute("first", inputs={"a": tip}, outputs={"y": 1}, run=echo)
    with pytest.raises(ValueError, match='control plan node id "first" is duplicated'):
        PolicyController(robot, control=(first["y"] + again["y"]).action())
    assert isinstance(second["y"], Signal)
