"""The page's input -> obs-commands vector, replayed from the fixture BotLab's
browser pipeline exported too (``scripts/sync_botlab_data.py`` mirrors BotLab's
``scripts/fixtures/command-input.json`` byte for byte; BotLab replays it in
``commandInputGolden.test.ts``).

Every step is one input snapshot at one clock reading: the pressed key set,
the ``navigator.getGamepads()`` snapshot and the touch buttons the page
forwards over the display socket. The native runner computes the vectors the
browser worker and observation pipeline computed, so a ramp, a deadzone or a
merge cannot drift on one side only.
"""

import json
import unittest
from pathlib import Path

import numpy as np  # noqa: E402

from botlab._runtime import _command_input as command_input  # noqa: E402

GOLDEN = json.loads(
    (Path(__file__).parents[1] / "fixtures/command-input.json").read_text()
)
BUTTON_COUNT = 17


def display_pad(spec, index):
    """A fixture pad as the page's ``gamepad`` command carries it
    (``snapshotGamepadInputs``); ``index`` is the pad's slot in the snapshot."""
    pressed = spec.get("buttons") or ()
    return {
        "id": spec["id"],
        "index": index,
        "connected": True,
        "axes": list(spec["axes"]),
        "buttons": [
            {"pressed": button in pressed, "value": 1.0 if button in pressed else 0.0}
            for button in range(BUTTON_COUNT)
        ],
    }


class CommandInputGoldenTest(unittest.TestCase):
    def setUp(self):
        self.reset_input()

    def tearDown(self):
        self.reset_input()

    @staticmethod
    def reset_input():
        command_input.release_all_command_nodes()
        command_input.reset_input_state()
        command_input.set_pressed_keys(())
        command_input.set_gamepads(())
        command_input.set_touch(False, ())

    def test_every_step_matches_the_browser_vectors(self):
        pads_by_name = {pad["name"]: pad for pad in GOLDEN["gamepads"]}
        mismatches = []
        for index, step in enumerate(GOLDEN["steps"]):
            if step["reset"]:
                command_input.reset_input_state()
            command_input.set_pressed_keys(step["keys"])
            command_input.set_gamepads(
                display_pad(pads_by_name[name], slot)
                for slot, name in enumerate(step["pads"])
            )
            command_input.set_touch(step["touch"]["active"], step["touch"]["pressed"])
            for node in GOLDEN["nodes"]:
                actual = command_input.command_vector(
                    node["data"], node["id"], None, now_seconds=step["t"]
                )
                expected = step["expected"][node["id"]]
                if len(actual) != len(expected) or not np.allclose(
                    actual, expected, rtol=0, atol=1e-6
                ):
                    mismatches.append(
                        f"step {index} (t={step['t']}) {node['id']}: "
                        f"{np.asarray(actual).tolist()} vs {expected}"
                    )
        self.assertEqual(mismatches, [])


if __name__ == "__main__":
    unittest.main()


class CommandInputMappingReuseTest(unittest.TestCase):
    """One sample validates the key-axis mapping once, not once per stage."""

    def tearDown(self):
        CommandInputGoldenTest.reset_input()

    def test_keyboard_gamepad_sample_parses_the_mapping_once(self):
        node = next(item for item in GOLDEN["nodes"] if item["id"] == "shared")
        command_input.set_pressed_keys(("KeyW",))
        calls = []
        original = command_input.command_key_axis_bindings

        def counted(config, dim):
            calls.append(dim)
            return original(config, dim)

        command_input.command_key_axis_bindings = counted
        try:
            vector = command_input.command_vector(node["data"], node["id"], None, now_seconds=0.0)
        finally:
            command_input.command_key_axis_bindings = original
        self.assertEqual(calls, [3])
        # The ramp, the merge and the manual-override verdict all saw that one
        # mapping: the first sample of a ramp rests, and the axis counts as active.
        self.assertEqual(float(vector[0]), 0.0)
        self.assertTrue(command_input.command_node_manual_active(node["id"]))

    def test_explicit_bindings_are_used_by_every_stage(self):
        node = next(item for item in GOLDEN["nodes"] if item["id"] == "keys")
        command_input.set_pressed_keys(("KeyW",))
        bindings = command_input.command_key_axis_bindings(node["data"], 3)
        output = np.zeros(3, dtype=np.float32)
        self.assertTrue(
            command_input.keyboard_axis_command_active(node["data"], 3, bindings=bindings)
        )
        vector = command_input.keyboard_command_vector(
            node["id"], node["data"], output, 0.0, bindings=bindings
        )
        self.assertEqual(float(vector[0]), 0.0)  # the first sample of a ramp rests


class InputSnapshotTest(unittest.TestCase):
    """A complete physical-input snapshot for one externally driven step."""

    def tearDown(self):
        CommandInputGoldenTest.reset_input()

    def test_snapshot_is_complete_and_the_previous_state_comes_back(self):
        command_input.set_pressed_keys(("KeyS",))
        command_input.set_gamepads([{"id": "Pad A", "index": 0, "connected": True,
                                     "axes": [0, 0], "buttons": []}])
        command_input.set_touch(True, ("accelerator",))
        before = dict(command_input._INPUT)
        previous = command_input.set_input_snapshot([
            {"type": "keys", "pressed": ["KeyW"]},
            {"type": "touch", "active": False, "pressed": []},
        ])
        self.assertEqual(previous, before)
        # No gamepad sample: the pad is gone, not kept.
        self.assertEqual(command_input.pressed_keys(), frozenset({"KeyW"}))
        self.assertEqual(command_input.gamepads(), ())
        self.assertEqual(command_input._INPUT["touch_buttons"], frozenset())
        command_input.restore_input_snapshot(previous)
        self.assertEqual(command_input._INPUT, before)

    def test_readback_can_be_limited_to_the_callers_nodes(self):
        command_input.release_all_command_nodes()
        command_input.report_command_readback("a", {"parameterNames": ["x"]}, [1.0])
        command_input.report_command_readback("b", {"parameterNames": ["y"]}, [2.0])
        self.assertEqual(command_input.command_readback(), {"x": 1.0, "y": 2.0})
        self.assertEqual(command_input.command_readback(("a",)), {"x": 1.0})
        self.assertEqual(command_input.command_readback(("a", "missing")), {"x": 1.0})
        self.assertEqual(command_input.command_readback(()), {})
        command_input.release_command_node("a")
        self.assertEqual(command_input.command_readback(), {"y": 2.0})


class ResetDropsStickRampsTest(unittest.TestCase):
    """C3: an episode reset drops the gamepad stick ramps where they are,
    exactly like the browser's ``ControlCommandInputState.reset()``."""

    def tearDown(self):
        CommandInputGoldenTest.reset_input()

    def test_the_golden_reset_step_rests_the_ramped_pad_nodes(self):
        pads_by_name = {pad["name"]: pad for pad in GOLDEN["gamepads"]}
        reset_step = next(index for index, step in enumerate(GOLDEN["steps"]) if step["reset"])
        self.assertEqual(reset_step, 10)
        before = GOLDEN["steps"][reset_step - 1]
        after = GOLDEN["steps"][reset_step]
        # The pad is still deflected at the reset step, and its ramp was under
        # way the step before; the reset alone rests the node.
        self.assertNotEqual(before["expected"]["pad"], [0, 0, 0])
        self.assertEqual(pads_by_name[after["pads"][0]]["axes"][1], -0.3)
        self.assertEqual(after["expected"]["pad"], [0, 0, 0])
        self.assertEqual(after["expected"]["shared"], [0, 0, 0])
        # An unramped slot-bound node is not a ramp: its value survives.
        self.assertEqual(after["expected"]["slotPad"], before["expected"]["slotPad"])

        CommandInputGoldenTest.reset_input()
        nodes = {node["id"]: node for node in GOLDEN["nodes"]}
        step = after
        command_input.reset_input_state()
        command_input.set_pressed_keys(step["keys"])
        command_input.set_gamepads(
            display_pad(pads_by_name[name], slot) for slot, name in enumerate(step["pads"])
        )
        command_input.set_touch(step["touch"]["active"], step["touch"]["pressed"])
        for node_id in ("pad", "shared", "slotPad"):
            actual = command_input.command_vector(
                nodes[node_id]["data"], node_id, None, now_seconds=step["t"]
            )
            np.testing.assert_allclose(actual, step["expected"][node_id], rtol=0, atol=1e-6)

    def test_a_stick_held_through_a_reset_restarts_its_ramp_from_rest(self):
        pad = {"id": "Pad A", "index": 0, "connected": True, "axes": [0, -1, 0, 0],
               "buttons": [{"pressed": False, "value": 0.0} for _ in range(BUTTON_COUNT)]}
        config = {"dim": 3, "parameterNames": ["forward", "lateral", "yaw"], "commandMode": "gamepad"}

        def sample(t):
            command_input.set_gamepads([pad])
            return [float(v) for v in command_input.command_vector(config, "pad", None, now_seconds=t)]

        try:
            rising = [sample(0.1 * index) for index in range(1, 6)]
            self.assertEqual(rising[0], [0.0, 0.0, 0.0])  # first sample rests
            self.assertTrue(all(0.0 <= rising[index][0] <= rising[index + 1][0] <= 1.0
                                for index in range(len(rising) - 1)))
            self.assertGreater(rising[-1][0], 0.5)
            command_input.reset_input_state()
            # Same stick, same clock spacing: the ramp starts over from rest.
            restarted = [sample(0.6 + 0.1 * index) for index in range(0, 5)]
            np.testing.assert_allclose(restarted, rising)
        finally:
            command_input.release_all_command_nodes()


# ---------------------------------------------------------------------------
# commandEncoding: mapped — the key gates against the page's snapshot
# ---------------------------------------------------------------------------

import re  # noqa: E402

from botlab._runtime._observations import ObservationProcessor, fill_observation  # noqa: E402
from botlab._runtime._observations import _commands as commands  # noqa: E402

KEYS = ["KeyW", "a", "Space", "ArrowUp,KeyS", "3", " q , e ", "ShiftLeft", "x y z", ""]
BAD_KEYS = ["KeyWW", "not-a-key", "é", "@", "F13"]
CODES = ["KeyW", "KeyA", "Space", "ArrowUp", "KeyS", "Digit3", "KeyQ", "KeyE", "ShiftLeft",
         "KeyX", "KeyY", "KeyZ"]
DIM = 3


def reference_key_list(raw, label):
    """``_commands._command_key_list`` as it was before a mapping's keys were
    remembered by what the mapping declares."""
    if raw is None or raw == "":
        return ()
    if isinstance(raw, str):
        keys = [part for part in re.split(r"[\s,]+", raw) if part]
    elif isinstance(raw, (list, tuple)):
        keys = [str(value).strip() for value in raw if str(value).strip()]
    else:
        raise ValueError(f"[mujocoObservations] {label} must be a string or string array")
    return tuple(
        command_input.normalize_command_key_code(key, f"{label}[{index}]")
        for index, key in enumerate(keys)
    )


def reference_mapping_active(mapping, label):
    """``commandMappingActive`` reading the snapshot per mapping, as it was."""
    all_keys = reference_key_list(commands._first_present(mapping, ("keys", "allKeys")), f"{label}.keys")
    any_keys = reference_key_list(
        commands._first_present(mapping, ("key", "anyKey", "anyKeys")), f"{label}.anyKeys"
    )
    pressed = command_input.pressed_keys()
    if all_keys and not all(key in pressed for key in all_keys):
        return False
    if any_keys and not any(key in pressed for key in any_keys):
        return False
    button = mapping.get("button")
    if isinstance(button, str) and button and not command_input.gamepad_button_pressed(button):
        return False
    return True


def reference_mapped(config, output, context, node_id=None):
    """``_commands._mapped_command_vector`` as it was."""
    if node_id is not None:
        injected = commands._INJECTED_COMMANDS.get(node_id)
        if injected is not None:
            output[:] = commands.vector_from(injected, len(output), "injected command values")
            return output
    raw_mappings = commands._first_present(config, ("commandMappings", "commandMap", "mappings"))
    if raw_mappings is None or raw_mappings == "":
        return output
    if not isinstance(raw_mappings, (list, tuple)):
        raise ValueError("[mujocoObservations] commandMappings must be an array")
    for i, mapping in enumerate(raw_mappings):
        label = f"commandMappings[{i}]"
        if not isinstance(mapping, dict):
            raise ValueError(f"[mujocoObservations] {label} must be an object")
        if not reference_mapping_active(mapping, label):
            continue
        commands._write_command_mapping(output, mapping, label)
        return output
    return output


def outcome(function, *args):
    try:
        result = function(*args)
    except Exception as error:  # compared below, not swallowed
        return type(error), str(error)
    return np.asarray(result).astype(np.float32).tobytes()


def random_gate(rng):
    choice = rng.integers(10)
    if choice < 3:
        return str(rng.choice(KEYS))
    if choice < 5:
        return [rng.choice(KEYS) for _ in range(int(rng.integers(0, 4)))]
    if choice < 7:
        return str(rng.choice(BAD_KEYS))
    if choice < 8:
        return [str(rng.choice(KEYS)), str(rng.choice(BAD_KEYS))]
    if choice < 9:
        return rng.choice([42, True, 3.5])
    return rng.choice(["", None])


def random_mapping(rng):
    mapping = {}
    for field in rng.choice(["key", "anyKey", "anyKeys", "keys", "allKeys"],
                            size=int(rng.integers(0, 3)), replace=False):
        mapping[str(field)] = random_gate(rng)
    if rng.random() < 0.3:
        mapping["button"] = str(rng.choice(["A", "RB", "Start", "Z"]))
    if rng.random() < 0.85:
        mapping["values"] = [float(value) for value in rng.normal(size=int(rng.integers(1, DIM + 1)))]
    else:
        mapping["index"] = int(rng.integers(0, DIM + 1))
        if rng.random() < 0.5:
            mapping["value"] = float(rng.choice([np.nan, np.inf, -0.0, 2.5]))
    return mapping


def random_config(rng):
    mappings = []
    for _ in range(int(rng.integers(0, 7))):
        if rng.random() < 0.1:
            mappings.append(rng.choice([42, "KeyW", None]))
        else:
            mappings.append(random_mapping(rng))
    field = str(rng.choice(["commandMappings", "commandMap", "mappings"]))
    config = {
        "dim": DIM, "parameterNames": [""] * DIM, "cmdMin": [0.0] * DIM, "cmdMax": [0.0] * DIM,
        "commandMode": "static", "commandEncoding": str(rng.choice(["mapped", "one-hot"])),
        field: mappings if rng.random() < 0.95 else [[], "", "KeyW", None][int(rng.integers(4))],
    }
    if rng.random() < 0.2:
        config["values"] = np.array(rng.normal(size=DIM), dtype=np.float32)
    return config


class MappedCommandTest(unittest.TestCase):
    """The mapped encodings: gates remembered by declaration, read once per vector."""

    def tearDown(self):
        commands.clear_injected_commands()
        commands._command_key_codes.cache_clear()
        CommandInputGoldenTest.reset_input()

    def test_matches_the_per_mapping_reference_on_random_input(self):
        rng = np.random.default_rng(7)
        checked = errors = 0
        for trial in range(3000):
            config = random_config(rng)
            command_input.set_pressed_keys(
                code for code in CODES if rng.random() < (0.3 if trial % 5 else 0.9)
            )
            pressed = [name for name in ("A", "RB", "Start") if rng.random() < 0.5]
            command_input.set_gamepads([{
                "id": "Pad", "index": 0, "connected": True, "axes": [0.0, 0.0, 0.0, 0.0],
                "buttons": [{"pressed": False, "value": 0.0}] * BUTTON_COUNT,
            }] if trial % 3 else [])
            for pad in command_input.gamepads():
                for name in pressed:
                    index = command_input.GAMEPAD_BUTTON_INDEX[name]
                    pad["buttons"][index] = {"pressed": True, "value": 1.0}
            node_id = str(rng.choice([None, "cmd", "other"]))
            if rng.random() < 0.15:
                commands.set_injected_command("cmd", rng.normal(size=DIM))
            else:
                commands.clear_injected_commands()
            output = np.full(DIM, 0.0, dtype=np.float32)
            expected = outcome(reference_mapped, config, output.copy(), None, node_id)
            actual = outcome(commands._mapped_command_vector, config, output.copy(), None, node_id)
            self.assertEqual(actual, expected, (trial, config, sorted(command_input.pressed_keys())))
            checked += 1
            errors += isinstance(expected, tuple)
        # The samples covered both outcomes, including errors raised at a mapping.
        self.assertGreater(errors, 300)
        self.assertGreater(checked - errors, 1500)

    def test_each_declared_key_is_normalized_once(self):
        calls = []
        original = command_input.normalize_command_key_code

        def counted(key, field="key"):
            calls.append(key)
            return original(key, field)

        command_input.normalize_command_key_code = counted
        try:
            config = {
                "dim": DIM, "parameterNames": [""] * DIM, "cmdMin": [0.0] * DIM,
                "cmdMax": [0.0] * DIM, "commandMode": "static", "commandEncoding": "mapped",
                "commandMappings": [
                    {"key": "KeyA", "values": [0, 0, 1]},
                    {"key": "KeyW, KeyS", "values": [1, 0, 0]},
                    {"keys": ["q"], "anyKey": "e", "values": [0, 1, 0]},
                ],
            }
            command_input.set_pressed_keys(())
            for _ in range(5):
                np.testing.assert_array_equal(
                    command_input.command_vector(config, "cmd", None, now_seconds=0.0), [0, 0, 0]
                )
            self.assertEqual(calls, ["KeyA", "KeyW", "KeyS", "q", "e"])
            # A changed declaration is read again: the cache follows what it says.
            config["commandMappings"][1]["key"] = "KeyD"
            command_input.set_pressed_keys(("KeyD",))
            np.testing.assert_array_equal(
                command_input.command_vector(config, "cmd", None, now_seconds=0.0), [1, 0, 0]
            )
            self.assertEqual(calls[-1], "KeyD")
        finally:
            command_input.normalize_command_key_code = original

    def test_one_pressed_key_read_per_mapped_vector_and_one_vector_per_node(self):
        """The two obs-commands nodes of a tick (g1-php-parkour: a key-mapped one and a
        parameter axis) are different declarations: each is evaluated once, and the
        mapped one reads the pressed-key set once for all of its mappings."""
        reads = []
        original = command_input.pressed_keys
        command_input.pressed_keys = lambda: (reads.append(1), original())[1]
        vectors = []
        evaluate = command_input.command_vector

        def counted(*args, **kwargs):
            vectors.append(args[1])
            return evaluate(*args, **kwargs)

        command_input.command_vector = counted
        try:
            mapped = ObservationProcessor()
            mapped.init({"dim": DIM}, [])
            axis = ObservationProcessor()
            axis.init({"dim": 1}, [])
            context = {"model": None, "data": None, "parameters": lambda name: 1.0}
            mappings = [
                {"key": code, "values": values}
                for code, values in (
                    ("KeyA", [0, 0, 1]), ("KeyD", [0, 0, -1]), ("KeyW", [1, 0, 0]),
                    ("KeyQ", [0, 1, 0]), ("KeyE", [0, -1, 0]),
                )
            ]
            bindings = [
                {"nodeId": "commands", "type": "obs-commands", "processor": mapped, "data": {
                    "dim": DIM, "parameterNames": [""] * DIM, "cmdMin": [0.0] * DIM,
                    "cmdMax": [0.0] * DIM, "commandMode": "static", "commandEncoding": "mapped",
                    "commandMappings": mappings}},
                {"nodeId": "commands-2", "type": "obs-commands", "processor": axis,
                 "data": {"dim": 1, "parameterNames": ["speed_mode"], "commandMode": "static"}},
            ]
            command_input.set_pressed_keys(("KeyQ",))
            for _ in range(3):
                del reads[:]
                del vectors[:]
                for binding in bindings:
                    fill_observation(binding, context)
                self.assertEqual(vectors, ["commands", "commands-2"])
                self.assertEqual(reads, [1])
                np.testing.assert_array_equal(mapped.output_buffers[0], [0, 1, 0])
                np.testing.assert_array_equal(axis.output_buffers[0], [1.0])
        finally:
            command_input.pressed_keys = original
            command_input.command_vector = evaluate
