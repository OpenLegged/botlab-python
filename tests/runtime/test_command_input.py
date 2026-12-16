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
