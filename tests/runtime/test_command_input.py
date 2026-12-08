"""The page's input -> obs-commands vector, replayed from the fixture BotLab's
browser pipeline exported too (``scripts/sync_sdk.py`` mirrors BotLab's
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
        self._saved_clock = command_input._now_seconds
        self.reset_input()

    def tearDown(self):
        command_input.set_clock(self._saved_clock)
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
            command_input.set_clock(lambda t=step["t"]: t)
            if step["reset"]:
                command_input.reset_input_state()
            command_input.set_pressed_keys(step["keys"])
            command_input.set_gamepads(
                display_pad(pads_by_name[name], slot)
                for slot, name in enumerate(step["pads"])
            )
            command_input.set_touch(step["touch"]["active"], step["touch"]["pressed"])
            for node in GOLDEN["nodes"]:
                actual = command_input.command_vector(node["data"], node["id"], None)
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
