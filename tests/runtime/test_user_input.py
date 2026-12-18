"""``obs-user-input`` on the native side (mirror of userInput.ts): the declared
keys, the four gamepad slots and the keys the page has to claim."""

import unittest

import numpy as np

from botlab._runtime import _command_input
from botlab._runtime._observations import get_mujoco_observation, user_input_vector


def vector(keys, dim=None):
    return user_input_vector({"keys": keys, "dim": len(keys) + 84 if dim is None else dim})


def pad(index, axes, buttons):
    return {
        "id": f"pad-{index}", "index": index, "connected": True,
        "axes": list(axes),
        "buttons": [{"pressed": pressed, "value": value} for pressed, value in buttons],
    }


class UserInputVectorTest(unittest.TestCase):
    def setUp(self):
        _command_input.reset_input_state()
        _command_input.set_pressed_keys([])
        _command_input.set_gamepads([])
        _command_input._queried_key_codes.clear()
        self.addCleanup(_command_input.reset_input_state)
        self.addCleanup(_command_input._queried_key_codes.clear)

    def test_neutral_without_devices_is_the_declared_width(self):
        result = vector(["KeyT"])
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(result.shape, (85,))
        np.testing.assert_array_equal(result, np.zeros(85, np.float32))
        # One key of 85 values: the 84 behind it are four slots of 4 axes + 17 buttons.
        self.assertEqual(84, 4 * (4 + 17))

    def test_the_config_is_checked_before_anything_is_read(self):
        for data in (
            {"keys": "KeyT", "dim": 85}, {"keys": ["KeyT"], "dim": 84}, {"keys": [1], "dim": 85},
            {"keys": ["KeyT"]}, {}, None,
        ):
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, "Invalid user input observation"):
                user_input_vector(data)
        # A declared key is validated like a command key code, hard.
        with self.assertRaisesRegex(ValueError, "user_input is required"):
            user_input_vector({"keys": [""], "dim": 85})

    def test_declared_keys_read_the_pressed_set_in_declaration_order(self):
        _command_input.set_pressed_keys({"KeyW", "Space", "KeyT"})
        result = vector(["w", "Space", "ArrowUp"])
        np.testing.assert_array_equal(result[:3], [1.0, 1.0, 0.0])
        # A key Python reads is claimed for the page, in its normalized form.
        self.assertEqual(_command_input.queried_key_codes(), {"KeyW", "Space", "ArrowUp"})

    def test_an_undeclared_key_code_is_refused(self):
        with self.assertRaisesRegex(ValueError, "user_input must be a KeyboardEvent.code"):
            vector(["not a key"])

    def test_gamepad_slots_follow_connected_pads_in_index_order(self):
        _command_input.set_gamepads([
            {"id": "pad-7", "index": 7, "connected": True, "axes": [0.25, -1.0, 0.0, 0.5],
             "buttons": [{"pressed": True, "value": 1.0}] + [{"pressed": False, "value": 0.0}] * 16},
            {"id": "pad-2", "index": 2, "connected": True, "axes": [0.0, 0.0, 0.0, 0.0],
             "buttons": [{"pressed": False, "value": 0.6}] + [{"pressed": False, "value": 0.0}] * 16},
            {"id": "pad-9", "index": 9, "connected": False, "axes": [1.0], "buttons": []},
        ])
        result = vector(["KeyT"])
        # Slot 0 is pad 2 (lowest index): only its first button, pressed by value.
        np.testing.assert_array_equal(result[1:22], [0.0, 0.0, 0.0, 0.0, 1.0] + [0.0] * 16)
        # Slot 1 is pad 7: its four axes clamped, its first button pressed.
        np.testing.assert_allclose(result[22:43], [0.25, -1.0, 0.0, 0.5, 1.0] + [0.0] * 16)
        # Slots 2 and 3 have no pad.
        np.testing.assert_array_equal(result[43:], np.zeros(42, np.float32))

    def test_a_short_pad_reads_neutral_for_what_it_does_not_have(self):
        _command_input.set_gamepads([
            {"id": "pad-0", "index": 0, "connected": True, "axes": [2.0],
             "buttons": [{"pressed": False, "value": 0.0}]},
        ])
        result = vector([])
        self.assertEqual(result.shape, (84,))
        np.testing.assert_allclose(result[:4], [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_array_equal(result[4:], np.zeros(80, np.float32))

    def test_the_observation_reader_dispatches_the_node(self):
        result = get_mujoco_observation("obs-user-input", {"nodeData": {"keys": ["KeyT"], "dim": 85}})
        self.assertEqual(result.shape, (85,))
        with self.assertRaisesRegex(ValueError, 'unsupported observation type "obs-user"'):
            get_mujoco_observation("obs-user", {"nodeData": {}})


if __name__ == "__main__":
    unittest.main()
