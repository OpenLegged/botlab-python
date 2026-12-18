"""``obs-user-input``: the keyboard and gamepad state a ``user_input()`` node reads.

Python mirror of ``userInput.ts``: the declared keys in declaration order
(each normalized like a command key code and claimed for the page), then four
gamepad slots of four axes and 17 buttons each. A slot with no connected pad
reads neutral.
"""

import numpy as np

from ._values import _error

USER_INPUT_NODE_TYPE = "obs-user-input"
_GAMEPAD_AXES = 4
_GAMEPAD_BUTTONS = 17
_GAMEPAD_SLOTS = 4
_PAD_WIDTH = _GAMEPAD_AXES + _GAMEPAD_BUTTONS
# The four gamepad slots behind the declared keys.
_PAD_VECTOR_WIDTH = _GAMEPAD_SLOTS * _PAD_WIDTH


def user_input_vector(node_data):
    # _command_input imports this package: the import stays inside the call.
    from .._command_input import (
        add_queried_key_code,
        normalize_command_key_code,
        pressed_keys,
        resolve_gamepad_slot,
    )

    data = node_data or {}
    keys = data.get("keys")
    if (
        not isinstance(keys, list)
        or not all(isinstance(key, str) for key in keys)
        or data.get("dim") != len(keys) + _PAD_VECTOR_WIDTH
    ):
        raise _error("mujocoObservations", "Invalid user input observation")
    result = np.zeros(len(keys) + _PAD_VECTOR_WIDTH, dtype=np.float32)
    held = pressed_keys()
    for index, key in enumerate(keys):
        normalized = normalize_command_key_code(key, "user_input")
        # The page claims a key Python reads (preventDefault + forward), the
        # same as the browser's addPythonQueriedCommandKeyCode.
        add_queried_key_code(normalized)
        result[index] = 1.0 if normalized in held else 0.0
    for slot in range(_GAMEPAD_SLOTS):
        pad = resolve_gamepad_slot(slot)
        if pad is None:
            continue
        start = len(keys) + slot * _PAD_WIDTH
        axes = pad.get("axes") or ()
        for index in range(_GAMEPAD_AXES):
            value = float(axes[index]) if index < len(axes) else 0.0
            result[start + index] = min(1.0, max(-1.0, value))
        buttons = pad.get("buttons") or ()
        for index in range(_GAMEPAD_BUTTONS):
            button = buttons[index] if index < len(buttons) else None
            pressed = button is not None and (
                bool(button["pressed"]) or float(button.get("value") or 0.0) > 0.5
            )
            result[start + _GAMEPAD_AXES + index] = 1.0 if pressed else 0.0
    return result
