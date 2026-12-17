"""Interactive command input for the native runtime — TypeScript mirror.

Ports the browser's physical-input -> ``obs-commands`` pipeline so the native
runner computes, from the raw key / gamepad / touch state the presentation page
forwards over the display socket, the vector the browser worker would have
computed itself. Counterparts, one per browser source file:

- ``commandKeys.ts``: ``normalizeCommandKeyCode`` (``GAMEPAD_BUTTON_INDEX``).
- ``keyboardCommands.ts``: binding tables, axis config, the keyboard ramp.
- ``gamepadCommands.ts`` ``normalizeGamepadCommandConfig`` +
  ``joymap/commandRuntime.ts`` sampling + ``joymap/joymap.ts`` pad binding.
- ``touchCommands.ts``: declared touch buttons -> axis sampling.
- ``wbcCommands.ts``: button modes (combo -> command code).
- ``mujocoObservationCommands.ts`` ``commandVector`` orchestration
  (``interactiveCommandState`` / ``applyScriptCommandOverride``).

The input state is an explicit snapshot (``_INPUT``) written by the display
session; with nothing attached it is the neutral snapshot, so headless runs
keep the parameter-injected baseline. Both repositories replay the same
``tests/fixtures/command-input.json`` (mirrored from BotLab's
``scripts/fixtures/``; BotLab: ``src/domain/controls/commandInputGolden.test.ts``,
here: ``tests/runtime/test_command_input.py``), which pins the vector every
node produces at every step for identical input and clock.

Deliberate differences, documented in place: the browser samples gamepads on
``requestAnimationFrame`` and the worker applies them one frame late; the
runner samples at the control step from the latest snapshot, with the same
ramp clock semantics. The legacy ``useScriptCommandStore`` velocity override
and ``modeCommandCode`` injection have no production writer and are not
ported; touch buttons are.
"""

import json
import math
import re

import numpy as np

from . import _observations as obs

# ---------------------------------------------------------------------------
# commandKeys.ts
# ---------------------------------------------------------------------------

# 手柄按钮：Gamepad API standard mapping 的规范名 → 按钮下标（plan 契约层）。
GAMEPAD_BUTTON_INDEX = {
    "A": 0, "B": 1, "X": 2, "Y": 3,
    "LB": 4, "RB": 5, "LT": 6, "RT": 7,
    "Back": 8, "Start": 9, "LStick": 10, "RStick": 11,
    "DPadUp": 12, "DPadDown": 13, "DPadLeft": 14, "DPadRight": 15,
}

_PASSTHROUGH_KEY_CODES = (
    re.compile(r"^Key[A-Z]$"),
    re.compile(r"^Digit[0-9]$"),
    re.compile(r"^Numpad[0-9]$"),
    re.compile(r"^Arrow(Up|Down|Left|Right)$"),
    re.compile(r"^F([1-9]|1[0-2])$"),
)
# W3C 标点键码：只收 code 本身，不收 "," "." 之类字符别名（plan 契约不接受别名）。
_EXACT_KEY_CODES = frozenset({
    "Enter", "Backspace", "Tab", "Space", "Escape",
    "ShiftLeft", "ShiftRight", "ControlLeft", "ControlRight",
    "AltLeft", "AltRight", "MetaLeft", "MetaRight",
    "Comma", "Period", "Slash", "Semicolon", "Quote",
    "BracketLeft", "BracketRight", "Backslash", "Minus", "Equal", "Backquote",
})
_NAMED_KEY_CODES = {
    "space": "Space",
    "enter": "Enter",
    "return": "Enter",
    "backspace": "Backspace",
    "tab": "Tab",
    "esc": "Escape",
    "escape": "Escape",
    "shift": "ShiftLeft",
    "shiftleft": "ShiftLeft",
    "shiftright": "ShiftRight",
    "ctrl": "ControlLeft",
    "control": "ControlLeft",
    "controlleft": "ControlLeft",
    "controlright": "ControlRight",
    "alt": "AltLeft",
    "altleft": "AltLeft",
    "altright": "AltRight",
    "meta": "MetaLeft",
    "metaleft": "MetaLeft",
    "metaright": "MetaRight",
}


def _js_string(value):
    """JS ``String(value ?? '')`` for the plan value shapes (strings, numbers, bools)."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def normalize_command_key_code(value, field="key"):
    raw = _js_string(value).strip()
    if not raw:
        raise ValueError(f"{field} is required")
    if any(pattern.match(raw) for pattern in _PASSTHROUGH_KEY_CODES):
        return raw
    if raw in _EXACT_KEY_CODES:
        return raw
    if re.match(r"^[a-z]$", raw, re.IGNORECASE):
        return f"Key{raw.upper()}"
    if re.match(r"^[0-9]$", raw):
        return f"Digit{raw}"
    named = _NAMED_KEY_CODES.get(raw.lower())
    if named:
        return named
    raise ValueError(
        f"{field} must be a KeyboardEvent.code value, a letter, a digit, or an arrow key"
    )


# ---------------------------------------------------------------------------
# keyboardCommands.ts — binding tables
# ---------------------------------------------------------------------------

DEFAULT_COMMAND_KEY_BINDINGS = {
    "forward": "KeyW",
    "backward": "KeyS",
    "left": "KeyA",
    "right": "KeyD",
    "yawLeft": "KeyQ",
    "yawRight": "KeyE",
}
DEFAULT_KEYBOARD_COMMAND_MIN = (-1.0, -1.0, -1.0)
DEFAULT_KEYBOARD_COMMAND_MAX = (1.0, 1.0, 1.0)
DEFAULT_KEYBOARD_COMMAND_RAMP_RATE = 4.0
FORWARD_ACTIVE_EPSILON = 1e-4
BUTTON_MODES = ("keyboard-buttons", "gamepad-buttons", "keyboard-gamepad-buttons")


def _is_array_like(raw):
    return isinstance(raw, (list, tuple, np.ndarray))


def _is_blank(raw):
    return raw is None or (isinstance(raw, str) and raw == "")


def _number_list(raw, field):
    """``finiteNumberList`` input decoding: null/'' -> None, string or array -> numbers.
    Length and finiteness are the caller's checks (same order as the TS)."""
    if _is_blank(raw):
        return None
    if isinstance(raw, str):
        parts = [part for part in re.split(r"[\s,]+", raw) if part]
        return [obs._number(part) for part in parts]
    if _is_array_like(raw):
        return [obs._number(item) for item in raw]
    raise ValueError(f"[keyboardCommands] {field} must be a number list")


def _all_finite(values, field):
    if any(not math.isfinite(value) for value in values):
        raise ValueError(f"[keyboardCommands] {field} contains a non-finite number")


def command_magnitude_flags(config, dim):
    """幅值轴标志：``magnitude`` 布尔向量，长度 = dim；缺省全 false（巡航语义）。"""
    raw = config.get("magnitude")
    if _is_blank(raw):
        return [False] * dim
    if isinstance(raw, str) or not _is_array_like(raw):
        raise ValueError("[keyboardCommands] magnitude must be a boolean list")
    flags = list(raw)
    if any(not isinstance(flag, (bool, np.bool_)) for flag in flags):
        raise ValueError("[keyboardCommands] magnitude must contain booleans")
    if len(flags) != dim:
        raise ValueError(f"[keyboardCommands] magnitude must contain exactly {dim} flags")
    return [bool(flag) for flag in flags]


def _required_command_bounds(raw, field, dim):
    if _is_blank(raw):
        raise ValueError(
            f"[keyboardCommands] commandBindings requires a full {field} vector"
        )
    values = _number_list(raw, field)
    if len(values) != dim:
        raise ValueError(f"[keyboardCommands] {field} must contain exactly {dim} numbers")
    _all_finite(values, field)
    return values


def _command_parameter_names(config, dim):
    raw = config.get("parameterNames")
    if not _is_array_like(raw):
        raise ValueError("[keyboardCommands] named commandBindings require parameterNames")
    if len(raw) != dim:
        raise ValueError(
            f"[keyboardCommands] parameterNames must contain exactly {dim} names"
        )
    if any(not isinstance(value, str) for value in raw):
        raise ValueError("[keyboardCommands] parameterNames must contain names")
    # 空串是常量轴占位：无名可绑，名字绑定自然找不到它。
    names = [value.strip() for value in raw]
    named = [name for name in names if name != ""]
    if len(set(named)) != len(named):
        raise ValueError("[keyboardCommands] parameterNames must be unique")
    return names


def _command_binding_index(key, config, dim, names):
    # YAML 会把 ``0:`` 读成 int key；TS 侧对象 key 恒为字符串。
    if isinstance(key, int) and not isinstance(key, bool):
        key = str(key)
    if not isinstance(key, str):
        raise ValueError(f"[keyboardCommands] commandBindings has invalid axis {key!r}")
    if re.match(r"^(0|[1-9]\d*)$", key):
        index = int(key)
        if index >= dim:
            raise ValueError(
                f"[keyboardCommands] commandBindings axis {index} is outside dim {dim}"
            )
        return index, names
    resolved_names = names if names is not None else _command_parameter_names(config, dim)
    if key not in resolved_names:
        raise ValueError(f'[keyboardCommands] commandBindings has unknown parameter "{key}"')
    return resolved_names.index(key), resolved_names


def _optional_command_key(raw, field):
    if raw is None or raw is False or (isinstance(raw, str) and raw == ""):
        return None
    return normalize_command_key_code(raw, field)


def _configured_command_key_axis_bindings(config, dim):
    raw = config.get("commandBindings")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(
            "[keyboardCommands] "
            "commandBindings must be an object keyed by parameter name or axis index"
        )
    if not raw:
        raise ValueError("[keyboardCommands] commandBindings must contain at least one axis")
    minimum = _required_command_bounds(config.get("cmdMin"), "cmdMin", dim)
    maximum = _required_command_bounds(config.get("cmdMax"), "cmdMax", dim)
    seen_axes = set()
    names = None
    magnitude = command_magnitude_flags(config, dim)

    bindings = []
    for key, rule in raw.items():
        index, names = _command_binding_index(key, config, dim, names)
        if index in seen_axes:
            raise ValueError(
                f"[keyboardCommands] commandBindings defines axis {index} more than once"
            )
        seen_axes.add(index)
        if not isinstance(rule, dict):
            raise ValueError(f"[keyboardCommands] commandBindings.{key} must be an object")
        if minimum[index] > maximum[index]:
            raise ValueError(f"[keyboardCommands] cmdMin[{index}] must be <= cmdMax[{index}]")
        unknown = sorted(set(rule) - {"increase", "decrease"})
        if unknown:
            raise ValueError(
                f"[keyboardCommands] commandBindings.{key} has unknown fields "
                + ", ".join(unknown)
            )
        increase = _optional_command_key(rule.get("increase"), f"commandBindings.{key}.increase")
        decrease = _optional_command_key(rule.get("decrease"), f"commandBindings.{key}.decrease")
        if increase is None and decrease is None:
            raise ValueError(
                f"[keyboardCommands] commandBindings.{key} requires increase or decrease"
            )
        bindings.append({
            "index": index,
            "min": minimum[index],
            "max": maximum[index],
            "increase": increase,
            "decrease": decrease,
            "magnitude": magnitude[index],
        })

    keys = [
        key
        for binding in bindings
        for key in (binding["increase"], binding["decrease"])
        if key is not None
    ]
    if len(set(keys)) != len(keys):
        raise ValueError("[keyboardCommands] command binding keys must be unique")
    return bindings


def _key_bindings_from_config(config):
    def binding(raw, fallback, field):
        if raw is False:
            return None
        return normalize_command_key_code(fallback if raw is None else raw, field)

    return {
        "forward": binding(config.get("keyForward"), DEFAULT_COMMAND_KEY_BINDINGS["forward"], "keyForward"),
        "backward": binding(config.get("keyBackward"), DEFAULT_COMMAND_KEY_BINDINGS["backward"], "keyBackward"),
        "left": binding(config.get("keyLeft"), DEFAULT_COMMAND_KEY_BINDINGS["left"], "keyLeft"),
        "right": binding(config.get("keyRight"), DEFAULT_COMMAND_KEY_BINDINGS["right"], "keyRight"),
        "yawLeft": binding(config.get("keyYawLeft"), DEFAULT_COMMAND_KEY_BINDINGS["yawLeft"], "keyYawLeft"),
        "yawRight": binding(config.get("keyYawRight"), DEFAULT_COMMAND_KEY_BINDINGS["yawRight"], "keyYawRight"),
    }


def command_key_axis_bindings(config, dim):
    configured = _configured_command_key_axis_bindings(config, dim)
    if configured is not None:
        return configured

    axis = obs.command_axis_config(config, dim)
    magnitude = command_magnitude_flags(config, dim)
    keys = _key_bindings_from_config(config)
    indices, minimum, maximum = axis["indices"], axis["min"], axis["max"]
    return [
        {"index": indices[0], "min": minimum[0], "max": maximum[0],
         "increase": keys["forward"], "decrease": keys["backward"], "magnitude": magnitude[indices[0]]},
        {"index": indices[1], "min": minimum[1], "max": maximum[1],
         "increase": keys["left"], "decrease": keys["right"], "magnitude": magnitude[indices[1]]},
        {"index": indices[2], "min": minimum[2], "max": maximum[2],
         "increase": keys["yawLeft"], "decrease": keys["yawRight"], "magnitude": magnitude[indices[2]]},
    ]


# ---------------------------------------------------------------------------
# Input snapshot (what the presentation page forwards)
# ---------------------------------------------------------------------------

# 键盘按住的 KeyboardEvent.code 集合；手柄快照（编辑器 ``gamepad`` 命令的 pads：
# {id, index, connected, axes, buttons: [{pressed, value}]}）；触控按钮 id 集合。
_INPUT = {
    "pressed_keys": frozenset(),
    "gamepads": (),
    "touch_enabled": False,
    "touch_buttons": frozenset(),
}

# 各命令节点的键盘 / 摇杆斜坡状态（插入序：摇杆自动连接按模块序挑第一个未用手柄）。
_keyboard_states = {}
_gamepad_runtimes = {}
_gamepad_runtime_keys = {}
_last_gamepads = ()
# 各命令节点最近一次实体输入活跃状态（键盘按键/手柄轴偏置）：command_vector 每步
# 计算时刷新，供 CLI/AI 占有期间的参数回读查询——实体输入激活的节点外部命令值让位。
_manual_active_by_node = {}


def _require_now_seconds(now_seconds, scope):
    if (
        isinstance(now_seconds, bool)
        or not isinstance(now_seconds, (int, float))
        or not math.isfinite(now_seconds)
        or now_seconds < 0
    ):
        raise ValueError(f"[{scope}] nowSeconds must be a finite non-negative number")
    return float(now_seconds)


def set_pressed_keys(codes):
    _INPUT["pressed_keys"] = frozenset(codes)


def set_gamepads(pads):
    """Replace the gamepad snapshot with the page's ``navigator.getGamepads()``."""
    _INPUT["gamepads"] = tuple(pads)


def set_touch(enabled, button_ids):
    _INPUT["touch_enabled"] = bool(enabled)
    _INPUT["touch_buttons"] = frozenset(button_ids)


def set_input_snapshot(samples):
    """Install one complete physical-input snapshot (the ``keys`` / ``gamepad``
    / ``touch`` samples of :func:`botlab._runtime._display.parse_input_snapshot`),
    returning the state to hand to :func:`restore_input_snapshot` afterwards.

    A source without a sample in ``samples`` is neutral for the call: the
    snapshot is complete, not a patch.
    """
    previous = _INPUT.copy()
    by_type = {sample["type"]: sample for sample in samples}
    set_pressed_keys(by_type.get("keys", {}).get("pressed", ()))
    set_gamepads(by_type.get("gamepad", {}).get("pads", ()))
    touch = by_type.get("touch", {})
    set_touch(touch.get("active", False), touch.get("pressed", ()))
    return previous


def restore_input_snapshot(previous):
    """Put back the state :func:`set_input_snapshot` returned."""
    _INPUT.update(previous)


def gamepads():
    """Every pad the page reported, connected or not (``navigator.getGamepads()``)."""
    return _INPUT["gamepads"]


def pressed_keys():
    return _INPUT["pressed_keys"]


# Keys an ``obs-user-input`` node declared (keyboardCommands.ts
# ``pythonQueriedCommandKeyCodes``): the presentation page claims them, the
# same way it claims the keys a Python controller asks ``key_pressed`` about.
_queried_key_codes = set()


def add_queried_key_code(code):
    _queried_key_codes.add(code)


def queried_key_codes():
    return frozenset(_queried_key_codes)


def reset_input_state():
    """Drop per-episode interactive ramp states on reset (aligned with BotLab's
    ``ControlCommandInputState.reset()``): keyboard ramps, gamepad stick ramps,
    and touch buttons. The pressed-key / gamepad snapshots are the page's to
    report."""
    _keyboard_states.clear()
    for runtime in _gamepad_runtimes.values():
        runtime.module.destroy()
    _gamepad_runtimes.clear()
    _gamepad_runtime_keys.clear()
    global _last_gamepads
    _last_gamepads = ()
    _INPUT["touch_enabled"] = False
    _INPUT["touch_buttons"] = frozenset()


# The last command vector by parameter name per obs-commands node (the
# browser's ``reportCommand`` per node); the display session publishes the
# merged view to the page on change.
_readback = {}


def report_command_readback(node_id, node_data, values):
    """Record one obs-commands node's final vector; constant axes (empty
    parameter name) are not read back."""
    names = node_data.get("parameterNames") or ()
    _readback[node_id] = {
        str(name): float(values[index])
        for index, name in enumerate(names)
        if name and index < len(values)
    }


def command_readback(node_ids=None):
    """The last command values by parameter name: every node's, or only the
    nodes named in ``node_ids`` (one session's or plan's nodes, when several
    share the process)."""
    merged = {}
    for node_id in _readback if node_ids is None else node_ids:
        merged.update(_readback.get(node_id, ()))
    return merged


def release_command_node(node_id):
    """``releaseKeyboardCommandNode`` + ``releaseGamepadCommandNode``: the node's
    ramp states go with its controller."""
    for key in (node_id, f"{node_id}:keyboard"):
        _keyboard_states.pop(key, None)
    runtime = _gamepad_runtimes.pop(node_id, None)
    if runtime is not None:
        runtime.module.destroy()
    _gamepad_runtime_keys.pop(node_id, None)
    _manual_active_by_node.pop(node_id, None)
    _readback.pop(node_id, None)


def release_all_command_nodes():
    """Every command node is gone (a test ends): a node left behind would keep
    a pad claimed and its last vector in the merged readback."""
    for node_id in list(_readback.keys() | _gamepad_runtimes.keys() | _manual_active_by_node.keys()):
        release_command_node(node_id)
    suffix = ":keyboard"
    for key in list(_keyboard_states):
        release_command_node(key[:-len(suffix)] if key.endswith(suffix) else key)


def command_node_manual_active(node_id):
    return node_id is not None and _manual_active_by_node.get(node_id, False)


def _key_is_pressed(code):
    return code is not None and code in _INPUT["pressed_keys"]


def keyboard_axis_command_active(config, dim, *, bindings=None):
    if not obs._is_integer(dim) or dim < 1:
        raise ValueError("[keyboardCommands] command dim must be a positive integer")
    if bindings is None:
        bindings = command_key_axis_bindings(config, int(dim))
    return any(
        _key_is_pressed(binding["increase"]) or _key_is_pressed(binding["decrease"])
        for binding in bindings
    )


# ---------------------------------------------------------------------------
# keyboardCommands.ts — the ramp
# ---------------------------------------------------------------------------


class _KeyboardState:
    __slots__ = ("values", "last_seconds", "binding_key")

    def __init__(self, values, last_seconds, binding_key):
        self.values = values
        self.last_seconds = last_seconds
        self.binding_key = binding_key


def _axis_target(positive, negative, minimum, maximum, neutral):
    if positive == negative:
        return neutral
    return maximum if positive else minimum


# 幅值轴目标：increase = +参数值、decrease = −参数值（夹在轴区间内）；无按键回 0。
# 参数值是符号幅值：滑块设 −0.1 时 W 指令 −0.1、S 指令 +0.1。
def _magnitude_axis_target(positive, negative, value, minimum, maximum):
    if positive == negative:
        return 0.0
    target = value if positive else -value
    return min(max(target, minimum), maximum)


def _move_linearly(current, target, max_step):
    delta = target - current
    if abs(delta) <= max_step:
        return target
    return current + math.copysign(max_step, delta)


def keyboard_command_vector(node_id, config, output, now_seconds, *, bindings=None):
    dim = len(output)
    if bindings is None:
        bindings = command_key_axis_bindings(config, dim)

    raw_ramp = config.get("rampRate")
    ramp_rate = DEFAULT_KEYBOARD_COMMAND_RAMP_RATE if raw_ramp is None else obs._number(raw_ramp)
    if not math.isfinite(ramp_rate) or ramp_rate < 0:
        raise ValueError("[keyboardCommands] rampRate must be a non-negative number")

    now = _require_now_seconds(now_seconds, "keyboardCommands")
    binding_key = json.dumps(bindings, sort_keys=True)
    state = _keyboard_states.get(node_id)
    if state is None or len(state.values) != dim or state.binding_key != binding_key:
        state = _KeyboardState(output.astype(np.float32).copy(), now, binding_key)
        # 幅值轴的斜坡状态从 0 起步（不是参数值），否则创建瞬间会带着参数值冲向 0。
        for binding in bindings:
            if binding["magnitude"]:
                state.values[binding["index"]] = 0.0
        _keyboard_states[node_id] = state

    if state.last_seconds is not None and now < state.last_seconds:
        raise ValueError(
            f"[keyboardCommands] nowSeconds moved backwards from "
            f"{state.last_seconds} to {now} without resetting ramp state"
        )
    dt = 0.0 if state.last_seconds is None else min(now - state.last_seconds, 0.25)
    state.last_seconds = now
    max_step = math.inf if ramp_rate == 0 else ramp_rate * dt

    # 无键绑定的幅值轴（如只接手柄的轴）也按幅值语义静息在 0。
    bound_indexes = {binding["index"] for binding in bindings}
    magnitude = command_magnitude_flags(config, dim)
    for index in range(dim):
        if magnitude[index] and index not in bound_indexes:
            output[index] = 0.0

    for binding in bindings:
        parameter_value = float(output[binding["index"]])
        if not math.isfinite(parameter_value) or parameter_value == 0.0:
            parameter_value = 0.0
        positive = _key_is_pressed(binding["increase"])
        negative = _key_is_pressed(binding["decrease"])
        if binding["magnitude"]:
            target = _magnitude_axis_target(
                positive, negative, parameter_value, binding["min"], binding["max"]
            )
        else:
            target = _axis_target(
                positive, negative, binding["min"], binding["max"], parameter_value
            )
        state.values[binding["index"]] = _move_linearly(
            float(state.values[binding["index"]]), target, max_step
        )
        output[binding["index"]] = state.values[binding["index"]]

    return output


# ---------------------------------------------------------------------------
# gamepadCommands.ts + joymap/joymap.ts + joymap/commandWorker.ts
# ---------------------------------------------------------------------------

DEFAULT_GAMEPAD_COMMAND_DEADZONE = 0.06
DEFAULT_GAMEPAD_COMMAND_RAMP_RATE = 6.0
# 旧 plan（还没有 gamepadBindings 字段）的缺省槽序：向量轴 [0,1,2] 依次绑
# 左摇杆 Y（前进）、左摇杆 X（横移）、右摇杆 X（转向）——发布工程靠它不重编译。
DEFAULT_GAMEPAD_COMMAND_SLOTS = (
    {"stick": "L", "stickAxis": 1, "invert": True},
    {"stick": "L", "stickAxis": 0, "invert": True},
    {"stick": "R", "stickAxis": 0, "invert": True},
)


class _QueryModule:
    """``createQueryModule`` with the default stick table (L = axes 0/1, R = axes
    2/3) and ``clampThreshold: false``: the worker only ever reads sticks."""

    def __init__(self, pad_id, slot, threshold):
        self.pad_id = pad_id
        self.slot = slot
        self.threshold = threshold
        self.bound_pad_id = None
        self.connected = bool(pad_id) or slot is not None
        self.axes = ()
        self.prev_axes = ()

    def get_pad_id(self):
        # 槽位绑定下 getPadId 汇报当前绑到的手柄 id（未绑到为 null）。
        return self.bound_pad_id if self.slot is not None else self.pad_id

    def is_connected(self):
        return self.connected

    def connect(self, pad_id=None):
        self.connected = True
        if pad_id and self.slot is None:
            self.pad_id = pad_id

    def disconnect(self):
        self.connected = False
        self.bound_pad_id = None

    def destroy(self):
        self.disconnect()
        self.axes = ()
        self.prev_axes = ()

    def update(self, pad):
        self.prev_axes = self.axes
        self.axes = tuple(float(value) for value in pad["axes"])
        self.bound_pad_id = pad["id"]

    def get_stick(self, name):
        if not self.connected:
            return (0.0, 0.0)
        indexes = (0, 1) if name == "L" else (2, 3)
        values = [self.axes[i] if i < len(self.axes) else 0.0 for i in indexes]
        # isStickSignificant: threshold^2 < |v|^2; below it roundSticks returns zeros.
        if not self.threshold * self.threshold < sum(value * value for value in values):
            return (0.0, 0.0)
        return (values[0], values[1])


class _GamepadRuntime:
    __slots__ = ("config", "module", "values", "last_seconds")

    def __init__(self, config, module, values, last_seconds):
        self.config = config
        self.module = module
        self.values = values
        self.last_seconds = last_seconds


def _pad_valid(pad):
    # gamepadIsValid
    return bool(
        pad.get("connected")
        and pad.get("id")
        and len(pad.get("axes") or ()) > 0
        and len(pad.get("buttons") or ()) > 0
    )


def _gamepads_by_slot(gamepads):
    # joymapGamepadsBySlot: valid connected pads in ascending index order.
    return sorted((pad for pad in gamepads if _pad_valid(pad)), key=lambda pad: pad["index"])


def _connected_gamepads(gamepads=None):
    # gamepadInput.connectedGamepads(): every connected pad, validity aside.
    source = _INPUT["gamepads"] if gamepads is None else gamepads
    return [pad for pad in source if pad.get("connected")]


def _pad_button_pressed(buttons, index):
    button = buttons[index] if index < len(buttons) else None
    if button is None:
        return False
    return bool(button["pressed"]) or float(button.get("value") or 0.0) > 0.5


def gamepad_button_pressed(name):
    """``gamepadButtonPressed``: any pad's button (standard mapping name)."""
    index = GAMEPAD_BUTTON_INDEX.get(name)
    if index is None:
        raise ValueError(f"[gamepadCommands] unknown gamepad button {name}")
    for pad in _INPUT["gamepads"]:
        buttons = pad.get("buttons") or ()
        if index < len(buttons) and bool(buttons[index]["pressed"]):
            return True
    return False


def resolve_gamepad(config):
    """``resolveGamepad`` (gamepadInput.ts): padId match, else the first connected pad."""
    pads = _connected_gamepads()
    if not pads:
        return None
    pad_id = _js_string(config.get("gamepadPadId")).strip()
    if not pad_id:
        return pads[0]
    matches = [pad for pad in pads if pad["id"] == pad_id]
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    raw_index = config.get("gamepadPadIndex")
    if raw_index is not None and not (isinstance(raw_index, str) and raw_index == ""):
        want = obs._number(raw_index)
        for pad in matches:
            if pad["index"] == want:
                return pad
    return matches[0]


def resolve_gamepad_slot(slot):
    """``resolveGamepadSlot``: the Nth connected pad in ascending index order."""
    pads = sorted(_connected_gamepads(), key=lambda pad: pad["index"])
    return pads[slot] if slot < len(pads) else None


def _parse_stick(raw, field):
    if raw in ("L", "R"):
        return raw
    raise ValueError(f"[gamepadCommands] {field} must be L or R")


def _parse_stick_axis(raw, field):
    if isinstance(raw, bool) or raw not in (0, 1):
        raise ValueError(f"[gamepadCommands] {field} must be 0 or 1")
    return int(raw)


def _number_field(raw, field, fallback):
    if _is_blank(raw):
        return fallback
    value = obs._number(raw)
    if not math.isfinite(value):
        raise ValueError(f"[gamepadCommands] {field} must be finite")
    return value


def _command_axis_index(axis_key, names, dim):
    if not isinstance(axis_key, str):
        raise ValueError(
            f"[gamepadCommands] gamepadBindings axis {axis_key!r} is not a command axis"
        )
    if re.match(r"^\d+$", axis_key):
        index = int(axis_key)
        if index >= dim:
            raise ValueError(
                f"[gamepadCommands] gamepadBindings axis {axis_key} is outside dim {dim}"
            )
        return index
    if axis_key not in names:
        raise ValueError(
            f"[gamepadCommands] gamepadBindings axis {axis_key} is not a command axis"
        )
    return names.index(axis_key)


# 一个摇杆槽驱动一个命令轴。幅值轴：从 0 向 ±|参数当前值| 插值（output 是本步
# 参数值基底；config 每步 upsert，幅值随参数实时）。巡航轴：从参数值向端点插值。
def _command_slot(binding, index, minimum, maximum, magnitude, output):
    if magnitude[index]:
        scale = abs(float(output[index]))
        scale = scale if math.isfinite(scale) else 0.0
        return {**binding, "index": index, "min": -scale, "max": scale}
    return {**binding, "index": index, "min": minimum, "max": maximum}


def _plan_slots(config, output, magnitude):
    raw = config.get("gamepadBindings")
    if _is_blank(raw):
        return None
    if not isinstance(raw, dict):
        raise ValueError("[gamepadCommands] gamepadBindings must be a mapping")
    dim = len(output)
    raw_names = config.get("parameterNames")
    names = [str(name) for name in raw_names] if _is_array_like(raw_names) else []
    minimum = _required_command_bounds(config.get("cmdMin"), "cmdMin", dim)
    maximum = _required_command_bounds(config.get("cmdMax"), "cmdMax", dim)
    slots = []
    used_slots = set()
    for raw_axis_key, raw_binding in raw.items():
        axis_key = (
            str(raw_axis_key)
            if isinstance(raw_axis_key, int) and not isinstance(raw_axis_key, bool)
            else raw_axis_key
        )
        index = _command_axis_index(axis_key, names, dim)
        if not isinstance(raw_binding, dict):
            raise ValueError(f"[gamepadCommands] gamepadBindings.{axis_key} must be a mapping")
        stick = _parse_stick(raw_binding.get("stick"), f"gamepadBindings.{axis_key}.stick")
        stick_axis = _parse_stick_axis(raw_binding.get("axis"), f"gamepadBindings.{axis_key}.axis")
        invert = raw_binding.get("invert")
        if invert is not None and not isinstance(invert, bool):
            raise ValueError(
                f"[gamepadCommands] gamepadBindings.{axis_key}.invert must be a boolean"
            )
        invert = True if invert is None else invert
        slot_key = f"{stick}{stick_axis}"
        if slot_key in used_slots:
            raise ValueError(
                f"[gamepadCommands] gamepadBindings stick {slot_key} drives two axes"
            )
        used_slots.add(slot_key)
        slots.append(_command_slot(
            {"stick": stick, "stickAxis": stick_axis, "invert": invert},
            index, minimum[index], maximum[index], magnitude, output,
        ))
    return slots


def _parse_deadzone(raw):
    value = _number_field(raw, "gamepadDeadzone", DEFAULT_GAMEPAD_COMMAND_DEADZONE)
    if value < 0 or value >= 1:
        raise ValueError("[gamepadCommands] gamepadDeadzone must be >= 0 and < 1")
    return value


def _parse_non_negative_number(raw, field, fallback):
    value = _number_field(raw, field, fallback)
    if value < 0:
        raise ValueError(f"[gamepadCommands] {field} must be >= 0")
    return value


def normalize_gamepad_command_config(node_id, config, output):
    dim = len(output)
    magnitude = command_magnitude_flags(config, dim)

    slots = _plan_slots(config, output, magnitude)
    if slots is None:
        # 旧 plan（还没有 gamepadBindings 字段）：固定三槽缺省序，行为与历史一致。
        if dim < 3:
            raise ValueError("[gamepadCommands] gamepad obs-commands requires dim >= 3")
        axis = obs.command_axis_config(config, dim)
        slots = [
            _command_slot(
                binding, axis["indices"][i], axis["min"][i], axis["max"][i], magnitude, output
            )
            for i, binding in enumerate(DEFAULT_GAMEPAD_COMMAND_SLOTS)
        ]

    neutral = [float(value) for value in output]
    for slot in slots:
        if magnitude[slot["index"]]:
            neutral[slot["index"]] = 0.0

    pad_id = _js_string(config.get("gamepadPadId")).strip() or None
    # robot.commands(gamepad=N) 的 plan 字段：槽位绑定（第 N 个 connected 手柄，
    # index 升序）。缺省 null 保持 padId / 自动连接的旧行为。
    raw_slot = config.get("gamepadSlot")
    slot = None
    if raw_slot is not None and not (isinstance(raw_slot, str) and raw_slot == ""):
        value = obs._number(raw_slot)
        if not obs._is_integer(value) or not 0 <= value <= 3:
            raise ValueError(
                "[gamepadCommands] gamepadSlot must be an integer slot 0..3 when provided"
            )
        slot = int(value)
    return {
        "nodeId": node_id,
        "dim": dim,
        "neutral": neutral,
        "slots": slots,
        "rampRate": _parse_non_negative_number(
            config.get("rampRate"), "rampRate", DEFAULT_GAMEPAD_COMMAND_RAMP_RATE
        ),
        "deadzone": _parse_deadzone(config.get("gamepadDeadzone")),
        "padId": pad_id,
        "slot": slot,
    }


def _runtime_key(config):
    return json.dumps(
        {
            "nodeId": config["nodeId"],
            "padId": config["padId"],
            "slot": config["slot"],
            "deadzone": config["deadzone"],
            "slots": config["slots"],
            "dim": config["dim"],
        },
        sort_keys=True,
    )


def _configure_node(config):
    """``configure`` for one node: a changed runtime key recreates the module
    (and moves it to the end of the auto-connect order), like the worker."""
    node_id = config["nodeId"]
    key = _runtime_key(config)
    existing = _gamepad_runtimes.get(node_id)
    if existing is not None and _gamepad_runtime_keys.get(node_id) == key:
        existing.config = config
        return existing
    if existing is not None:
        del _gamepad_runtimes[node_id]
        existing.module.destroy()
    module = _QueryModule(pad_id=config["padId"], slot=config["slot"], threshold=config["deadzone"])
    runtime = _GamepadRuntime(
        config, module, np.array(config["neutral"], dtype=np.float32), None
    )
    _gamepad_runtimes[node_id] = runtime
    _gamepad_runtime_keys[node_id] = key
    return runtime


def _poll(gamepads):
    """``joymap.poll``: bind every module to its pad from the latest snapshot."""
    valid = [pad for pad in gamepads if _pad_valid(pad)]
    by_slot = sorted(valid, key=lambda pad: pad["index"])
    modules = [runtime.module for runtime in _gamepad_runtimes.values()]
    for module in modules:
        if module.slot is not None:
            # 槽位绑定：connected 手柄按 index 升序后的第 N 个；缺位即断开（热插拔）。
            pad = by_slot[module.slot] if module.slot < len(by_slot) else None
            if pad is not None:
                if not module.is_connected():
                    module.connect()
                module.update(pad)
            elif module.is_connected():
                module.disconnect()
            continue
        if not module.get_pad_id():
            used = {other.get_pad_id() for other in modules if other.get_pad_id()}
            unused = [pad["id"] for pad in valid if pad["id"] not in used]
            if unused:
                module.connect(unused[0])
        gamepad = next((pad for pad in valid if pad["id"] == module.get_pad_id()), None)
        if gamepad is not None:
            if not module.is_connected():
                module.connect()
            module.update(gamepad)
        elif module.is_connected():
            module.disconnect()


def _connected_pad(module, gamepads):
    # commandWorker.connectedPad reads the raw snapshot; the slot table filters.
    if module.slot is not None:
        by_slot = _gamepads_by_slot(gamepads)
        return by_slot[module.slot] if module.slot < len(by_slot) else None
    pad_id = module.get_pad_id()
    if not pad_id:
        return None
    return next((pad for pad in gamepads if pad["id"] == pad_id), None)


def _scaled_axis_target(value, minimum, maximum, neutral):
    if value > 0:
        return neutral + value * (maximum - neutral)
    if value < 0:
        return neutral + -value * (minimum - neutral)
    return neutral


def _slot_value(runtime, slot):
    stick = runtime.module.get_stick(slot["stick"])
    x, y = stick
    magnitude = math.hypot(x, y)
    raw = stick[slot["stickAxis"]]

    if magnitude > 0:
        deadzone = runtime.config["deadzone"]
        if magnitude <= deadzone:
            raw = 0.0
        else:
            # Radial deadzone rescale: continuous at the edge (0 at |v|=dz,
            # full at |v|=1), so small inputs respond and there is no jump.
            raw *= (magnitude - deadzone) / ((1 - deadzone) * magnitude)

    return -raw if slot["invert"] else raw


def _sample_runtime(runtime, now_seconds):
    """``computeRuntime``: the node's vector from the latest snapshot; neutral
    unless a pad is connected."""
    now = _require_now_seconds(now_seconds, "gamepadCommands")
    config = runtime.config
    pad = _connected_pad(runtime.module, _last_gamepads)
    if not runtime.module.is_connected() or pad is None:
        runtime.values = np.array(config["neutral"], dtype=np.float32)
        runtime.last_seconds = None
        return runtime.values

    if runtime.last_seconds is not None and now < runtime.last_seconds:
        raise ValueError(
            f"[gamepadCommands] nowSeconds moved backwards from "
            f"{runtime.last_seconds} to {now} without resetting ramp state"
        )
    dt = 0.0 if runtime.last_seconds is None else min(now - runtime.last_seconds, 0.25)
    runtime.last_seconds = now
    max_step = math.inf if config["rampRate"] == 0 else config["rampRate"] * dt
    output = np.array(config["neutral"], dtype=np.float32)

    for slot in config["slots"]:
        neutral = config["neutral"][slot["index"]]
        target = _scaled_axis_target(_slot_value(runtime, slot), slot["min"], slot["max"], neutral)
        runtime.values[slot["index"]] = _move_linearly(
            float(runtime.values[slot["index"]]), target, max_step
        )
        output[slot["index"]] = runtime.values[slot["index"]]

    runtime.values = output
    return output


def gamepad_command_vector(node_id, config, output, now_seconds):
    """``gamepadCommandVector``: upsert the node's config, sample every runtime
    against the latest snapshot at the frozen step simulation time, and copy
    this node's vector in."""
    now = _require_now_seconds(now_seconds, "gamepadCommands")
    runtime = _configure_node(normalize_gamepad_command_config(node_id, config, output))
    global _last_gamepads
    _last_gamepads = _INPUT["gamepads"]
    _poll(_last_gamepads)
    for other in _gamepad_runtimes.values():
        _sample_runtime(other, now)
    vector = runtime.values
    if runtime.module.is_connected() and len(vector) == len(output):
        output[:] = vector
    else:
        # 手柄未连接：幅值轴静息 0（output 此处还是参数值基底，不能当指令用）。
        magnitude = command_magnitude_flags(config, len(output))
        for index in range(len(output)):
            if magnitude[index]:
                output[index] = 0.0
    return output


# ---------------------------------------------------------------------------
# touchCommands.ts
# ---------------------------------------------------------------------------

TOUCH_BUTTON_SLOTS = ("left", "right")
TOUCH_BUTTON_ICONS = ("chevrons-up", "chevrons-down", "chevron-left", "chevron-right")
_TOUCH_DIRECTIONS = ("increase", "decrease")


def _touch_error(message):
    return ValueError(f"[touchCommands] {message}")


def touch_bindings_from_config(config):
    """plan 节点 data 的 touchBindings：缺失返回 None（缺省三键路径），坏形状硬失败。

    Only the axis keys are consumed here (button layout is the page's); the
    shape is still validated whole so a malformed plan fails the same way on
    both sides."""
    raw = config.get("touchBindings")
    if _is_blank(raw):
        return None
    if not isinstance(raw, dict):
        raise _touch_error("touchBindings must be a mapping")
    bindings = {}
    for axis, directions in raw.items():
        if isinstance(axis, int) and not isinstance(axis, bool):
            axis = str(axis)
        if not axis:
            raise _touch_error("touchBindings axis keys must be non-empty")
        if not isinstance(directions, dict):
            raise _touch_error(f"touchBindings.{axis} must be a mapping")
        entry = {}
        for direction in _TOUCH_DIRECTIONS:
            button = directions.get(direction)
            if button is None:
                continue
            if not isinstance(button, dict):
                raise _touch_error(f"touchBindings.{axis}.{direction} must be a mapping")
            unknown = sorted(set(button) - {"slot", "icon", "label"})
            if unknown:
                raise _touch_error(
                    f"touchBindings.{axis}.{direction} has unknown fields {', '.join(unknown)}"
                )
            if button.get("slot") not in TOUCH_BUTTON_SLOTS:
                raise _touch_error(
                    f"touchBindings.{axis}.{direction}.slot must be one of "
                    + str(list(TOUCH_BUTTON_SLOTS))
                )
            if button.get("icon") not in TOUCH_BUTTON_ICONS:
                raise _touch_error(
                    f"touchBindings.{axis}.{direction}.icon must be one of "
                    + str(list(TOUCH_BUTTON_ICONS))
                )
            label = button.get("label")
            if isinstance(label, str):
                if not label:
                    raise _touch_error(f"touchBindings.{axis}.{direction}.label must be non-empty")
            elif isinstance(label, dict):
                if not isinstance(label.get("en"), str):
                    raise _touch_error(
                        f'touchBindings.{axis}.{direction}.label must include an "en" entry'
                    )
            else:
                raise _touch_error(
                    f"touchBindings.{axis}.{direction}.label must be a string or a {{en, zh}} mapping"
                )
            entry[direction] = button
        if not entry.get("increase") and not entry.get("decrease"):
            raise _touch_error(f"touchBindings.{axis} requires increase or decrease")
        bindings[axis] = entry
    if not bindings:
        raise _touch_error("touchBindings must not be empty")
    return bindings


def _touch_axis_index(axis, parameter_names, dim):
    # 绑定轴键 → 命令轴下标：数字串直接作下标，参数名查 parameterNames。
    if re.match(r"^\d+$", axis):
        index = int(axis)
        if index >= dim:
            raise _touch_error(f"touchBindings axis {axis} is outside dim {dim}")
        return index
    if axis not in parameter_names:
        raise _touch_error(f"touchBindings axis {axis} is not a command axis")
    return parameter_names.index(axis)


def sample_touch_axes(pressed, config, bindings, dim):
    """按住的按钮集合 → ``(axis_values, tracked_indices)``。

    bindings 为 None 时走缺省驾驶三键（accelerator/turnLeft/turnRight），轴下标取
    commandAxisConfig 的缺省三轴序，与历史行为逐位一致（三轴全跟踪、lateral 恒
    归零）；有 touchBindings 时按声明解析轴键，同轴方向叠加后截断到 [-1, 1]，
    声明的全部轴都被跟踪。
    """
    axis_values = {}
    tracked_indices = []

    if bindings is None:
        indices = obs.command_axis_config(config, dim)["indices"]
        forward = 1 if "accelerator" in pressed else 0
        yaw = (1 if "turnLeft" in pressed else 0) - (1 if "turnRight" in pressed else 0)
        for i in range(3):
            axis = indices[i]
            tracked_indices.append(axis)
            value = forward if i == 0 else yaw if i == 2 else 0
            if value != 0:
                axis_values[axis] = float(value)
        return axis_values, tracked_indices

    raw_names = config.get("parameterNames")
    parameter_names = [str(name) for name in raw_names] if _is_array_like(raw_names) else []
    for axis in bindings:
        index = _touch_axis_index(axis, parameter_names, dim)
        tracked_indices.append(index)
        value = 0
        if f"{axis}:increase" in pressed:
            value += 1
        if f"{axis}:decrease" in pressed:
            value -= 1
        value = max(-1, min(1, value))
        if value != 0:
            axis_values[index] = float(value)
    return axis_values, tracked_indices


def touch_axis_bounds(config, dim):
    # 声明路径的命令轴量程：touchBindings 要求参数范围齐全，cmdMin/cmdMax 恒为 dim 长。
    return (
        _required_command_bounds(config.get("cmdMin"), "cmdMin", dim),
        _required_command_bounds(config.get("cmdMax"), "cmdMax", dim),
    )


def _normalized_touch_axis_value(value, minimum, maximum):
    # useScriptCommandStore.normalizedTouchAxisValue
    if not math.isfinite(value):
        value = 0.0
    normalized = max(-1.0, min(1.0, value))
    return normalized * max(0.0, maximum) if normalized >= 0 else -normalized * min(0.0, minimum)


# ---------------------------------------------------------------------------
# wbcCommands.ts — button modes
# ---------------------------------------------------------------------------

G1_COMMAND_CODE = {
    "NONE": 0, "START": 1, "SELECT": 2, "R2": 3, "L2": 4, "R1": 5,
    "R2_A": 6, "L2_B": 7, "R1_UP": 8, "R1_LEFT": 9, "R1_RIGHT": 10,
    "R2_UP": 11, "R2_DOWN": 12, "R2_B": 13,
}
G1_GAMEPAD_BUTTON_NAMES = (
    "start", "select", "a", "b", "r1", "r2", "l2", "up", "down", "left", "right",
)
DEFAULT_G1_GAMEPAD_BUTTON_BINDINGS = {
    "a": 0, "b": 1, "l2": 6, "r2": 7, "select": 8, "start": 9, "r1": 5,
    "up": 12, "down": 13, "left": 14, "right": 15,
}
GAMEPAD_BUTTON_CONFIG_KEYS = {
    "start": "gamepadButtonStart", "select": "gamepadButtonSelect", "a": "gamepadButtonA",
    "b": "gamepadButtonB", "r1": "gamepadButtonR1", "r2": "gamepadButtonR2",
    "l2": "gamepadButtonL2", "up": "gamepadButtonUp", "down": "gamepadButtonDown",
    "left": "gamepadButtonLeft", "right": "gamepadButtonRight",
}
KEY_BUTTON_CONFIG_KEYS = {
    "start": "keyButtonStart", "select": "keyButtonSelect", "a": "keyButtonA",
    "b": "keyButtonB", "r1": "keyButtonR1", "r2": "keyButtonR2", "l2": "keyButtonL2",
    "up": "keyButtonUp", "down": "keyButtonDown", "left": "keyButtonLeft",
    "right": "keyButtonRight",
}
DEFAULT_COMMAND_BUTTON_KEY_BINDINGS = {
    "start": "Enter", "select": "Backspace", "a": "KeyJ", "b": "KeyK",
    "r1": "KeyU", "r2": "KeyI", "l2": "KeyO",
    "up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight",
}
# Generic, data-driven combo -> command-code table; the default seed reproduces
# the legacy G1 combo table exactly so existing plans are unchanged.
G1_DEFAULT_COMMAND_RULES = (
    {"buttons": ["r2", "a"], "code": 6, "label": "R2_A"},
    {"buttons": ["l2", "b"], "code": 7, "label": "L2_B"},
    {"buttons": ["r1", "up"], "code": 8, "label": "R1_UP"},
    {"buttons": ["r1", "left"], "code": 9, "label": "R1_LEFT"},
    {"buttons": ["r1", "right"], "code": 10, "label": "R1_RIGHT"},
    {"buttons": ["r2", "up"], "code": 11, "label": "R2_UP"},
    {"buttons": ["r2", "down"], "code": 12, "label": "R2_DOWN"},
    {"buttons": ["r2", "b"], "code": 13, "label": "R2_B"},
    {"buttons": ["start"], "code": 1, "label": "START"},
    {"buttons": ["select"], "code": 2, "label": "SELECT"},
    {"buttons": ["r2"], "code": 3, "label": "R2"},
    {"buttons": ["l2"], "code": 4, "label": "L2"},
    {"buttons": ["r1"], "code": 5, "label": "R1"},
)


def _g1_gamepad_button_bindings_from_config(config):
    bindings = {}
    used = {}
    for name in G1_GAMEPAD_BUTTON_NAMES:
        field = GAMEPAD_BUTTON_CONFIG_KEYS[name]
        raw = config.get(field)
        value = (
            DEFAULT_G1_GAMEPAD_BUTTON_BINDINGS[name]
            if raw is None or (isinstance(raw, str) and raw == "")
            else obs._number(raw)
        )
        if not obs._is_integer(value) or value < 0:
            raise ValueError(f"[G1WbcRuntime] {field} must be a non-negative integer button index")
        index = int(value)
        duplicate = used.get(index)
        if duplicate is not None:
            raise ValueError(
                f"[G1WbcRuntime] {field} duplicates "
                f"{GAMEPAD_BUTTON_CONFIG_KEYS[duplicate]} at button {index}"
            )
        used[index] = name
        bindings[name] = index
    return bindings


def read_g1_gamepad_buttons(config):
    pad = resolve_gamepad(config)
    buttons = pad["buttons"] if pad is not None else []
    bindings = _g1_gamepad_button_bindings_from_config(config)
    return {name: _pad_button_pressed(buttons, bindings[name]) for name in G1_GAMEPAD_BUTTON_NAMES}


def command_button_key_bindings_from_config(config):
    bindings = {}
    for name in G1_GAMEPAD_BUTTON_NAMES:
        field = KEY_BUTTON_CONFIG_KEYS[name]
        raw = config.get(field)
        bindings[name] = normalize_command_key_code(
            DEFAULT_COMMAND_BUTTON_KEY_BINDINGS[name] if raw is None else raw, field
        )
    return bindings


def read_keyboard_command_buttons(config):
    bindings = command_button_key_bindings_from_config(config)
    return {name: _key_is_pressed(bindings[name]) for name in G1_GAMEPAD_BUTTON_NAMES}


def command_rules_from_config(config):
    raw = config.get("commandBindings")
    if _is_blank(raw):
        return G1_DEFAULT_COMMAND_RULES
    if not _is_array_like(raw):
        raise ValueError("[wbcRuntime] commandBindings must be an array of rules")
    if len(raw) == 0:
        return G1_DEFAULT_COMMAND_RULES
    rules = []
    for index, rule in enumerate(raw):
        if not isinstance(rule, dict):
            raise ValueError(f"[wbcRuntime] commandBindings[{index}] must be an object")
        raw_buttons = rule.get("buttons")
        if not _is_array_like(raw_buttons) or len(raw_buttons) == 0:
            raise ValueError(
                f"[wbcRuntime] commandBindings[{index}].buttons must be a non-empty array"
            )
        buttons = []
        for name in raw_buttons:
            value = str(name)
            if value not in G1_GAMEPAD_BUTTON_NAMES:
                raise ValueError(
                    f'[wbcRuntime] commandBindings[{index}] has unknown button "{value}"'
                )
            buttons.append(value)
        code = obs._number(rule.get("code"))
        if not obs._is_integer(code):
            raise ValueError(f"[wbcRuntime] commandBindings[{index}].code must be an integer")
        parsed = {"buttons": buttons, "code": int(code)}
        label = rule.get("label")
        if label is not None and not (isinstance(label, str) and label == ""):
            parsed["label"] = _js_string(label)
        rules.append(parsed)
    return rules


def command_code_from_buttons(buttons, config):
    # Rules are evaluated in order; the first whose buttons are all pressed wins.
    for rule in command_rules_from_config(config):
        if all(buttons[name] for name in rule["buttons"]):
            return rule["code"]
    return G1_COMMAND_CODE["NONE"]


def _button_command_vector(config):
    mode = config.get("commandMode")
    if mode == "keyboard-buttons":
        code = command_code_from_buttons(read_keyboard_command_buttons(config), config)
    elif mode == "gamepad-buttons":
        code = command_code_from_buttons(read_g1_gamepad_buttons(config), config)
    else:
        keyboard_buttons = read_keyboard_command_buttons(config)
        gamepad_buttons = read_g1_gamepad_buttons(config)
        code = command_code_from_buttons(
            {name: keyboard_buttons[name] or gamepad_buttons[name] for name in G1_GAMEPAD_BUTTON_NAMES},
            config,
        )
    return np.array([code], dtype=np.float32)


# ---------------------------------------------------------------------------
# mujocoObservationCommands.ts — commandVector
# ---------------------------------------------------------------------------


def _required_command_node_id(node_id, mode):
    if not node_id:
        raise ValueError(f"[mujocoObservations] {mode} obs-commands requires nodeId")
    return node_id


def _shared_keyboard_gamepad_command_vector(
    node_id, config, output, now_seconds, *, bindings=None
):
    neutral = output.copy()
    gamepad_output = gamepad_command_vector(node_id, config, output, now_seconds)
    keyboard_output = keyboard_command_vector(
        f"{node_id}:keyboard", config, neutral.copy(), now_seconds, bindings=bindings
    )
    magnitude = command_magnitude_flags(config, len(output))
    for index in range(len(output)):
        if magnitude[index] and float(keyboard_output[index]) != 0:
            # 幅值轴：键盘输出即最终值（静息 0）；无键盘指令时交给摇杆（未连接时摇杆侧已归 0）。
            gamepad_output[index] = keyboard_output[index]
    if bindings is None:
        bindings = command_key_axis_bindings(config, len(output))
    for binding in bindings:
        if magnitude[binding["index"]]:
            continue
        keyboard_delta = float(keyboard_output[binding["index"]]) - float(neutral[binding["index"]])
        gamepad_output[binding["index"]] = obs._clamp(
            float(gamepad_output[binding["index"]]) + keyboard_delta,
            binding["min"],
            binding["max"],
        )
    return gamepad_output


def _resolve_command_now_seconds(context, now_seconds):
    explicit = now_seconds
    sim_time = None
    if isinstance(context, dict):
        if explicit is None:
            if "now_seconds" in context:
                explicit = context["now_seconds"]
            elif "nowSeconds" in context:
                explicit = context["nowSeconds"]
        data = context.get("data")
        if data is not None and hasattr(data, "time"):
            sim_time = _require_now_seconds(float(data.time), "mujocoObservations")
    if explicit is not None:
        resolved = _require_now_seconds(explicit, "mujocoObservations")
        if sim_time is not None and resolved != sim_time:
            raise ValueError(
                f"[mujocoObservations] commandInput.nowSeconds ({resolved}) "
                f"must equal step simTime ({sim_time})"
            )
        return resolved
    return sim_time


def _interactive_command_state(node_id, config, output, now_seconds):
    neutral = output.copy()
    command = output
    mode = config.get("commandMode")
    keyboard_active = False
    if mode in ("keyboard", "keyboard-gamepad"):
        # The ramp, the merge and the manual-override test share one
        # validated mapping per sample; a changed mapping applies next sample.
        bindings = command_key_axis_bindings(config, len(output))
        if mode == "keyboard":
            command = keyboard_command_vector(
                _required_command_node_id(node_id, mode), config, output, now_seconds,
                bindings=bindings,
            )
        else:
            command = _shared_keyboard_gamepad_command_vector(
                _required_command_node_id(node_id, mode), config, output, now_seconds,
                bindings=bindings,
            )
        keyboard_active = keyboard_axis_command_active(config, len(command), bindings=bindings)
    elif mode == "gamepad":
        command = gamepad_command_vector(
            _required_command_node_id(node_id, mode), config, output, now_seconds
        )
    # 幅值轴的静息是 0 不是参数值（gamepad 未连接时 command 已被归 0，参数值会造成假活跃）。
    magnitude = command_magnitude_flags(config, len(command))
    axis_active = False
    if mode in ("gamepad", "keyboard-gamepad"):
        indices = obs.command_axis_config(config, len(command))["indices"]
        axis_active = any(
            abs(float(command[index]) - (0.0 if magnitude[index] else float(neutral[index])))
            > FORWARD_ACTIVE_EPSILON
            for index in indices
        )
    manual_active = keyboard_active or axis_active
    if node_id is not None:
        _manual_active_by_node[node_id] = manual_active
    return {"command": command, "manual_active": manual_active}


def _apply_touch_override(config, command, manual_active):
    """``applyScriptCommandOverride``: the page's touch buttons, after physical
    input. Released buttons keep ``touch_enabled`` and write 0 so a non-zero
    project default does not keep the robot walking."""
    if manual_active:
        return command
    touch_bindings = touch_bindings_from_config(config)
    if not _INPUT["touch_enabled"] or not (touch_bindings is not None or len(command) >= 3):
        return command
    # 幅值轴：触控按钮是相对输入，按参数当前值缩放（values 是每步刷新的参数基底）；
    # 巡航轴保持向端点插值。基底不是向量时幅值取 0（触控归零，不猜）。
    magnitude = command_magnitude_flags(config, len(command))
    parameter_base = obs._first_present(config, ("values", "commands", "command", "cmd", "cmd_init"))

    def base_value(index):
        if _is_array_like(parameter_base) and index < len(parameter_base):
            value = obs._number(parameter_base[index])
            return value if math.isfinite(value) and value != 0 else 0.0
        return 0.0

    pressed = _INPUT["touch_buttons"]
    axis_values, tracked_indices = sample_touch_axes(pressed, config, touch_bindings, len(command))
    if touch_bindings is None:
        axis = obs.command_axis_config(config, len(command))
        for i in range(3):
            index = axis["indices"][i]
            scale = abs(base_value(index)) if magnitude[index] else None
            low = axis["min"][i] if scale is None else -scale
            high = axis["max"][i] if scale is None else scale
            command[index] = obs._clamp(
                _normalized_touch_axis_value(axis_values.get(index, 0.0), low, high),
                axis["min"][i],
                axis["max"][i],
            )
    else:
        # 声明路径：touchBindings 要求参数范围齐全，量程是 dim 长向量。
        full_min, full_max = touch_axis_bounds(config, len(command))
        for index in tracked_indices:
            scale = abs(base_value(index)) if magnitude[index] else None
            low = full_min[index] if scale is None else -scale
            high = full_max[index] if scale is None else scale
            command[index] = obs._clamp(
                _normalized_touch_axis_value(axis_values.get(index, 0.0), low, high),
                full_min[index],
                full_max[index],
            )
    return command


def command_vector(config, node_id, context, *, now_seconds=None):
    """``commandVector``: the physical-input pipeline around the ported
    mapped / pose-velocity stages of ``_observations``."""
    config = config or {}
    mode = config.get("commandMode")
    if mode in BUTTON_MODES:
        return _button_command_vector(config)

    dim = obs.configured_dim(config, obs.DEFAULT_COMMAND_DIM)
    raw = obs._first_present(config, ("values", "commands", "command", "cmd", "cmd_init"))
    if isinstance(raw, dict):
        output = obs._object_command_vector(raw, dim)
    else:
        output = obs.vector_from(raw if raw is not None else [], dim, "obs-commands")

    if config.get("commandEncoding") in ("one-hot", "mapped") or config.get("encoding") in (
        "one-hot",
        "mapped",
    ):
        return obs._mapped_command_vector(config, output, context, node_id)

    resolved_now = _resolve_command_now_seconds(context, now_seconds)
    interactive = _interactive_command_state(node_id, config, output, resolved_now)
    return obs._pose_velocity_command_vector(
        config,
        node_id,
        _apply_touch_override(config, interactive["command"], interactive["manual_active"]),
        context,
    )
