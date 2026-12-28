"""Static BotLab host for the offline CLI and the native runtime.

The browser runs ``botlab_host`` as a JS module wired into the simulation
bridge. This module is its CPython counterpart: it collects the declarations
a project's ``controller.py`` makes at import time, answers the few queries
the SDK needs while building signal expressions (``actionDimension``,
``parameterRange``), and captures the compiled controller plan that
``Simulation.run()`` registers. The native runtime (``botlab run``, the
locally maintained ``botlab._runtime`` package) installs its session via
``set_runtime_session`` before a project's ``main.py`` runs; runtime calls
then delegate to that session instead of raising.

It mirrors the TypeScript collector in BotLab
(``src/domain/python/pythonDeclaredProject.ts``) field by field so the
manifest produced here is the same shape the browser produces.
"""

from __future__ import annotations

import math
import re
import warnings
from copy import deepcopy
from pathlib import Path
from typing import Any

from ._contract import (  # noqa: F401  (re-exported)
    DEFAULT_CONTROL_HZ,
    DEFAULT_PHYSICS_HZ,
    MODEL_PROVIDERS,
    MOTION_REQUIRED_FILES,
    PRESET_FILE_SUFFIX,
    RESOURCE_KINDS,
    SUPPORTED_NODE_TYPES,
)
from ._errors import BotLabError
from ._json import json_value
from ._preset_files import _preset_lookup

# The observation face (``declare_observation``): which scene bodies' world-frame
# truth joins the privileged control state frame. Mirrors observationDeclaration.ts;
# the cap keeps the per-body state frame bounded.
OBSERVATION_DECLARATION_SCHEMA = "botlab.observation.profile.v1"
OBSERVATION_WORLD_BODIES_MAX = 16


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise BotLabError(f"[botlab] {label} must be a non-empty string")
    return value


# 展示文案支持的界面语言；与 BotLab 前端 localizedText.ts、SDK _declaration.py 保持一致。
_TEXT_LOCALES = ("en", "zh")


def _localized_text(value: Any, label: str) -> str | dict:
    """Display text: a non-empty string, or {"en": ..., "zh": ...} with "en" as fallback."""
    if isinstance(value, str):
        return _text(value, label)
    if not isinstance(value, dict):
        raise BotLabError(f'[botlab] {label} must be a non-empty string or a {{"en": ..., "zh": ...}} mapping')
    unknown = sorted(set(value) - set(_TEXT_LOCALES))
    if unknown:
        raise BotLabError(f"[botlab] {label} has unsupported locales {unknown} (expected {list(_TEXT_LOCALES)})")
    if "en" not in value:
        raise BotLabError(f'[botlab] {label} must include an "en" entry')
    table = {}
    for locale in _TEXT_LOCALES:
        if locale not in value:
            continue
        text = value[locale]
        if not isinstance(text, str) or not text.strip():
            raise BotLabError(f"[botlab] {label}.{locale} must be a non-empty string")
        table[locale] = text.strip()
    return table


def validate_project_panels(value: Any) -> dict:
    """Check resolved presentation metadata without modifying the input."""
    from .sdk._panels import validate_resolved_panels

    try:
        return validate_resolved_panels(value)
    except (TypeError, ValueError) as error:
        raise BotLabError(str(error)) from error


def _resource_source(value: Any, label: str) -> str:
    source = _text(value, label)
    if source.startswith("/") or "\\" in source or ".." in source.split("/"):
        raise BotLabError(f"[botlab] {label} must be a URL or a safe project-relative/public asset path")
    return source


def _positive_runtime_frequency(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise BotLabError(f"[botlab] {label} must be a positive integer")
    return value


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BotLabError(f"[botlab] {label} must be a finite number")
    if not math.isfinite(value):
        raise BotLabError(f"[botlab] {label} must be a finite number")
    return value


def _declared_parameter(pid: str, value: Any) -> dict:
    if not isinstance(value, dict):
        raise BotLabError(f"[botlab] Parameter {pid!r} must be a mapping")
    known = {"label", "default", "range", "step", "unit", "options"}
    for key in value:
        if key not in known:
            raise BotLabError(f"[botlab] Parameter {pid!r} has unknown field {key!r}")
    default_value = _finite_number(value.get("default"), f"Parameter {pid!r} default")
    options = None
    if "options" in value:
        if any(key in value for key in ("range", "step", "unit")):
            raise BotLabError(f"[botlab] Parameter {pid!r} options cannot be combined with range, step or unit")
        if not isinstance(value["options"], list) or not value["options"]:
            raise BotLabError(f"[botlab] Parameter {pid!r} options must be a non-empty list")
        options, seen = [], set()
        for option in value["options"]:
            if not isinstance(option, dict) or set(option) != {"label", "value"}:
                raise BotLabError(f"[botlab] Parameter {pid!r} option requires only label and value")
            label = _localized_text(option["label"], f"Parameter {pid!r} option label")
            number = _finite_number(option["value"], f"Parameter {pid!r} option value")
            if number != int(number) or abs(number) > 9007199254740991:
                raise BotLabError(f"[botlab] Parameter {pid!r} option value must be a safe integer")
            if number in seen:
                raise BotLabError(f"[botlab] Parameter {pid!r} option values must be unique")
            seen.add(number)
            options.append({"label": label, "value": number})
        if default_value not in seen:
            raise BotLabError(f"[botlab] Parameter {pid!r} default must be one of the option values")
    low = high = None
    if "range" in value:
        if not isinstance(value["range"], (list, tuple)) or len(value["range"]) != 2:
            raise BotLabError(f"[botlab] Parameter {pid!r} range must be [min, max]")
        low = _finite_number(value["range"][0], f"Parameter {pid!r} range minimum")
        high = _finite_number(value["range"][1], f"Parameter {pid!r} range maximum")
    if low is not None and high is not None and low > high:
        raise BotLabError(f"[botlab] Parameter {pid!r} min must not exceed max")
    if (low is not None and default_value < low) or (high is not None and default_value > high):
        raise BotLabError(f"[botlab] Parameter {pid!r} default is outside its range")
    step = value.get("step")
    if step is not None:
        step = _finite_number(step, f"Parameter {pid!r} step")
        if step <= 0:
            raise BotLabError(f"[botlab] Parameter {pid!r} step must be positive")
    result = {"type": "number", "default": default_value}
    if options is not None:
        result["options"] = options
    if low is not None:
        result["min"] = low
    if high is not None:
        result["max"] = high
    if step is not None:
        result["step"] = step
    if "label" in value:
        result["label"] = _localized_text(value["label"], f"Parameter {pid!r} label")
    if "unit" in value:
        result["unit"] = _text(value["unit"], f"Parameter {pid!r} unit")
    return result


def resource_config_value(resource, field, default=None):
    """Keep the original preset in the manifest, including during release hashing."""
    if resource["kind"] == "robot":
        from .sdk._limits import config_field

        session = ACTIVE or RUN_SESSION
        if session is not None:
            resolved = session.preset_resolutions.get(resource["id"])
            if resolved and resolved.config is resource["config"]:
                config = resolved.effective
                if field in ("jointPositionLimits", "torqueSpeed"):
                    key = "position" if field == "jointPositionLimits" else "torqueSpeed"
                    return config.get("limits", {}).get(key, default)
                return config_field(config, field, default)
        return config_field(resource["config"], field, default)
    return resource["config"].get(field, default)


def _assert_robot_config(resource: dict) -> None:
    from .sdk._limits import resolve_limits

    # actionDimension 0 is a passive robot (pythonDeclaredProject.ts): it
    # takes part in the scene and is observed, but owns no actuator slot.
    for field in ("actionDimension", "jointQposOffset", "jointQvelOffset"):
        value = resource["config"].get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            hint = " (0 for a passive robot)" if field == "actionDimension" else ""
            raise BotLabError(
                f"[botlab] Robot {resource['id']!r} needs a non-negative integer {field}{hint}"
            )
    try:
        resolve_limits(resource["config"])
    except ValueError as exc:
        raise BotLabError(f"[botlab] Robot {resource['id']!r}: {exc}") from exc


def _parse_observation_declaration(observation: Any) -> dict:
    """The declaration's own shape only (mirrors ``parseObservationDeclaration``).

    Body names are checked against the composed MuJoCo model where one exists:
    the browser bridge at registration, the native runner at startup.
    """
    if not isinstance(observation, dict):
        raise BotLabError("[botlab] project observation declaration must be a mapping")
    if observation.get("schema") != OBSERVATION_DECLARATION_SCHEMA:
        raise BotLabError(
            f'[botlab] project observation schema must be "{OBSERVATION_DECLARATION_SCHEMA}"'
        )
    for key in observation:
        if key not in ("schema", "bodies"):
            raise BotLabError(f'[botlab] project observation declaration has unknown field "{key}"')
    bodies = observation.get("bodies")
    if not isinstance(bodies, list) or not bodies:
        raise BotLabError("[botlab] project observation bodies must be a non-empty array")
    if len(bodies) > OBSERVATION_WORLD_BODIES_MAX:
        raise BotLabError(
            f"[botlab] project observation bodies exceeds {OBSERVATION_WORLD_BODIES_MAX} entries"
        )
    world_bodies: list[str] = []
    for index, body in enumerate(bodies):
        if not isinstance(body, str) or not body.strip() or body != body.strip():
            raise BotLabError(
                f"[botlab] project observation bodies[{index}] must be a non-empty body name"
            )
        if body in world_bodies:
            raise BotLabError(f'[botlab] project observation bodies repeats "{body}"')
        world_bodies.append(body)
    return {"schema": OBSERVATION_DECLARATION_SCHEMA, "worldBodies": world_bodies}


# The control face (``declare_control``): what a site's page uploads to a paired
# ``botlab control`` middleware. Mirrors parseControlDeclaration (controlDescriptor.ts):
# the declaration sits in the manifest next to the compiled plan, so the release the
# CLI writes carries it exactly like the editor's does (projectDigest covers it too).
CONTROL_DECLARATION_SCHEMA = "botlab.control.profile.v3"
CONTROL_BUDGET_CAPS_MS = {"move_ms": 60_000, "event_ms": 300_000, "task_ms": 600_000}
MAX_EXPERIENCE_BYTES = 32768
_CONTROL_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_CONTROL_CAPABILITY = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$")
_CONTROL_RESERVED_CAPABILITIES = ("motion.twist", "control.stop")
_CONTROL_DECLARATION_KEYS = (
    "schema", "robot", "state_node", "motion_parameters", "motion_states", "states",
    "experience", "feedback", "actions", "budgets",
)
_CONTROL_ACTION_KEYS = (
    "name", "event_value", "allowed_states", "target_states", "capability", "idempotent", "task",
)
# Wire keys are snake_case, the manifest form camelCase.
_CONTROL_FEEDBACK_CHANNELS = (
    ("policy_observation", "policyObservation"),
    ("position", "position"),
    ("orientation", "orientation"),
    ("base_velocity", "baseVelocity"),
    ("joint_positions", "jointPositions"),
)


def _mapping(value: Any, label: str) -> dict:
    if not isinstance(value, dict):
        raise BotLabError(f"[botlab] project control {label} must be a mapping")
    return value


def _reject_unknown_fields(raw: dict, allowed: tuple, label: str) -> None:
    for key in raw:
        if key not in allowed:
            raise BotLabError(f'[botlab] project control {label} has unknown field "{key}"')


def _safe_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and abs(value) <= 2**53 - 1


def _state_list(value: Any, label: str) -> list[int]:
    if not isinstance(value, list) or not value:
        raise BotLabError(f"[botlab] project control {label} must be a non-empty integer array")
    states: list[int] = []
    for item in value:
        if not _safe_integer(item) or item < 0:
            raise BotLabError(f"[botlab] project control {label} must contain non-negative integers")
        states.append(item)
    if len(set(states)) != len(states):
        raise BotLabError(f"[botlab] project control {label} must not repeat states")
    return states


def _control_feedback(value: Any) -> dict:
    """A missing block closes every channel; the full mapping keeps re-declaration equality stable."""
    raw = {} if value is None else _mapping(value, "feedback")
    _reject_unknown_fields(raw, tuple(wire for wire, _ in _CONTROL_FEEDBACK_CHANNELS), "feedback")
    feedback = {}
    for wire, manifest_key in _CONTROL_FEEDBACK_CHANNELS:
        enabled = raw.get(wire, False)
        if not isinstance(enabled, bool):
            raise BotLabError(f"[botlab] project control feedback {wire} must be a boolean")
        feedback[manifest_key] = enabled
    return feedback


def _control_budgets(value: Any) -> dict:
    """Only declared slots survive (null = platform default); the caps are a protocol invariant."""
    raw = _mapping(value, "budgets")
    _reject_unknown_fields(raw, tuple(CONTROL_BUDGET_CAPS_MS), "budgets")
    budgets = {"moveMs": None, "eventMs": None, "taskMs": None}
    for wire, manifest_key in (("move_ms", "moveMs"), ("event_ms", "eventMs"), ("task_ms", "taskMs")):
        declared = raw.get(wire)
        if declared is None:
            continue
        cap = CONTROL_BUDGET_CAPS_MS[wire]
        if not _safe_integer(declared) or declared <= 0 or declared > cap:
            raise BotLabError(f"[botlab] project control budgets {wire} must be an integer in (0, {cap}]")
        budgets[manifest_key] = declared
    return budgets


def _parse_control_declaration(control: Any) -> dict:
    """The wire declaration from ``control_profile(...)`` in its manifest form.

    Defaults are filled in, aliases are not accepted and a malformed declaration
    fails the load instead of being silently reduced — the same rules the browser
    bridge applies, so both hosts write the same manifest for one project.
    """
    raw = _mapping(control, "declaration")
    schema = raw.get("schema")
    if schema != CONTROL_DECLARATION_SCHEMA:
        raise BotLabError(f'[botlab] project control schema must be "{CONTROL_DECLARATION_SCHEMA}"')
    _reject_unknown_fields(raw, _CONTROL_DECLARATION_KEYS, "declaration")
    robot = _text(raw.get("robot"), "project control robot")
    state_node = _text(raw.get("state_node"), "project control state_node")
    motion_parameters = None
    if raw.get("motion_parameters") is not None:
        motion_raw = _mapping(raw["motion_parameters"], "motion_parameters")
        _reject_unknown_fields(motion_raw, ("vx", "yaw_rate"), "motion_parameters")
        motion_parameters = {
            "vx": _text(motion_raw.get("vx"), "project control motion_parameters.vx"),
            "yawRate": _text(motion_raw.get("yaw_rate"), "project control motion_parameters.yaw_rate"),
        }
        if motion_parameters["vx"] == motion_parameters["yawRate"]:
            raise BotLabError("[botlab] project control vx and yaw_rate parameters must be distinct")
    if motion_parameters is None and raw.get("motion_states") is not None:
        raise BotLabError("[botlab] project control motion_states requires motion_parameters")

    raw_actions = raw.get("actions")
    if not isinstance(raw_actions, list):
        raise BotLabError("[botlab] project control actions must be an array")
    actions: list[dict] = []
    names: set[str] = set()
    capabilities: set[str] = set()
    event_values: list[int] = []
    for index, raw_action in enumerate(raw_actions):
        label = f"actions[{index}]"
        action = _mapping(raw_action, label)
        _reject_unknown_fields(action, _CONTROL_ACTION_KEYS, label)
        name = _text(action.get("name"), f"project control {label}.name")
        if not _CONTROL_NAME.match(name):
            raise BotLabError(
                f'[botlab] project control action name "{name}" must match ^[a-z][a-z0-9_]{{0,63}}$'
            )
        if name in names:
            raise BotLabError(f'[botlab] duplicate project control action name "{name}"')
        names.add(name)
        event_value = action.get("event_value")
        if not _safe_integer(event_value) or event_value == 0:
            raise BotLabError(
                f'[botlab] project control action "{name}" needs a non-zero integer event_value'
            )
        if event_value not in event_values:
            event_values.append(event_value)
        # The resolved id is stored, so a defaulting action and an explicit
        # "action.<name>" normalize to the same declaration.
        capability = (
            f"action.{name}" if action.get("capability") is None
            else _text(action.get("capability"), f"project control {label}.capability")
        )
        if not _CONTROL_CAPABILITY.match(capability) or capability in _CONTROL_RESERVED_CAPABILITIES:
            raise BotLabError(
                f'[botlab] project control action "{name}" has an invalid capability id "{capability}"'
            )
        if capability in capabilities:
            raise BotLabError(f'[botlab] duplicate project control capability id "{capability}"')
        capabilities.add(capability)
        idempotent = action.get("idempotent", False)
        if not isinstance(idempotent, bool):
            raise BotLabError(f'[botlab] project control action "{name}" idempotent must be a boolean')
        task = action.get("task", False)
        if not isinstance(task, bool):
            raise BotLabError(f'[botlab] project control action "{name}" task must be a boolean')
        actions.append({
            "name": name,
            "eventValue": event_value,
            "allowedStates": _state_list(action.get("allowed_states"), f'action "{name}" allowed_states'),
            "targetStates": _state_list(action.get("target_states"), f'action "{name}" target_states'),
            "capability": capability,
            "idempotent": idempotent,
            "task": task,
        })
    if not event_values:
        raise BotLabError("[botlab] project control needs at least one action")

    motion_allowed_states = None if raw.get("motion_states") is None else _state_list(raw["motion_states"], "motion_states")
    states = None
    if raw.get("states") is not None:
        states = {}
        for key, value in _mapping(raw["states"], "states").items():
            if not isinstance(key, str) or not re.match(r"^(0|[1-9][0-9]*)$", key):
                raise BotLabError(
                    f'[botlab] project control states key "{key}" must be a canonical decimal state code'
                )
            states[key] = _text(value, f"project control states[{key}]")
    experience = None
    if raw.get("experience") is not None:
        experience = _text(raw["experience"], "project control experience")
        if len(experience.encode("utf-8")) > MAX_EXPERIENCE_BYTES:
            raise BotLabError(f"[botlab] project control experience exceeds {MAX_EXPERIENCE_BYTES} bytes")
    return {
        "schema": schema,
        "robot": robot,
        "stateNode": state_node,
        "motionParameters": motion_parameters,
        "eventValues": event_values,
        "motionAllowedStates": motion_allowed_states,
        "states": states,
        "actions": actions,
        "experience": experience,
        "budgets": None if raw.get("budgets") is None else _control_budgets(raw["budgets"]),
        "feedback": _control_feedback(raw.get("feedback")),
    }


# The respawn binding (``project(respawn=...)``): the page key / gamepad button a
# site's page listens for. Mirrors respawnBinding (pythonDeclaredProject.ts) and
# normalizeCommandKeyCode (commandKeys.ts): the key code is normalized here exactly
# as the browser bridge normalizes it, so both ends write the same manifest.
GAMEPAD_BUTTONS = (
    "A", "B", "X", "Y",
    "LB", "RB", "LT", "RT",
    "Back", "Start", "LStick", "RStick",
    "DPadUp", "DPadDown", "DPadLeft", "DPadRight",
)
_KEY_CODE = re.compile(r"^(Key[A-Z]|Digit[0-9]|Numpad[0-9]|Arrow(Up|Down|Left|Right)|F([1-9]|1[0-2]))$")
_EXACT_KEY_CODES = frozenset({
    "Enter", "Backspace", "Tab", "Space", "Escape",
    "ShiftLeft", "ShiftRight", "ControlLeft", "ControlRight", "AltLeft", "AltRight", "MetaLeft", "MetaRight",
    "Comma", "Period", "Slash", "Semicolon", "Quote", "BracketLeft", "BracketRight", "Backslash", "Minus", "Equal",
    "Backquote",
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


def _normalized_key_code(value: Any, field: str) -> str:
    raw = ("" if value is None else str(value)).strip()
    if not raw:
        raise BotLabError(f"[botlab] {field} is required")
    if _KEY_CODE.fullmatch(raw) or raw in _EXACT_KEY_CODES:
        return raw
    if len(raw) == 1 and raw.isascii() and raw.isalpha():
        return f"Key{raw.upper()}"
    if len(raw) == 1 and raw.isascii() and raw.isdigit():
        return f"Digit{raw}"
    named = _NAMED_KEY_CODES.get(raw.lower())
    if named is None:
        raise BotLabError(f"[botlab] {field} must be a KeyboardEvent.code value, a letter, a digit, or an arrow key")
    return named


def _respawn_section(value: Any, label: str) -> dict:
    if not isinstance(value, dict):
        raise BotLabError(f"[botlab] {label} must be a mapping")
    return value


def _parse_respawn_binding(value: Any) -> dict | None:
    if value is None:
        return None
    raw = _respawn_section(value, "project respawn")
    unknown = next((key for key in raw if key not in ("keyboard", "gamepad")), None)
    if unknown is not None:
        raise BotLabError(f'[botlab] project respawn has unknown key "{unknown}" (only keyboard/gamepad)')
    binding: dict = {}
    if raw.get("keyboard") is not None:
        section = _respawn_section(raw["keyboard"], "project respawn.keyboard")
        key = section.get("key")
        if list(section) != ["key"] or not isinstance(key, str):
            raise BotLabError('[botlab] project respawn.keyboard must be {key: "<code>"}')
        normalized = _normalized_key_code(key, "respawn.keyboard.key")
        # Backspace is the viewer's own reset key: one press would reset twice.
        if normalized == "Backspace":
            raise BotLabError("[botlab] project respawn.keyboard.key cannot be Backspace (the viewer reset key)")
        binding["keyboard"] = {"key": normalized}
    if raw.get("gamepad") is not None:
        section = _respawn_section(raw["gamepad"], "project respawn.gamepad")
        button = section.get("button")
        if list(section) != ["button"] or not isinstance(button, str):
            raise BotLabError('[botlab] project respawn.gamepad must be {button: "<name>"}')
        if button not in GAMEPAD_BUTTONS:
            raise BotLabError(
                f'[botlab] project respawn.gamepad button "{button}" is not a gamepad button '
                f"({', '.join(GAMEPAD_BUTTONS)})"
            )
        binding["gamepad"] = {"button": button}
    if not binding:
        raise BotLabError("[botlab] project respawn needs a keyboard key or a gamepad button")
    return binding


def _respawn_binding_conflicts(node_lists: list[list[Any]], respawn: dict) -> list[str]:
    """Mirror of respawnBindingConflicts (respawnConflicts.ts): a key or button an
    ``obs-commands`` node already claims cannot be the respawn input too, or one
    press would drive the policy and reset the simulation at the same time."""
    keys: set[str] = set()
    buttons: set[str] = set()
    for nodes in node_lists:
        for node in nodes:
            if not isinstance(node, dict) or node.get("type") != "obs-commands":
                continue
            data = node.get("data")
            if not isinstance(data, dict):
                continue
            bindings = data.get("commandBindings")
            if isinstance(bindings, dict):
                for raw_rule in bindings.values():
                    if isinstance(raw_rule, dict):
                        for code in (raw_rule.get("increase"), raw_rule.get("decrease")):
                            if isinstance(code, str) and code.strip():
                                keys.add(code)
            mappings = data.get("commandMappings")
            if not isinstance(mappings, list):
                continue
            for mapping in mappings:
                if not isinstance(mapping, dict):
                    continue
                # The plan writes a list of keys (``keys``) or a single one (``key``).
                raw_keys = mapping.get("keys") if mapping.get("keys") is not None else mapping.get("key")
                for key in raw_keys if isinstance(raw_keys, list) else [raw_keys]:
                    if isinstance(key, str) and key.strip():
                        keys.add(key)
                button = mapping.get("button")
                if isinstance(button, str) and button.strip():
                    buttons.add(button)
    conflicts: list[str] = []
    key = (respawn.get("keyboard") or {}).get("key")
    if key and key in keys:
        conflicts.append(f'[botlab] respawn key "{key}" is already bound to a command input')
    button = (respawn.get("gamepad") or {}).get("button")
    if button and button in buttons:
        conflicts.append(f'[botlab] respawn button "{button}" is already bound to a command input')
    return conflicts


# -- plan registration (botlabBridge.ts registerPolicyController) ---------------
#
# How many physics steps a control step holds is the project's to say, and only
# the host knows it. ``obs-sensor-samples`` nodes are the one plan node whose
# width depends on it (``sensorSamplesObservation.ts`` declareSensorSamplesWidth),
# so the count is written into the node at registration — here in the offline
# host (whose stored plan is what ``botlab build`` packages) and in the local
# runtime session — exactly where the browser bridge writes it.

SENSOR_SAMPLES_NODE_TYPE = "obs-sensor-samples"

_MIN_CONTROL_STEP_DT = 0.000001
_MAX_CONTROL_STEP_DT = 1
_MAX_PHYSICS_STEPS_PER_TICK = 250


def plan_entries(plan: Any) -> list[Any]:
    """The controller plans of a single or group envelope (policyControllerPlanEntries)."""
    controllers = plan.get("controllers") if isinstance(plan, dict) else None
    return controllers if isinstance(controllers, list) else [plan]


def physics_steps_per_control_tick(control_hz: int, physics_hz: int) -> int:
    """``controlStepPhysicsSteps`` as ``pythonProjectMujocoSchedule`` calls it:
    the physics steps of one control step of a project."""
    source = "Python project control period"
    control_dt = 1.0 / control_hz
    if not _MIN_CONTROL_STEP_DT <= control_dt <= _MAX_CONTROL_STEP_DT:
        # The bounds the way the TS template literal prints them (0.000001, not 1e-06).
        raise BotLabError(f"{source} must be between 0.000001 and {_MAX_CONTROL_STEP_DT}")
    timestep = 1.0 / physics_hz
    if not timestep > 0:
        raise BotLabError("physics timestep must be a finite number > 0")
    exact_steps = control_dt / timestep
    rounded_steps = math.floor(exact_steps + 0.5)
    if rounded_steps < 1 or abs(exact_steps - rounded_steps) > 1e-9:
        raise BotLabError(f"{source} must be an integer multiple of physics timestep")
    if rounded_steps > _MAX_PHYSICS_STEPS_PER_TICK:
        raise BotLabError(
            f"{source} physics steps must be between 1 and {_MAX_PHYSICS_STEPS_PER_TICK}"
        )
    return rounded_steps


def _sensor_samples_size(size: Any, node_id: Any) -> int:
    if (
        isinstance(size, bool)
        or not isinstance(size, (int, float))
        or not math.isfinite(size)
        or not float(size).is_integer()
        or size < 1
        or size > 2**53 - 1
    ):
        raise BotLabError(
            f'[sensorSamples] node "{_js_string(node_id)}" size must be a positive integer'
        )
    return int(size)


def _js_string(value: Any) -> str:
    """A value the way a JS template literal prints it (``undefined``, ``3``)."""
    if value is None:
        return "undefined"
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return str(int(value))
    return str(value)


def declare_sensor_samples_width(plans: list[Any], substeps) -> None:
    """``declareSensorSamplesWidth``: give every ``obs-sensor-samples`` node of
    ``plans`` its width, in place.

    The SDK writes which sensor to sample and how many values one row holds;
    how many rows a control step has is ``physics_hz / control_hz``, which
    only the host knows. The count is written into the node — ``substeps``,
    and ``dim = substeps * size`` for the engine — so the plan that gets
    compiled, and the one a release package stores, both say it outright. A
    node that already carries a count has to agree with this project: a plan
    compiled for another control or physics rate would be sized for the wrong
    number of rows. ``substeps`` is only asked for when a plan actually holds
    such a node.
    """
    count = None
    for plan in plans:
        nodes = plan.get("nodes") if isinstance(plan, dict) else None
        for node in nodes if isinstance(nodes, list) else []:
            if not isinstance(node, dict) or node.get("type") != SENSOR_SAMPLES_NODE_TYPE:
                continue
            data = node.get("data")
            if not isinstance(data, dict):
                raise BotLabError(
                    f'[sensorSamples] node "{_js_string(node.get("id"))}" data must be a mapping'
                )
            size = _sensor_samples_size(data.get("size"), node.get("id"))
            if count is None:
                count = substeps()
            declared = data.get("substeps")
            if declared is not None and declared != count:
                raise BotLabError(
                    f'[sensorSamples] node "{_js_string(node.get("id"))}" declares '
                    f"{_js_string(declared)} physics substeps per control step, but this "
                    f"project runs {count}"
                )
            data["substeps"] = count
            data["dim"] = count * size


class HostSession:
    """One Apply: import controller.py, collect declarations, capture the plan."""

    def __init__(self, preset_lookup, project_dir=None):
        self._preset_lookup = preset_lookup
        # ``read_config`` reads project files by relative path; the declaration
        # session is the one place that knows the directory they live in.
        self._project_dir = None if project_dir is None else Path(project_dir)
        self._resources: list[dict] = []
        self._resource_ids: set[str] = set()
        self._running = False
        self.preset_resolutions = {}
        self._release_configs = {}
        self._default_warnings = set()
        self._parameters: dict[str, dict] = {}
        self._parameter_overrides: dict[str, float] = {}
        self._project_name: str | None = None
        self._control_hz: int | None = None
        self._physics_hz: int | None = None
        self._panels: dict | None = None
        self._observation: dict | None = None
        self._control: dict | None = None
        self._respawn: dict | None = None
        self._policy_controller_plan: dict | None = None
        self._plan_has_modifier = False
        self._has_custom_controller = False
        # robot id -> {field name: {"type", "data"}} declared by
        # Robot.bind_observations(); the runtime session samples them per step.
        self._bound_observations: dict[str, dict] = {}
        self._declaration_closed = False

    def finish_declaration(self) -> None:
        """Close the declaration channel; keep queries alive for main.py.

        In the browser, Apply writes the manifest to the project store and
        Run executes main.py against it — resource constructors then fail
        while lookups keep working. This flag reproduces that split.
        """
        self._declaration_closed = True

    # -- collector entry points --------------------------------------------

    def declare_resource(self, kind, rid, source, preset, provider, config):
        if self._declaration_closed:
            raise BotLabError("[botlab] Resources can only be declared while a project is being applied")
        kind = _text(kind, "resource kind")
        if kind not in RESOURCE_KINDS:
            raise BotLabError(f"[botlab] Unknown resource kind {kind!r}")
        rid = _text(rid, "resource id")
        source = _resource_source(source, f"{kind} source")
        if rid in self._resource_ids:
            raise BotLabError(
                f"[botlab] Resource {rid!r} is already declared. Two resources "
                "sharing a source need distinct names: pass name=\"...\"."
            )
        if provider is not None:
            provider = _text(provider, f"{kind} provider")
            if kind != "model":
                raise BotLabError("[botlab] Only model resources accept a provider")
            if provider not in MODEL_PROVIDERS:
                raise BotLabError(
                    f"[botlab] Unknown model provider {provider!r}. Available providers: "
                    + ", ".join(sorted(MODEL_PROVIDERS)) + "."
                )
        if preset is not None:
            preset = _text(preset, f"{kind} preset")
        config = json_value({} if config is None else config, f"{kind} config")
        if not isinstance(config, dict):
            raise BotLabError(f"[botlab] {kind} config must be a mapping")

        declared = {
            "id": rid,
            "kind": kind,
            "source": source,
        }
        if preset is not None:
            declared["preset"] = preset
        if kind == "model":
            declared["provider"] = provider if provider is not None else "auto"
        declared["config"] = dict(config)

        resolved = self._resolve_preset(declared)
        if resolved["kind"] == "robot":
            if self._project_dir is not None:
                self._resolve_robot(resolved)
            elif "limits" in resolved["config"]:
                # Static plan verification has no assets. Normalize aliases
                # before checking the declaration, without changing its digest.
                from ._preset_resolution import resolve_preset

                try:
                    config = resolve_preset(resolved["config"], strict=False).config
                except ValueError as exc:
                    raise BotLabError(f"[botlab] Robot {rid!r}: {exc}") from exc
                resolved = dict(resolved, config=config)
            _assert_robot_config(resolved)
        self._resources.append(resolved)
        self._resource_ids.add(rid)

    def declare_project(self, name, control_hz, physics_hz, parameters, respawn=None, panels=None):
        if self._declaration_closed:
            raise BotLabError("[botlab] project() can only be called while a project is being applied")
        if self._project_name is not None:
            raise BotLabError("[botlab] project() can only be called once")
        self._project_name = _text(name, "project name")
        if control_hz is not None:
            self._control_hz = _positive_runtime_frequency(control_hz, "project control_hz")
        if physics_hz is not None:
            self._physics_hz = _positive_runtime_frequency(physics_hz, "project physics_hz")
        if physics_hz is None or control_hz is None:
            control = self._control_hz if control_hz is not None else DEFAULT_CONTROL_HZ
            physics = self._physics_hz if physics_hz is not None else DEFAULT_PHYSICS_HZ
        else:
            control, physics = control_hz, physics_hz
        if physics % control != 0:
            raise BotLabError("[botlab] project physics_hz must be an integer multiple of control_hz")
        if not isinstance(parameters, dict):
            raise BotLabError("[botlab] project parameters must be a mapping")
        for pid, value in parameters.items():
            self._parameters[pid] = _declared_parameter(pid, value)
        self._respawn = _parse_respawn_binding(respawn)
        if panels is not None:
            self._panels = validate_project_panels(panels)

    def declare_observation(self, observation):
        if self._declaration_closed:
            raise BotLabError(
                "[botlab] declare_observation() can only be called while a project is being applied"
            )
        if self._project_name is None:
            raise BotLabError("[botlab] declare_observation() requires project() first")
        if self._observation is not None:
            raise BotLabError("[botlab] declare_observation() can only be called once")
        self._observation = _parse_observation_declaration(observation)

    def declare_control(self, control):
        if self._declaration_closed:
            raise BotLabError(
                "[botlab] declare_control() can only be called while a project is being applied"
            )
        if self._project_name is None:
            raise BotLabError("[botlab] declare_control() requires project() first")
        if self._control is not None:
            raise BotLabError("[botlab] declare_control() can only be called once")
        parsed = _parse_control_declaration(control)
        motion = parsed["motionParameters"]
        for axis in ((motion["vx"], motion["yawRate"]) if motion is not None else ()):
            if axis not in self._parameters:
                raise BotLabError(f'[botlab] control axis "{axis}" is not a declared project parameter')
        self._control = parsed

    def register_policy_controller(self, plan, modifier=None):
        stored = json_value(plan, "policy controller plan")
        # The bridge writes the physics steps per control step into every
        # obs-sensor-samples node before anything reads the node's width; the
        # plan stored here is the one a release package carries.
        declare_sensor_samples_width(
            plan_entries(stored),
            lambda: physics_steps_per_control_tick(
                self._control_hz if self._control_hz is not None else DEFAULT_CONTROL_HZ,
                self._physics_hz if self._physics_hz is not None else DEFAULT_PHYSICS_HZ,
            ),
        )
        self._policy_controller_plan = stored
        self._plan_has_modifier = modifier is not None
        self._assert_no_respawn_conflicts(self._policy_controller_plan)

    def _assert_no_respawn_conflicts(self, plan: dict) -> None:
        # The browser bridge refuses such a plan when the controller is registered
        # (a site built from it would fail the same check on load); refuse it here.
        if self._respawn is None:
            return
        controllers = plan.get("controllers")
        if isinstance(controllers, list):
            node_lists = [
                item["nodes"] for item in controllers
                if isinstance(item, dict) and isinstance(item.get("nodes"), list)
            ]
        else:
            node_lists = [plan["nodes"]] if isinstance(plan.get("nodes"), list) else []
        conflicts = _respawn_binding_conflicts(node_lists, self._respawn)
        if conflicts:
            raise BotLabError(conflicts[0])

    def register_custom_controller(self):
        # A custom Controller runs in Python (editor Pyodide, native runner), so
        # there is no plan to collect: only the fact is recorded, and the package
        # is written without one.
        self._has_custom_controller = True

    def register_observations(self, robot_id, bindings):
        """``Robot.bind_observations(...)``: named MuJoCo query fields a custom
        controller reads next to the built-in observation. They are bound
        before the controller registers, and every field once per robot; the
        runtime session samples them at each control step."""
        if self._has_custom_controller or self._policy_controller_plan is not None:
            raise BotLabError(
                "bind_observations must be called in create_controller before Simulation.run"
            )
        rid = str(robot_id)
        self.require_resource(rid, "robot")
        if not isinstance(bindings, dict) or not bindings:
            raise BotLabError("bind_observations requires named signals")
        # One list with the SDK: the fields observe() always carries.
        from .sdk._robot import _RESERVED_OBSERVATIONS

        fields = self._bound_observations.setdefault(rid, {})
        for name, node in bindings.items():
            if (
                not isinstance(name, str)
                or not name
                or name.strip() != name
                or name in _RESERVED_OBSERVATIONS
                or name in fields
            ):
                raise BotLabError(f'Invalid or duplicate observation name "{name}"')
            if (
                not isinstance(node, dict)
                or node.get("type") != "obs-mujoco-query"
                or not isinstance(node.get("data"), dict)
            ):
                raise BotLabError("Expected a MuJoCo observation node")
            fields[name] = deepcopy(node)

    # -- SDK runtime queries --------------------------------------------------

    def require_resource(self, rid, kind):
        for resource in self._resources:
            if resource["id"] == rid:
                if resource["kind"] != kind:
                    raise BotLabError(
                        f"[botlab] Resource {rid!r} is {resource['kind']}, expected {kind!r}"
                    )
                return resource
        raise BotLabError(f"[botlab] Unknown resource {rid!r}")

    def resource_source(self, rid):
        return self.require_resource(rid, self.require_resource(rid, self._kind_of(rid))["kind"])["source"]

    def _kind_of(self, rid):
        for resource in self._resources:
            if resource["id"] == rid:
                return resource["kind"]
        raise BotLabError(f"[botlab] Unknown resource {rid!r}")

    def action_dimension(self, rid):
        """The robot's action width; 0 for a passive robot (no actuator slot)."""
        resource = self.require_resource(rid, "robot")
        value = resource["config"].get("actionDimension")
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise BotLabError(
                f"[botlab] {rid}.actionDimension must be a non-negative integer "
                "(0 for a passive robot)"
            )
        return value

    def default_joint_positions(self, rid):
        resource = self.require_resource(rid, "robot")
        dimension = self.action_dimension(rid)
        config = resource["config"]
        if "defaultJointPositions" in config:
            values = config["defaultJointPositions"]
            if not isinstance(values, list) or len(values) != dimension:
                raise BotLabError(
                    f"[botlab] {rid}.defaultJointPositions must contain {dimension} finite numbers"
                )
            return values
        qpos_offset = config.get("jointQposOffset", 0)
        initial_qpos = config.get("initialQpos")
        if isinstance(initial_qpos, list):
            if rid not in self._default_warnings:
                warnings.warn(
                    f"[botlab] {rid}: using legacy initialQpos for defaultJointPositions, "
                    "set the policy pose explicitly", stacklevel=2,
                )
                self._default_warnings.add(rid)
            values = initial_qpos[qpos_offset:qpos_offset + dimension]
            if len(values) != dimension:
                raise BotLabError(
                    f"[botlab] {rid}.initialQpos joint state must contain {dimension} finite numbers"
                )
            return values
        raise BotLabError(f"[botlab] {rid}.defaultJointPositions is required by this controller")

    def control_parameter(self, rid, field):
        resource = self.require_resource(rid, "robot")
        dimension = self.action_dimension(rid)
        raw = resource_config_value(resource, field)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return [raw] * dimension
        if isinstance(raw, list) and len(raw) == dimension:
            return raw
        raise BotLabError(f"[botlab] {rid}.{field} must contain {dimension} finite numbers")

    def parameter(self, name):
        # Overrides win over declared defaults: the runtime queries this every
        # control step, so an override applied between steps takes effect on
        # the next one — the headless counterpart of dragging a slider live.
        if name in self._parameter_overrides:
            return self._parameter_overrides[name]
        parameter = self._parameters.get(name)
        if parameter is None:
            return None
        return parameter.get("default")

    def set_parameter(self, pid, value):
        """Override a declared parameter's value, range-checked like the
        declaration. Parameters only; undeclared ids and out-of-range values
        are rejected the same way ``project()`` rejects them."""
        parameter = self._parameters.get(pid)
        if parameter is None:
            known = ", ".join(sorted(self._parameters)) or "(none declared)"
            raise BotLabError(
                f"[botlab] Parameter {pid!r} is not declared by this project: {known}"
            )
        value = _finite_number(value, f"Parameter {pid!r} value")
        if "options" in parameter and value not in {option["value"] for option in parameter["options"]}:
            raise BotLabError(f"[botlab] Parameter {pid!r} value must be one of the option values")
        low = parameter.get("min")
        high = parameter.get("max")
        if (low is not None and value < low) or (high is not None and value > high):
            bounds = []
            if low is not None:
                bounds.append(f"min {low}")
            if high is not None:
                bounds.append(f"max {high}")
            raise BotLabError(
                f"[botlab] Parameter {pid!r} value {value} is outside its range "
                f"({', '.join(bounds)})"
            )
        self._parameter_overrides[pid] = value

    def parameter_range(self, name):
        parameter = self._parameters.get(name)
        if parameter is None:
            return None
        if "min" not in parameter or "max" not in parameter:
            return None
        return [parameter["min"], parameter["max"]]

    def read_project_file(self, path):
        """The raw text of one project file — what ``read_config`` parses.

        Restricted to paths inside the project directory: no absolute paths,
        no ``..``. The SDK additionally only ever asks for ``config/*.yaml``.
        """
        name = str(path)
        if not name:
            raise BotLabError("[botlab] read_project_file needs a project-relative path")
        if Path(name).is_absolute() or ".." in name.replace("\\", "/").split("/"):
            raise BotLabError(f"[botlab] project file {name!r} must stay inside the project directory")
        if self._project_dir is None:
            raise BotLabError(
                f"[botlab] project file {name!r} needs a project directory; no declaration is active"
            )
        target = self._project_dir / name
        if not target.is_file():
            raise BotLabError(f"[botlab] project file {name!r} was not found in {self._project_dir}")
        return target.read_text(encoding="utf-8")

    def log(self, level, source, message):
        # Info-level SDK chatter (sim.run(...) started) is compile detail the
        # debug loop keeps behind --verbose; warnings and errors always print.
        import os

        if level == "info" and not os.environ.get("BOTLAB_VERBOSE"):
            return
        print(f"[{level}] [{source}] {message}")

    # -- preset resolution ----------------------------------------------------

    def _resolve_robot(self, resource):
        from ._compat import is_relative_to
        from ._preset_resolution import _compile_model, resolve_preset
        from .sdk import parse_restricted_yaml

        root = self._project_dir.resolve()
        path = root / resource["source"]
        config = resource["config"]
        rid = resource["id"]
        runtime = root / "config/runtime.yaml"
        runtime_config = None
        if runtime.is_file() and is_relative_to(runtime.resolve(), root):
            text = runtime.read_text(encoding="utf-8")
            if "limit_pd_target_to_joint_range" in text:
                data = parse_restricted_yaml("config/runtime.yaml", text)
                if isinstance(data, dict):
                    runtime_config = data
        layout = ("actionDimension", "jointQposOffset", "jointQvelOffset")
        declared_layout = all(key in config for key in layout)
        model = None
        if (path.suffix.lower() == ".xml" and path.is_file()
                and config.get("actionDimension") != 0):
            try:
                model = _compile_model(config, path, root)
            except ModuleNotFoundError as exc:
                if exc.name != "mujoco":
                    raise
                # The packaging-only installation can still use fully declared assets.
                warnings.warn(f"[botlab] {rid}: install botlab-python[runtime] to resolve MJCF", stacklevel=2)
            except ValueError as exc:
                if self._running or not declared_layout:
                    raise BotLabError(f"[botlab] Robot {rid!r}: cannot compile MJCF: {exc}") from exc
                warnings.warn(f"[botlab] {rid}: cannot verify MJCF during packaging: {exc}", stacklevel=2)
            if declared_layout and not self._running and model is not None and not model.njnt and not model.nu:
                # A declaration-only asset can be empty. Native layout binding
                # still requires the actual model to own all declared slots.
                model = None
        try:
            resolved = resolve_preset(config, model, strict=not declared_layout, runtime=runtime_config)
        except ValueError as exc:
            raise BotLabError(f"[botlab] Robot {rid!r}: {exc}") from exc
        for message in resolved.warnings:
            warnings.warn(f"[botlab] {rid}: {message}", stacklevel=2)
        self.preset_resolutions[rid] = resolved
        resource["config"] = resolved.config
        # Unmodified declarations retain their release digest. Only materialize
        # missing mandatory layout for static hosts that cannot load MuJoCo.
        release = dict(config)
        for key in layout:
            if key not in config and key in resolved.config:
                release[key] = resolved.config[key]
        if "limits" in config and "jointNames" not in config and "jointNames" in resolved.config:
            release["jointNames"] = resolved.config["jointNames"]
        self._release_configs[rid] = release

    def _resolve_preset(self, declared):
        preset = declared.get("preset")
        if preset is None:
            return declared
        resolved = self._preset_lookup(preset)
        if resolved is None:
            raise BotLabError(f"Unknown BotLab resource preset {preset!r}.")
        preset_kind, preset_config, allow_overrides = resolved
        if preset_kind != declared["kind"]:
            raise BotLabError(
                f"BotLab resource preset {preset!r} is {preset_kind}, not {declared['kind']}."
            )
        if not allow_overrides and declared["config"]:
            raise BotLabError(
                f"BotLab resource preset {preset!r} no longer accepts config overrides; "
                "select and configure the controller in controller.py."
            )
        merged = dict(declared)
        merged["config"] = {**preset_config, **declared["config"]}
        return merged

    # -- results ----------------------------------------------------------------

    @property
    def policy_controller_plan(self):
        return self._policy_controller_plan

    @property
    def plan_has_modifier(self):
        return self._plan_has_modifier

    @property
    def has_custom_controller(self):
        return self._has_custom_controller

    def resource_manifest(self, *, original=False):
        configs = self._release_configs if original else {}
        return [
            dict(item, config=dict(configs.get(item["id"], item["config"])))
            for item in self._resources
        ]

    def project_manifest(self, fallback_name: str) -> dict:
        if not any(item["kind"] == "robot" for item in self._resources):
            raise BotLabError(
                '[botlab] A project must declare a robot: Robot("<model path>", preset="<preset>")'
            )
        return {
            "botlab": 1,
            "project": {
                "name": self._project_name or fallback_name,
                "entry": "main.py",
            },
            "runtime": {
                "language": "python",
                "simulator": "mujoco",
                "version": "3",
                "controlHz": self._control_hz if self._control_hz is not None else DEFAULT_CONTROL_HZ,
                "physicsHz": self._physics_hz if self._physics_hz is not None else DEFAULT_PHYSICS_HZ,
            },
            "resources": self.resource_manifest(original=True),
            "parameters": {pid: dict(value) for pid, value in self._parameters.items()},
            **({"control": deepcopy(self._control)} if self._control is not None else {}),
            **({"observation": deepcopy(self._observation)} if self._observation is not None else {}),
            **({"respawn": deepcopy(self._respawn)} if self._respawn is not None else {}),
            "outputs": {"variables": [], "curves": []},
            **({"panels": deepcopy(self._panels)} if self._panels is not None else {}),
        }


# The SDK module calls ``botlab_host.<fn>`` with positional args that carry JS
# shapes (None for null, etc.). Wrapping each method keeps the call sites plain.
ACTIVE: HostSession | None = None
RUN_SESSION: HostSession | None = None


def _active() -> HostSession:
    # Declaration calls must see the live collector; run-stage queries
    # (parameterRange, actionDimension, ...) resolve the detached session the
    # same way the browser bridge reads the applied manifest store.
    session = ACTIVE or RUN_SESSION
    if session is None:
        raise BotLabError("[botlab] Resources can only be declared while a project is being applied")
    return session


def begin_project_declaration(preset_lookup, project_dir=None) -> HostSession:
    global ACTIVE
    ACTIVE = HostSession(preset_lookup, project_dir)
    return ACTIVE


def finish_declaration() -> HostSession:
    """Close the declaration channel and detach the session for Run."""
    global ACTIVE, RUN_SESSION
    if ACTIVE is None:
        raise BotLabError("[botlab] No project declaration is active")
    ACTIVE.finish_declaration()
    RUN_SESSION = ACTIVE
    ACTIVE = None
    return RUN_SESSION


def end_project_declaration() -> None:
    global ACTIVE, RUN_SESSION
    ACTIVE = None
    RUN_SESSION = None


class _ProjectStateView:
    """The flat project state the native runtime drives (``botlab run``):
    ``reset(directory)`` opens a fresh declaration session, importing
    ``controller.py`` fills it, and ``manifest()``/``resource()`` read the
    collected declarations in the shape ``botlab._runtime.run`` consumes.
    """

    def __init__(self):
        self.directory = None

    def reset(self, directory=None):
        end_project_declaration()
        self.directory = directory
        if directory is not None:
            begin_project_declaration(_preset_lookup(Path(directory)), directory)._running = True

    def _session(self) -> HostSession:
        session = ACTIVE or RUN_SESSION
        if session is None:
            raise BotLabError("[botlab] project_state() has no declarations; reset(directory) first")
        return session

    def preset_resolution(self, robot_id):
        return self._session().preset_resolutions.get(str(robot_id))

    def manifest(self, *, original=False):
        session = self._session()
        return {
            "name": session._project_name
            or Path(self.directory or ".").resolve().name,
            "control_hz": session._control_hz if session._control_hz is not None else DEFAULT_CONTROL_HZ,
            "physics_hz": session._physics_hz if session._physics_hz is not None else DEFAULT_PHYSICS_HZ,
            "parameters": {pid: dict(value) for pid, value in session._parameters.items()},
            "resources": session.resource_manifest(original=original),
            **({"observation": deepcopy(session._observation)} if session._observation is not None else {}),
            **({"panels": deepcopy(session._panels)} if session._panels is not None else {}),
        }

    def resource(self, resource_id, kind=None):
        session = self._session()
        rid = str(resource_id)
        item = session.require_resource(rid, session._kind_of(rid))
        if kind is not None and item["kind"] != str(kind):
            raise BotLabError(f'[botlab] resource "{rid}" is {item["kind"]}, expected {kind}')
        return item

    def set_parameter(self, name, value):
        """Override a declared parameter (headless parameter "slider").

        The runtime re-queries parameters every control step, so calling this
        between steps of a rollout changes the simulation from the next step
        on — the same live effect a key press or slider drag has in the
        browser. The declared default is untouched. Overrides live on the
        declaration session: ``HeadlessRun.reset()`` keeps them (a browser
        refresh keeps slider positions), while re-declaring the project
        (``project_state().reset(directory)``, or the next ``open_headless``)
        starts over from the declared defaults.
        """
        self._session().set_parameter(str(name), value)


_project_state = _ProjectStateView()


def project_state() -> _ProjectStateView:
    """The declarations of the project the native runtime most recently reset."""
    return _project_state


# The native runtime (`botlab run`) installs its session before the project's
# main.py runs; None keeps every runtime call on its offline error.
_runtime_session = None


def set_runtime_session(session) -> None:
    global _runtime_session
    _runtime_session = session


def _runtime_only(name, message):
    def call(*args, **kwargs):
        if _runtime_session is not None:
            return getattr(_runtime_session, name)(*args, **kwargs)
        raise BotLabError(message)

    call.__name__ = name
    return call


# -- botlab_host module surface (called by the vendored sdk/ package) ---------


def declareResource(kind, rid, source, preset, provider, config, location=None):  # noqa: N802
    # ``location`` (the declaring controller.py line) only feeds the browser
    # host's error attribution; the offline collector has no use for it.
    del location
    _active().declare_resource(kind, rid, source, preset, provider, config)


def declareProject(name, control_hz, physics_hz, parameters, respawn=None, location=None, panels=None):  # noqa: N802
    del location
    # The respawn binding travels in the manifest like the control face: the site's
    # page binds the key from the manifest next to the compiled plan, and the release
    # digest covers it.
    _active().declare_project(name, control_hz, physics_hz, parameters, respawn, panels)
    if panels is not None:
        return "botlab.panels.v1"


def declareProjectControl(control, location=None):  # noqa: N802
    del location
    # The control face travels in the manifest like the observation profile: a
    # site's page pairs with a `botlab control` middleware only when the
    # declaration sits next to the compiled plan, and the release digest covers it.
    _active().declare_control(control)


def declareProjectObservation(observation, location=None):  # noqa: N802
    del location
    # Travels in the manifest: the browser composes the scene and publishes
    # ``world_bodies`` to privileged observers; the native runner checks the
    # body names against its model.
    _active().declare_observation(observation)


def requireResource(rid, kind):  # noqa: N802
    return _active().require_resource(rid, kind)


def resourceSource(rid):  # noqa: N802
    active = _active()
    return active.require_resource(rid, active._kind_of(rid))["source"]


def resourceConfig(rid, field):  # noqa: N802
    active = _active()
    return resource_config_value(active.require_resource(rid, active._kind_of(rid)), str(field))


def read_project_file(path):
    # The one snake_case member of the botlab_host surface: every host (browser
    # JS bridge, offline host, native collector) exposes it under this name so
    # the shared SDK's ``read_config`` call site never branches per host.
    return _active().read_project_file(path)


# List-returning queries stay plain (no JsProxy-style wrapper): the SDK's
# ``_host_value`` unwraps ``to_py`` when present and passes plain data through,
# while the native runtime reads these directly and expects Python lists.
def parameterRange(name):  # noqa: N802
    return _active().parameter_range(name)


def actionDimension(rid):  # noqa: N802
    return _active().action_dimension(rid)


def defaultJointPositions(rid):  # noqa: N802
    return _active().default_joint_positions(rid)


def controlParameter(rid, field):  # noqa: N802
    return _active().control_parameter(rid, field)


def parameter(name):  # noqa: N802
    return _active().parameter(name)


def assert_camera_gimbal_parameters(resources, parameters) -> None:
    """``assertCameraGimbalParameters``: every camera gimbal stage names a declared parameter.

    Controllers call this when they register, so a name the project does not
    declare fails there and not at the first frame. A malformed ``gimbal``
    block is left for the camera config to report. Stdlib only: the offline
    host must import without the runtime extras.
    """
    for resource in resources:
        if resource.get("kind") != "sensor":
            continue
        gimbal = (resource.get("config") or {}).get("gimbal")
        if not isinstance(gimbal, dict):
            continue
        for axis in ("pan", "tilt"):
            stage = gimbal.get(axis)
            if not isinstance(stage, dict):
                continue
            name = stage.get("parameter")
            if isinstance(name, str) and name not in parameters:
                raise BotLabError(
                    f'[botlab] Camera "{resource["id"]}" gimbal.{axis} reads parameter '
                    f'"{name}", which the project does not declare'
                )


def _assert_project_camera_gimbals() -> None:
    if ACTIVE is None and RUN_SESSION is None:
        return  # nothing was declared, so there is no preset to check
    manifest = project_state().manifest()
    assert_camera_gimbal_parameters(manifest["resources"], manifest["parameters"])


def registerPolicyController(plan, modifier=None):  # noqa: N802
    # Validated first: a rejected registration leaves the previous one untouched.
    _assert_project_camera_gimbals()
    if _runtime_session is not None:
        return _runtime_session.registerPolicyController(plan, modifier)
    _active().register_policy_controller(plan, modifier)


def log(level, source, message):  # noqa: N802
    _active().log(level, source, message)


def registerReset(proxy):  # noqa: N802
    _assert_project_camera_gimbals()
    if _runtime_session is not None:
        return _runtime_session.registerReset(proxy)
    _active().register_custom_controller()


def registerStep(proxy, robot_ids=None):  # noqa: N802
    _assert_project_camera_gimbals()
    if _runtime_session is not None:
        return _runtime_session.registerStep(proxy, robot_ids)
    _active().register_custom_controller()


def registerObservations(robot_id, bindings):  # noqa: N802
    if _runtime_session is not None:
        return _runtime_session.registerObservations(robot_id, bindings)
    _active().register_observations(robot_id, bindings)


def registerComputation(name, run, reset):  # noqa: N802
    # A ``compute()`` node is per-frame Python: packaging collects the plan it
    # sits in but carries no compiled plan for it (``_project._load_project``);
    # the project functions matter only to a runtime that executes the source.
    if _runtime_session is not None:
        return _runtime_session.registerComputation(name, run, reset)


def registerSubstepObserver(callback):  # noqa: N802
    if _runtime_session is not None:
        return _runtime_session.registerSubstepObserver(callback)
    raise BotLabError(
        "on_substep is only supported by the local botlab-python runtime "
        "(botlab run --native or --headless); the browser editor and published "
        "packages do not run Python per physics substep"
    )


# Interactive input queries. The browser bridge owns keyboard and gamepad
# capture; the native runner only knows what the presentation page forwards
# over the display socket (``botlab run --native``), so without a live
# session — or without a browser attached — a held key reads False and an
# axis reads neutral. The SDK has already validated the argument shapes (key
# code, button/axis indices, gamepad slot) before calling here.
def keyPressed(code):  # noqa: N802
    if _runtime_session is not None:
        return _runtime_session.key_pressed(code)
    return False


def gamepadPressed(slot, button):  # noqa: N802
    if _runtime_session is not None:
        return _runtime_session.gamepad_pressed(slot, button)
    return False


def gamepadAxis(slot, axis):  # noqa: N802
    if _runtime_session is not None:
        return _runtime_session.gamepad_axis(slot, axis)
    return 0.0


# Runtime calls the SDK makes from a running simulation. With a session
# installed they delegate 1:1 (the session owns the async shapes — e.g.
# predictModel returns the coroutine the SDK awaits); without one they keep
# the offline packager's hard errors.
observe = _runtime_only(
    "observe",
    "Robot.observe() requires the live simulation runtime; the offline packager never steps.",
)
observeSensor = _runtime_only(
    "observeSensor",
    "Sensor.observe() requires the live simulation runtime; the offline packager never steps.",
)
publishRgbPreview = _runtime_only(
    "publishRgbPreview",
    "Sensor.preview_rgb() requires the live simulation runtime; the offline packager never steps.",
)
applyAction = _runtime_only(
    "applyAction",
    "Robot.apply_action() requires the live simulation runtime; the offline packager never steps.",
)
predictModel = _runtime_only(
    "predictModel",
    "Model.predict() requires the live ONNX runtime; the offline packager never infers.",
)
submitModel = _runtime_only(
    "submitModel",
    "Model.submit() requires the live ONNX runtime; the offline packager never infers.",
)
pollPrediction = _runtime_only(
    "pollPrediction",
    "InferenceJob.poll() requires the live ONNX runtime.",
)
waitPrediction = _runtime_only(
    "waitPrediction",
    "InferenceJob.wait() requires the live ONNX runtime.",
)
cancelPrediction = _runtime_only(
    "cancelPrediction",
    "InferenceJob.cancel() requires the live ONNX runtime.",
)
readMujoco = _runtime_only(
    "readMujoco",
    "Robot mujoco queries require the live simulation runtime; the offline packager never steps.",
)
emitScene = _runtime_only(
    "emitScene",
    "Simulation.emit_scene() requires a simulator-side scene module; the offline packager has none.",
)
sceneEvents = _runtime_only(
    "sceneEvents",
    "Simulation.scene_events requires a simulator-side scene module; the offline packager has none.",
)
loadMotion = _runtime_only(
    "loadMotion",
    "Motion.load() requires the live simulation runtime; the offline packager never loads trajectories.",
)
updateHeightfield = _runtime_only(
    "updateHeightfield",
    "Scene.update_heightfield() requires the live simulation runtime.",
)
writeResult = _runtime_only(
    "writeResult",
    "Simulation.write_result() requires an active control step in the live simulation runtime.",
)
updateMetrics = _runtime_only(
    "updateMetrics",
    "Metrics updates require the live simulation runtime.",
)
updateDiagnostics = _runtime_only(
    "updateDiagnostics",
    "Diagnostics updates require the live simulation runtime.",
)
updateOverlay = _runtime_only(
    "updateOverlay",
    "Overlay updates require the live simulation runtime.",
)
updateControlsHud = _runtime_only(
    "updateControlsHud",
    "Controls HUD updates require the live simulation runtime.",
)
applyExternalForce = _runtime_only(
    "applyExternalForce",
    "Robot.apply_force() requires the live simulation runtime; the offline packager never steps.",
)
requestReset = _runtime_only(
    "requestReset",
    "Simulation.request_reset() requires the live simulation runtime; the offline packager never resets.",
)
