"""BotLab Python SDK.

Declare a robot project in ``controller.py`` with ``project()``, ``Robot``,
``Model``, ``Sensor``, ``Motion`` and ``Scene``, compose its controller as
signal expressions, and let :mod:`botlab` package and run it in the browser
BotLab simulation runtime.

The SDK implementation lives in the ``sdk/`` subpackage — the flat Python
modules BotLab serves in the browser, authored here and referenced by BotLab
through its ``vendor/botlab-python`` submodule. The native runtime behind
``botlab run`` is maintained here in ``botlab._runtime``; the host that
collects declarations and bridges that runtime lives in ``_host.py``.
"""

import sys

from . import _host

# The SDK resolves its host bridge through the top-level ``botlab_host``
# module, same contract as the browser runtime. Alias the CPython host in
# place so the SDK needs no edits between the browser and CPython;
# ``setdefault`` keeps a real ``botlab_host`` module authoritative if one is
# already installed.
sys.modules.setdefault("botlab_host", _host)

# One control step of a project's controller, computed from a snapshot the
# caller supplies: the second public surface next to open_headless, for
# drivers that own the physics themselves (hardware, replay, remote simulation).
from . import sdk  # noqa: E402
from ._control import PD_COLUMNS, ControllerInput, ControllerOutput, ObservationFrame  # noqa: E402

# Headless verification lives outside the SDK: it adapts the runner's
# assembly (_runtime/run.py) into a step-by-step public API.
from ._headless import HeadlessRun, StepRecord, load_motion, open_headless  # noqa: E402
from .sdk import (  # noqa: E402
    Controller,
    Frame,
    HistoryBuffer,
    Model,
    Motion,
    OutputChannel,
    Parameters,
    PolicyController,
    PositionController,
    Resources,
    Robot,
    Scene,
    Sensor,
    Signal,
    Simulation,
    UserInput,
    absolute,
    action,
    affine,
    all_of,
    any_of,
    clip,
    clock,
    compute,
    concat,
    constant,
    control_profile,
    cos,
    cross,
    declare_control,
    declare_observation,
    default_joint_positions,
    delay,
    derivative,
    dot,
    dropout,
    exp,
    history,
    inverse_rotate,
    log,
    logical_not,
    low_pass,
    mode_select,
    mode_switch,
    motion_reference,
    moving_average,
    noise,
    norm,
    normalize,
    observation_profile,
    observe,
    one_hot,
    one_hot_index,
    phase_clock,
    policy_bank,
    policy_inputs,
    project,
    projected_gravity,
    quaternion_heading,
    quaternion_inverse,
    quaternion_multiply,
    quaternion_slerp,
    quaternion_yaw,
    read_config,
    reduce_max,
    reduce_min,
    reduce_sum,
    relative_position,
    relative_quaternion,
    reorder,
    require_vector,
    resize,
    resource_config,
    rotate,
    rotation_6d,
    rotation_matrix,
    rule_index,
    sample_hold,
    sin,
    split,
    sqrt,
    state_machine,
    take,
    tangent_normal,
    user_input,
    waypoint_tracking,
    where,
)
from .sdk._config import _parse_restricted_yaml as parse_restricted_yaml  # noqa: E402

# Publish the native parser without changing the browser SDK source tree.
sdk.parse_restricted_yaml = parse_restricted_yaml
if "parse_restricted_yaml" not in sdk.__all__:
    sdk.__all__.append("parse_restricted_yaml")

__all__ = [
    "Controller",
    "ControllerInput",
    "ControllerOutput",
    "Frame",
    "HeadlessRun",
    "HistoryBuffer",
    "Model",
    "Motion",
    "OutputChannel",
    "PD_COLUMNS",
    "Parameters",
    "PolicyController",
    "PositionController",
    "Resources",
    "Robot",
    "Scene",
    "Sensor",
    "Signal",
    "Simulation",
    "StepRecord",
    "UserInput",
    "absolute",
    "action",
    "affine",
    "all_of",
    "any_of",
    "clip",
    "clock",
    "compute",
    "concat",
    "constant",
    "control_profile",
    "cos",
    "cross",
    "declare_control",
    "declare_observation",
    "default_joint_positions",
    "delay",
    "derivative",
    "dot",
    "dropout",
    "exp",
    "history",
    "inverse_rotate",
    "load_motion",
    "log",
    "logical_not",
    "low_pass",
    "mode_select",
    "mode_switch",
    "motion_reference",
    "moving_average",
    "noise",
    "norm",
    "normalize",
    "observe",
    "observation_profile",
    "ObservationFrame",
    "parse_restricted_yaml",
    "one_hot",
    "one_hot_index",
    "open_headless",
    "phase_clock",
    "policy_bank",
    "policy_inputs",
    "project",
    "projected_gravity",
    "quaternion_heading",
    "quaternion_inverse",
    "quaternion_multiply",
    "quaternion_slerp",
    "quaternion_yaw",
    "read_config",
    "reduce_max",
    "reduce_min",
    "reduce_sum",
    "relative_position",
    "relative_quaternion",
    "reorder",
    "require_vector",
    "resize",
    "resource_config",
    "rotate",
    "rotation_6d",
    "rotation_matrix",
    "rule_index",
    "sample_hold",
    "sin",
    "split",
    "sqrt",
    "state_machine",
    "take",
    "tangent_normal",
    "user_input",
    "waypoint_tracking",
    "where",
]

__version__ = "0.4.1"
