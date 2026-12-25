"""BotLab Python SDK: declare a robot project and compile its controller.

Everything public is re-exported here; import names from ``botlab`` only.
"""

from ._async_inference import ActionQueue, InferenceJob
from ._chunking import ActionChunker, ActionPrefix
from ._compat import create_proxy
from ._computation import UserInput, compute, user_input
from ._config import read_config
from ._controllers import Controller, PolicyController, PositionController
from ._declaration import (
    action,
    control_profile,
    declare_control,
    declare_observation,
    default_joint_positions,
    observation_profile,
    project,
    resource_config,
)
from ._history import history, resize
from ._math import (
    absolute,
    clock,
    cos,
    cross,
    derivative,
    dot,
    dropout,
    exp,
    log,
    low_pass,
    moving_average,
    noise,
    norm,
    normalize,
    reduce_max,
    reduce_min,
    reduce_sum,
    sample_hold,
    sin,
    sqrt,
)
from ._modes import (
    delay,
    mode_select,
    mode_switch,
    one_hot_index,
    phase_clock,
    state_machine,
)
from ._motion import motion_reference
from ._observe import observe
from ._policy import policy_bank, policy_inputs
from ._resources import Model, Motion, Scene, Sensor
from ._robot import Robot, waypoint_tracking
from ._rules import one_hot, rule_index
from ._runtime_types import Frame, HistoryBuffer
from ._signal import (
    Signal,
    all_of,
    any_of,
    concat,
    constant,
    logical_not,
    split,
    take,
    where,
)
from ._simulation import OutputChannel, Parameters, Resources, Simulation
from ._spatial import (
    inverse_rotate,
    projected_gravity,
    quaternion_heading,
    quaternion_inverse,
    quaternion_multiply,
    quaternion_slerp,
    quaternion_yaw,
    relative_position,
    relative_quaternion,
    rotate,
    rotation_6d,
    rotation_matrix,
    tangent_normal,
)
from ._vectors import affine, clip, reorder, require_vector

__version__ = "0.2.0"

__all__ = [
    "ActionChunker",
    "ActionPrefix",
    "ActionQueue",
    "Controller",
    "Frame",
    "HistoryBuffer",
    "InferenceJob",
    "Model",
    "Motion",
    "OutputChannel",
    "Parameters",
    "PolicyController",
    "PositionController",
    "Resources",
    "Robot",
    "Scene",
    "Sensor",
    "Signal",
    "Simulation",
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
    "default_joint_positions",
    "declare_control",
    "declare_observation",
    "delay",
    "derivative",
    "dot",
    "dropout",
    "exp",
    "history",
    "inverse_rotate",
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
    "one_hot",
    "one_hot_index",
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
