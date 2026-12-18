"""Public observation primitives for drivers that fill bindings themselves.

The local runtime fills observation bindings from its own MuJoCo state. An
external driver (hardware-in-the-loop, replay, remote simulation) that owns
the observations uses the same building blocks through this module:

- :func:`fill_observation` and :class:`ObservationProcessor` push one
  binding's observation into its processor; :data:`SET_DATA` and
  :data:`SET_OUTPUT_DATA` are the unwrapped accessor identities fast fillers
  guard against.
- :func:`projected_gravity_from_quaternion`, :func:`transform_vector` and
  :func:`observation_mapping` are the pure per-node transforms.
- :data:`SNAPSHOT_FIELDS`, :data:`RAW_QUERIES`, :data:`ROW_QUERIES`,
  :data:`JOINT_QUERIES`, :data:`SENSOR_QUERIES`,
  :data:`SCALAR_ENTITY_QUERIES` and :func:`derived_body_velocities` describe
  and resolve ``obs-mujoco-query`` reads.
- :func:`camera_frame_size` and :func:`camera_output_mode` resolve an
  ``obs-camera`` node's output layout.

The implementation lives in ``botlab._runtime._observations``; this module
is the stable public import path.
"""

from types import MappingProxyType

from ._runtime._observations import (
    SET_DATA,
    SET_OUTPUT_DATA,
    ObservationProcessor,
    camera_frame_size,
    camera_output_mode,
    fill_observation,
    projected_gravity_from_quaternion,
    transform_vector,
)
from ._runtime._observations._queries import (
    _JOINT_QUERIES,
    _RAW_QUERIES,
    _ROW_QUERIES,
    _SCALAR_ENTITY_QUERIES,
    _SENSOR_QUERIES,
    SNAPSHOT_FIELDS,
    _derived_body_velocities,
)
from ._runtime._observations._values import _mapping as observation_mapping

#: ``obs-mujoco-query`` registry, read-only: query id -> field name.
RAW_QUERIES = MappingProxyType(_RAW_QUERIES)
#: Row queries: query id -> (entity kind, data field, row size, count attribute).
ROW_QUERIES = MappingProxyType(_ROW_QUERIES)
#: Joint queries: query id -> data field.
JOINT_QUERIES = MappingProxyType(_JOINT_QUERIES)
#: Sensor query ids (reading ``sensordata``).
SENSOR_QUERIES = frozenset(_SENSOR_QUERIES)
#: Single-value actuator queries: query id -> data field.
SCALAR_ENTITY_QUERIES = MappingProxyType(_SCALAR_ENTITY_QUERIES)
#: Per-body derived velocities from a model/data pair.
derived_body_velocities = _derived_body_velocities

__all__ = [
    "ObservationProcessor",
    "RAW_QUERIES",
    "ROW_QUERIES",
    "SCALAR_ENTITY_QUERIES",
    "SENSOR_QUERIES",
    "SET_DATA",
    "SET_OUTPUT_DATA",
    "SNAPSHOT_FIELDS",
    "JOINT_QUERIES",
    "camera_frame_size",
    "camera_output_mode",
    "derived_body_velocities",
    "fill_observation",
    "observation_mapping",
    "projected_gravity_from_quaternion",
    "transform_vector",
]
