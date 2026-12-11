"""Physics-substep sensor rows for ``obs-sensor-samples`` nodes — TypeScript mirror.

- ``sensor_sample_request`` mirrors the second half of
  ``src/domain/mujoco/sensorSamplesObservation.ts``: the registration-time
  check that turns one ``obs-sensor-samples`` node into the slice of
  ``sensordata`` the physics records. The sensor is resolved by name exactly
  as the ``sensor.data`` query resolves its target (``_queries``), and the
  declared ``size`` has to equal the sensor's own width — never a truncated
  or padded row.
- ``prepare_sensor_sampler`` mirrors
  ``src/platform/workers/mujocoWorkerSensorSamples.ts``: one row of every
  requested slice per physics substep of a control tick, the oldest first.

Which state a recorded row describes: MuJoCo fills ``sensordata`` on the way
into an integration step, not on the way out. By the time ``mj_step``
returns, the position, velocity and acceleration sensors still describe the
state the step started from, while ``qpos``, ``qvel`` and ``data.time``
already are the state it ended in. The row recorded after physics step ``k``
of a tick therefore belongs to simulation time ``startTime + k * timestep``,
one timestep behind ``data.time``. The default (semi-implicit Euler) and the
implicit integrator behave this way, and so does RK4, whose sensor pass runs
on the state at the start of the step.

The first half of ``sensorSamplesObservation.ts`` — ``declareSensorSamplesWidth``,
which writes ``substeps`` and ``dim`` into the plan nodes — is plan-only and
also runs in the offline host, so it lives in ``botlab._host`` next to the
registration that stores plans.

Requires the runtime extras (``numpy``, ``mujoco``).
"""

import math

import numpy as np

from ._queries import _resolve_entity_index
from ._values import _error

SENSOR_SAMPLES_NODE_TYPE = "obs-sensor-samples"

_SAFE_INTEGER_MAX = 2 ** 53 - 1


def _is_safe_integer(raw):
    """JS ``Number.isSafeInteger`` on a raw value (no coercion)."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float, np.integer, np.floating)):
        return False
    value = float(raw)
    return math.isfinite(value) and value.is_integer() and abs(value) <= _SAFE_INTEGER_MAX


def _js_string(value):
    if value is None:
        return "undefined"
    if isinstance(value, str):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return str(int(value))
    return str(value)


def _positive_size(size, node_id):
    if not _is_safe_integer(size) or size < 1:
        raise _error(
            "sensorSamples", f'node "{_js_string(node_id)}" size must be a positive integer'
        )
    return int(size)


def sensor_sample_request(node_id, data, model, name_prefix=""):
    """``sensorSampleRequest``: turn one ``obs-sensor-samples`` plan node into the
    request the physics samples sensor data for.

    Every value is required and has to fit the model: the declared ``size``
    is what the signal was wired up as, so a sensor with another number of
    values is an error.
    """
    target = data.get("target")
    if not isinstance(target, str) or target.strip() == "":
        raise _error(
            "sensorSamples", f'node "{node_id}" needs the name of the MJCF sensor it samples'
        )
    size = _positive_size(data.get("size"), node_id)
    sensor = _resolve_entity_index(model, "sensor", int(model.nsensor), target, name_prefix)
    address = int(model.sensor_adr[sensor])
    dimension = int(model.sensor_dim[sensor])
    if address < 0 or dimension < 1:
        raise _error(
            "sensorSamples", f'node "{node_id}" sensor "{target}" has no valid data address'
        )
    if dimension != size:
        raise _error(
            "sensorSamples",
            f'node "{node_id}" declares size {size}, but MJCF sensor "{target}" has '
            f"{dimension} values",
        )
    return {"id": node_id, "address": address, "dimension": dimension}


class SensorSampleRecorder:
    """Records one row of every requested sensor slice after each physics step of a
    control tick.

    ``record(step_index)`` is called right after ``mj_step`` returned;
    ``step_index`` counts the physics steps of the control tick from 0.
    ``finish()`` returns what was recorded — ``{id: {"values", "times"}}``,
    one entry per request — and is never called before the last physics step.
    """

    def __init__(self, sensordata, ids, addresses, dimensions, values, times):
        self._sensordata = sensordata
        self._ids = ids
        self._addresses = addresses
        self._dimensions = dimensions
        self._values = values
        self._times = times

    def record(self, step_index):
        sensordata = self._sensordata
        for index, values in enumerate(self._values):
            address = self._addresses[index]
            dimension = self._dimensions[index]
            base = step_index * dimension
            # sensordata still describes the state this step started from.
            values[base : base + dimension] = sensordata[address : address + dimension]

    def finish(self):
        return {
            self._ids[index]: {"values": values, "times": self._times[index]}
            for index, values in enumerate(self._values)
        }


def prepare_sensor_sampler(data, requests, steps, start_time, timestep):
    """``prepareSensorSampler``: the recorder of one control tick, or None when
    nothing is requested (no view of ``sensordata``, no timestamps and
    nothing done per substep).

    Prepared before the first physics step, so a request that does not fit
    ``sensordata`` fails the tick without having advanced the simulation.
    """
    if not requests:
        return None

    sensordata = data.sensordata
    taken = set()
    ids = []
    values = []
    times = []
    addresses = []
    dimensions = []
    for request in requests:
        request_id = request.get("id") if isinstance(request.get("id"), str) else ""
        if not request_id:
            raise _error("mujocoWorker", "sensor sample request needs an id")
        if request_id in taken:
            raise _error("mujocoWorker", f'duplicate sensor sample id "{request_id}"')
        taken.add(request_id)
        address = request.get("address")
        dimension = request.get("dimension")
        if not _is_safe_integer(address) or address < 0:
            raise _error(
                "mujocoWorker",
                f'sensor sample "{request_id}" address {_js_string(address)} is not a '
                "non-negative integer",
            )
        if not _is_safe_integer(dimension) or dimension < 1:
            raise _error(
                "mujocoWorker",
                f'sensor sample "{request_id}" dimension {_js_string(dimension)} is not a '
                "positive integer",
            )
        if address + dimension > len(sensordata):
            raise _error(
                "mujocoWorker",
                f'sensor sample "{request_id}" reads sensordata[{address}:{address + dimension}]'
                f", which exceeds its length {len(sensordata)}",
            )
        addresses.append(int(address))
        dimensions.append(int(dimension))
        ids.append(request_id)
        values.append(np.zeros(steps * dimension, dtype=np.float32))
        times.append(np.asarray(
            [start_time + step * timestep for step in range(steps)], dtype=np.float64
        ))
    return SensorSampleRecorder(sensordata, ids, addresses, dimensions, values, times)
