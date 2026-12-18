"""Ray scans and physics-step sensor samples of one model — the worker's half.

The browser split this three ways: the plan nodes became worker requests in
``botlabBridge.ts`` at registration, the worker cast the rays and recorded
the rows around its physics steps (``mujocoWorkerStep.ts``), and the bridge
handed the latest readings to the controller at the next control step. The
native physics adapter owns one :class:`ScanRuntime` per model and plays all
three:

- :meth:`ScanRuntime.declare` — every ``obs-ray-scan`` and
  ``obs-sensor-samples`` node of the registered controller plans becomes a
  request (:func:`scan_requests`, the bridge's registration half), filed
  under the node id the way the bridge namespaces it for a controller group.
- :meth:`ScanRuntime.begin_step` / :meth:`ScanRuntime.record` /
  :meth:`ScanRuntime.end_step` — around the ``mj_step`` calls of a control
  tick: one row of every requested sensor slice per physics substep, then the
  ray scans cast from the state the tick ended in.
- :meth:`ScanRuntime.reset` / :meth:`ScanRuntime.resume` — the two moments a
  sweep starts over: a reset drops the rows of the episode that ended and
  primes the first control step's rows from the current reading, and a run
  that resumes keeps those rows; both make the next ray cast a complete one.

Nothing here reads a default into a node that has no reading: a declared
node without rows fails when it is read, with the bridge's own message.

Requires the runtime extras (``numpy``, ``mujoco``).
"""

import math

import numpy as np

from ._observations._ray_scan import (
    RAY_SCAN_NODE_TYPE,
    RayScanSweeps,
    body_index_table,
    compute_ray_scan_segment_times,
    compute_ray_scans,
    ray_scan_request,
    scoped_body_index,
)
from ._observations._sensor_samples import (
    SENSOR_SAMPLES_NODE_TYPE,
    prepare_sensor_sampler,
    sensor_sample_request,
)
from ._observations._values import _error


def _node_id(node, label):
    """``requiredString(node, 'id', ...)`` of the bridge."""
    value = node.get("id") if isinstance(node, dict) else None
    if not isinstance(value, str) or not value:
        raise _error("botlab", f"Controller id must be a {label}")
    return value


def scan_requests(namespace, robot_id, nodes, model, name_prefix_of, body_table):
    """The registration half for one controller plan: the ray scan requests and
    the sensor sample requests of its ``obs-ray-scan`` / ``obs-sensor-samples``
    nodes, each filed under ``namespace + node id``.

    Ray scans resolve their mount body exactly like the bridge's height scans:
    the node's own ``robot`` if it names one, else the plan's; the body name
    is looked up in that robot's namespace first (``body_table`` is a callable
    that hands out the model's name table when a scan first needs it). Sensor
    samples resolve their MJCF sensor the way ``robot.sensor_data`` resolves
    its name.
    """
    ray_requests = []
    sample_requests = []
    for node in nodes if isinstance(nodes, list) else []:
        node_type = node.get("type") if isinstance(node, dict) else None
        if node_type not in (RAY_SCAN_NODE_TYPE, SENSOR_SAMPLES_NODE_TYPE):
            continue
        # Raw Python plans carry the owning robot at plan level; resolve the
        # scope from whichever level declares it.
        node_data = node.get("data")
        data = node_data if isinstance(node_data, dict) else {}
        robot = data["robot"] if isinstance(data.get("robot"), str) and data["robot"] else robot_id
        if not isinstance(robot, str) or not robot:
            raise _error("botlab", "Controller robot must be a resource ID")
        name_prefix = name_prefix_of(robot)
        if node_type == RAY_SCAN_NODE_TYPE:
            node_key = namespace + _node_id(node, "ray scan node ID")

            def body_index(name, prefix=name_prefix):
                return scoped_body_index(model, name, prefix, body_table())

            ray_requests.append(ray_scan_request(node_key, node_data, body_index))
        else:
            node_key = namespace + _node_id(node, "sensor samples node ID")
            sample_requests.append(
                sensor_sample_request(node_key, data, model, name_prefix)
            )
    return ray_requests, sample_requests


class ScanRuntime:
    """The declared scans of one model, the sweeps in progress and the latest readings.

    A registration replaces the declarations wholesale ("dropped here, with
    the controllers they belonged to"), so a registration that fails further
    down never leaves the physics sampling slices nothing reads.
    """

    def __init__(self):
        self._ray_requests = {}
        self._sample_requests = {}
        self._substeps = 0
        self._sweeps = RayScanSweeps()
        self._latest_rays = {}
        self._latest_segment_times = {}
        self._latest_samples = {}
        self._recorder = None

    @property
    def declared(self):
        return bool(self._ray_requests or self._sample_requests)

    @property
    def ray_request_keys(self):
        return list(self._ray_requests)

    @property
    def sample_request_keys(self):
        return list(self._sample_requests)

    def declare(self, ray_requests, sample_requests, substeps):
        self._ray_requests = {request["id"]: request for request in ray_requests}
        self._sample_requests = {request["id"]: request for request in sample_requests}
        self._substeps = substeps
        self._sweeps = RayScanSweeps()
        self._latest_rays = {}
        self._latest_segment_times = {}
        self._latest_samples = {}
        self._recorder = None

    # -- one control tick -----------------------------------------------------

    def begin_step(self, data, steps, start_time, timestep):
        """``prepareSensorSampler`` before the first physics step of the tick, so a
        request that does not fit ``sensordata`` fails it without advancing the
        simulation by one substep. Nothing is requested: nothing is done."""
        if not self._sample_requests:
            return None
        self._recorder = prepare_sensor_sampler(
            data, list(self._sample_requests.values()), steps, start_time, timestep
        )
        return self._recorder

    def record(self, step_index):
        """One row per request, right after ``mj_step`` returned."""
        if self._recorder is not None:
            self._recorder.record(step_index)

    def end_step(self, model, data):
        """``stepStrictSimulation`` after the last physics step: the rows of this
        tick are published, and the ray scans are cast from the state the
        snapshot of the same step reports and the controller is about to observe."""
        if self._ray_requests:
            requests = list(self._ray_requests.values())
            self._latest_rays = compute_ray_scans(model, data, requests, self._sweeps)
            # Read off the sweeps right after they were cast: the times the worker recorded.
            self._latest_segment_times = compute_ray_scan_segment_times(
                model, data, requests, self._sweeps
            )
        if self._recorder is not None:
            samples = self._recorder.finish()
            self._latest_samples = {
                key: sample["values"] for key, sample in samples.items()
            }
            self._recorder = None

    # -- the moments a sweep starts over --------------------------------------

    def reset(self, model, data):
        """A reset starts the episode over.

        The next cast of every ray scan is complete, the rows of the episode
        that just ended are dropped, and the first control step — which runs
        before any physics step of this episode has produced a sample — reads
        rows that are the reading of the state the simulation currently is in,
        once per row.
        """
        self._sweeps.reset()
        self._latest_samples = {}
        self._recorder = None
        self._prime_samples(data)
        self._cast_all(model, data)

    def resume(self, model, data):
        """A run that resumes: the first sample is a complete cast, and the rows
        of the last physics steps before the pause are kept."""
        self._sweeps.reset()
        self._cast_all(model, data)

    def _cast_all(self, model, data):
        if not self._ray_requests:
            return
        requests = list(self._ray_requests.values())
        self._latest_rays = compute_ray_scans(model, data, requests, self._sweeps)
        self._latest_segment_times = compute_ray_scan_segment_times(
            model, data, requests, self._sweeps
        )

    def _prime_samples(self, data):
        """``primePythonSensorSamples``: only nodes without rows are primed."""
        if not self._sample_requests:
            return
        sensordata = data.sensordata
        sim_time = float(data.time)
        if not math.isfinite(sim_time):
            raise _error(
                "botlab", "MuJoCo simulation time is not ready to prime sensor samples"
            )
        for key, request in self._sample_requests.items():
            if key in self._latest_samples:
                continue
            address = request["address"]
            dimension = request["dimension"]
            reading = np.asarray(
                sensordata[address : address + dimension], dtype=np.float64
            )
            if not np.isfinite(reading).all():
                raise _error(
                    "botlab",
                    f'Sensor samples for node "{key}" cannot start: the current sensor '
                    "reading is not finite",
                )
            self._latest_samples[key] = np.tile(reading, self._substeps).astype(np.float32)

    # -- what the controller reads ---------------------------------------------

    def ray_scan(self, key):
        """The ranges a ray scan node last returned — the stored float64 vector,
        which no caller writes — or None before its first cast."""
        values = self._latest_rays.get(key)
        return None if values is None else values

    def sensor_samples(self, key):
        """The rows a ``obs-sensor-samples`` node reads this control step — float32,
        oldest row first — or None when it has none."""
        return self._latest_samples.get(key)

    def ray_scan_segment_times(self, key):
        """Simulation time each segment of a ray scan was last cast at, one entry
        per segment in sweep order, or None before its first cast."""
        return self._latest_segment_times.get(key)


def build_scan_declarations(plans, model, name_prefix_of):
    """``registerPolicyController``'s scan half over every controller plan:
    ``(ray_requests, sample_requests)``.

    ``plans``: ``(namespace, robot_id, nodes)`` per controller; the namespace
    is ``""`` for a single controller and ``controller-<n>:`` inside a group,
    the same prefix the bridge puts on a group's node ids, so two robots'
    scans filed under one node id never share a sweep. Ray scans of every
    plan are resolved before the sensor samples of any, as the bridge does.
    """
    # The body name table is read once, and only once a ray scan needs it.
    table = []

    def body_table():
        if not table:
            table.append(body_index_table(model))
        return table[0]

    ray_requests = []
    sample_requests = []
    for namespace, robot_id, nodes in plans:
        rays, samples = scan_requests(
            namespace, robot_id, nodes, model, name_prefix_of, body_table
        )
        ray_requests.extend(rays)
        sample_requests.extend(samples)
    return ray_requests, sample_requests
