"""Local runtime session: the third botlab_host state.

Offline host: declarations + compiled plan only. Browser: the TypeScript
bridge replaces the host module outright. Here: a session owns the plan
executor, a physics adapter (native MuJoCo), optional ONNX models and an
optional display server, and drives the control loop with the same semantics
as the browser stack — observations fill at the control-step boundary, the
graph executes once, the output reaches physics as ctrl or a substep PD view,
then physics substeps run for the rest of the control period.
"""

import asyncio
import inspect
import math
import os
import select
import sys
import time
from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from threading import Lock
from types import MappingProxyType

from .._compat import zip
from .._control import ControllerInput, ControllerOutput
from .._host import (
    SENSOR_SAMPLES_NODE_TYPE,
    declare_sensor_samples_width,
    physics_steps_per_control_tick,
    resource_config_value,
)
from ..sdk._runtime_types import Frame
from ._checks import numpy_nonfinite
from ._command_input import reset_input_state, set_input_snapshot
from ._observations import clear_pose_velocity_states
from ._physics_ctrl import (
    compose_scoped_actions,
    controller_action,
    robot_observation,
    sensor_snapshot,
    single_pd_payload,
)
from ._predictions import PredictionSlot
from ._processors._model import InferenceObservable, ModelProcessor

_DISPLAY_POLL_SECONDS = 0.005
_STATS_INTERVAL_SECONDS = 1.0
# macOS coalesces timer wakeups: time.sleep(15 ms) returns after 15-22 ms,
# a kqueue timeout after ~16 ms. Linux nanosleep is already exact and Windows
# has no kqueue. One empty queue per process; it only ever times out.
_KQUEUE = select.kqueue() if hasattr(select, "kqueue") else None


def _sleep(seconds):
    if _KQUEUE is not None:
        _KQUEUE.control([], 1, seconds)
    else:
        time.sleep(seconds)



class _Pacer:
    """Real-time clock for interactive runs: one control period per step.

    The step's own work counts toward its period; a stall longer than one
    period re-anchors instead of catching up with a burst the browser could
    not render. The wait uses the platform's most accurate sleeper and spins
    its last stretch: a plain ``time.sleep`` oversleeps short waits by
    several milliseconds on macOS (a 20 ms period landed at ~33 Hz).
    """

    _SPIN_SECONDS = 0.002

    def __init__(self, control_hz):
        self._period = 1.0 / control_hz
        self._deadline = None

    def reset(self):
        self._deadline = None

    def wait(self):
        now = time.monotonic()
        # Behind by more than one period means a stall, not the step's own
        # work: re-anchor instead of catching up with a burst.
        if self._deadline is None or now - self._deadline > self._period:
            self._deadline = now
        self._deadline += self._period
        target = time.perf_counter() + max(0.0, self._deadline - time.monotonic())
        sleep = target - time.perf_counter() - self._SPIN_SECONDS
        if sleep > 0.0:
            _sleep(sleep)
        while time.perf_counter() < target:
            pass


def _observation_robot_reference(data):
    """Explicit robot reference of an observation node; None means "no reference"."""
    robot = (data or {}).get("robot")
    if not isinstance(robot, str) or robot in ("", "auto"):
        return None
    return robot


def _sampling_node_copy(node):
    """A raw plan node as is, except that a sampling node's data is copied: for a
    width check that must never write the caller's plan."""
    if (
        isinstance(node, dict)
        and node.get("type") == SENSOR_SAMPLES_NODE_TYPE
        and isinstance(node.get("data"), dict)
    ):
        return {**node, "data": dict(node["data"])}
    return node


def scoped_node_id(owner, node_id):
    """Qualify a plan node id with the robot whose controller compiled it.

    Controllers compile independently, so ids are only unique inside their
    own graph; anything shared outside it (a bound field, a telemetry entry)
    carries the owner. The escaping keeps the split unambiguous.
    """
    if owner is None:
        return node_id
    return str(owner).replace("%", "%25").replace(":", "%3A") + ":" + node_id


def _with_imu_sensors(nodes, robot_id):
    """Write ``imuSensors`` on every observation node (mujocoPolicyController.parseNode).

    Plans that predate the field preferred IMU sensors exactly when the
    observed robot's resource id was "g1"; absence keeps that, resolved once
    here. The observed robot is the node's own ``data.robot`` reference when
    it has one, else the plan's robot: a node of one controller reading
    another robot takes that robot's rule.
    """
    resolved = []
    for node in nodes:
        node_type = node.get("type")
        if not (isinstance(node_type, str) and node_type.startswith("obs-")):
            resolved.append(node)
            continue
        data = node.get("data") or {}
        flag = data.get("imuSensors")
        if flag is not None and not isinstance(flag, bool):
            raise RuntimeError(
                f'[botlab] PolicyController observation node "{node.get("id")}" '
                "imuSensors must be a boolean"
            )
        if flag is None:
            flag = (_observation_robot_reference(data) or robot_id) == "g1"
        resolved.append(dict(node, data=dict(data, imuSensors=flag)))
    return resolved


class PooledModelRuntime(InferenceObservable):
    """predictModel backing for custom controllers: shared ONNX session pool.

    Paths resolve through botlab_host.resourceSource (the declaration state
    knows every resource source); shapes go through the same dynamic-dim
    inference the model node uses. Its observers see every ``Model.predict``
    run (``node_id`` is None).
    """

    def __init__(self, pool=None, path_resolver=None):
        if pool is None:
            from ._processors._model import shared_session_pool

            pool = shared_session_pool()
        self._pool = pool
        self._path_resolver = path_resolver
        self.inference_observers = []
        self.inference_timings = []
        #: ``(session, dims)`` -> the session's binding for that shape: a model asked for the
        #: same shape again runs on the buffers it bound the first time.
        self._bound = {}
        self._binding_lock = Lock()

    async def predict(self, resource_id, values):
        import botlab_host

        return self.publish(self.infer(resource_id, botlab_host.resourceSource(resource_id), values))

    def infer(self, resource_id, source, values):
        # The same model can be used via both predict and submit. Protect
        # writes to the cached input and reads of the output as well as run().
        with self._binding_lock:
            return self._infer(resource_id, source, values)

    def _infer(self, resource_id, source, values):
        import numpy as np

        from ._checks import checker
        from ._processors._model import input_tensor_dims_from_metadata

        path = (
            self._path_resolver(source)
            if self._path_resolver is not None
            else source
        )
        session = self._pool.get(resource_id, path)
        array = np.asarray(values)
        if array.ndim != 1 or array.dtype.kind not in "iuf":
            raise ValueError(f'Model "{resource_id}" predict input must be a flat numeric array')
        array = array.astype(np.float32, copy=False)
        inputs = session.get_inputs()
        if len(inputs) != 1:
            raise ValueError(f'Model "{resource_id}" predict() requires exactly one input')
        primary = inputs[0]
        metadata = {"is_tensor": True, "shape": list(primary.shape)}
        dims = input_tensor_dims_from_metadata(
            metadata, f'model "{resource_id}" input "{primary.name}"', int(array.size)
        )
        key = (session, tuple(dims))
        binding = self._bound.get(key)
        if binding is None:
            bound = session.bind({primary.name: tuple(dims)})
            if bound.inputs[primary.name].shape != tuple(dims):
                raise ValueError(f'Model "{resource_id}" input "{primary.name}" expects shape {dims}')
            if bound.inputs[primary.name].dtype != np.float32:
                raise ValueError(f'Model "{resource_id}" input "{primary.name}" must be float32')
            ports, checks, tensors = session.get_outputs(), [], []
            if not ports:
                raise ValueError(f'Model "{resource_id}" predict() requires an output')
            for port in ports:
                value = bound.outputs[port.name]
                if value.dtype.kind not in "biuf":
                    raise ValueError(f'Model "{resource_id}" output "{port.name}" must be numeric')
                shape = getattr(port, "shape", None)
                if shape and (len(shape) != value.ndim or any(
                    isinstance(dim, int) and dim != actual
                    for dim, actual in zip(shape, value.shape)
                )):
                    raise ValueError(
                        f'Model "{resource_id}" output "{port.name}" expects shape {shape}, '
                        f'got {value.shape}'
                    )
                # Each check reads its own tensor: the compiled one a contiguous float32
                # array, NumPy's anything else (an integer or float64 output, a strided view).
                flat = value.reshape(-1) if value.flags.c_contiguous else None
                checks.append(checker(flat) if flat is not None else numpy_nonfinite)
                tensors.append((port.name, value, flat))
            self._bound[key] = binding = (bound, checks, tensors)
        bound, checks, tensors = binding
        buffer = bound.inputs[primary.name]
        check = checker(array)
        bad = check(array)
        if bad >= 0:
            raise ValueError(
                f'[Model.predict] resource "{resource_id}" input "{primary.name}" is not '
                f"finite at index {bad}"
            )
        buffer[...] = array.reshape(buffer.shape)
        timings, observers = self.inference_timings, self.inference_observers
        started = time.perf_counter_ns() if (timings or observers) else None
        bound.run()
        elapsed = time.perf_counter_ns() - started if started is not None else 0
        for (name, value, flat), check in zip(tensors, checks):
            bad = check(flat if flat is not None else value)
            if bad >= 0:
                raise ValueError(
                    f'[Model.predict] resource "{resource_id}" output "{name}" is not '
                    f"finite at index {bad}"
                )
        record = None
        if observers:
            # Copies: an observer may keep the arrays, and the buffers are written again.
            record = ({primary.name: buffer.copy()}, {name: value.copy() for name, value, _flat in tensors})
        primary_output = tensors[0][1]
        converted = np.asarray(primary_output, dtype=np.float32)
        if converted is not primary_output and not np.isfinite(converted).all():
            raise ValueError(f'Model "{resource_id}" output "{tensors[0][0]}" overflows float32')
        result = converted.ravel().tolist()
        return resource_id, result, elapsed, record

    def publish(self, prediction):
        # Only the control thread may update the current step's telemetry or
        # call project observers. Cancelled and reset jobs never reach here.
        resource_id, result, elapsed, record = prediction
        for listen in self.inference_timings:
            listen(None, resource_id, elapsed)
        if record is not None:
            self._notify_inference(None, resource_id, *record, elapsed)
        return result


def _marks_filled(method, binding):
    def filling(*args, **kwargs):
        binding["filled"] = True
        return method(*args, **kwargs)

    return filling


class LocalRuntimeSession:
    """Physics-agnostic driver; adapters provide MuJoCo, models and display.

    The SDK's controller callbacks and Model.predict are async (the browser
    bridge returns promises); this session owns one event loop and drives
    them to completion per control step.

    ``report`` (a ``_report.RunReport``) is optional; every recording call
    sits behind an ``is not None`` check so an unreported run pays nothing.
    """

    def __init__(self, physics, display=None, models=None, registry=None,
                 control_hz=50, physics_hz=200, path_resolver=None, project_directory=None,
                 report=None, preset_resolutions=None):
        from pathlib import Path

        self._project_directory = (
            Path(project_directory).resolve() if project_directory is not None else None
        )
        self._physics = physics
        self._display = display
        self._report = report
        self._preset_resolutions = dict(preset_resolutions or {})
        self.steps_completed = 0
        self._current_step = None
        self._models = models
        self._predictions = PredictionSlot()
        # Inference observers of this session (``add_inference_observer``): told
        # about every ONNX run of the model pool and of each registered
        # model-onnx node. The step timing that ``compute_control`` reports is
        # one of them.
        self._inference_observers = []
        self._step_inference_calls = 0
        self._step_inference_ns = 0
        if models is not None:
            self._observe_model(models)
        # Scene events of the control step being computed (``Simulation.emit_scene``):
        # handed to the registered scene event receiver, if any, and readable
        # back through ``Simulation.scene_events`` for the rest of the step.
        self._scene_events = []
        self._claimed = None
        self._scene_event_receiver = None
        self._registry = registry
        self._path_resolver = path_resolver
        self._executor = None
        self._compiled_plans = None
        self._groups = []
        self._scoped_index_cache = {}
        self._plan_nodes = None
        self._plan_output = {}
        self._plan_robot_id = None
        self._modifier = None
        self._reset_callback = None
        self._step_callback = None
        self._step_robot_ids = None
        # Robot.bind_observations(...) fields per robot, and the snapshot of
        # every controlled robot frozen before a custom step's first callback.
        self._observation_bindings = {}
        self._step_observations = {}
        self._current_frame = None
        self._in_plan_step = False
        self._pending_plan_reset = None
        self._plan_step_offset = 0
        self._metric_bindings = []
        self._completed_steps = 0
        self.completed = False
        self._active_step_limit = None
        self._run_step_limit = None
        self._run_revision = 0
        self._substep_observer = None
        self._custom_step_active = False
        # robot id -> robot-local payload of the action a custom controller
        # produced in the step being computed; composed once the step ends.
        self._custom_step_actions = {}
        # robot id -> control layout (MujocoPhysics.robot_layout) of every
        # robot a controller group or a custom controller drives, and the
        # cached absolute indices of a single plan's substep PD view.
        self._layouts = {}
        self._pd_index_cache = {}
        # A custom controller's Robot.bind_observations fields and sensor
        # cameras as observation bindings: the step's snapshot producer fills
        # them like a plan's nodes (``observation_bindings``).
        self._custom_bindings = []
        self._sensor_bindings = {}
        # proc-state-machine nodes by their namespaced id: step telemetry.
        self._machines = {}
        # The metrics the controller published most recently (validated).
        self._metrics = {}
        # Set while a step is computed: whether a reset request waits for the
        # step's callbacks to end (the caller resets) and whether the
        # snapshot comes from the session's own physics.
        self._defer_reset = False
        self._snapshot_from_physics = True
        # The validated physical-input samples of the step being computed.
        self._step_samples = ()
        # The ControllerOutput of the last step_native (None before the first).
        self.last_output = None
        # Latest processed RGB preview per sensor (float32 HWC); nothing renders it.
        self._rgb_previews = {}
        self._control_hz = control_hz
        self._dt = 1.0 / control_hz
        self._physics_hz = physics_hz
        self._loop = asyncio.new_event_loop()
        self._closed = False
        # Interactive clock (``botlab run --native`` with a browser attached
        # and no step cap): the loop paces itself to control_hz and applies
        # browser commands at every step boundary. It starts held: the browser
        # attaches long before its scene is loaded, so the clock waits for its
        # first play instead of starting an episode nobody is watching.
        self._paused = True
        self._pending_user_reset = False
        self._pending_reset_placement = "initial"
        self._display_running = False
        self._stats_mark = None
        # The obs-commands nodes of the registered plans: the session's share
        # of the process-wide command input (ramp states, readback), released
        # on close so the next session in the process starts clean.
        self._command_node_ids = ()
        self._command_plans = []
        self._published_readback = None
        self._queried_keys = set()
        # Static obs-user-input key codes of the registered plans, collected
        # once per session at registration/reset rather than per control step.
        self._declared_user_input_key_codes = frozenset()
        self._published_claimed = None
        # Ray scans and physics-step sensor samples (``obs-ray-scan`` /
        # ``obs-sensor-samples``): the physics steps of a control step the
        # sampling nodes were sized for, and whether the registered plans made
        # the physics sample anything between its steps at all.
        self._sample_substeps = None
        self._has_scans = False

    def preset_resolution(self, robot_id):
        """Return the resolved calibration and source diagnostics for this run."""
        return self._preset_resolutions.get(str(robot_id))

    @property
    def current_step(self):
        """Index of the control step being executed; None outside the loop."""
        return self._current_step

    def _record_inference(self, node_id, resource_id, feeds, outputs, elapsed_ns=None):
        self._report.record_inference(
            self.current_step, node_id, resource_id, feeds, outputs
        )

    def _record_inference_time(self, node_id, resource_id, feeds, outputs, elapsed_ns):
        self._record_inference_elapsed(node_id, resource_id, elapsed_ns)

    def _record_inference_elapsed(self, node_id, resource_id, elapsed_ns):
        self._step_inference_calls += 1
        self._step_inference_ns = elapsed_ns

    def _inference_recorder(self, owner=None):
        """The run report's I/O recorder for one ONNX caller.

        A controller group compiles every sub-plan with plan-local node ids,
        so a member's recorder qualifies them with the robot whose controller
        compiled them (``"<robot>:<id>"``, the id public introspection uses):
        two robots running the same node id on the same model stay two
        streams in the report instead of interleaving into one.
        """
        if owner is None:
            return self._record_inference

        def record(node_id, resource_id, feeds, outputs, elapsed_ns=None):
            self._record_inference(
                scoped_node_id(owner, node_id), resource_id, feeds, outputs, elapsed_ns
            )

        return record

    def _observe_model(self, target, owner=None):
        """Hook this session's inference observers to one ONNX caller: the run
        report's I/O recording first, then the step timing, then the user's.
        ``owner`` is the robot a controller group member's node belongs to."""
        recorder = self._inference_recorder(owner)
        if not hasattr(target, "add_inference_observer"):
            # A duck-typed caller that only knows the single-observer attribute.
            if self._report is not None and self._report.records_io:
                target.inference_observer = recorder
            return
        if self._report is not None and self._report.records_io:
            target.add_inference_observer(recorder)
        if isinstance(target, (ModelProcessor, PooledModelRuntime)):
            # The step's count and time need no arrays, so none are copied for them.
            target.add_inference_timing(self._record_inference_elapsed)
        else:
            target.add_inference_observer(self._record_inference_time)
        for observer in self._inference_observers:
            target.add_inference_observer(observer)

    def _observe_plan_models(self, executor, nodes, owner=None):
        for node in nodes:
            if node.get("type") != "model-onnx":
                continue
            processor = executor.get_processor(node["id"])
            if processor is not None:
                self._observe_model(processor, owner)

    def add_inference_observer(self, observer):
        """Observe every ONNX run of this session: plan ``model-onnx`` nodes
        and ``Model.predict`` alike, registered ones and ones registered later.

        ``observer(node_id, resource_id, feeds, outputs, elapsed_ns)`` runs
        after each successful run with the node's id (``None`` for
        ``Model.predict``), the resource id, the exact input and output arrays
        and the wall time of that run alone. Several observers may be
        registered; one that raises fails the step that produced the run.
        """
        if not callable(observer):
            raise TypeError("[botlab] an inference observer must be callable")
        self._inference_observers.append(observer)
        for target in self._model_targets():
            if hasattr(target, "add_inference_observer"):
                target.add_inference_observer(observer)

    def _model_targets(self):
        """Every ONNX caller of this session: the model pool, then the
        ``model-onnx`` node of each compiled plan."""
        if self._models is not None:
            yield self._models
        plans = [(self._executor, self._plan_nodes)] if self._executor is not None else []
        plans.extend((entry["executor"], entry["local_nodes"]) for entry in self._groups)
        for executor, nodes in plans:
            for node in nodes:
                if node.get("type") != "model-onnx":
                    continue
                processor = executor.get_processor(node["id"])
                if processor is not None:
                    yield processor

    def _report_controller(self, kind, plans=()):
        """Record which controller drives the run. ``plans`` is accepted and
        ignored: the I/O observers are hooked where each plan compiles
        (``_observe_plan_models``), report or not."""
        del plans
        if self._report is None:
            return
        self._report.set_controller(kind)

    def _call_maybe_async(self, result):
        if inspect.isawaitable(result):
            return self._loop.run_until_complete(result)
        return result

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._predictions.close()
        errors = []
        if self._command_node_ids:
            from ._command_input import release_command_node
            from ._observations import clear_injected_commands, clear_pose_velocity_states

            for node_id in self._command_node_ids:
                try:
                    clear_injected_commands(node_id)
                    clear_pose_velocity_states(node_id)
                    release_command_node(node_id)
                except Exception as error:
                    errors.append(error)
            self._command_node_ids = ()
        if self._executor is not None:
            try:
                self._executor.dispose()
            except Exception as error:
                errors.append(error)
        for entry in self._groups:
            try:
                entry["executor"].dispose()
            except Exception as error:
                errors.append(error)
        self._groups = []
        self._compiled_plans = None
        self._scoped_index_cache.clear()
        try:
            from ._processors._python import clear_graph_computations

            clear_graph_computations()
        except Exception as error:
            errors.append(error)
        try:
            from ._observations import dispose_camera_renderers

            dispose_camera_renderers()
        except Exception as error:
            errors.append(error)
        try:
            self._loop.close()
        except Exception as error:
            errors.append(error)
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise RuntimeError(
                "[botlab] local runtime cleanup failed: "
                + "; ".join(str(error) for error in errors)
            )

    # -- registration surface (botlab_host delegates here) --------------------

    def registerPolicyController(self, plan, modifier=None):
        from ._executor import PlanExecutor

        registry = self._registry
        if registry is None:
            from ._processors import build_registry

            registry = build_registry()

        controllers = plan.get("controllers") if isinstance(plan, dict) else None
        self._metric_bindings = []
        self._sample_substeps = None
        if controllers is not None:
            if modifier is not None and (
                not isinstance(modifier, (tuple, list)) or len(modifier) != len(controllers)
            ):
                raise ValueError("a controller group requires one modifier slot per controller")
            # The bridge declares the sampling width before it looks at anything else
            # in the controllers; a dry run on copies keeps that order for a group whose
            # sampling nodes are wrong. The compile of each sub-plan writes the width.
            self._declare_sensor_samples_width(
                [(None, entry.get("nodes")) for entry in controllers], check_only=True
            )
            if any(node.get("data", {}).get("resetOnChange") is not None
                   for entry in controllers for node in entry.get("nodes", [])):
                raise ValueError("reset_on_change requires a single controller")
            if any("endAfterSteps" in node.get("data", {})
                   for entry in controllers for node in entry.get("nodes", [])):
                raise ValueError("end_after_steps requires a single controller")
            self._register_controller_group(controllers, registry, modifier)
            return

        executor = PlanExecutor(registry)
        nodes = self._resolve_nodes(plan)
        edges = self._resolve_plan_references(plan["edges"])
        self._declare_sensor_samples_width([(plan.get("robot"), nodes)])
        nodes = self._inject_motion_data(nodes, {})
        self._resolve_model_paths(nodes)
        metrics = plan.get("metrics")
        executor.compile(nodes, edges, observed_node_ids=self._metric_node_ids(metrics))
        self._bind_plan_metrics(executor, metrics)
        self._observe_plan_models(executor, nodes)
        self._scope_observation_bindings(executor, plan.get("robot"), "")
        self._executor = executor
        self._plan_nodes = nodes
        self._plan_output = plan.get("output") or {}
        self._compiled_plans = None
        self._plan_robot_id = plan.get("robot")
        self._modifier = modifier
        # The plan changed: its static key declarations are this session's from
        # here on, whatever else the registration still does.
        self._rebuild_declared_user_input_keys()
        if self._plan_output.get("pdNodeId"):
            self._layouts = {self._plan_robot_id: self._physics.robot_layout(self._plan_robot_id)}
        self._machines.clear()
        self._register_machines(executor, nodes, "")
        reset_specs = [node.get("data", {}).get("resetOnChange") for node in nodes
                       if node.get("data", {}).get("resetOnChange") is not None]
        if reset_specs:
            if modifier is not None or len(reset_specs) != 1:
                raise ValueError("reset_on_change requires one reset rule and no Python modifier")
            modifier = self._motion_reset_modifier(reset_specs[0])
        end_specs = [node["data"]["endAfterSteps"] for node in nodes
                     if "endAfterSteps" in node.get("data", {})]
        self._run_step_limit = None
        if end_specs:
            import botlab_host

            from ..sdk._run_end import parse_end_after_steps

            if self._modifier is not None or len(end_specs) != 1:
                raise ValueError("end_after_steps requires one rule and no Python modifier")
            self._run_step_limit = parse_end_after_steps(
                end_specs[0], botlab_host.project_state().manifest()["parameters"],
            )
        if modifier is not None:
            self._attach_action_hook(modifier, executor, nodes)
        self._declare_scans([("", plan.get("robot"), nodes)])
        self._publish_command_nodes()
        self._report_controller("policy", [(None, nodes, executor)])

    def _declare_sensor_samples_width(self, plans, check_only=False):
        """``declareSensorSamplesWidth`` where the bridge runs it: before anything
        reads an ``obs-sensor-samples`` node's width, the project's physics
        steps per control step are written into the node — here into the
        resolved copy the executor compiles, so the caller's plan stays
        untouched like every other injection. A node that declares another
        count than this project runs is refused. The count is asked for only
        when a plan holds such a node.

        ``plans``: ``(robot_id, nodes)`` per controller plan. ``check_only``
        validates the sampling nodes (on copies, so raw plan nodes are never
        written) without changing the nodes it is given.

        From ``botlab._host`` (the plan-only half, shared with the offline host
        that packages projects): ``declare_sensor_samples_width`` and
        ``physics_steps_per_control_tick``.
        """
        count = self._sample_substeps

        def substeps():
            nonlocal count
            if count is None:
                count = physics_steps_per_control_tick(self._control_hz, self._physics_hz)
            return count

        entries = []
        for _robot_id, nodes in plans:
            if check_only and isinstance(nodes, list):
                nodes = [_sampling_node_copy(node) for node in nodes]
            entries.append({"nodes": nodes})
        declare_sensor_samples_width(entries, substeps)
        self._sample_substeps = count

    def _declare_scans(self, plans):
        """The registration half of the ray scans and sensor samples
        (botlabBridge.ts): every ``obs-ray-scan`` / ``obs-sensor-samples`` node
        of the registered plans — compiled into the engine or not — becomes a
        request the physics casts rays for or records rows of on every control
        tick, so a plan that names a body or a sensor the model does not have
        fails here, at registration.

        A registration that holds no such node still clears what the one
        before declared. Only a plan with scan nodes touches the physics scan
        surface at all.

        ``plans``: ``(namespace, robot_id, nodes)`` per controller plan.
        """
        from ._observations import RAY_SCAN_NODE_TYPE, SENSOR_SAMPLES_NODE_TYPE

        scan_types = (RAY_SCAN_NODE_TYPE, SENSOR_SAMPLES_NODE_TYPE)
        holds = any(
            isinstance(node, dict) and node.get("type") in scan_types
            for _namespace, _robot_id, nodes in plans
            for node in (nodes if isinstance(nodes, list) else [])
        )
        if not holds and not self._has_scans:
            return
        self._physics.declare_scans(plans, self._sample_substeps)
        self._has_scans = holds

    @staticmethod
    def _metric_node_ids(metrics):
        """Validate the ``metrics=`` wiring and name the nodes it reads, so
        compile keeps them in the plan."""
        node_ids = []
        for name, spec in (metrics or {}).items():
            if not isinstance(spec, dict) or set(spec) != {"nodeId", "outputSlot"}:
                raise ValueError(
                    f'[botlab] PolicyController metric "{name}" only accepts nodeId and outputSlot'
                )
            node_ids.append(spec["nodeId"])
        return node_ids

    def _bind_plan_metrics(self, executor, metrics):
        """Controller ``metrics=`` signals: scalar node outputs published every
        step, the same contract as the browser's policy controller."""
        for name, spec in (metrics or {}).items():
            label = f'PolicyController metric "{name}"'
            processor = executor.get_processor(spec["nodeId"])
            slot = spec["outputSlot"]
            buffers = processor.output_buffers if processor is not None else None
            if (buffers is None or not isinstance(slot, int) or isinstance(slot, bool)
                    or slot < 0 or slot >= len(buffers) or len(buffers[slot]) != 1):
                raise ValueError(f"[botlab] {label} must reference a scalar output")
            if any(binding[0] == name for binding in self._metric_bindings):
                raise ValueError(
                    f'[botlab] Multiple controllers publish metric "{name}"; '
                    "use distinct project metric names"
                )
            self._metric_bindings.append((name, processor, slot))

    def _publish_plan_metrics(self):
        if not self._metric_bindings:
            return
        self.updateMetrics({
            name: float(processor.output_buffers[slot][0])
            for name, processor, slot in self._metric_bindings
        })

    def _publish_command_nodes(self):
        """Hand the page the registered plans' obs-commands nodes: it derives
        the controls HUD, claimed keys, touch buttons and parameter rows from
        them exactly as the browser bridge does for a local run. Without a
        display the nodes are still remembered: they own this session's share
        of the command input."""
        if self._groups:
            sources = [(entry["robot_id"], entry["nodes"]) for entry in self._groups]
        elif self._plan_nodes is not None:
            sources = [(None, self._plan_nodes)]
        else:
            sources = []
        plans = [
            {
                "owner": owner,
                "nodes": [
                    {
                        "id": node.get("id"),
                        "type": node["type"],
                        "data": deepcopy(node.get("data") or {}),
                    }
                    for node in nodes
                    if node.get("type") == "obs-commands"
                ],
            }
            for owner, nodes in sources
        ]
        if not plans:
            self._command_node_ids = ()
            self._command_plans = []
            return
        # Snapshot the declaration at registration: the runtime writes the
        # evaluated command vector into the compiled node's data, which must
        # not leak into the page's subscription or introspection.
        self._command_plans = plans
        self._command_node_ids = tuple(
            dict.fromkeys(node["id"] for plan in plans for node in plan["nodes"])
        )
        if self._display is not None:
            self._display.publish_intro({"type": "commandNodes", "plans": plans})

    def _publish_readback(self):
        """The command vector the policies just saw, by parameter name, when it
        changed (the page's ``reportCommand``). No command node, no frame —
        and no readback call either, the rule the control result's
        ``readback`` follows. An intro frame: the values only change with
        input, so a page attached while the robot idles would otherwise never
        learn them."""
        if self._display is None or not self._command_node_ids:
            return
        values = self.command_readback()
        if values != self._published_readback:
            self._published_readback = values
            if values:
                self._display.publish_intro({"type": "readback", "values": values})

    def command_readback(self):
        """The command values this session's own ``obs-commands`` nodes last
        produced, by parameter name (other sessions in the process excluded)."""
        from ._command_input import command_readback

        return command_readback(self._command_node_ids)

    def _publish_claimed_keys(self):
        """Keys Python controllers asked ``key_pressed`` about, and the keys an
        ``obs-user-input`` node declared: the page claims them (preventDefault)
        and forwards them; published when the set grows."""
        if self._display is None:
            return
        from ._command_input import queried_key_codes

        codes = sorted(
            self._queried_keys | self._declared_user_input_key_codes | queried_key_codes()
        )
        if codes and codes != self._published_claimed:
            self._published_claimed = codes
            self._display.publish_intro({"type": "claimedKeys", "codes": codes})

    def _compile_sub_plan(self, registry, sub_plan, motion_assets):
        from ._executor import PlanExecutor

        executor = PlanExecutor(registry)
        nodes = self._resolve_nodes(sub_plan)
        edges = self._resolve_plan_references(sub_plan["edges"])
        self._declare_sensor_samples_width([(sub_plan.get("robot"), nodes)])
        nodes = self._inject_motion_data(nodes, motion_assets)
        self._resolve_model_paths(nodes)
        metrics = sub_plan.get("metrics")
        executor.compile(nodes, edges, observed_node_ids=self._metric_node_ids(metrics))
        try:
            self._bind_plan_metrics(executor, metrics)
            # The report's I/O streams of a group member are the robot's own.
            self._observe_plan_models(executor, nodes, sub_plan.get("robot"))
        except Exception:
            executor.dispose()
            raise
        return executor, nodes

    def _declared_robots(self):
        import botlab_host

        return [
            item["id"] for item in botlab_host.project_state().manifest()["resources"]
            if item["kind"] == "robot"
        ]

    def _scope_observation_bindings(
        self, executor, robot_id, namespace, declared=None, *, node_id_owner=None
    ):
        """Point every observation binding at the robot it reads
        (SimulationEngine.compile with ``robotOffsets``): an explicit
        ``data.robot`` reference must name a declared robot, a node without
        one reads the plan's own robot (``robot_id``; no scope when the plan
        names none). ``obs-actions`` may not read another robot. As in the
        browser's ``parseNode``, every observation node is stamped with the
        robot it observes in ``data.robot``.

        A controller group member qualifies its public node ids with the robot
        whose plan compiled it (``node_id_owner``); its scan key keeps the
        plan-local node id behind the group namespace.
        """
        for binding in executor.observation_bindings:
            local_node_id = binding["nodeId"]
            data = binding["data"]
            reference = _observation_robot_reference(data)
            if reference is not None:
                if declared is None:
                    declared = self._declared_robots()
                if reference not in declared:
                    raise RuntimeError(
                        f'[SimulationEngine] observation node "{local_node_id}" '
                        f'references robot "{reference}", which has no scene offsets'
                    )
            if binding["type"] == "obs-actions" and reference is not None and reference != robot_id:
                raise RuntimeError("[botlab] obs-actions may only read its own robot's last action")
            observed_robot = robot_id if reference is None else reference
            if observed_robot is not None:
                scope = self._physics.robot_scope(observed_robot)
                binding["qposOffset"] = scope["qpos_start"]
                binding["qvelOffset"] = scope["qvel_start"]
                binding["namePrefix"] = scope["name_prefix"]
                if not isinstance(data, dict):
                    data = {}
                    binding["data"] = data
                data["robot"] = observed_robot
            binding["nodeId"] = scoped_node_id(node_id_owner, local_node_id)
            binding["scanKey"] = namespace + local_node_id
            # The robot whose plan compiled the node: whose last action an
            # ``obs-actions`` node reads when the snapshot carries one per robot.
            binding["owner"] = robot_id

    def _register_machines(self, executor, nodes, namespace):
        """Remember the ``proc-state-machine`` nodes by the namespaced id the
        page knows them by: their state after a step is telemetry."""
        for node in nodes:
            if node.get("type") != "proc-state-machine":
                continue
            processor = executor.get_processor(node["id"])
            if processor is not None:
                self._machines[namespace + node["id"]] = processor

    def _register_controller_group(self, controllers, registry, modifiers=None):
        """Native controller group: one compiled plan per declared robot.

        Mirrors the browser bridge (botlabBridge.ts): each sub-plan is
        compiled independently and drives its own robot scope; observation
        bindings get the robot's composed-model scope so reads and writes
        land in the right slices. ``modifiers`` aligns with the controllers:
        the ``Signal.action(modify=...)`` callable of each sub-plan's policy
        action, or ``None`` for a sub-plan without one.
        """
        if not isinstance(controllers, list) or not controllers:
            raise RuntimeError(
                "[botlab] PolicyController group plan.controllers must be a non-empty list"
            )
        declared = self._declared_robots()
        plan_robot_ids = []
        for index, sub_plan in enumerate(controllers):
            robot_id = sub_plan.get("robot") if isinstance(sub_plan, dict) else None
            if not isinstance(robot_id, str) or not robot_id:
                raise RuntimeError(
                    f"[botlab] group controller {index} is missing its robot id"
                )
            plan_robot_ids.append(robot_id)
        if len(plan_robot_ids) != len(set(plan_robot_ids)):
            raise RuntimeError(
                "[botlab] Simulation.run controllers must target distinct robots"
            )
        missing = [robot_id for robot_id in declared if robot_id not in plan_robot_ids]
        unknown = [robot_id for robot_id in plan_robot_ids if robot_id not in declared]
        if missing or unknown:
            details = []
            if missing:
                details.append("missing: " + ", ".join(missing))
            if unknown:
                details.append("unknown: " + ", ".join(unknown))
            raise RuntimeError(
                "[botlab] PolicyController plans must cover every declared robot "
                f"exactly once ({'; '.join(details)})"
            )

        groups = []
        scan_plans = []
        motion_assets = {}
        try:
            for index, (sub_plan, robot_id) in enumerate(
                zip(controllers, plan_robot_ids, strict=True), start=1
            ):
                executor, nodes = self._compile_sub_plan(registry, sub_plan, motion_assets)
                # The bridge namespaces a group's node ids (``controller-N:``);
                # the scans filed for this plan use the same key.
                namespace = f"controller-{index}:"
                self._scope_observation_bindings(
                    executor, robot_id, namespace, declared, node_id_owner=robot_id
                )
                groups.append({
                    "robot_id": robot_id,
                    "executor": executor,
                    # Public introspection sees owner-qualified node ids; the
                    # executor and its scan declarations stay plan-local.
                    "nodes": [
                        {**node, "id": scoped_node_id(robot_id, node["id"])}
                        for node in nodes
                    ],
                    "local_nodes": nodes,
                    "output": sub_plan.get("output") or {},
                })
                scan_plans.append((namespace, robot_id, nodes))
            for entry, modify in zip(groups, modifiers or (None,) * len(groups), strict=True):
                if modify is not None:
                    self._attach_action_hook(modify, entry["executor"], entry["local_nodes"])
        except Exception:
            for entry in groups:
                entry["executor"].dispose()
            raise
        self._groups = groups
        self._compiled_plans = None
        self._rebuild_declared_user_input_keys()
        # Every plan's robot is driven through its layout: resolve them once.
        self._layouts = {
            entry["robot_id"]: self._physics.robot_layout(entry["robot_id"]) for entry in groups
        }
        self._machines.clear()
        for index, entry in enumerate(groups, start=1):
            self._register_machines(entry["executor"], entry["local_nodes"], f"controller-{index}:")
        self._report_controller("policy")
        self._declare_scans(scan_plans)
        self._publish_command_nodes()

    def _inject_motion_data(self, nodes, motion_assets):
        """Motion bytes load host-side (browser: asset registry); inject locally.

        Returns a new node list — the caller's plan stays untouched, matching
        the offline host's deep-copy behavior. ``motion_assets`` is the
        registration's cache: a clip is loaded once however many nodes, or
        sub-plans of a controller group, read it, and every node shares that
        one read-only copy of its channels (a mapping proxy over arrays with
        writing turned off). Each processor still owns its playback position,
        sampling indices and output buffers.
        """
        motion_types = ("proc-motion-reference", "proc-motion-sample")
        injected = []
        for node in nodes:
            data = node.get("data") or {}
            if (
                node.get("type") in motion_types
                and "motionData" not in data
                and "motion_data" not in data
            ):
                source = data.get("motionSource") or data.get("motionPath")
                if source:
                    key = str(source)
                    if key not in motion_assets:
                        import numpy as np

                        clip = self._physics.load_motion(key)
                        for name, values in clip.items():
                            if isinstance(values, np.ndarray):
                                values.setflags(write=False)
                            elif isinstance(values, list):
                                clip[name] = tuple(values)
                        motion_assets[key] = MappingProxyType(clip)
                    injected.append(dict(node, data=dict(data, motionData=motion_assets[key])))
                    continue
            injected.append(node)
        return injected

    def _resolve_nodes(self, plan):
        import botlab_host

        from ..sdk._limits import resolve_limits

        robot_id = plan.get("robot")
        nodes = self._resolve_plan_references(plan["nodes"])
        # Once these processors emit clipped torque, physics cannot validate the
        # original target, gain or budget. Bind their native-order bounds here.
        for node in nodes:
            data = node.get("data") or {}
            if node.get("type") == "proc-pd" and data.get("pdType") in ("velocity", "effort"):
                config = botlab_host.project_state().resource(robot_id, "robot")["config"]
                data["_preset_limits"] = resolve_limits(config)
        return _with_imu_sensors(nodes, robot_id)

    def _resolve_plan_references(self, value):
        """Mirror mujocoPolicyController.resolvePlanValue: swap ``$botlab``
        plan references for resource config values at registration time."""
        import botlab_host

        if isinstance(value, list):
            return [self._resolve_plan_references(item) for item in value]
        if not isinstance(value, dict):
            return value

        reference_kind = value.get("$botlab")
        if reference_kind in ("resource-config", "optional-resource-config"):
            resource_id, field = value["resource"], value["field"]
            resource = botlab_host.project_state().resource(resource_id)
            missing = object()
            resolved = resource_config_value(resource, field, missing)
            if resolved is missing:
                if reference_kind == "optional-resource-config":
                    return None
                raise RuntimeError(
                    f'[botlab] Resource "{resource_id}" has no config field "{field}"'
                )
            return resolved
        if reference_kind == "default-joint-positions":
            return botlab_host.defaultJointPositions(value["resource"])
        if reference_kind is not None:
            raise RuntimeError(
                f"[botlab] plan has unknown BotLab reference \"{reference_kind}\""
            )
        return {key: self._resolve_plan_references(item) for key, item in value.items()}

    def _resolve_model_paths(self, nodes):
        """ONNX sources resolve through the runner's path resolver (shared
        assets root) before the model pool loads them."""
        if self._path_resolver is None:
            return
        import botlab_host

        for node in nodes:
            if node.get("type") != "model-onnx":
                continue
            data = node.get("data") or {}
            path = data.get("modelPath") or data.get("model_path")
            if isinstance(path, str) and os.path.isabs(path):
                continue
            resource_id = data.get("resourceId") or data.get("resource_id") or node.get("id")
            try:
                source = botlab_host.resourceSource(resource_id)
            except Exception:
                source = path if isinstance(path, str) else None
            if isinstance(source, str) and source:
                enriched = dict(data)
                enriched["modelPath"] = self._path_resolver(source)
                node["data"] = enriched

    def _motion_reset_modifier(self, spec):
        import botlab_host

        manifest = botlab_host.project_state().manifest()
        parameter = spec.get("parameter")
        options = manifest["parameters"].get(parameter, {}).get("options")
        mappings = spec.get("motions")
        resources = {entry["id"]: entry["kind"] for entry in manifest["resources"]}
        if not options or not isinstance(mappings, list) or len(mappings) != len(options):
            raise ValueError("reset_on_change must map every option value to a Motion")
        motion_ids = {}
        for entry in mappings:
            value, motion_id = entry.get("value"), entry.get("motionId")
            if value not in {option["value"] for option in options} or value in motion_ids or resources.get(motion_id) != "motion":
                raise ValueError("reset_on_change must map every option value to a Motion")
            motion_ids[value] = motion_id
        if spec.get("robotId") != self._plan_robot_id:
            raise ValueError("reset_on_change must reset its controller's robot")
        active, active_revision = None, -1

        def modify(action, frame):
            nonlocal active, active_revision
            selected = botlab_host.parameter(parameter)
            if selected not in motion_ids:
                raise ValueError("reset_on_change received an unknown option value")
            if selected != active or active_revision != self._run_revision:
                active, active_revision = selected, self._run_revision
                self.requestReset("Parameter changed", {
                    "motionId": motion_ids[selected], "robotId": spec["robotId"],
                    "frame": 0, "rootBody": 0,
                })
            return action

        return modify

    def _attach_action_hook(self, modifier, executor, nodes):
        """Wire one ``Signal.action(modify=...)`` callable to the
        ``proc-action-hook`` nodes of the plan ``executor`` compiled from
        ``nodes`` (a controller group has one hook per sub-plan)."""
        hook_nodes = [node for node in nodes if node["type"] == "proc-action-hook"]
        if not hook_nodes:
            raise RuntimeError(
                "plan carries a Signal.action(modify=...) but has no proc-action-hook node"
            )
        for node in hook_nodes:
            processor = executor.get_processor(node["id"])
            if processor is None:
                raise RuntimeError(f"action hook node {node['id']} was not compiled")
            # ActionHookProcessor calls run(action) with one argument; the SDK
            # modifier signature is modify(action, frame) and may be async, so
            # close over the frame the loop publishes before each step and
            # drive awaitables on the session loop.
            def run(action, _modifier=modifier):
                result = _modifier(list(action), self._current_frame)
                if inspect.isawaitable(result):
                    return self._loop.run_until_complete(result)
                return result

            processor.run = run

    def set_substep_limiter(self, limiter):
        """Bound what reaches the actuators: ``limiter(SubstepCommand)`` runs
        before every physics substep of every control step (see
        ``MujocoPhysics.set_substep_limiter``). ``None`` removes it. Explicit
        about adapters: one without the hook refuses instead of ignoring
        the limiter."""
        setter = getattr(self._physics, "set_substep_limiter", None)
        if setter is None:
            raise RuntimeError(
                "[botlab] this session's physics adapter has no substep limiter hook "
                f"({type(self._physics).__name__})"
            )
        setter(limiter)

    def registerSubstepObserver(self, callback):
        if self._substep_observer is not None:
            raise RuntimeError("[botlab] on_substep accepts exactly one observer")
        def drive(frame):
            result = callback(frame)
            if inspect.isawaitable(result):
                return self._loop.run_until_complete(result)
            return result
        self._substep_observer = drive

    def registerReset(self, callback):
        self._reset_callback = callback

    def registerStep(self, callback, robot_ids=None):
        import botlab_host

        declared = [
            item["id"] for item in botlab_host.project_state().manifest()["resources"]
            if item["kind"] == "robot"
        ]
        ids = declared if robot_ids is None and len(declared) == 1 else list(robot_ids or [])
        if not ids:
            raise RuntimeError(
                "[botlab] Custom controller robot IDs must be a non-empty list"
            )
        if len(ids) != len(set(ids)):
            raise RuntimeError(
                "[botlab] Simulation.run controllers must target distinct robots"
            )
        missing = [robot_id for robot_id in declared if robot_id not in ids]
        unknown = (
            [robot_id for robot_id in ids if robot_id not in declared]
            if declared else []
        )
        if missing or unknown:
            details = []
            if missing:
                details.append("missing: " + ", ".join(missing))
            if unknown:
                details.append("unknown: " + ", ".join(unknown))
            raise RuntimeError(
                "[botlab] Custom controllers must cover every declared robot exactly "
                f"once ({'; '.join(details)})"
            )
        self._step_callback = callback
        self._step_robot_ids = ids
        if unbound := self._observation_bindings.keys() - set(ids):
            raise RuntimeError(f"observations for unknown robots: {sorted(unbound)}")
        self._layouts = {robot_id: self._physics.robot_layout(robot_id) for robot_id in ids}
        self._machines.clear()
        self._bind_custom_observations(botlab_host.project_state().manifest()["resources"])
        self._report_controller("custom")

    def _bind_custom_observations(self, resources):
        """The custom controller's observation bindings: one
        ``ObservationProcessor`` per ``Robot.bind_observations`` field, in its
        robot's scope, and one ``obs-camera`` binding per declared sensor.
        The step's snapshot producer fills them exactly like a plan's nodes;
        inside the step ``observe()`` / ``observeSensor()`` read what was
        filled."""
        from ._observations import ObservationProcessor

        def bind(node_id, kind, data, **scope):
            processor = ObservationProcessor()
            processor.init(dict(data, nodeType=kind, nodeId=node_id), [])
            binding = dict(type=kind, nodeId=node_id, data=data, processor=processor, **scope)
            self._custom_bindings.append(binding)
            return binding

        for robot_id, fields in self._observation_bindings.items():
            layout = self._layouts[robot_id]
            for name, signal in fields.items():
                bind(
                    scoped_node_id(robot_id, "field:" + name), signal["type"], signal["data"],
                    owner=robot_id, field=name, namePrefix=layout["name_prefix"],
                    qposOffset=layout["qpos_start"], qvelOffset=layout["qvel_start"],
                )
        for item in resources:
            if item.get("kind") != "sensor":
                continue
            sensor_id = str(item["id"])
            binding = bind("sensor:" + sensor_id, "obs-camera", dict(item.get("config") or {}))
            # Whether this step's snapshot carried the camera: a local run
            # renders it on demand, an external snapshot must bring it.
            binding["filled"] = False
            processor = binding["processor"]
            for name in ("set_data_all", "set_data"):
                setattr(processor, name, _marks_filled(getattr(processor, name), binding))
            self._sensor_bindings[sensor_id] = binding

    def registerObservations(self, robot_id, bindings):
        """``Robot.bind_observations(...)``: bound in create_controller, before
        Simulation.run registers the controller that reads them."""
        from ..sdk._robot import _RESERVED_OBSERVATIONS

        if (self._closed or self._step_callback is not None or self._executor is not None
                or self._groups):
            raise RuntimeError("bind_observations must be called in create_controller before Simulation.run")
        if not isinstance(bindings, dict) or not bindings:
            raise ValueError("bind_observations requires named signals")
        fields = self._observation_bindings.setdefault(robot_id, {})
        for name, signal in bindings.items():
            if (not isinstance(name, str) or not name or name.strip() != name
                    or name in _RESERVED_OBSERVATIONS or name in fields):
                raise ValueError(f"invalid or duplicate observation {name!r} for {robot_id}")
            if (not isinstance(signal, dict) or signal.get("type") != "obs-mujoco-query"
                    or not isinstance(signal.get("data"), dict)):
                raise ValueError(f"observation {name!r} requires a direct MuJoCo query Signal")
        fields.update(deepcopy(bindings))

    def registerComputation(self, name, execute, restart):
        """A ``compute()`` node: registered by name for PythonComputationProcessor,
        which calls ``run`` once per control step and shares the result. An
        async project ``run`` completes on the session loop, like the modifier
        hook's awaitables."""
        from ._processors._python import register_graph_computation

        def run(vectors, frame):
            result = execute(vectors, frame.dt, frame.time, frame.index)
            if inspect.isawaitable(result):
                return self._loop.run_until_complete(result)
            return result

        register_graph_computation(name, run, restart)

    # -- runtime host surface (custom controllers) ------------------------------

    def _robot_observation(self, robot_id):
        # The bound fields are passed only when the robot has any: a physics
        # adapter without bind_observations keeps its one-argument call.
        bindings = self._observation_bindings.get(robot_id)
        if bindings:
            return self._physics.robot_observation(robot_id, bindings)
        return self._physics.robot_observation(robot_id)

    def observe(self, robot_id):
        if self._custom_step_active and robot_id in self._step_observations:
            # The snapshot frozen before this step's first callback: every
            # controller of the step reads one frame of the whole scene.
            return {name: values.copy() for name, values in self._step_observations[robot_id].items()}
        return self._robot_observation(robot_id)

    def register_scene_event_receiver(self, receiver):
        """Stand in for the simulator-side scene module of this session.

        ``receiver(event)`` is called, synchronously, for every event a
        controller emits with ``Simulation.emit_scene(event)`` during a control
        step, with its own deep copy of the event; the same events are
        readable through ``Simulation.scene_events`` for the rest of the step
        and leave with the step's output (``ControllerOutput.scene_events``).
        A driver that owns the simulation elsewhere forwards them to whatever
        plays the scene. A receiver that raises fails the step. Without one,
        emitting and reading scene events stay hard errors: the local runtime
        has no scene to send them to.
        """
        if not callable(receiver):
            raise TypeError("[botlab] a scene event receiver must be callable")
        self._scene_event_receiver = receiver

    def emitScene(self, event):
        if self._scene_event_receiver is None:
            raise RuntimeError(
                "[botlab] Simulation.emit_scene() needs a simulator-side scene module; "
                "the local botlab-python runtime has none (register one with "
                "LocalRuntimeSession.register_scene_event_receiver)"
            )
        if not self._in_plan_step or not isinstance(event, dict):
            raise RuntimeError(
                "[botlab] scene events require a controller step and an event object"
            )
        self._scene_events.append(deepcopy(event))
        self._scene_event_receiver(deepcopy(event))

    def sceneEvents(self):
        if self._scene_event_receiver is None:
            raise RuntimeError(
                "[botlab] Simulation.scene_events needs a simulator-side scene module; "
                "the local botlab-python runtime has none (register one with "
                "LocalRuntimeSession.register_scene_event_receiver)"
            )
        return [deepcopy(event) for event in self._scene_events]

    def observeSensor(self, sensor_id, channel=None):
        if self._custom_step_active:
            binding = self._sensor_bindings.get(str(sensor_id))
            if binding is None:
                # Unknown sensors fail the way the physics adapter says so.
                return self._physics.sensor_observation(sensor_id, channel)
            if binding["filled"]:
                # The snapshot producer brought this step's frame.
                return sensor_snapshot(
                    dict(binding["data"], nodeId=binding["nodeId"]),
                    binding["processor"].output_buffers,
                    self._current_frame.index + 1,
                )
            if self._snapshot_from_physics:
                # A local run renders on demand, exactly as outside a step.
                return self._physics.sensor_observation(sensor_id, channel)
            raise RuntimeError(
                f'[botlab] the observation snapshot of control step {self._current_frame.index} '
                f'did not include sensor "{sensor_id}"; fill its obs-camera binding '
                "(LocalRuntimeSession.observation_bindings) or do not observe it"
            )
        return self._physics.sensor_observation(sensor_id, channel)

    def publishRgbPreview(self, sensor_id, data, height=None, width=None):
        """Validate like the browser host, keep the latest frame in memory.

        Same rules as the browser: inside Controller.step, camera has RGB, the
        pixel count (and a declared height/width) matches the camera, every value
        is finite and in [0, 1]. A rejected call leaves the previous frame.
        """
        import numpy as np

        if not self._custom_step_active:
            raise RuntimeError("[botlab] preview_rgb() is only valid inside Controller.step")
        shape = self._physics.sensor_rgb_shape(sensor_id)
        if shape is None:
            raise ValueError(f'[botlab] Sensor "{sensor_id}" has no RGB channel to preview')
        if data is None:
            self._rgb_previews.pop(str(sensor_id), None)
            return
        if (height is not None or width is not None) and (height, width) != shape[:2]:
            raise ValueError(
                f"[botlab] RGB preview array shape ({height}, {width}, 3) must equal the "
                f'camera RGB shape {shape} for "{sensor_id}"'
            )
        pixels = np.asarray(data, dtype=np.float32).ravel()
        expected = shape[0] * shape[1] * 3
        if pixels.size != expected:
            raise ValueError(
                f'[botlab] RGB preview for "{sensor_id}" must contain {expected} '
                f"finite numbers (height * width * 3), got {pixels.size}"
            )
        if not np.isfinite(pixels).all():
            raise ValueError(f'[botlab] RGB preview for "{sensor_id}" must contain finite numbers')
        if pixels.min() < 0.0 or pixels.max() > 1.0:
            raise ValueError("[botlab] RGB preview values must be in [0, 1]")
        self._rgb_previews[str(sensor_id)] = pixels.reshape(shape).copy()

    def latest_rgb_preview(self, sensor_id):
        """The last accepted preview as a float32 (H, W, 3) array, or None."""
        frame = self._rgb_previews.get(str(sensor_id))
        return None if frame is None else frame.copy()

    def applyAction(self, robot_id, action):
        if not self._custom_step_active:
            # Outside a step the physics adapter queues it, as before.
            self._physics.apply_action(robot_id, action)
            return
        if robot_id not in self._step_robot_ids:
            raise RuntimeError(
                f'[botlab] No custom controller is registered for robot "{robot_id}"'
            )
        if robot_id in self._custom_step_actions:
            raise RuntimeError(
                f'[botlab] Controller.step must produce exactly one action for robot "{robot_id}"'
            )
        # Held until the step's callbacks end, then composed with the other
        # robots' into the one payload the physics owner applies
        # (``ControllerOutput``): the step must not touch the physics itself.
        self._custom_step_actions[robot_id] = controller_action(
            robot_id, self._layouts[robot_id], action
        )

    async def predictModel(self, resource_id, inputs):
        if self._models is None:
            raise RuntimeError(
                f"predictModel({resource_id}) needs a model runtime; "
                "the local session was started without one"
            )
        return await self._models.predict(resource_id, inputs)

    def _require_prediction_step(self):
        if self._closed or not self._custom_step_active:
            raise RuntimeError("[botlab] Background inference requires an active Controller.step")

    def submitModel(self, resource_id, inputs):
        import botlab_host

        self._require_prediction_step()
        if self._models is None:
            raise RuntimeError("[botlab] Model.submit requires a model runtime")
        if not isinstance(resource_id, str) or not resource_id.strip():
            raise ValueError("[botlab] Model.submit requires a non-empty model id")
        source = botlab_host.project_state().resource(resource_id, "model")["source"]
        models = self._models

        def infer(snapshot):
            if isinstance(models, PooledModelRuntime):
                return models.infer(resource_id, source, snapshot)
            return asyncio.run(models.predict(resource_id, snapshot))

        return self._predictions.submit(infer, inputs)

    def _publish_prediction(self, result):
        if result is not None and isinstance(self._models, PooledModelRuntime):
            return self._models.publish(result)
        return result

    def pollPrediction(self, key):
        self._require_prediction_step()
        return self._publish_prediction(self._predictions.poll(key))

    async def waitPrediction(self, key):
        self._require_prediction_step()
        return self._publish_prediction(await self._predictions.wait(key))

    def cancelPrediction(self, key):
        self._predictions.cancel(key)

    def readMujoco(self, robot_id, query, target=None, start=None, length=None):
        return self._physics.read_mujoco(robot_id, query, target, start, length)

    async def loadMotion(self, motion_id):
        return self._physics.load_motion(motion_id)

    def updateHeightfield(self, terrain_id, heights):
        return self._physics.update_heightfield(terrain_id, heights)

    def writeResult(self, path, content):
        if self._closed or not (self._custom_step_active or self._in_plan_step):
            raise RuntimeError("[botlab] write_result requires an active control step")
        if self._project_directory is None:
            raise RuntimeError("[botlab] write_result requires the session's project directory")
        from ._results import write_result_file

        write_result_file(self._project_directory, path, content)

    def updateMetrics(self, metrics):
        if not isinstance(metrics, Mapping):
            raise ValueError("[botlab] metrics.update() expects a mapping of {name: number}")
        # Same contract as the browser: every value maps to a finite number or
        # the step fails.
        values = {}
        for key, raw in metrics.items():
            try:
                number = float(raw)
            except (TypeError, ValueError):
                raise ValueError(f'[botlab] Metric "{key}" must be a number') from None
            if not math.isfinite(number):
                raise ValueError(f'[botlab] Metric "{key}" must be finite')
            values[str(key)] = number
        # What the controller published most recently, for the step's
        # telemetry (ControllerOutput.metrics); it survives until a reset.
        self._metrics = values
        if self._report is not None:
            self._report.record_metrics(self.current_step, values)
        if self._display is not None:
            self._display.update_metrics(values)

    def updateDiagnostics(self, diagnostics):
        if self._display is not None:
            self._display.update_diagnostics(diagnostics)

    def updateOverlay(self, overlay):
        # Presentation-only channels: validate the payload so a bad update
        # still fails hard, then hand it to a display adapter that supports
        # scene overlays. The bundled local display does not (yet), so a
        # headless or native run simply drops the value.
        if not isinstance(overlay, Mapping):
            raise TypeError("overlay.update() expects a mapping of {id: item}")
        if self._display is not None:
            update = getattr(self._display, "update_overlay", None)
            if update is not None:
                update(overlay)

    def updateControlsHud(self, items):
        if not isinstance(items, list):
            raise TypeError("controls_hud.update() expects a list of items")
        if self._display is not None:
            update = getattr(self._display, "update_controls_hud", None)
            if update is not None:
                update(items)

    def applyExternalForce(self, robot_id, body, force):
        del robot_id, body, force
        raise RuntimeError(
            "[botlab] Robot.apply_force() is not supported by the local runtime; "
            "external force assists are only applied by the browser simulation."
        )

    def requestReset(self, reason, spec=None):
        step = self.current_step
        where = "before the control loop" if step is None else f"at control step {step}"
        print(f"[botlab] reset requested {where}: {reason}", file=sys.stderr)
        if self._report is not None:
            self._report.record_reset(step, str(reason), spec)
        if self._in_plan_step and self._defer_reset:
            # A plan step, or a step whose caller resets the physics: the
            # request waits for the step's callbacks to end, then the first
            # action is rebuilt from the reset state.
            self._pending_plan_reset = (reason, spec)
            return None
        return self._apply_reset(reason, spec)

    def _apply_reset(self, reason, spec):
        """Reset the physics for a request that was already announced and
        recorded: a plan step replays a deferred request through here."""
        self._predictions.reset()
        result = self._physics.request_reset(reason, spec)
        # Every simulation reset puts the cameras back where they started, the
        # way the browser's reset does for all of its camera renderers: the
        # depth noise stream re-anchors and a gimbal returns to its zero
        # position, whatever the clock does next.
        from ._observations import reset_camera_observation_state

        reset_camera_observation_state()
        return result

    def _sample_report(self, step_index):
        """Base state at the start of control step ``step_index`` (the state
        that step first observes), at ``time_s = step_index / control_hz`` —
        the run report's clock. One sample per control step: a plan step that
        is rebuilt after an in-step reset re-observes the state, but the reset
        then shows up from the next step's sample on, like the contract says."""
        if self._report is not None:
            self._report.sample(
                step_index,
                step_index / self._control_hz,
                self._physics.qpos(),
                self._physics.qvel(),
            )

    def _finish_report(self, step_index):
        """One terminal sample after the loop, then leave the control loop."""
        self._sample_report(step_index)
        self._current_step = None

    # -- interactive display (browser presentation mode) -------------------------

    def key_pressed(self, code):
        from ._command_input import normalize_command_key_code, pressed_keys

        raw = "" if code is None else str(code).strip()
        if not raw:
            raise RuntimeError("[botlab] key_pressed requires a key code")
        normalized = normalize_command_key_code(raw, "key_pressed code")
        # Queried keys are claimed on the page (preventDefault + forwarded);
        # the set is published to it on change, like the browser's
        # addPythonQueriedCommandKeyCode.
        self._queried_keys.add(normalized)
        return normalized in pressed_keys()

    def gamepad_pressed(self, slot, button):
        """``Robot.gamepad_pressed``: the Nth connected pad (ascending index)."""
        from ._command_input import _pad_button_pressed, resolve_gamepad_slot

        pad = resolve_gamepad_slot(slot)
        if pad is None:
            return False
        return _pad_button_pressed(pad["buttons"], button)

    def gamepad_axis(self, slot, axis):
        """``Robot.gamepad_axis``: raw axis of the Nth connected pad, clamped;
        a pad that is there but has no such axis is a hard failure."""
        from ._command_input import resolve_gamepad_slot

        pad = resolve_gamepad_slot(slot)
        if pad is None:
            return 0.0
        if axis >= len(pad["axes"]):
            raise RuntimeError(
                f"[botlab] gamepad_axis axis {axis} is unreadable on gamepad slot {slot}"
            )
        return max(-1.0, min(1.0, float(pad["axes"][axis])))

    def _interactive_display(self, max_control_steps):
        """The browser is the clock's audience only for open-ended runs.

        A step cap (``BOTLAB_STEPS``, tests, ``--report`` batches) marks a batch
        run: it steps through as fast as it can and the display is a plain
        stream sink, exactly like before the browser could talk back.
        """
        return max_control_steps is None and self._display is not None

    def _apply_display_commands(self, commands):
        display = self._display
        for command in commands:
            try:
                self._apply_display_command(command)
            except Exception as error:
                display.reply(command["id"], False, error)
            else:
                display.reply(command["id"], True)

    def _apply_display_command(self, command):
        from . import _command_input

        kind = command["type"]
        if kind == "parameter":
            import botlab_host

            botlab_host.project_state().set_parameter(command["name"], command["value"])
        elif kind == "reset":
            self._pending_user_reset = True
            self._pending_reset_placement = command["placement"]
        elif kind == "play":
            if command["playing"] and self.completed:
                # The browser replays a completed run from the initial state.
                self._paused = False
                self._pending_user_reset = True
                self._pending_reset_placement = "initial"
            elif self._paused == command["playing"]:
                self._paused = not command["playing"]
        elif kind == "keys":
            _command_input.set_pressed_keys(command["pressed"])
        elif kind == "gamepad":
            _command_input.set_gamepads(command["pads"])
        elif kind == "touch":
            _command_input.set_touch(command["active"], command["pressed"])
        elif kind == "drag":
            self._physics.set_drag(command["bodyID"], command["force"], command["point"])
        elif kind == "place":
            self._physics.place_body(command["bodyID"], command["offset"])
            # The page measures its next offset from the pose it sees, and
            # the clock is held: show the moved body now, no step will.
            frame = self._current_frame
            if self._display is not None:
                self._display.broadcast(
                    frame.time if frame is not None else 0.0,
                    self._physics.qpos(),
                    self._physics.qvel(),
                )
        else:
            raise RuntimeError(f"[botlab] unsupported display command: {kind!r}")

    def _hold_display_clock(self, pacer):
        """Block while paused, completed or no browser is attached; returns the
        placement of a requested reset (``"initial"`` / ``"nearby"``), else None.

        Commands keep draining during the hold so resume, reset and parameter
        edits land without waiting for a step. Every change of the running
        state is published here, so the browser's play/pause mirror never
        drifts from the clock's.
        """
        display = self._display
        held = False
        while True:
            self._apply_display_commands(display.poll_commands())
            if self._pending_user_reset:
                self._pending_user_reset = False
                placement, self._pending_reset_placement = self._pending_reset_placement, "initial"
                return placement
            running = display.client_count > 0 and not self._paused and not self.completed
            if running != self._display_running:
                self._display_running = running
                self._publish_state()
            if running:
                if held and self._has_scans:
                    # The browser's pump restarts on play, so the first sample
                    # of a sweeping ray scan after a pause is a complete cast.
                    self._physics.resume_scans()
                return None
            if not held:
                held = True
                pacer.reset()
                self._publish_stats()
            time.sleep(_DISPLAY_POLL_SECONDS)

    def _publish_state(self):
        frame = self._current_frame
        self._display.send_json({
            "type": "state",
            "playing": self._display_running,
            "step": frame.index if frame is not None else 0,
            "time": frame.time if frame is not None else 0.0,
        })

    def _publish_stats(self):
        """Wall-clock rate report, at most once per second."""
        now = time.monotonic()
        frame = self._current_frame
        step = frame.index if frame is not None else 0
        sim_time = frame.time if frame is not None else 0.0
        if self._stats_mark is not None:
            elapsed = now - self._stats_mark[0]
            if elapsed < _STATS_INTERVAL_SECONDS:
                return
            fps = (step - self._stats_mark[1]) / elapsed
            real_time = (sim_time - self._stats_mark[2]) / elapsed
        else:
            fps = 0.0
            real_time = 0.0
        self._stats_mark = (now, step, sim_time)
        self._display.send_json({
            "type": "stats", "step": step, "fps": fps, "realTimeFactor": real_time,
        })

    def _reset_group_rollout(self, placement="initial"):
        from ._command_input import reset_input_state
        from ._observations import clear_pose_velocity_states, reset_camera_observation_state

        self._run_revision += 1
        self._rgb_previews.clear()
        self._scene_events.clear()
        self._metrics = {}
        if self._reset_callback is not None:
            self._call_maybe_async(self._reset_callback())
        clear_pose_velocity_states()
        reset_input_state()
        reset_camera_observation_state()
        for entry in self._groups:
            entry["executor"].reset()
        self._rebuild_declared_user_input_keys()
        self._physics.reset(placement)

    def _broadcast_reset_pose(self):
        """Show the reset state immediately, even while the clock is held."""
        self._current_frame = Frame(1.0 / self._control_hz, 0.0, 0)
        self._broadcast_display(self._current_frame)
        self._publish_state()

    # -- control loop -------------------------------------------------------------

    def run(self, max_control_steps=None):
        if self._groups:
            return self._run_group(max_control_steps)
        if self._executor is not None:
            return self._run_plan(max_control_steps)
        if self._step_callback is not None:
            return self._run_custom(max_control_steps)
        raise RuntimeError(
            "local runtime has no controller; call Simulation.run() before running"
        )

    @property
    def decimation(self):
        if self._control_hz <= 0 or self._physics_hz <= 0:
            raise RuntimeError("control_hz and physics_hz must be positive")
        if self._physics_hz % self._control_hz != 0:
            raise RuntimeError(
                f"physics_hz {self._physics_hz} must be a multiple of control_hz {self._control_hz}"
            )
        return self._physics_hz // self._control_hz

    @property
    def has_custom_controller(self):
        """A Python ``Controller`` drives the robots (``Simulation.run`` with
        custom controllers): its step is a callback, not a compiled plan."""
        return self._step_callback is not None

    @property
    def has_controller_group(self):
        """One compiled plan per robot drives the scene."""
        return bool(self._groups)

    def compiled_plans(self):
        """The compiled plans in controller order — ``{"robot_id", "executor",
        "nodes", "output"}`` each — for an external driver that fills the
        observations itself: one entry per robot for a controller group, a
        single entry (``robot_id`` None) for one plan, nothing for a custom
        controller. ``executor.observation_bindings`` are the bindings to
        fill; ``nodes`` and ``output`` describe the plan as registered. A
        controller group member's node ids carry their owner
        (``"<robot>:<id>"``), matching its bindings; a single plan keeps its
        plan-local ids."""
        plans = self._compiled_plans
        if plans is None or not self._plans_current(plans):
            plans = self._compiled_plans = self._describe_plans()
        return plans

    def _plans_current(self, plans):
        """Whether the cached descriptions still show the registered plans (by identity of
        what they were made from), so that a plan replaced or edited in place is described again."""
        if self._groups:
            return len(plans) == len(self._groups) and all(
                plan["executor"] is entry["executor"] and plan["nodes"] is entry["nodes"]
                and plan["output"] is entry["output"] for plan, entry in zip(plans, self._groups))
        return (bool(plans) and plans[0]["executor"] is self._executor
                and plans[0]["nodes"] is self._plan_nodes and plans[0]["output"] is self._plan_output)

    def _describe_plans(self):
        """What :meth:`compiled_plans` answers, made once per registered controller (the step
        reads it every control period)."""
        if self._groups:
            return tuple(
                {
                    "robot_id": entry["robot_id"],
                    "executor": entry["executor"],
                    "nodes": entry["nodes"],
                    "output": entry["output"],
                }
                for entry in self._groups
            )
        if self._executor is None:
            return ()
        return ({"robot_id": None, "executor": self._executor,
                 "nodes": self._plan_nodes, "output": self._plan_output},)

    def controller_fields(self):
        """Raw state a snapshot must carry next to the observation nodes.

        A custom controller's ``Robot.observe()`` needs ``ctrl`` and
        ``actuator_force``; a controller group with a plan writing raw
        control needs ``ctrl`` (the slots no plan owns are kept as they are).
        A single plan's raw output is the whole ctrl vector, so it needs
        nothing."""
        if self.has_custom_controller:
            return {"ctrl", "actuator_force"}
        if any(plan["output"].get("kind") == "raw" for plan in self._groups):
            return {"ctrl"}
        return set()

    def observation_bindings(self):
        """Every observation binding the registered controller reads, in the
        order a step fills them: each compiled plan's, or for a custom
        controller its ``Robot.bind_observations`` fields (scoped to their
        robot, with an ``owner`` and a ``field``) and its sensor cameras.
        ``ControllerInput.fill_observations`` fills exactly these."""
        if self.has_custom_controller:
            return list(self._custom_bindings)
        return [binding for plan in self.compiled_plans()
                for binding in plan["executor"].observation_bindings]

    def command_plans(self):
        """The registered ``obs-commands`` nodes by owner, as the page's
        controls HUD, claimed keys, touch buttons and parameter rows derive
        from them (the browser bridge's ``commandNodes`` intro frame). A
        controller group member's node ids carry their owner
        (``"<robot>:<id>"``). The returned data is the declaration captured at
        registration, without the runtime command vector (``values``) that a
        step writes into the compiled node."""
        return deepcopy(self._command_plans)

    @contextmanager
    def available_metrics(self, unavailable):
        """Run the next steps with some observation sources missing.

        ``unavailable`` names the observation nodes a snapshot cannot supply.
        Inside the context the controller's ``metrics=`` signals that read one
        of them (or anything downstream of one) are left out, while every
        sink, the feedback action and the other metrics stay; the context
        yields ``self.observation_bindings()`` reduced the same way, which is
        what the caller fills. Nothing is read from an unavailable source.
        """
        metrics, machines = self._metric_bindings, self._machines
        if not metrics or self._executor is None:
            yield self.observation_bindings()
            return
        with self._executor.available_metrics(unavailable, (m[1] for m in metrics)) as needed:
            try:
                self._metric_bindings = [m for m in metrics if id(m[1]) in needed]
                self._machines = {key: machine for key, machine in machines.items()
                                  if id(machine) in needed}
                yield self.observation_bindings()
            finally:
                self._metric_bindings, self._machines = metrics, machines

    @staticmethod
    def _policy_action(plan):
        """The plan's policy action as a float32 copy safe to retain and feed back."""
        import numpy as np

        node_id = plan["output"].get("policyActionNodeId")
        processor = plan["executor"].get_processor(node_id) if node_id else None
        buffer = processor.output_buffers[0] if processor else None
        if buffer is None:
            raise RuntimeError(
                "[botlab] PolicyController policy action output is unavailable"
            )
        return np.array(buffer, dtype=np.float32)

    def _group_control_payload(self, data=None):
        """Read each robot's plan output and compose one physics payload.

        Mirrors composePythonRobotActions (src/domain/python/pythonScopedActions.ts):
        the scope math and overlap checks live in compose_scoped_actions. The
        ctrl slots the scene already holds are kept — a snapshot that carries
        ``ctrl`` (``controller_fields()``) hands them in; a static preflight
        without state starts from zeros.
        """
        import numpy as np

        actions = {}
        for entry in self._groups:
            robot_id = entry["robot_id"]
            layout = self._layouts[robot_id]
            dimension = layout["dimension"]
            output = entry["output"]
            executor = entry["executor"]
            if output.get("kind") == "raw":
                node_id = output.get("controlNodeId")
                processor = executor.get_processor(node_id) if node_id else None
                slot = int(output.get("controlOutputSlot") or 0)
                buffer = (
                    processor.output_buffers[slot]
                    if processor and len(processor.output_buffers) > slot
                    else None
                )
                if buffer is None:
                    raise RuntimeError(
                        "[botlab] PolicyController raw control output is unavailable "
                        f'for robot "{robot_id}"'
                    )
                values = np.asarray(buffer, dtype=np.float64).ravel()
                if values.shape[0] != dimension:
                    raise RuntimeError(
                        f"[botlab] {robot_id} ctrl action must contain {dimension} values"
                    )
                actions[robot_id] = ("ctrl", values)
            else:
                node_id = output.get("pdNodeId")
                processor = executor.get_processor(node_id) if node_id else None
                view = processor.get_substep_pd() if processor is not None else None
                if view is None:
                    raise RuntimeError(
                        "[botlab] PolicyController PD output is unavailable "
                        f'for robot "{robot_id}"'
                    )
                actions[robot_id] = ("pd", view)
        if data is not None and self.controller_fields():
            current = data.ctrl
        else:
            span = max(layout["actuator_start"] + layout["dimension"]
                       for layout in self._layouts.values())
            current = np.zeros(span)
        ctrl, substep_pd = compose_scoped_actions(
            self._layouts, actions, current, self._scoped_index_cache,
        )
        return (ctrl.tolist() if ctrl is not None else None), substep_pd

    def control_payload(self, data=None):
        """``(ctrl, substep_pd)`` the registered controller produced in the
        step, before physics advances. Custom controllers answer
        ``(None, None)`` here: their payload is composed from the actions
        they applied (``_evaluate``).

        External drivers call this before the first step (with ``data=None``)
        to learn the output layout: raw plan output is a ctrl vector, a
        PolicyController PD plan is a substep-PD payload, and a controller
        group composes both per robot. The step loop calls it with the live
        snapshot ``data`` so group ctrl slots not owned by a plan are kept."""
        if self.has_custom_controller:
            return None, None
        if self._groups:
            return self._group_control_payload(data)
        output = self._plan_output
        if output.get("kind") == "raw":
            node_id = output.get("controlNodeId")
            processor = self._executor.get_processor(node_id) if node_id else None
            slot = int(output.get("controlOutputSlot") or 0)
            buffer = (
                processor.output_buffers[slot] if processor and len(processor.output_buffers) > slot else None
            )
            if buffer is None:
                raise RuntimeError(
                    "[botlab] PolicyController raw control output is unavailable"
                )
            return buffer, None
        node_id = output.get("pdNodeId")
        processor = self._executor.get_processor(node_id) if node_id else None
        view = processor.get_substep_pd() if processor is not None else None
        if view is None:
            raise RuntimeError("[botlab] PolicyController PD output is unavailable")
        # The PD processor emits robot-local indices, just like a controller
        # group; one owner needs no ctrl buffer or concatenation.
        robot_id = self._plan_robot_id
        return None, single_pd_payload(
            robot_id, self._layouts[robot_id], view, self._pd_index_cache
        )

    def _fill_parameters(self, name):
        import botlab_host

        return botlab_host.parameter(name)

    def _run_plan(self, max_control_steps):
        import os

        interactive = self._interactive_display(max_control_steps)
        pacer = _Pacer(self._control_hz) if interactive else None
        loop_steps = round(float(os.environ.get("BOTLAB_LOOP_SECONDS", "0")) * self._control_hz)
        loop_from_motion = loop_steps < 0
        self.reset_for_run()
        last_action = None

        step_index = 0
        while max_control_steps is None or step_index < max_control_steps:
            if interactive:
                placement = self._hold_display_clock(pacer)
                if placement is not None:
                    self.reset_for_run(placement)
                    last_action = None
                    step_index = 0
                    self._broadcast_reset_pose()
                    continue
            frame, last_action, _ctrl, _substep_pd = self.plan_step(
                step_index, last_action
            )
            self._broadcast_display(frame)
            step_index += 1
            if interactive:
                pacer.wait()
                self._publish_stats()
                self._publish_readback()
                self._publish_claimed_keys()
            if loop_from_motion and self._active_step_limit:
                loop_steps = self._active_step_limit
            if loop_steps > 0 and step_index >= loop_steps:
                self.reset_for_run()
                last_action = None
                step_index = 0
                print("[botlab] loop reset", flush=True)
            # A completed run (end_after_steps) keeps the browser: the hold
            # publishes the stop and waits for the browser's replay or reset.
            if self._physics.should_stop() or (self.completed and not interactive):
                break
        self._finish_report(step_index)
        return step_index

    def _run_group(self, max_control_steps):
        """Drive a native controller group: one compiled plan per robot."""
        interactive = self._interactive_display(max_control_steps)
        pacer = _Pacer(self._control_hz) if interactive else None
        self._reset_group_rollout()
        last_actions = {entry["robot_id"]: None for entry in self._groups}

        step_index = 0
        while max_control_steps is None or step_index < max_control_steps:
            if interactive:
                placement = self._hold_display_clock(pacer)
                if placement is not None:
                    self._reset_group_rollout(placement)
                    last_actions = {entry["robot_id"]: None for entry in self._groups}
                    step_index = 0
                    self._broadcast_reset_pose()
                    continue
            result = self.step_native(step_index, last_actions)
            frame, last_actions = result.frame, result.action
            self._broadcast_display(frame)
            step_index += 1
            if interactive:
                pacer.wait()
                self._publish_stats()
                self._publish_readback()
                self._publish_claimed_keys()
            if self._physics.should_stop():
                break
        self._finish_report(step_index)
        return step_index

    def _run_custom(self, max_control_steps):
        interactive = self._interactive_display(max_control_steps)
        pacer = _Pacer(self._control_hz) if interactive else None
        self.reset_for_run()

        step_index = 0
        while max_control_steps is None or step_index < max_control_steps:
            if interactive:
                placement = self._hold_display_clock(pacer)
                if placement is not None:
                    self.reset_for_run(placement)
                    step_index = 0
                    self._broadcast_reset_pose()
                    continue
            frame = self.custom_step(step_index)
            self._broadcast_display(frame)
            step_index += 1
            if interactive:
                pacer.wait()
                self._publish_stats()
                self._publish_claimed_keys()
            if self._physics.should_stop():
                break
        self._finish_report(step_index)
        return step_index

    # -- shared rollout primitives -------------------------------------------
    # ``botlab-run``'s loops and ``botlab.open_headless`` call the same
    # primitives below, so a phase added here cannot silently skip the
    # headless verification path (or vice versa).

    def reset_for_run(self, placement="initial", *, reset_physics=True):
        """The reset preamble every rollout performs before its first step.

        ``reset_physics=False`` leaves the physics state alone: a simulation
        the caller owns elsewhere (a remote simulator, a device) resets it
        itself and asks for the session's half only — controller reset
        callbacks, input ramps, executors, counters, scene events, metrics.
        """
        from ._command_input import reset_input_state
        from ._observations import clear_pose_velocity_states, reset_camera_observation_state

        self._predictions.reset()
        self._pending_plan_reset = None
        self._plan_step_offset = 0
        self._completed_steps = 0
        self.completed = False
        self._active_step_limit = None
        self._run_revision += 1
        self._rgb_previews.clear()
        self._scene_events.clear()
        self._metrics = {}
        for binding in self._custom_bindings:
            binding["processor"].reset()
        if self._reset_callback is not None:
            self._call_maybe_async(self._reset_callback())
        clear_pose_velocity_states()
        reset_input_state()
        reset_camera_observation_state()
        for plan in self.compiled_plans():
            plan["executor"].reset()
        self._rebuild_declared_user_input_keys()
        if reset_physics:
            self._physics.reset(placement)

    def compute_control(self, inputs: ControllerInput) -> ControllerOutput:
        """Compute exactly one control step, independent of where physics runs.

        The caller owns the snapshot: ``inputs.fill_observations`` fills
        :meth:`observation_bindings` from it and returns the raw state. The
        session runs the registered controller once — plans, or a custom
        controller's ``step`` against the frozen snapshot — and returns what
        it produced; the caller applies the buffers to its own physics and
        feeds ``action`` back as the next call's ``last_action``. Parameter
        and raw-input overrides (``inputs.parameters``, ``inputs.commands``)
        hold for this call only. A reset the controller asks for goes to
        ``inputs.reset`` when given (the step is then rebuilt from the reset
        state before returning); without it the session's own physics resets,
        as in a local run. Nothing here steps the physics.
        """
        if self._closed:
            raise RuntimeError("controller session is closed")
        if self.completed:
            raise RuntimeError("run is completed; reset before stepping again")
        if inputs.parameters is None and inputs.commands is None:
            return self._evaluate(inputs)
        import botlab_host

        from ._command_input import restore_input_snapshot, set_input_snapshot
        from ._display import parse_input_snapshot

        state = botlab_host.project_state()
        previous = {}
        commands = None
        try:
            for name, value in (inputs.parameters or {}).items():
                current = self._fill_parameters(name)
                if current != value:  # the page's slider already is the parameter's value: nothing to set
                    previous[name] = current
                    state.set_parameter(name, value)
            if inputs.commands is not None:
                # The same validation the display socket applies to the page.
                self._step_samples = parse_input_snapshot(inputs.commands)
                commands = set_input_snapshot(self._step_samples)
            return self._evaluate(inputs)
        finally:
            if commands is not None:
                restore_input_snapshot(commands)
            for name, value in previous.items():
                state.set_parameter(name, value)

    def _begin_step(self):
        """What one control step accumulates: scene events, inference
        telemetry and which sensors the snapshot carried."""
        self._scene_events.clear()
        self._step_inference_calls, self._step_inference_ns = 0, 0
        for binding in self._sensor_bindings.values():
            binding["filled"] = False

    def _sample_native(self, last_action, parameters):
        """``fill_observations`` for the session's own physics: every plan
        against its robot's last action, then a custom controller's bound
        fields. Sensors are not rendered here — a local run observes them on
        demand. Returns the live physics state."""
        for plan in self.compiled_plans():
            action = last_action
            if self._groups and last_action is not None:
                action = last_action.get(plan["robot_id"])
            self._physics.fill_observations(
                plan["executor"], last_action=action, parameters=parameters,
            )
        fields = [binding for binding in self._custom_bindings if "field" in binding]
        if fields:
            self._physics.fill_bindings(fields, last_action, parameters)
        return getattr(self._physics, "data", None)

    def _evaluate(self, inputs):
        """A failed step must not leave a pending result for the next one."""
        try:
            return self._evaluate_step(inputs)
        except BaseException:
            self._predictions.reset()
            raise

    def _evaluate_step(self, inputs):
        """Run the controller once against a snapshot; rebuild once on reset."""
        plans = self.compiled_plans()
        if not plans and not self.has_custom_controller:
            raise RuntimeError(
                "local runtime has no controller; call Simulation.run() before running"
            )
        dt = self._dt
        self._current_step = inputs.index
        self._defer_reset = inputs.reset is not None
        # Bound methods are created per attribute access: compare by equality.
        self._snapshot_from_physics = inputs.fill_observations == self._sample_native
        last_action = inputs.last_action
        data = None
        for attempt in range(2):
            self._begin_step()
            if self._active_step_limit is None and self._run_step_limit is not None:
                self._active_step_limit = self._run_step_limit(self._fill_parameters)
            index = inputs.index - self._plan_step_offset
            frame = Frame(dt, index * dt, index)
            self._current_frame = frame
            data = inputs.fill_observations(last_action, self._fill_parameters)
            self._in_plan_step = True
            try:
                if self.has_custom_controller:
                    self._compute_custom(frame, data)
                else:
                    for plan in plans:
                        plan["executor"].step(frame=frame)
            finally:
                self._in_plan_step = False
            if self._pending_plan_reset is None:
                break
            reason, spec = self._pending_plan_reset
            self._pending_plan_reset = None
            if attempt:
                raise RuntimeError("[botlab] controller requested reset again on its first reset frame")
            self._predictions.reset()
            start_time = inputs.reset(reason, spec)
            clear_pose_velocity_states()
            reset_input_state()
            if inputs.commands is not None:
                # The reset dropped the touch state; the step's own samples rule.
                set_input_snapshot(self._step_samples)
            for plan in plans:
                plan["executor"].reset()
            self._rebuild_declared_user_input_keys()
            for binding in self._custom_bindings:
                binding["processor"].reset()
            if self._reset_callback is not None:
                self._call_maybe_async(self._reset_callback())
            self._plan_step_offset = inputs.index - round(float(start_time or 0) / dt)
            self._completed_steps = 0
            self._active_step_limit = None
            last_action = None

        if self.has_custom_controller:
            action = ctrl = substep_pd = None
            if self._custom_step_actions:
                if not hasattr(data, "ctrl"):
                    raise RuntimeError(
                        "[botlab] a custom controller step composes its actions onto the "
                        "snapshot's ctrl (see LocalRuntimeSession.controller_fields)"
                    )
                ctrl, substep_pd = compose_scoped_actions(
                    self._layouts, self._custom_step_actions, data.ctrl
                )
                ctrl = ctrl.tolist() if ctrl is not None else None
        else:
            self._publish_plan_metrics()
            action = (
                {plan["robot_id"]: self._policy_action(plan) for plan in plans}
                if self._groups else self._policy_action(plans[0])
            )
            ctrl, substep_pd = self.control_payload(data)
        self._completed_steps += 1
        self.completed = (self._active_step_limit is not None
                          and self._completed_steps >= self._active_step_limit)
        decisions = []
        for name, machine in self._machines.items():
            code, steps = (float(slot[0]) for slot in machine.output_buffers[:2])
            if code.is_integer() and steps.is_integer():
                decisions.append({
                    "nodeId": name, "stateCode": int(code), "elapsedSteps": int(steps),
                    "simTime": getattr(data, "time", frame.time),
                })
        return ControllerOutput(
            frame=frame, action=action, control=ctrl, substep_pd=substep_pd,
            completed=self.completed, metrics=dict(self._metrics),
            decisions=decisions, scene_events=list(self._scene_events),
            calls=self._step_inference_calls, inference_ms=self._step_inference_ns / 1e6,
            readback=self.command_readback() if self._command_node_ids else {},
            claimed_keys=self._claimed_keys(),
        )

    def _claimed_keys(self):
        """The keys the page claims, sorted: made again only when a controller asked about a
        new key or the declared ones were rebuilt (``_rebuild_declared_user_input_keys``)."""
        declared = self._declared_user_input_key_codes
        if (self._claimed is None or self._claimed[0] != len(self._queried_keys)
                or self._claimed[1] is not declared):
            self._claimed = (len(self._queried_keys), declared, sorted(self._queried_keys | declared))
        return self._claimed[2]

    def _collect_declared_user_input_keys(self):
        """Collect the ``obs-user-input`` key codes of the registered plans.

        Each code is normalized the way the node reads it and the way a
        Python controller's ``key_pressed`` code is (``"w"`` and ``"KeyW"``
        are one key), so a declared key and the same key queried at runtime
        dedupe into one claimed code and the page is told a real
        ``KeyboardEvent.code``. A key the node will refuse on its first step
        (not a string, or not a key code at all) claims nothing: the node's
        own error names it, at the same moment as before.
        """
        from ._command_input import normalize_command_key_code

        codes = set()
        for plan in self.compiled_plans():
            for node in plan["nodes"]:
                if node.get("type") != "obs-user-input":
                    continue
                keys = (node.get("data") or {}).get("keys")
                if not isinstance(keys, list):
                    continue
                for key in keys:
                    if isinstance(key, str):
                        try:
                            codes.add(normalize_command_key_code(key, "user_input"))
                        except ValueError:
                            pass
        return codes

    def _rebuild_declared_user_input_keys(self):
        """Refresh the session's cached static key codes after plan changes/reset."""
        self._declared_user_input_key_codes = frozenset(
            self._collect_declared_user_input_keys()
        )

    def _declared_user_input_keys(self):
        """The key codes this session's ``obs-user-input`` nodes declare: the
        page claims them (preventDefault) and forwards them, like the keys a
        Python controller asks ``key_pressed`` about. The set is cached at
        registration/reset so another session's nodes in the same process do
        not count and steady-state steps never walk the plan nodes."""
        return set(self._declared_user_input_key_codes)

    def _compute_custom(self, frame, data):
        """A custom controller's step against one frozen snapshot."""
        import numpy as np

        self._custom_step_actions.clear()
        # Freeze every robot and named field before the first callback,
        # async groups included, so each controller reads one frame.
        self._step_observations = {
            robot_id: robot_observation(layout, data)
            for robot_id, layout in self._layouts.items()
        }
        for binding in self._custom_bindings:
            if "field" not in binding:
                continue
            values = binding["processor"].output_buffers[0]
            if len(values) != binding["data"]["dim"] or not np.isfinite(values).all():
                raise ValueError(f"[botlab] invalid observation {binding['nodeId']!r}")
            self._step_observations[binding["owner"]][binding["field"]] = values.tolist()
        self._custom_step_active = True
        try:
            self._call_maybe_async(self._step_callback(frame.dt, frame.time, frame.index))
        finally:
            self._custom_step_active = False
            self._step_observations = {}
        missing = [
            robot_id for robot_id in (self._step_robot_ids or [])
            if robot_id not in self._custom_step_actions
        ]
        if missing:
            raise RuntimeError(
                "[botlab] Controller.step must produce exactly one action for: "
                + ", ".join(missing)
            )

    def step_native(self, step_index, last_action=None) -> ControllerOutput:
        """Advance one control step on the session's own physics and return
        what it produced: ``compute_control`` fed from the live state, then
        exactly one period of physics substeps with the resulting payload.

        ``last_action`` is the previous step's returned action (``None``
        before the first; a ``{robot_id: action}`` mapping for a controller
        group). The buffers of the result are the live ones of the step.
        """
        self._current_step = step_index
        self._sample_report(step_index)
        result = self.compute_control(ControllerInput(
            index=step_index, last_action=last_action,
            fill_observations=self._sample_native,
            # A plan's in-step reset is announced when requested, applied
            # once the step's callbacks end and rebuilt before physics steps.
            # A custom controller's resets the physics at once, as it always
            # did here; a caller that resets elsewhere passes its own handler.
            reset=None if self.has_custom_controller else self._apply_reset,
        ))
        if (self._report is not None and self._report.records_io
                and not self.has_custom_controller):
            # The policy-order action of the step: the plan's, or each
            # controller group member's under its robot.
            if self._groups:
                for robot_id, action in result.action.items():
                    self._report.record_action(step_index, action, robot_id=robot_id)
            else:
                self._report.record_action(step_index, result.action)
        if result.control is None and result.substep_pd is None:
            self._physics.step_substeps(self.decimation, observer=self._substep_observer)
        else:
            self._physics.step_substeps(
                self.decimation, ctrl=result.control, substep_pd=result.substep_pd,
                observer=self._substep_observer,
            )
        self._physics.after_control_step()
        self.steps_completed = step_index + 1
        self.last_output = result
        return result

    def plan_step(self, step_index, last_action):
        """Advance one compiled-plan control step.

        ``last_action`` is the previous step's returned action (``None``
        before the first). Returns ``(frame, action, ctrl, substep_pd)``
        where ``action`` is a float32 copy safe to retain and feed back.
        """
        result = self.step_native(step_index, last_action)
        return result.frame, result.action, result.control, result.substep_pd

    def custom_step(self, step_index):
        """Advance one custom-controller control step and return its frame."""
        return self.step_native(step_index).frame

    def _broadcast_display(self, frame):
        if self._display is not None:
            self._display.broadcast(
                frame.time,
                self._physics.qpos(),
                self._physics.qvel(),
                actuator_force=self._physics.actuator_force(),
            )
