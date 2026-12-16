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
from copy import deepcopy

from .._host import (
    SENSOR_SAMPLES_NODE_TYPE,
    declare_sensor_samples_width,
    physics_steps_per_control_tick,
)
from ..sdk._runtime_types import Frame
from ._processors._model import InferenceObservable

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


def _with_imu_sensors(nodes, robot_id):
    """Write ``imuSensors`` on every observation node (mujocoPolicyController.parseNode).

    Plans that predate the field preferred IMU sensors exactly when the plan's
    robot resource id was "g1"; absence keeps that, resolved once here.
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
            flag = robot_id == "g1"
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

    async def predict(self, resource_id, values):
        import botlab_host
        import numpy as np

        from ._processors._model import input_tensor_dims_from_metadata

        source = botlab_host.resourceSource(resource_id)
        path = (
            self._path_resolver(source)
            if self._path_resolver is not None
            else source
        )
        session = self._pool.get(resource_id, path)
        array = np.asarray(values, dtype=np.float32)
        inputs = session.get_inputs()
        primary = inputs[0]
        metadata = {"is_tensor": True, "shape": list(primary.shape)}
        dims = input_tensor_dims_from_metadata(
            metadata, f'input "{primary.name}"', int(array.size)
        )
        feeds = {primary.name: array.reshape(dims)}
        observers = self.inference_observers
        if observers:
            started = time.perf_counter_ns()
        outputs = session.run(None, feeds)
        if observers:
            names = [output.name for output in session.get_outputs()]
            self._notify_inference(
                None, resource_id, feeds, dict(zip(names, outputs, strict=True)),
                time.perf_counter_ns() - started,
            )
        return np.asarray(outputs[0], dtype=np.float32).ravel().tolist()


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
                 report=None):
        from pathlib import Path

        self._project_directory = (
            Path(project_directory).resolve() if project_directory is not None else None
        )
        self._physics = physics
        self._display = display
        self._report = report
        self.steps_completed = 0
        self._current_step = None
        self._models = models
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
        self._scene_event_receiver = None
        self._registry = registry
        self._path_resolver = path_resolver
        self._executor = None
        self._groups = []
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
        self._custom_step_actions = set()
        # Latest processed RGB preview per sensor (float32 HWC); nothing renders it.
        self._rgb_previews = {}
        self._control_hz = control_hz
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
        self._published_readback = None
        self._queried_keys = set()
        self._published_claimed = None
        # Ray scans and physics-step sensor samples (``obs-ray-scan`` /
        # ``obs-sensor-samples``): the physics steps of a control step the
        # sampling nodes were sized for, and whether the registered plans made
        # the physics sample anything between its steps at all.
        self._sample_substeps = None
        self._has_scans = False

    @property
    def current_step(self):
        """Index of the control step being executed; None outside the loop."""
        return self._current_step

    def _record_inference(self, node_id, resource_id, feeds, outputs, elapsed_ns=None):
        self._report.record_inference(
            self.current_step, node_id, resource_id, feeds, outputs
        )

    def _record_inference_time(self, node_id, resource_id, feeds, outputs, elapsed_ns):
        self._step_inference_calls += 1
        self._step_inference_ns = elapsed_ns

    def _observe_model(self, target):
        """Hook this session's inference observers to one ONNX caller: the run
        report's I/O recording first, then the step timing, then the user's."""
        if not hasattr(target, "add_inference_observer"):
            # A duck-typed caller that only knows the single-observer attribute.
            if self._report is not None and self._report.records_io:
                target.inference_observer = self._record_inference
            return
        if self._report is not None and self._report.records_io:
            target.add_inference_observer(self._record_inference)
        target.add_inference_observer(self._record_inference_time)
        for observer in self._inference_observers:
            target.add_inference_observer(observer)

    def _observe_plan_models(self, executor, nodes):
        for node in nodes:
            if node.get("type") != "model-onnx":
                continue
            processor = executor.get_processor(node["id"])
            if processor is not None:
                self._observe_model(processor)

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
        plans.extend((entry["executor"], entry["nodes"]) for entry in self._groups)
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
            self._register_controller_group(controllers, registry)
            return

        executor = PlanExecutor(registry)
        nodes = self._resolve_plan_references(plan["nodes"])
        edges = self._resolve_plan_references(plan["edges"])
        nodes = _with_imu_sensors(nodes, plan.get("robot"))
        self._declare_sensor_samples_width([(plan.get("robot"), nodes)])
        nodes = self._inject_motion_data(nodes)
        self._resolve_model_paths(nodes)
        metrics = plan.get("metrics")
        executor.compile(nodes, edges, observed_node_ids=self._metric_node_ids(metrics))
        self._bind_plan_metrics(executor, metrics)
        self._observe_plan_models(executor, nodes)
        self._scope_observation_bindings(executor, None, "")
        self._executor = executor
        self._plan_nodes = nodes
        self._plan_output = plan.get("output") or {}
        self._plan_robot_id = plan.get("robot")
        self._modifier = modifier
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
            self._attach_action_hook(modifier)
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
        def command_nodes(nodes):
            return [
                {"id": node.get("id"), "type": node["type"], "data": node.get("data") or {}}
                for node in nodes
                if node.get("type") == "obs-commands"
            ]

        if self._groups:
            plans = [
                {"owner": entry["robot_id"], "nodes": command_nodes(entry["nodes"])}
                for entry in self._groups
            ]
        elif self._plan_nodes is not None:
            plans = [{"owner": None, "nodes": command_nodes(self._plan_nodes)}]
        else:
            self._command_node_ids = ()
            return
        self._command_node_ids = tuple(
            dict.fromkeys(node["id"] for plan in plans for node in plan["nodes"])
        )
        if self._display is not None:
            self._display.publish_intro({"type": "commandNodes", "plans": plans})

    def _publish_readback(self):
        """The command vector the policies just saw, by parameter name, when it
        changed (the page's ``reportCommand``). No command node, no frame. An
        intro frame: the values only change with input, so a page attached
        while the robot idles would otherwise never learn them."""
        if self._display is None:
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

        codes = sorted(self._queried_keys | queried_key_codes())
        if codes and codes != self._published_claimed:
            self._published_claimed = codes
            self._display.publish_intro({"type": "claimedKeys", "codes": codes})

    def _compile_sub_plan(self, registry, sub_plan):
        from ._executor import PlanExecutor

        executor = PlanExecutor(registry)
        nodes = self._resolve_plan_references(sub_plan["nodes"])
        edges = self._resolve_plan_references(sub_plan["edges"])
        nodes = _with_imu_sensors(nodes, sub_plan.get("robot"))
        self._declare_sensor_samples_width([(sub_plan.get("robot"), nodes)])
        nodes = self._inject_motion_data(nodes)
        self._resolve_model_paths(nodes)
        metrics = sub_plan.get("metrics")
        executor.compile(nodes, edges, observed_node_ids=self._metric_node_ids(metrics))
        try:
            self._bind_plan_metrics(executor, metrics)
            self._observe_plan_models(executor, nodes)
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

    def _scope_observation_bindings(self, executor, default_robot, namespace, declared=None):
        """Point every observation binding at the robot it reads
        (SimulationEngine.compile with ``robotOffsets``): an explicit
        ``data.robot`` reference must name a declared robot, a node without
        one reads ``default_robot`` — or the origin robot when that is None,
        like a single plan's own nodes in the browser. ``declared`` is looked
        up only when a node carries a reference.
        """
        for binding in executor.observation_bindings:
            reference = _observation_robot_reference(binding["data"])
            if reference is not None:
                if declared is None:
                    declared = self._declared_robots()
                if reference not in declared:
                    raise RuntimeError(
                        f'[SimulationEngine] observation node "{binding["nodeId"]}" '
                        f'references robot "{reference}", which has no scene offsets'
                    )
            robot_id = default_robot if reference is None else reference
            if robot_id is not None:
                scope = self._physics.robot_scope(robot_id)
                binding["qposOffset"] = scope["qpos_start"]
                binding["qvelOffset"] = scope["qvel_start"]
                binding["namePrefix"] = scope["name_prefix"]
            binding["scanKey"] = namespace + binding["nodeId"]

    def _register_controller_group(self, controllers, registry):
        """Native controller group: one compiled plan per declared robot.

        Mirrors the browser bridge (botlabBridge.ts): each sub-plan is
        compiled independently and drives its own robot scope; observation
        bindings get the robot's composed-model scope so reads and writes
        land in the right slices.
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
        try:
            for index, (sub_plan, robot_id) in enumerate(
                zip(controllers, plan_robot_ids, strict=True), start=1
            ):
                executor, nodes = self._compile_sub_plan(registry, sub_plan)
                # The bridge namespaces a group's node ids (``controller-N:``);
                # the scans filed for this plan use the same key.
                namespace = f"controller-{index}:"
                self._scope_observation_bindings(executor, robot_id, namespace, declared)
                groups.append({
                    "robot_id": robot_id,
                    "executor": executor,
                    "nodes": nodes,
                    "output": sub_plan.get("output") or {},
                })
                scan_plans.append((namespace, robot_id, nodes))
        except Exception:
            for entry in groups:
                entry["executor"].dispose()
            raise
        self._groups = groups
        self._report_controller(
            "policy", [(None, entry["nodes"], entry["executor"]) for entry in groups]
        )
        self._declare_scans(scan_plans)
        self._publish_command_nodes()

    def _inject_motion_data(self, nodes):
        """Motion bytes load host-side (browser: asset registry); inject locally.

        Returns a new node list — the caller's plan stays untouched, matching
        the offline host's deep-copy behavior.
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
                    enriched = dict(data)
                    enriched["motionData"] = self._physics.load_motion(str(source))
                    injected.append(dict(node, data=enriched))
                    continue
            injected.append(node)
        return injected

    def _resolve_plan_references(self, value):
        """Mirror mujocoPolicyController.resolvePlanValue: swap ``$botlab``
        plan references for resource config values at registration time."""
        import botlab_host

        if isinstance(value, list):
            return [self._resolve_plan_references(item) for item in value]
        if not isinstance(value, dict):
            return value

        reference_kind = value.get("$botlab")
        if reference_kind == "resource-config":
            resource_id = value["resource"]
            field = value["field"]
            config = botlab_host.project_state().resource(resource_id)["config"]
            if field not in config:
                raise RuntimeError(
                    f'[botlab] Resource "{resource_id}" has no config field "{field}"'
                )
            return config[field]
        if reference_kind == "optional-resource-config":
            resource_id = value["resource"]
            config = botlab_host.project_state().resource(resource_id)["config"]
            return config.get(value["field"])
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

    def _attach_action_hook(self, modifier):
        hook_nodes = [node for node in self._plan_nodes if node["type"] == "proc-action-hook"]
        if not hook_nodes:
            raise RuntimeError(
                "plan carries a Signal.action(modify=...) but has no proc-action-hook node"
            )
        for node in hook_nodes:
            processor = self._executor.get_processor(node["id"])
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
        self._report_controller("custom")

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
        if self._custom_step_active:
            if robot_id not in self._step_robot_ids:
                raise RuntimeError(
                    f'[botlab] No custom controller is registered for robot "{robot_id}"'
                )
            if robot_id in self._custom_step_actions:
                raise RuntimeError(
                    f'[botlab] Controller.step must produce exactly one action for robot "{robot_id}"'
                )
        self._physics.apply_action(robot_id, action)
        if self._custom_step_active:
            self._custom_step_actions.add(robot_id)

    async def predictModel(self, resource_id, inputs):
        if self._models is None:
            raise RuntimeError(
                f"predictModel({resource_id}) needs a model runtime; "
                "the local session was started without one"
            )
        return await self._models.predict(resource_id, inputs)

    def readMujoco(self, robot_id, query, target=None, start=None, length=None):
        return self._physics.read_mujoco(robot_id, query, target, start, length)

    def loadMotion(self, motion_id):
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
        if self._in_plan_step:
            self._pending_plan_reset = (reason, spec)
            return None
        return self._apply_reset(reason, spec)

    def _apply_reset(self, reason, spec):
        """Reset the physics for a request that was already announced and
        recorded: a plan step replays a deferred request through here."""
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
        if self._reset_callback is not None:
            self._call_maybe_async(self._reset_callback())
        clear_pose_velocity_states()
        reset_input_state()
        reset_camera_observation_state()
        for entry in self._groups:
            entry["executor"].reset()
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

    def _policy_action(self):
        node_id = self._plan_output.get("policyActionNodeId")
        processor = self._executor.get_processor(node_id) if node_id else None
        buffer = processor.output_buffers[0] if processor else None
        if buffer is None:
            raise RuntimeError(
                "[botlab] PolicyController policy action output is unavailable"
            )
        return buffer

    def _group_control_payload(self):
        """Read each robot's plan output and compose one physics payload.

        Mirrors composePythonRobotActions (src/domain/python/pythonScopedActions.ts):
        the scope math and overlap checks live in MujocoPhysics.compose_payloads.
        """
        import numpy as np

        physics = self._physics
        actions = {}
        for entry in self._groups:
            robot_id = entry["robot_id"]
            layout = physics.robot_layout(robot_id)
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
        ctrl, substep_pd = physics.compose_payloads(actions)
        return (ctrl.tolist() if ctrl is not None else None), substep_pd

    def _control_payload(self):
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
        # group. Resolve all three absolute index arrays before worker stepping.
        return self._physics.compose_payloads({self._plan_robot_id: ("pd", view)})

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
        import numpy as np

        interactive = self._interactive_display(max_control_steps)
        pacer = _Pacer(self._control_hz) if interactive else None
        dt = 1.0 / self._control_hz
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
            self._scene_events.clear()
            self._step_inference_calls, self._step_inference_ns = 0, 0
            frame = Frame(dt, step_index * dt, step_index)
            self._current_frame = frame
            self._current_step = step_index
            self._sample_report(step_index)
            for entry in self._groups:
                self._physics.fill_observations(
                    entry["executor"],
                    last_action=last_actions[entry["robot_id"]],
                    parameters=self._fill_parameters,
                )
            self._in_plan_step = True
            try:
                for entry in self._groups:
                    entry["executor"].step(frame=frame)
            finally:
                self._in_plan_step = False
            self._publish_plan_metrics()
            for entry in self._groups:
                node_id = entry["output"].get("policyActionNodeId")
                processor = (
                    entry["executor"].get_processor(node_id) if node_id else None
                )
                buffer = processor.output_buffers[0] if processor else None
                if buffer is None:
                    raise RuntimeError(
                        "[botlab] PolicyController policy action output is unavailable "
                        f'for robot "{entry["robot_id"]}"'
                    )
                last_actions[entry["robot_id"]] = np.array(buffer, dtype=np.float32)
            ctrl, substep_pd = self._group_control_payload()
            self._physics.step_substeps(
                self.decimation, ctrl=ctrl, substep_pd=substep_pd,
                observer=self._substep_observer,
            )
            self._physics.after_control_step()
            self._broadcast_display(frame)
            self.steps_completed = step_index + 1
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

    def reset_for_run(self, placement="initial"):
        """The reset preamble every rollout performs before its first step."""
        from ._command_input import reset_input_state
        from ._observations import clear_pose_velocity_states, reset_camera_observation_state

        self._pending_plan_reset = None
        self._plan_step_offset = 0
        self._completed_steps = 0
        self.completed = False
        self._active_step_limit = None
        self._run_revision += 1
        self._rgb_previews.clear()
        self._scene_events.clear()
        if self._reset_callback is not None:
            self._call_maybe_async(self._reset_callback())
        clear_pose_velocity_states()
        reset_input_state()
        reset_camera_observation_state()
        if self._executor is not None:
            self._executor.reset()
        self._physics.reset(placement)

    def plan_step(self, step_index, last_action):
        """Advance one compiled-plan control step.

        ``last_action`` is the previous step's returned action (``None``
        before the first). Returns ``(frame, action, ctrl, substep_pd)``
        where ``action`` is a float32 copy safe to retain and feed back.
        """
        import numpy as np

        if self.completed:
            raise RuntimeError("run is completed; reset before stepping again")
        dt = 1.0 / self._control_hz
        self._current_step = step_index
        self._sample_report(step_index)
        # A hook may request a scene reset after inference. Discard that plan's
        # output and rebuild the first action from reset state before physics.
        self._scene_events.clear()
        self._step_inference_calls, self._step_inference_ns = 0, 0
        for attempt in range(2):
            if self._active_step_limit is None and self._run_step_limit is not None:
                self._active_step_limit = self._run_step_limit(self._fill_parameters)
            index = step_index - self._plan_step_offset
            frame = Frame(dt, index * dt, index)
            self._current_frame = frame
            self._physics.fill_observations(
                self._executor, last_action=last_action, parameters=self._fill_parameters,
            )
            self._in_plan_step = True
            try:
                self._executor.step(frame=frame)
            finally:
                self._in_plan_step = False
            if self._pending_plan_reset is None:
                break
            reason, spec = self._pending_plan_reset
            self._pending_plan_reset = None
            if attempt:
                raise RuntimeError("[botlab] controller requested reset again on its first reset frame")
            start_time = self._apply_reset(reason, spec)
            from ._command_input import reset_input_state
            from ._observations import clear_pose_velocity_states

            clear_pose_velocity_states()
            reset_input_state()
            self._executor.reset()
            self._plan_step_offset = step_index - round(float(start_time or 0) / dt)
            self._completed_steps = 0
            self._active_step_limit = None
            last_action = None
        self._publish_plan_metrics()
        action = np.array(self._policy_action(), dtype=np.float32)
        if self._report is not None and self._report.records_io:
            self._report.record_action(step_index, action)
        ctrl, substep_pd = self._control_payload()
        self._physics.step_substeps(
            self.decimation, ctrl=ctrl, substep_pd=substep_pd,
            observer=self._substep_observer,
        )
        self._physics.after_control_step()
        self.steps_completed = step_index + 1
        self._completed_steps += 1
        self.completed = (self._active_step_limit is not None
                          and self._completed_steps >= self._active_step_limit)
        return frame, action, ctrl, substep_pd

    def custom_step(self, step_index):
        """Advance one custom-controller control step (no plan payload)."""
        dt = 1.0 / self._control_hz
        frame = Frame(dt, step_index * dt, step_index)
        self._current_frame = frame
        self._current_step = step_index
        self._sample_report(step_index)
        self._custom_step_actions.clear()
        self._scene_events.clear()
        self._step_inference_calls, self._step_inference_ns = 0, 0
        # Freeze every controlled robot before the first callback, async groups
        # included, so each controller reads one frame of the whole scene.
        self._step_observations = {
            robot_id: self._robot_observation(robot_id)
            for robot_id in self._step_robot_ids or ()
        }
        self._custom_step_active = True
        try:
            self._call_maybe_async(self._step_callback(dt, frame.time, frame.index))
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
        self._physics.step_substeps(self.decimation, observer=self._substep_observer)
        self._physics.after_control_step()
        self.steps_completed = step_index + 1
        return frame

    def _broadcast_display(self, frame):
        if self._display is not None:
            self._display.broadcast(
                frame.time,
                self._physics.qpos(),
                self._physics.qvel(),
                actuator_force=self._physics.actuator_force(),
            )
