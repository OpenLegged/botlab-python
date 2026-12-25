"""Plan graph scheduler — Python mirror of SimulationEngine compile/step.

Consumes the same ``{nodes, edges, output}`` plan contract as the TypeScript
engine (src/domain/runtime/engine/SimulationEngine.ts) with identical
semantics: port-to-slot routing, sink-reachability pruning, topological
execution, zero-copy buffer aliasing, execution-data keys, reset/dispose and
the explicit error shapes. Differences are deliberate and documented:

- synchronous compute only: the browser needs computeAsync for ORT-Web, the
  local onnxruntime call is synchronous;
- processors are duck-typed (output_buffers / init / compute / reset? /
  dispose?) exactly like INodeProcessor;
- stdlib only: buffers are opaque to the scheduler (processors own numpy).

Branches nobody selected are not computed: a stateless processor marked
``on_demand`` whose every reader is a data input of a selector (a processor
with ``selected_slot`` and ``compute_selected``) runs only when that selector picks it. A project that
samples ten motions and selects one pays for one. Observed nodes and
``execution_data`` traces still see every node computed.

The schedule is bound once at compile: every step keeps its processor and the
``(source processor, source slot, target slot)`` links to read inputs from.
A processor may replace its output buffers, so each step still reads the
current source slot instead of caching the buffer object.

Plan execution kernels
----------------------

A kernel is an alternative executor of the built-in node types (typically
native). Register one with :func:`register_plan_kernel`; every plan compiled
afterwards is described (:mod:`botlab._runtime._plan_description`) and handed
to it. A kernel that takes the plan returns a runner that ``step`` uses; one
that declines — returns ``None`` or raises :class:`PlanKernelUnsupported` —
leaves the plan to Python, and ``PlanExecutor.kernel`` says so with the
reason. Nothing declines silently: a caller that needs a kernel reads
``executor.kernel.accelerated`` and fails when it is False.
"""

import os
import re
import time
from contextlib import ExitStack, contextmanager
from dataclasses import replace

from .._compat import zip
from . import _batch, _tape
from ._observations import SET_DATA, SET_OUTPUT_DATA, ObservationProcessor
from ._plan_description import (
    PLAN_DESCRIPTION_VERSION,
    PlanDescription,
    PlanLink,
    describe_step,
)
from ._processors._math import (
    PhaseClockProcessor,
    SignalFilterProcessor,
    SignalNoiseProcessor,
)
from ._processors._model import ModelProcessor
from ._processors._modes import ModeSwitchProcessor, StateMachineProcessor
from ._processors._motion_reference import MotionReferenceProcessor
from ._processors._output import (
    ActionHookProcessor,
    ActionProcessor,
    ControlMergeProcessor,
    ScopeProcessor,
)
from ._processors._parts import (
    DemuxProcessor,
    OneHotIndexProcessor,
    RerouteProcessor,
    SignalLabelProcessor,
)
from ._processors._policy_input import PolicyInputProcessor
from ._processors._python import PythonComputationProcessor
from ._processors._signal_sampling import SampleHoldProcessor, SignalDropoutProcessor

SIGNAL_SEND_NODE_TYPE = "proc-signal-send"
SIGNAL_RECEIVE_NODE_TYPE = "proc-signal-receive"

SINK_NODE_TYPES = frozenset({"out-mujoco", "out-scope", "out-logger"})

_PORT_PATTERN = "^(?P<direction>{direction})-(?P<slot>\\d+)$"

# Readers that never write into a buffer they read: the classes the compiled loop
# lowers (``_tape._LOWERINGS``: pure functions of their inputs into buffers of
# their own) and the other built-ins audited the same way. A constant every reader
# of which is one of these is held by ``fill_observation`` after its first fill.
_READONLY_READERS = frozenset((
    *_tape._LOWERINGS,
    PhaseClockProcessor, SignalFilterProcessor, SignalNoiseProcessor,
    ModeSwitchProcessor, StateMachineProcessor,
    MotionReferenceProcessor, ActionProcessor, ControlMergeProcessor, ScopeProcessor,
    DemuxProcessor, OneHotIndexProcessor, SampleHoldProcessor, SignalDropoutProcessor,
    PolicyInputProcessor,
))
# Built-ins that hand an input buffer to code this package does not vouch for:
# the project's ``compute()`` or action hook, or a model session's feeds with the
# observers'. A constant one of these reads is copied again at every fill.
_PROJECT_READERS = frozenset((PythonComputationProcessor, ActionHookProcessor, ModelProcessor))
# Whose output is their input: the readers of these read the very same buffer.
_PASS_THROUGH_READERS = (RerouteProcessor, SignalLabelProcessor)
_COMPUTE = {cls: cls.compute for cls in (*_READONLY_READERS, *_PASS_THROUGH_READERS)}


def slot_from_port_id(port, direction):
    if port is None:
        return 0
    match = re.match(_PORT_PATTERN.format(direction=direction), port)
    if not match:
        raise ValueError(f"[executionKeys] Invalid {direction} port \"{port}\"")
    return int(match.group("slot"))


def signal_label_key(value):
    if not isinstance(value, str):
        return ""
    return value.strip().lower()


def _display_signal_label(node):
    label = node.get("data", {}).get("signalLabel")
    if isinstance(label, str) and label.strip():
        return label.strip()
    return str(node.get("data", {}).get("label", node["id"]))


def build_signal_label_virtual_edges(nodes, source):
    senders = {}
    duplicate_labels = set()

    for node in nodes:
        if node["type"] != SIGNAL_SEND_NODE_TYPE:
            continue
        key = signal_label_key(node.get("data", {}).get("signalLabel"))
        if not key:
            continue
        if key in senders:
            duplicate_labels.add(key)
            continue
        senders[key] = node

    if duplicate_labels:
        raise ValueError(
            f"[SignalLabels] {source} has duplicate signal send labels: "
            + ", ".join(sorted(duplicate_labels))
        )

    virtual_edges = []
    for receiver in nodes:
        if receiver["type"] != SIGNAL_RECEIVE_NODE_TYPE:
            continue
        key = signal_label_key(receiver.get("data", {}).get("signalLabel"))
        if not key:
            continue
        sender = senders.get(key)
        if sender is None or key in duplicate_labels:
            raise ValueError(
                f"[SignalLabels] {source} receiver {receiver['id']} cannot resolve "
                f"label \"{_display_signal_label(receiver)}\""
            )
        virtual_edges.append(
            {
                "id": f"signal:{sender['id']}:{receiver['id']}",
                "source": sender["id"],
                "sourcePort": "out-0",
                "target": receiver["id"],
                "targetPort": "in-0",
            }
        )
    return virtual_edges


def select_runtime_nodes(nodes, edges, observed_node_ids=()):
    """Sinks and their upstream, plus every observed node (controller
    ``metrics=`` reads): an observed node stays in the plan even when no sink
    consumes it, like the browser engine's ``observedNodeIds``."""
    node_by_id = {node["id"]: node for node in nodes}
    incoming_sources = {}
    for edge in edges:
        source = edge.get("source")
        target = edge.get("target")
        if not source or not target:
            continue
        if source not in node_by_id or target not in node_by_id:
            continue
        incoming_sources.setdefault(target, []).append(source)

    active_ids = set()

    def visit(node_id):
        if node_id in active_ids:
            return
        active_ids.add(node_id)
        for source in incoming_sources.get(node_id, []):
            visit(source)

    for node in nodes:
        if node["type"] in SINK_NODE_TYPES:
            visit(node["id"])
    for node_id in observed_node_ids:
        if node_id not in node_by_id:
            raise ValueError(f'[SimulationEngine] Observed node "{node_id}" does not exist')
        visit(node_id)

    return [node for node in nodes if node["id"] in active_ids]


def topological_sort(nodes, edges):
    node_ids = {node["id"] for node in nodes}
    outgoing = {}
    indegree = {node_id: 0 for node_id in node_ids}

    for edge in edges:
        if edge["source"] not in node_ids:
            raise ValueError(
                f"[SimulationEngine] Edge {edge['id']} source \"{edge['source']}\" is missing"
            )
        if edge["target"] not in node_ids:
            raise ValueError(
                f"[SimulationEngine] Edge {edge['id']} target \"{edge['target']}\" is missing"
            )
        outgoing.setdefault(edge["source"], []).append(edge["target"])
        indegree[edge["target"]] += 1

    queue = [node_id for node_id in node_ids if indegree[node_id] == 0]
    result = []
    head = 0
    while head < len(queue):
        node_id = queue[head]
        head += 1
        result.append(node_id)
        for target in outgoing.get(node_id, []):
            indegree[target] -= 1
            if indegree[target] == 0:
                queue.append(target)

    if len(result) != len(nodes):
        raise ValueError("[SimulationEngine] Cycle detected in plan")
    return result


def _output_execution_key(node_id, slot):
    return node_id if slot == 0 else f"{node_id}_out-{slot}"


class PlanKernelUnsupported(Exception):
    """A registered plan kernel cannot execute the description it was given.

    ``reason`` is reported to the caller through ``PlanExecutor.kernel``:
    an unsupported description version, an operation the kernel does not
    implement, a parameter outside what it can take over."""


class PlanKernel:
    """The protocol of a plan execution kernel (duck-typed; not imported).

    ``name`` identifies it in reports. ``compile(description)`` receives the
    :class:`botlab._runtime._plan_description.PlanDescription` of a compiled
    plan and returns a *runner* — an object whose ``run(frame,
    execution_data)`` has the contract of ``PlanExecutor.step`` and whose
    optional ``dispose()`` is called with the executor — or ``None`` to leave
    this plan to Python. It raises :class:`PlanKernelUnsupported` to decline
    with a reason. The kernel checks ``description.version`` first.

    A runner reads inputs through the steps' ``links`` (the current source
    buffers, every step) and writes through the processors' own output
    buffers, so the rest of the runtime — observations filled into them,
    outputs read from them, ``execution_data`` keys, ``reset()`` — sees the
    same state as the Python executor. Before it relies on a step's
    ``operation`` it rechecks ``step.still_described()`` and falls back to
    ``step.run(inputs, frame)`` for a step that changed.
    """


_KERNEL = None


def register_plan_kernel(kernel):
    """Install the process-wide plan execution kernel (``None`` removes it).

    Plans compiled from now on are handed to it; plans compiled before keep
    running the way they were built. The kernel is checked: it must be
    named and callable-compiling, so a broken registration fails here rather
    than leaving every plan on Python without a word.
    """
    global _KERNEL
    if kernel is not None:
        if not isinstance(getattr(kernel, "name", None), str) or not kernel.name:
            raise TypeError("[botlab] a plan kernel needs a non-empty 'name'")
        if not callable(getattr(kernel, "compile", None)):
            raise TypeError("[botlab] a plan kernel needs a callable 'compile(description)'")
    _KERNEL = kernel


def registered_plan_kernel():
    """The kernel registered with :func:`register_plan_kernel`, or None."""
    return _KERNEL


class KernelBinding:
    """How a plan is executed: by the registered kernel, or by Python with
    the reason the kernel did not take it."""

    def __init__(self, accelerated, reason, description, kernel=None):
        self.accelerated = accelerated
        self.reason = reason
        self.description = description
        self.kernel = kernel

    def __repr__(self):
        state = "kernel" if self.accelerated else "python"
        return f"<KernelBinding {state} reason={self.reason!r}>"


def _bind_branches(steps, observed_node_ids):
    """Bind ``steps`` to the schedule Python runs without a trace.

    Returns ``(step, links, branches)`` entries in execution order. A
    ``passive`` processor (its ``compute`` does nothing) has none. An
    on-demand step is left out too: its selector carries it in ``branches``,
    by input slot, as ``(step, source, source slot)``, and ``links`` are the
    inputs read whichever slot is selected."""
    readers = {}
    for _node_id, _kind, processor, links, _inputs in steps:
        for source, _source_slot, target_slot in links:
            readers.setdefault(id(source), []).append((processor, target_slot))

    deferred = {}
    for step in steps:
        node_id, _kind, processor, _links, _inputs = step
        reads = readers.get(id(processor))
        if (reads and node_id not in observed_node_ids
                and getattr(processor, "on_demand", False)
                and all(slot in getattr(reader, "selectable_slots", ()) for reader, slot in reads)):
            deferred[id(processor)] = step

    schedule = []
    for step in steps:
        _node_id, _kind, processor, links, inputs = step
        if id(processor) in deferred or getattr(processor, "passive", False):
            continue
        branches = {}
        for source, source_slot, target_slot in links:
            if id(source) in deferred:
                # Connected and of the right size, whether or not it has run.
                inputs[target_slot] = source.output_buffers[source_slot]
                branches[target_slot] = (deferred[id(source)], source, source_slot)
        schedule.append(
            (step, tuple(link for link in links if id(link[0]) not in deferred), branches),
        )
    return tuple(schedule)


def _compute(step, inputs, frame):
    node_id, kind, processor, _links, _inputs = step
    try:
        if frame is not None and getattr(processor, "uses_frame", False):
            processor.compute(inputs, frame)
        else:
            processor.compute(inputs)
    except Exception as error:
        raise ValueError(f"Node {node_id} ({kind}) compute failed: {error}") from error


def _read_inputs(step):
    """One step's current source buffers, by input slot."""
    _node_id, _kind, _processor, links, inputs = step
    if not links:
        return []
    for source, source_slot, target_slot in links:
        inputs[target_slot] = source.output_buffers[source_slot]
    return inputs


def _run_entry(entry, frame):
    """Run one ``(step, links, branches)`` entry of a schedule :func:`_bind_branches` bound:
    the step, the branch its selector picks (and only that one), then the selection."""
    step, links, branches = entry
    if not branches:
        _compute(step, _read_inputs(step), frame)
        return
    node_id, kind, selector, _links, inputs = step
    for source, source_slot, target_slot in links:
        inputs[target_slot] = source.output_buffers[source_slot]
    try:
        slot = selector.selected_slot(inputs)
    except Exception as error:
        raise ValueError(f"Node {node_id} ({kind}) compute failed: {error}") from error
    if slot in branches:
        branch, source, source_slot = branches[slot]
        _compute(branch, _read_inputs(branch), frame)
        inputs[slot] = source.output_buffers[source_slot]
    try:
        selector.compute_selected(inputs, slot)
    except Exception as error:
        raise ValueError(f"Node {node_id} ({kind}) compute failed: {error}") from error


def _run_schedule(schedule, frame):
    """Run a schedule :func:`_bind_branches` bound."""
    for entry in schedule:
        _run_entry(entry, frame)


class _Branching:
    """A selector that carries on-demand branches, as one item of the program.

    The compiled loop lowers it into the unit together with its selector and
    branches when they can be lowered. Otherwise (a replaced method, a class
    the loop does not know) Python runs it between the units exactly as
    :func:`_run_schedule` does (the branch the selector picks, and only that
    one), so its errors and the branches' state are the schedule's own.
    ``members`` lists the selector's step and the branches' steps as a unit
    lists its nodes; ``sources`` are the processors read before it is done:
    the selector's own inputs and every branch's.
    """

    def __init__(self, entry):
        self.step, self.links, self.branches = entry
        self.members = (self.step, *(branch for branch, _source, _slot in self.branches.values()))
        self.sources = tuple(dict.fromkeys(
            [source for source, _slot, _target in self.links]
            + [source for branch in self.members[1:] for source, _slot, _target in branch[3]]
        ))

    def recheck(self):
        """A fallback item runs by Python: a replaced ``compute`` runs at once, as on a plain step."""

    def run(self, frame):
        _run_entry((self.step, self.links, self.branches), frame)
        return True


def _trace_step(step, frame, execution_data):
    """Compute one step and record its inputs and outputs."""
    node_id, _kind, processor, links, _inputs = step
    inputs = _read_inputs(step)
    for _source, _source_slot, target_slot in links:
        execution_data[f"{node_id}_in-{target_slot}"] = inputs[target_slot]
        if target_slot == 0:
            execution_data[f"{node_id}_in"] = inputs[0]
    _compute(step, inputs, frame)
    for slot, output in enumerate(processor.output_buffers):
        execution_data[_output_execution_key(node_id, slot)] = output


def _describe_schedule(steps):
    """Describe ``(node_id, kind, processor, links, inputs)`` steps, links
    pointing at the description of the step they read from."""
    described = [
        describe_step(index, node_id, kind, processor, (), len(inputs))
        for index, (node_id, kind, processor, _links, inputs) in enumerate(steps)
    ]
    by_processor = {id(step.processor): step for step in described}
    return tuple(
        replace(step, links=tuple(
            PlanLink(by_processor[id(source)], source_slot, target_slot)
            for source, source_slot, target_slot in links
        ))
        for step, (_node_id, _kind, _processor, links, _inputs) in zip(described, steps, strict=True)
    )


def _run_plain_step(step, frame):
    """Run one ``(node_id, kind, processor, links, inputs)`` step without a trace."""
    node_id, kind, processor, links, inputs = step
    if not links:
        inputs = []
    for source, source_slot, target_slot in links:
        inputs[target_slot] = source.output_buffers[source_slot]
    try:
        if frame is not None and getattr(processor, "uses_frame", False):
            processor.compute(inputs, frame)
        else:
            processor.compute(inputs)
    except Exception as error:
        raise ValueError(f"Node {node_id} ({kind}) compute failed: {error}") from error


def _own_compute(processor):
    """The processor still runs the ``compute`` of its class (not one set on it)."""
    return "compute" not in vars(processor)


def _restore_buffer(holder, name, original, view):
    """Return a reduced program's outputs and state to the enclosing program's storage."""
    original[:] = view
    if isinstance(holder, list):
        holder[name] = original
    else:
        setattr(holder, name, original)


class PlanExecutor:
    """Compiles a plan once and executes it across control steps."""

    def __init__(self, registry):
        self._registry = registry
        self._compiled_nodes = []
        # ``(node_id, kind, processor, links, inputs)`` in execution order;
        # ``links`` are ``(source processor, source slot, target slot)``.
        self._steps = ()
        # What Python runs of ``_steps``, as :func:`_bind_branches` bound it.
        self._schedule = ()
        self._has_branches = False
        self._observed_node_ids = frozenset()
        # The description of every step, made once at compile.
        self._descriptions = ()
        self._kernel_plan = None
        self._kernel_binding = KernelBinding(False, "plan not compiled yet", None)
        # The steps and grouped units the Python path runs when it is not tracing (or None).
        self._program = None
        # What the program was built from: ``_steps`` with every on-demand branch
        # left to the selector that carries it (a ``_Branching`` item).
        self._items = ()
        self._id_to_index = {}
        self._observation_bindings = []
        # The obs-constant processors ``fill_observation`` holds a buffer for,
        # the readers that made it safe, their classes and the readers whose
        # replaced ``compute`` would run at once (``step`` looks at those);
        # None holds nothing.
        self._held = self._held_readers = self._held_classes = self._held_watched = None
        self.profile_steps = os.environ.get("OMO_PROFILE_NODES") == "1"
        self.last_step_profile = None

    @property
    def observation_bindings(self):
        """Mirror of the engine's observation bindings (fill each step)."""
        return self._observation_bindings

    @property
    def kernel(self):
        """The :class:`KernelBinding` of this plan: whether the registered
        kernel executes it, and if not, why."""
        return self._kernel_binding

    @property
    def description(self):
        """The :class:`PlanDescription` of the schedule that runs now (the
        whole plan, or the reduced one inside ``available_metrics``)."""
        if not self._descriptions:
            return PlanDescription(PLAN_DESCRIPTION_VERSION, ())
        described = {id(step.processor): step for step in self._descriptions}
        return PlanDescription(
            PLAN_DESCRIPTION_VERSION,
            tuple(described[id(step[2])] for step in self._steps),
        )

    def _bind_kernel(self):
        """Hand the schedule that runs now to the registered kernel."""
        self._schedule = _bind_branches(self._steps, self._observed_node_ids)
        self._has_branches = any(branches for _step, _links, branches in self._schedule)
        kernel = registered_plan_kernel()
        self._kernel_plan = None
        if kernel is None:
            self._kernel_binding = KernelBinding(False, "no plan kernel registered", None)
            return
        description = self.description
        try:
            runner = kernel.compile(description)
        except PlanKernelUnsupported as error:
            self._kernel_binding = KernelBinding(False, f"{kernel.name}: {error}", description)
            return
        if runner is None:
            self._kernel_binding = KernelBinding(False, f"{kernel.name} declined the plan", description)
            return
        if not callable(getattr(runner, "run", None)):
            raise TypeError(
                f"[botlab] plan kernel {kernel.name!r} returned a runner without a callable run()"
            )
        self._kernel_plan = runner
        self._kernel_binding = KernelBinding(True, None, description, kernel.name)

    def compile(self, nodes, edges, observed_node_ids=()):
        steps = []
        runtime_edges = edges + build_signal_label_virtual_edges(nodes, "runtime plan")
        active_nodes = select_runtime_nodes(nodes, runtime_edges, observed_node_ids)
        active_ids = {node["id"] for node in active_nodes}
        active_edges = [
            edge
            for edge in runtime_edges
            if edge["source"] in active_ids and edge["target"] in active_ids
        ]
        execution_order_ids = topological_sort(active_nodes, active_edges)

        self.dispose()

        node_by_id = {node["id"]: node for node in active_nodes}
        incoming_by_target = {}
        for edge in active_edges:
            incoming_by_target.setdefault(edge["target"], []).append(edge)

        for index, node_id in enumerate(execution_order_ids):
            self._id_to_index[node_id] = index

        try:
            for index, node_id in enumerate(execution_order_ids):
                node = node_by_id[node_id]
                processor_class = self._registry.get(node["type"])
                if processor_class is None:
                    raise ValueError(
                        f"[SimulationEngine] No processor registered for node type \"{node['type']}\""
                    )

                incoming_edges = incoming_by_target.get(node_id, [])
                max_target_slot = -1
                for edge in incoming_edges:
                    max_target_slot = max(
                        max_target_slot, slot_from_port_id(edge.get("targetPort"), "in")
                    )
                input_dims = [0] * (max_target_slot + 1)
                input_segments = [None] * (max_target_slot + 1)
                seen_target_slots = set()

                node_links = []
                for edge in incoming_edges:
                    if edge["source"] not in self._id_to_index:
                        raise ValueError(
                            f"[SimulationEngine] Edge source \"{edge['source']}\" "
                            "not found in compiled plan"
                        )
                    source_index = self._id_to_index[edge["source"]]
                    source_slot = slot_from_port_id(edge.get("sourcePort"), "out")
                    target_slot = slot_from_port_id(edge.get("targetPort"), "in")
                    if target_slot in seen_target_slots:
                        target_port = edge.get("targetPort") or "in-0"
                        raise ValueError(
                            f"[SimulationEngine] Multiple edges target "
                            f"{edge['target']}:{target_port}"
                        )
                    seen_target_slots.add(target_slot)

                    source_processor = self._compiled_nodes[source_index]["processor"]
                    source_outputs = source_processor.output_buffers
                    if source_slot >= len(source_outputs) or source_outputs[source_slot] is None:
                        source_port = edge.get("sourcePort") or "out-0"
                        raise ValueError(
                            f"[SimulationEngine] Source {edge['source']}:{source_port} "
                            "has no output buffer"
                        )

                    source_output = source_outputs[source_slot]
                    input_dims[target_slot] = len(source_output)
                    segments = getattr(source_processor, "output_segments", None)
                    if segments is not None and source_slot < len(segments):
                        input_segments[target_slot] = segments[source_slot]
                    else:
                        input_segments[target_slot] = [len(source_output)]
                    # Links keep the processor itself, so a replaced output
                    # buffer list is read from the current source slot.
                    node_links.append((source_processor, source_slot, target_slot))

                processor = processor_class()
                self._compiled_nodes.append(
                    {
                        "id": node_id,
                        "type": node["type"],
                        "data": node.get("data", {}),
                        "processor": processor,
                    }
                )
                config = dict(node.get("data", {}))
                config["nodeId"] = node_id
                config["nodeType"] = node["type"]
                config["upstreamInputSegments"] = input_segments
                processor.init(config, input_dims)

                if getattr(processor, "is_observation", False):
                    self._observation_bindings.append(
                        {
                            "nodeId": node_id,
                            "type": node["type"],
                            "data": node.get("data", {}),
                            "processor": processor,
                            "qposOffset": 0,
                            "qvelOffset": 0,
                            "namePrefix": "",
                        }
                    )

                steps.append((node_id, node["type"], processor, tuple(node_links),
                              [None] * (max_target_slot + 1)))
            # An in-flight call owns this schedule even if a callback disposes
            # the executor. Only the input lists and processor state can change.
            self._steps = tuple(steps)
            self._observed_node_ids = frozenset(observed_node_ids)
            self._descriptions = _describe_schedule(self._steps)
            self._bind_kernel()
            self._hold_constants()
            self._build_program()
            self._watch_held_readers()
        except Exception:
            try:
                self.dispose()
            except Exception as dispose_error:
                raise RuntimeError(
                    "[SimulationEngine] Compilation and partial processor cleanup both failed: "
                    f"{dispose_error}"
                ) from dispose_error
            raise

    def _build_program(self, undo=None):
        """Prepare the Python path (not when a kernel runs the plan): the compiled loop where
        Numba is installed, otherwise same-kind steps grouped with NumPy.

        A plan with branches is built the same way from ``_program_items``: a
        selector and its branches are lowered into the unit when they can be;
        otherwise the selector stays with Python between the units, which never
        span one, so a branch's inputs are complete before its selector and
        what reads the selector comes after it, as in the schedule."""
        self._program = None
        if self._kernel_plan is None:
            self._items = self._program_items()
            self._program = _tape.build_program(self._items, _run_plain_step, undo)
            if self._program is None:
                self._program = _batch.build_program(self._items, undo)
                return
            # The compiled loop moved arrays that the descriptions guard by identity.
            self._descriptions = _describe_schedule(self._steps)

    def _reuse_observation_program(self, needed):
        """Avoid copying the full motion table on the first measured sample.

        A passive observation with no links emits no instruction rows, changes
        no upstream reader set and (by closure) has no surviving reader. Only
        in this case can every instruction and branch keep its original inputs.
        """
        if not needed or not _tape.ENABLED or not any(
            type(item) is _tape.TapeUnit for item in self._program or ()
        ):
            return None
        for _, _, processor, links, _ in self._steps:
            if id(processor) not in needed and (type(processor) is not ObservationProcessor or links):
                return None
        program = []
        for item in self._program:
            if type(item) is _tape.TapeUnit:
                item = item.without_observations(needed)
                if item is None:
                    continue
            elif type(item) is tuple and id(item[2]) not in needed:
                continue
            program.append(item)
        return program

    def _program_items(self):
        """``_steps`` as the program runs them without a trace.

        Without branches that is ``_steps`` itself. With branches, a step is
        left out when a selector carries it (it runs when selected, from that
        selector), and a selector with branches stands as a ``_Branching``
        item where its step was."""
        if not self._has_branches:
            return self._steps
        selectors, deferred = {}, set()
        for entry in self._schedule:
            if entry[2]:
                selectors[id(entry[0][2])] = entry
                deferred.update(id(branch[2]) for branch, _source, _slot in entry[2].values())
        items = []
        for step in self._steps:
            if id(step[2]) in deferred:
                continue
            entry = selectors.get(id(step[2]))
            items.append(_Branching(entry) if entry is not None else step)
        return items

    def _hold_constants(self):
        """Mark every obs-constant node that ``fill_observation`` may fill once.

        That is safe when every reader of the node's buffer leaves it alone: a
        built-in of ``_READONLY_READERS`` running the ``compute`` of its class,
        directly or through the pass-through nodes whose output is their input.
        A ``compute()`` node, an action hook, a class of the project's own or a
        replaced ``compute`` keeps the constant on a fresh copy at every fill.

        Which nodes read which is settled here, at compile. A reader's
        ``compute`` can still be replaced while the plan runs: ``step`` and
        ``reset`` look for that and drop the holds. Belongs to this executor;
        lives until it is disposed.
        """
        self._held = self._held_readers = self._held_classes = self._held_watched = None
        readers = {}
        for _node_id, _kind, processor, links, _inputs in self._steps:
            for source, _slot, _target in links:
                readers.setdefault(id(source), []).append(processor)
        held, checked, classes = [], set(), set()
        for _node_id, kind, processor, _links, _inputs in self._steps:
            if (kind != "obs-constant" or type(processor) is not ObservationProcessor
                    or "set_data" in vars(processor) or "set_output_data" in vars(processor)):
                continue
            frontier, seen, safe = [processor], {id(processor)}, True
            while safe and frontier:
                for reader in readers.get(id(frontier.pop()), ()):
                    cls = type(reader)
                    if not _own_compute(reader):
                        safe = False
                    elif cls in _PASS_THROUGH_READERS or cls in _READONLY_READERS:
                        checked.add(reader)
                        classes.add(cls)
                        if cls in _PASS_THROUGH_READERS and id(reader) not in seen:
                            seen.add(id(reader))
                            frontier.append(reader)
                    else:
                        safe = False
            if safe:
                processor._constant_hold = True
                held.append(processor)
        if held:
            self._held, self._held_readers, self._held_classes = held, checked, classes

    def _watch_held_readers(self):
        """The held readers ``step`` looks at for a replaced ``compute`` every step.

        A plain step or a NumPy unit runs a replacement as soon as it is set.
        The compiled loop keeps to its rows until the next reset, and ``reset``
        looks at every reader again: its members need no look per step.
        """
        # Restoring a program rechecks the compiled units too. A replacement
        # made while the program was suspended may now run on the fallback path.
        if self._held_readers and not all(map(_own_compute, self._held_readers)):
            self._drop_holds()
            return
        lowered = {
            id(member[2])
            for item in self._program or ()
            if type(item) is _tape.TapeUnit
            for member in item.members
        }
        self._held_watched = (
            tuple(reader for reader in self._held_readers if id(reader) not in lowered)
            if self._held_readers else ()
        )

    def _holds_intact(self):
        """Whether the held constants can stay held: every reader class still has
        the ``compute`` that was audited (a wrapper set on a class while the plan runs
        counts, at the next step), every reader a replacement on which would run now still
        its own, and the observation accessors the originals (a fill goes through them
        whenever it does copy)."""
        watched = self._held_readers if self._program is None else self._held_watched
        return (
            all(_COMPUTE[cls] is vars(cls).get("compute") for cls in self._held_classes)
            and all(map(_own_compute, watched))
            and ObservationProcessor.set_data is SET_DATA
            and ObservationProcessor.set_output_data is SET_OUTPUT_DATA
        )

    def _drop_holds(self):
        """A reader changed its ``compute``: back to a fresh copy at every fill,
        from the next one; the loop copies the buffers in again from now on."""
        for processor in self._held:
            processor._constant_hold = False
            processor._constant_buffer = None
        self._held = self._held_readers = self._held_classes = self._held_watched = None
        for item in self._program or ():
            if type(item) is _tape.TapeUnit:
                item.drop_holds()

    def _run_rest(self, program, position, frame):
        """Run what ``program[position:]`` has not done, node by node in schedule order.

        A unit that cannot take its inputs hands over here: everything before it
        ran, and any order of the rest that respects the schedule is valid, so the
        schedule's own gives the nodes' own errors in the nodes' own order.
        """
        done = set()
        for item in program[:position]:
            if type(item) is tuple:
                done.add(id(item[2]))
            else:
                done.update(id(member[2]) for member in item.members)
        for item in self._items:
            if type(item) is tuple:
                if id(item[2]) not in done:
                    _run_plain_step(item, frame)
            elif id(item.step[2]) not in done:
                # The selector's branches ran with it, the selected one only.
                _run_entry((item.step, item.links, item.branches), frame)

    @property
    def program_size(self):
        """``(nodes, calls)``: the nodes of the schedule and the steps and units
        one control step runs on the Python path (a selector with its branches
        is one call)."""
        calls = len(self._steps) if self._program is None else len(self._program)
        return len(self._steps), calls

    def get_processor(self, node_id):
        index = self._id_to_index.get(node_id)
        if index is None or index >= len(self._compiled_nodes):
            return None
        return self._compiled_nodes[index]["processor"]

    @contextmanager
    def available_metrics(self, unavailable, metrics):
        """Omit optional branches that depend on unavailable observations.

        An external driver that cannot supply every observation source
        (``unavailable``: the node ids it lacks) still runs the plan: a metric
        whose input is missing, or downstream of something missing, is left
        out, while every sink and the feedback action stay. ``metrics`` are the
        processors the controller's ``metrics=`` read; the context yields the
        ids of the processors that remain in the schedule, so the caller keeps
        exactly those metric bindings. Nothing else changes: step() runs the
        reduced schedule and the observation bindings shrink to match.
        """
        # Links contain processor references, including virtual signal edges.
        # Walk downstream once to identify metrics with unavailable inputs.
        blocked = set()
        for node_id, _kind, processor, links, _inputs in self._steps:
            if node_id in unavailable or any(id(source) in blocked for source, _, _ in links):
                blocked.add(id(processor))
        # An outer context may already have removed some of the requested metrics.
        active = {id(step[2]) for step in self._steps}
        needed = active.intersection(id(processor) for processor in metrics) - blocked
        # Retain exactly the upstream closure of the remaining roots.
        for _node_id, kind, processor, links, _inputs in reversed(self._steps):
            if kind in SINK_NODE_TYPES or kind == "proc-action-hook" or id(processor) in needed:
                needed.add(id(processor))
                needed.update(id(source) for source, _, _ in links)
        if len(needed) == len(self._steps):
            yield needed
            return

        reusable = self._reuse_observation_program(needed)
        saved = (self._steps, self._schedule, self._has_branches,
                 self._observation_bindings, self._descriptions,
                 self._kernel_plan, self._kernel_binding, self._program, self._items)
        self._program = None
        self._steps = tuple(step for step in self._steps if id(step[2]) in needed)
        self._observation_bindings = [
            b for b in self._observation_bindings if id(b["processor"]) in needed
        ]
        try:
            self._bind_kernel()
            # Compiling the reduced plan can move outputs and state (including
            # history rings) into new arrays. Keep the parent's views valid,
            # even for nested contexts and partially completed builds.
            with ExitStack() as stack:
                def undo(holder, name, original, view):
                    stack.callback(_restore_buffer, holder, name, original, view)

                if reusable is not None and self._kernel_plan is None:
                    self._items = self._program_items()
                    self._program = reusable
                else:
                    self._build_program(undo)
                self._watch_held_readers()
                yield needed
        finally:
            (self._steps, self._schedule, self._has_branches,
             self._observation_bindings, self._descriptions,
             self._kernel_plan, self._kernel_binding, self._program, self._items) = saved
            # A reset or a reader replacement in the child also affects the
            # parent. Never revive cached constant inputs across this boundary.
            for item in self._program or ():
                if type(item) is _tape.TapeUnit:
                    item.recheck()
                    item.drop_holds()
            self._watch_held_readers()

    def step(self, execution_data=None, frame=None):
        """Run one control step; processors with ``uses_frame`` get the frame.

        The frame mirrors SimulationStepContext.frame ({dt, time, index}) —
        the TS engine only exposes it through computeAsync; here it is an
        explicit channel for the same processors (e.g. proc-clock).
        """
        if self._held_readers is not None and not self._holds_intact():
            self._drop_holds()
        if self._kernel_plan is not None:
            return self._kernel_plan.run(frame, execution_data)
        program = self._program
        if program is not None and execution_data is None:
            if self.profile_steps:
                tape_s = py_s = other_s = 0.0
                for position, item in enumerate(program):
                    t0 = time.perf_counter()
                    if type(item) is tuple:
                        _run_plain_step(item, frame)
                        dt = time.perf_counter() - t0
                        if item[1] == "proc-python":
                            py_s += dt
                        else:
                            other_s += dt
                    else:
                        ok = item.run(frame)
                        dt = time.perf_counter() - t0
                        if type(item) is _tape.TapeUnit:
                            tape_s += dt
                        else:
                            other_s += dt
                        if not ok:
                            self._run_rest(program, position, frame)
                            break
                self.last_step_profile = {
                    "tape_ms": tape_s * 1000.0,
                    "python_ms": py_s * 1000.0,
                    "other_ms": other_s * 1000.0,
                }
                return
            for position, item in enumerate(program):
                if type(item) is tuple:
                    _run_plain_step(item, frame)
                elif not item.run(frame):
                    self._run_rest(program, position, frame)
                    return
            return
        if execution_data is not None:
            # A trace records every node, selected or not.
            for step in self._steps:
                _trace_step(step, frame, execution_data)
            return
        if self._has_branches:
            _run_schedule(self._schedule, frame)
            return
        for step in self._steps:
            _run_plain_step(step, frame)

    def reset(self):
        for compiled in self._compiled_nodes:
            reset = getattr(compiled["processor"], "reset", None)
            if reset is not None:
                reset()
        for item in self._program or ():
            if type(item) is not tuple:
                item.recheck()
        # The loop runs a member's replaced ``compute`` from now on: every reader
        # is looked at again. So is a held constant whose accessors were replaced
        # on the instance: it is filled through them again, like one that never held.
        if self._held and (
            not all(map(_own_compute, self._held_readers))
            or any(
                "set_data" in vars(processor) or "set_output_data" in vars(processor)
                for processor in self._held
            )
        ):
            self._drop_holds()

    def dispose(self):
        errors = []
        for compiled in self._compiled_nodes:
            dispose = getattr(compiled["processor"], "dispose", None)
            if dispose is not None:
                try:
                    dispose()
                except Exception as error:
                    errors.append(error)

        runner, self._kernel_plan = self._kernel_plan, None
        if runner is not None:
            dispose = getattr(runner, "dispose", None)
            if dispose is not None:
                try:
                    dispose()
                except Exception as error:
                    errors.append(error)
        self._compiled_nodes = []
        self._steps = ()
        self._schedule = ()
        self._has_branches = False
        self._program = None
        self._items = ()
        self._descriptions = ()
        self._kernel_binding = KernelBinding(False, "plan disposed", None)
        self._id_to_index = {}
        self._observation_bindings = []
        self._held = self._held_readers = self._held_classes = self._held_watched = None
        self.profile_steps = os.environ.get("OMO_PROFILE_NODES") == "1"
        self.last_step_profile = None

        if len(errors) == 1:
            raise errors[0]
        if len(errors) > 1:
            raise RuntimeError(
                "[SimulationEngine] Multiple processors failed to dispose: "
                + "; ".join(str(error) for error in errors)
            )
