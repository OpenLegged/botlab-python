"""Machine-readable run report for the local runner (``BOTLAB_REPORT=<path>``).

The report is the raw record of one ``botlab run``: what was run, how it
ended (with the project-code frame of a failure), where the floating base
went at control rate, every ``sim.metrics.update`` value, every requested
reset with its reason and, opt-in (``BOTLAB_REPORT_IO=1``), every tensor fed
to and returned by each ONNX model plus the policy-order action. The platform
judges nothing — no "fell" flag, no thresholds; summaries are plain
statistics of the recorded values.

The schema is the ``botlab-run-report`` version 1 document of BotLab's
``docs/local-python-runtime.md``; ``VERSION`` changes whenever it does. This
repository adds fields for the multi-robot projects only it can run:
``robots`` carries every declared robot's floating-base section in the same
shape as ``base``, which stays the primary robot's, and an I/O sidecar
(``BOTLAB_REPORT_IO=1``) of a controller group keeps every member apart —
``io.robots`` holds each robot's policy-order action (``io.action`` is null:
a group has no single one) and ``io.models`` names a member's node
``"<robot>:<id>"``. A single-robot report has neither key and is
byte-for-byte the documented layout.

This module is stdlib-only so a run that fails before the runtime extras
load still gets its report; NumPy is imported only to write the I/O sidecar,
which can only hold data when the extras ran.
"""

import datetime
import json
import os
import time
import traceback

from .._compat import zip

FORMAT = "botlab-run-report"
VERSION = 1

_BASE_FRAMES = {
    "position": "world frame, origin of the floating-base body (free-joint qpos[0:3])",
    "quaternion_wxyz": "body orientation in the world frame, w first (free-joint qpos[3:7])",
    "linear_velocity_world": "world frame, velocity of the body origin, not the COM "
    "(free-joint qvel[0:3])",
    "angular_velocity_body": "body frame (free-joint qvel[3:6])",
}


class ReportConfigError(ValueError):
    """BOTLAB_REPORT / BOTLAB_REPORT_IO cannot be honored; nothing has run yet."""


def report_from_environ(environ, cwd, directory, requested_path=None):
    """The requested report for the project in ``directory``, or None.

    ``requested_path`` is the runner's own ``--report PATH`` argument; it wins
    over ``BOTLAB_REPORT`` and resolves the same way. Relative paths resolve
    against ``cwd`` (the caller's shell directory, not the project directory).
    """
    explicit = requested_path is not None and requested_path.strip() != ""
    label = "--report" if explicit else "BOTLAB_REPORT"
    raw = (requested_path or environ.get("BOTLAB_REPORT", "")).strip()
    record_io = environ.get("BOTLAB_REPORT_IO", "").strip() not in ("", "0")
    if not raw:
        if record_io:
            raise ReportConfigError("BOTLAB_REPORT_IO needs BOTLAB_REPORT=<path>")
        return None
    path = os.path.abspath(os.path.join(cwd, raw))
    if os.path.isdir(path):
        raise ReportConfigError(f"{label} is a directory: {path}")
    parent = os.path.dirname(path)
    if not os.path.isdir(parent):
        raise ReportConfigError(f"{label} directory does not exist: {parent}")
    return RunReport(path, directory, record_io=record_io)


def io_sidecar_path(path):
    stem = path[: -len(".json")] if path.endswith(".json") else path
    return stem + ".io.npz"


class RunReport:
    """Accumulates one run; ``write`` emits the JSON (and the I/O sidecar).

    The session passes the control step explicitly with every event; ``None``
    means "outside the control loop" (for example a metric published while
    main.py runs).
    """

    def __init__(self, path, directory, record_io=False):
        self.path = path
        self.io_path = io_sidecar_path(path) if record_io else None
        self._directory = directory
        self._started_at = datetime.datetime.now(datetime.timezone.utc)
        self._wall_start = time.perf_counter()
        self._loop_start = None
        self._project = {
            "name": None,
            "directory": directory,
            "control_hz": None,
            "physics_hz": None,
            "parameters": None,
        }
        self._controller = None
        self._base = None
        # robot id -> base layout; only set for projects that declare several robots.
        self._robots = None
        self._samples = []
        self._robot_samples = {}
        self._resets = []
        self._metrics = {}
        self._models = {}
        self._actions = []
        # robot id -> [(step, action)]: the members of a controller group, each
        # its own policy-action stream.
        self._robot_actions = {}

    @property
    def records_io(self):
        return self.io_path is not None

    # -- setup (runner) ---------------------------------------------------------

    def set_project(self, manifest):
        """Declarations collected from controller.py; until then (an import
        failure) every field but ``directory`` stays null."""
        self._project.update(
            name=manifest["name"],
            control_hz=manifest["control_hz"],
            physics_hz=manifest["physics_hz"],
            parameters={
                name: spec.get("default") for name, spec in manifest["parameters"].items()
            },
        )

    def set_base(self, layout):
        """``layout`` comes from the physics adapter: the free joint that opens
        qpos (names and addresses), or None for a fixed-base model."""
        self._base = layout

    def set_robots(self, layouts):
        """Floating-base layout per declared robot id (``{robot_id: layout or
        None}``). Sets the ``robots`` field of the document; every layout is
        sliced out of the same per-step sample as ``base``."""
        self._robots = dict(layouts)
        self._robot_samples = {robot_id: [] for robot_id in self._robots}

    def set_controller(self, kind):
        self._controller = kind

    # -- per control step (session) -----------------------------------------------

    def sample(self, step, time_s, qpos, qvel):
        """Base state at the start of control step ``step`` (the state that
        step observes); the runner adds one terminal sample after the loop."""
        if self._loop_start is None:
            self._loop_start = time.perf_counter()
        if self._base is not None:
            self._samples.append(_slice_base(self._base, step, time_s, qpos, qvel))
        for robot_id, layout in (self._robots or {}).items():
            if layout is not None:
                self._robot_samples[robot_id].append(
                    _slice_base(layout, step, time_s, qpos, qvel)
                )

    def record_reset(self, step, reason, spec):
        self._resets.append({"step": step, "reason": reason, "motion_reset": spec})

    def record_metrics(self, step, metrics):
        for name, value in metrics.items():
            series = self._metrics.setdefault(name, {"step": [], "value": []})
            series["step"].append(step)
            series["value"].append(value)

    def record_inference(self, step, node_id, resource_id, feeds, outputs):
        """One ONNX session.run: the exact feeds and the fetched outputs."""
        import numpy as np

        key = (node_id, resource_id)
        stream = self._models.get(key)
        if stream is None:
            stream = self._models[key] = {
                "step": [],
                "inputs": {name: [] for name in feeds},
                "outputs": {name: [] for name in outputs},
            }
        stream["step"].append(step)
        for group, values in (("inputs", feeds), ("outputs", outputs)):
            columns = stream[group]
            if list(columns) != list(values):
                raise RuntimeError(
                    f"[botlab.report] model {resource_id} changed its {group} between "
                    f"calls: {list(columns)} -> {list(values)}"
                )
            for name, value in values.items():
                columns[name].append(np.array(value))  # a copy: feeds alias live buffers

    def record_action(self, step, action, robot_id=None):
        """The policy-order action of control step ``step``: the single
        plan's, or — with ``robot_id`` — one controller group member's."""
        if robot_id is None:
            self._actions.append((step, action))
        else:
            self._robot_actions.setdefault(robot_id, []).append((step, action))

    # -- output -------------------------------------------------------------------

    def write(self, *, outcome, steps_requested, steps_completed, error=None, error_step=None):
        """Write the sidecar first, then the JSON that references it; both
        atomically, so a reader never sees a half-written report."""
        now = time.perf_counter()
        document = {
            "format": FORMAT,
            "version": VERSION,
            "project": {**self._project, "controller": self._controller},
            "run": {
                "outcome": outcome,
                "steps_requested": steps_requested,
                "steps_completed": steps_completed,
                "started_at": self._started_at.isoformat(timespec="seconds"),
                "wall_time_s": now - self._wall_start,
                "loop_wall_time_s": None if self._loop_start is None else now - self._loop_start,
                "error": None if error is None else self._error_record(error, error_step),
            },
            "resets": self._resets,
            "io": self._write_io() if self.records_io else None,
            "metrics": {
                name: {
                    "last": series["value"][-1],
                    "min": min(series["value"]),
                    "max": max(series["value"]),
                    **series,
                }
                for name, series in self._metrics.items()
            },
            "base": _base_section(self._base, self._samples),
        }
        if self._robots is not None:
            document["robots"] = {
                robot_id: _base_section(layout, self._robot_samples[robot_id])
                for robot_id, layout in self._robots.items()
            }
        _replace_atomically(self.path, lambda handle: handle.write(
            (_encode(document) + "\n").encode("utf-8")
        ))

    def _write_io(self):
        import numpy as np

        arrays = {}
        models = []
        for index, ((node_id, resource_id), stream) in enumerate(self._models.items()):
            prefix = f"model{index}"
            # -1: called outside the control loop (e.g. from Controller.reset).
            arrays[f"{prefix}.step"] = np.asarray(
                [-1 if step is None else step for step in stream["step"]], dtype=np.int64
            )
            entry = {
                "node": node_id,
                "resource": resource_id,
                "calls": len(stream["step"]),
                "step": f"{prefix}.step",
            }
            for group, label in (("inputs", "input"), ("outputs", "output")):
                entry[group] = []
                for slot, (name, values) in enumerate(stream[group].items()):
                    array_name = f"{prefix}.{label}{slot}"
                    arrays[array_name] = _stack(values, f"{resource_id} {label} {name}")
                    entry[group].append({
                        "name": name,
                        "array": array_name,
                        "shape": list(arrays[array_name].shape),
                    })
            models.append(entry)

        action = _write_action(arrays, "action", self._actions, "policy action")
        # A controller group has no single policy-order action: every member's
        # is its own stream, named by its robot like the ``robots`` base
        # sections. A single-plan report has no ``robots`` here.
        robots = {}
        for index, (robot_id, actions) in enumerate(self._robot_actions.items()):
            entry = _write_action(
                arrays, f"robot{index}.action", actions, f"{robot_id} policy action"
            )
            if entry is not None:
                robots[robot_id] = entry

        _replace_atomically(self.io_path, lambda handle: np.savez(handle, **arrays))
        document = {
            "file": os.path.basename(self.io_path),
            "action": action,
            "models": models,
        }
        if robots:
            document["robots"] = robots
        return document

    def _error_record(self, error, step):
        frame = _project_frame(error, self._directory)
        return {
            "type": _type_name(error),
            "message": str(error),
            "step": step,
            "project_frame": frame,
            "traceback": "".join(
                traceback.format_exception(type(error), error, error.__traceback__)
            ),
        }


def _slice_base(base, step, time_s, qpos, qvel):
    q = base["qpos_address"]
    v = base["qvel_address"]
    return (
        step,
        time_s,
        [float(value) for value in qpos[q : q + 7]],
        [float(value) for value in qvel[v : v + 6]],
    )


def _base_section(base, samples):
    if base is None:
        return None
    positions = [sample[2][:3] for sample in samples]
    return {
        "joint": base["joint"],
        "body": base["body"],
        "frames": _BASE_FRAMES,
        "summary": None if not samples else {
            "position": {
                "initial": positions[0],
                "final": positions[-1],
                "min": [min(axis) for axis in zip(*positions, strict=True)],
                "max": [max(axis) for axis in zip(*positions, strict=True)],
            },
        },
        "series": {
            "step": [sample[0] for sample in samples],
            "time_s": [sample[1] for sample in samples],
            "position": positions,
            "quaternion_wxyz": [sample[2][3:7] for sample in samples],
            "linear_velocity_world": [sample[3][:3] for sample in samples],
            "angular_velocity_body": [sample[3][3:6] for sample in samples],
        },
    }


def _stack(values, label):
    import numpy as np

    shapes = {value.shape for value in values}
    if len(shapes) != 1:
        raise RuntimeError(
            f"[botlab.report] {label} changed shape during the run: {sorted(shapes)}"
        )
    return np.stack(values)


def _write_action(arrays, prefix, actions, label):
    """One policy-action stream as ``<prefix>.step`` / ``<prefix>.value``
    arrays and the ``io`` entry naming them; None when nothing was recorded."""
    import numpy as np

    if not actions:
        return None
    arrays[f"{prefix}.step"] = np.asarray(
        [step for step, _ in actions], dtype=np.int64
    )
    arrays[f"{prefix}.value"] = _stack([values for _, values in actions], label)
    return {
        "order": "policy",
        "step": f"{prefix}.step",
        "value": f"{prefix}.value",
        "shape": list(arrays[f"{prefix}.value"].shape),
    }


def _type_name(error):
    kind = type(error)
    if kind.__module__ == "builtins":
        return kind.__qualname__
    return f"{kind.__module__}.{kind.__qualname__}"


def _project_frame(error, directory):
    """Innermost traceback frame in a project file, starting from the root
    ``raise ... from`` cause: wrapped runtime errors (a failing node or
    action hook) still point at the project line that raised. None when no
    frame of the chain is project code."""
    root = os.path.realpath(directory)
    chain = []
    while error is not None and error not in chain:
        chain.append(error)
        error = error.__cause__
    for item in reversed(chain):
        frames = [
            frame for frame in traceback.extract_tb(item.__traceback__)
            if _is_project_file(frame.filename, root)
        ]
        if frames:
            frame = frames[-1]
            return {
                "file": frame.filename,
                "line": frame.lineno,
                "function": frame.name,
                "code": frame.line,
            }
    return None


def _is_project_file(filename, root):
    if not os.path.isabs(filename):
        return False  # "<frozen runpy>", "<string>", …
    path = os.path.realpath(filename)
    parts = path.split(os.sep)
    if "site-packages" in parts or "dist-packages" in parts:
        return False  # a virtualenv living inside the project directory
    return os.path.commonpath([path, root]) == root


def _replace_atomically(path, write):
    temporary = f"{path}.tmp-{os.getpid()}"
    try:
        with open(temporary, "wb") as handle:
            write(handle)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def _encode(value, depth=0):
    """JSON with nesting indented but flat lists on one line, so the summary
    sits near the top and each series row stays one line."""
    if isinstance(value, dict) and value:
        inner = "  " * (depth + 1)
        items = ",\n".join(
            f"{inner}{json.dumps(str(key))}: {_encode(item, depth + 1)}"
            for key, item in value.items()
        )
        return "{\n" + items + "\n" + "  " * depth + "}"
    if isinstance(value, list) and any(isinstance(item, (dict, list)) for item in value):
        inner = "  " * (depth + 1)
        items = ",\n".join(f"{inner}{_encode(item, depth + 1)}" for item in value)
        return "[\n" + items + "\n" + "  " * depth + "]"
    return json.dumps(value)
