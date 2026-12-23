"""Public headless rollouts: step a compiled project and record every step.

``python -m botlab.run`` drives a project start to finish; verification
scripts need the same loop under their own control — step by step, with the
policy action, the control payload, and the live physics state in hand, plus
parameter changes between steps (the headless counterpart of pressing a key).
:func:`open_headless` assembles the exact runtime that entry uses — same
declaration reset, same physics wiring, same session and model pool — and
hands it back unrun:

.. code-block:: python

    with open_headless(project_dir) as run:
        run.set_parameter("clip_command", 2)
        run.reset()
        for step in run.steps(320):
            error = metric(run.physics.data, step.frame.index)

:func:`load_motion` reads either motion layout (.npz archive or .bin folder)
for reference data; the runtime accepts both, so verification no longer has
to care which one the project ships.
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

from ._project import evict_project_modules


class StepRecord:
    """What one control step produced, snapshotted after physics advanced.

    ``action`` is the policy's raw action (the ``Signal.action()`` output),
    ``control`` the raw ctrl payload when the plan writes one directly;
    ``substep_pd`` is the plan's live substep PD view, already consumed by
    the step that produced it. Custom-controller steps carry ``None`` for
    all three — their actions go through ``Robot.apply_action`` instead.
    """

    def __init__(self, frame, action, control, substep_pd):
        self.frame = frame
        self.action = action
        self.control = control
        self.substep_pd = substep_pd


class HeadlessRun:
    """A live native runtime for one project, driven one control step at a time."""

    def __init__(self, directory, manifest, physics, session,
                 original_directory=None, original_path=None):
        self._directory = directory
        self._manifest = manifest
        self.physics = physics
        self.session = session
        self._step_index = 0
        self._last_action = None
        # The ControllerOutput of the last step (None before the first).
        self.last_output = None
        self._closed = False
        self._reset_done = False
        # The assembly chdir'd into the project; close() returns the caller to
        # where open_headless was called from, like the runner's finally block.
        self._original_directory = original_directory or os.getcwd()
        self._original_path = list(sys.path if original_path is None else original_path)

    # -- configuration -----------------------------------------------------

    @property
    def directory(self) -> Path:
        return self._directory

    @property
    def manifest(self) -> dict:
        return self._manifest

    @property
    def control_hz(self) -> int:
        return self.session._control_hz

    @property
    def physics_hz(self) -> int:
        return self.session._physics_hz

    @property
    def completed(self) -> bool:
        """Whether the declared end condition was reached (cleared by reset)."""
        return self.session.completed

    def latest_rgb_preview(self, sensor_id):
        """Last frame a controller passed to ``Sensor.preview_rgb`` as float32 (H, W, 3).

        None when nothing is overriding the camera's own frame (never submitted,
        cleared with ``None``, or reset). Kept in memory only; nothing is rendered
        or written to disk.
        """
        return self.session.latest_rgb_preview(sensor_id)

    def set_parameter(self, name, value) -> None:
        """Override a declared parameter from the next control step on."""
        import botlab_host

        botlab_host.project_state().set_parameter(name, value)

    def set_command(self, node_id, values) -> None:
        """Inject a discrete command value from the next control step on.

        The browser's CLI/AI command channel, headless: a mapped ``commands``
        node (no parameter axis — the mappings' values are the value set)
        receives ``values`` wholesale, overriding held key mappings, until the
        matching :meth:`clear_command` or the next ``set_command``. Values are
        checked against the node's mapping codes plus its resting code, like
        ``set_parameter`` range-checks a slider.
        """
        from botlab._runtime._observations import set_injected_command

        node = self._command_node(node_id)
        if len(tuple(values)) != len(node["parameterNames"]):
            raise ValueError(
                f"[botlab] Command {node_id!r} expects {len(node['parameterNames'])} "
                f"value(s), got {len(tuple(values))}"
            )
        legal = [tuple(node["rest"])] + [tuple(code) for code in node["codes"]]
        if tuple(float(value) for value in values) not in legal:
            codes = ", ".join(
                "/".join(str(int(item)) if float(item).is_integer() else str(item)
                         for item in code)
                for code in node["codes"]
            )
            expected = f"the resting code or one of {codes}" if codes else "the resting code"
            raise ValueError(
                f"[botlab] Command {node_id!r} value must be {expected}"
            )
        set_injected_command(node_id, values)

    def clear_command(self, node_id) -> None:
        """Drop one node's injection; the command falls back to its resting code."""
        from botlab._runtime._observations import clear_injected_commands

        self._command_node(node_id)
        clear_injected_commands(node_id)

    def _command_node(self, node_id) -> dict:
        """Validate one mapped commands node from the live plans and describe it."""
        plans = self.session.compiled_plans()
        if not plans:
            raise RuntimeError(
                "[botlab] command injection needs a compiled policy plan; this "
                "project runs a custom controller"
            )
        node_id = str(node_id)
        known = []
        for binding in self.session.observation_bindings():
            data = binding.get("data") or {}
            if binding["type"] != "obs-commands" or data.get("commandEncoding") != "mapped":
                continue
            known.append(binding["nodeId"])
            if binding["nodeId"] != node_id:
                continue
            names = [
                name for name in (data.get("parameterNames") or [])
                if isinstance(name, str)
            ]
            rest = [float(item) for item in (data.get("cmdMin") or [0.0])[: len(names)]]
            if len(rest) != len(names):
                rest = [0.0] * len(names)
            codes = [
                [float(item) for item in (mapping.get("values") or [])]
                for mapping in (data.get("commandMappings") or [])
                if isinstance(mapping, dict)
            ]
            return {"parameterNames": names, "rest": rest, "codes": codes}
        known_text = ", ".join(known) or "(none declared)"
        raise ValueError(
            f"[botlab] Command node {node_id!r} is not a mapped commands node "
            f"of this project: {known_text}"
        )

    # -- driving ------------------------------------------------------------

    def reset(self) -> None:
        """Reset like the runner does before its first step.

        Called automatically before the first :meth:`step` when skipped;
        call it directly to re-run a rollout. Parameter overrides and command
        injections survive, like a browser refresh keeps slider positions.
        """
        self.session.reset_for_run()
        self._step_index = 0
        self._last_action = None
        self._reset_done = True

    def step(self) -> StepRecord:
        """Advance exactly one control step and return what it produced."""
        if self._closed:
            raise RuntimeError("headless run is closed")
        if not self._reset_done:
            self.reset()
        session = self.session
        if session.compiled_plans():
            import numpy as np

            # One plan or a controller group: the action is an array, or one
            # array per robot for a group.
            result = session.step_native(self._step_index, self._last_action)
            self._last_action = result.action
            control = None if result.control is None else np.array(result.control, dtype=np.float32)
            self._step_index += 1
            record = StepRecord(result.frame, result.action, control, result.substep_pd)
        elif session._step_callback is not None:
            frame = session.custom_step(self._step_index)
            self._step_index += 1
            record = StepRecord(frame, None, None, None)
        else:
            raise RuntimeError(
                "headless run has no controller; the project's main.py never called "
                "Simulation.run()"
            )
        # The same step as ControllerOutput (telemetry, scene events, the
        # buffers as the physics owner applied them); its buffers are the
        # live ones of the step just run.
        self.last_output = session.last_output
        return record

    def steps(self, count, on_step=None) -> list[StepRecord]:
        """Run up to ``count`` control steps, stopping on completion or if physics asks."""
        records = []
        for _ in range(count):
            if self.completed:
                break
            record = self.step()
            records.append(record)
            if on_step is not None:
                on_step(record)
            if self.physics.should_stop():
                break
        return records

    # -- assets ---------------------------------------------------------------

    def load_motion(self, source) -> dict:
        """Read a motion asset resolving relative sources against the project
        directory — works regardless of the caller's CWD."""
        return load_motion(source, project=self._directory)

    # -- teardown ------------------------------------------------------------

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        import botlab_host

        botlab_host.set_runtime_session(None)
        try:
            self.session.close()
        finally:
            # Drop this run's cached ONNX sessions: the pool is keyed by
            # resource id (not file contents), so leaving them behind would
            # make the next open_headless silently re-run this project's
            # models — even for the same resource id re-exported on disk.
            try:
                from botlab._runtime._processors._model import shared_session_pool

                shared_session_pool().clear()
            except Exception as error:
                # Teardown must still evict modules and restore cwd/sys.path,
                # so report the failure instead of raising from `finally`
                # (which would also mask a session.close() error).
                warnings.warn(f"botlab: ONNX session pool cleanup failed: {error!r}", stacklevel=2)
            # Evict the project's modules so the next open_headless (another
            # project, or this one again) re-imports controller.py and its
            # declarations run against the fresh session.
            evict_project_modules(self._directory)
            os.chdir(self._original_directory)
            sys.path[:] = self._original_path

    def __enter__(self) -> HeadlessRun:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def open_headless(directory) -> HeadlessRun:
    """Assemble the ``botlab-run`` runtime for a project without running it.

    Requires the runtime extras (numpy, mujoco, onnxruntime); the error names
    what is missing. The returned run owns the process-global declaration and
    runtime state — close it (or use it as a context manager) before opening
    another.
    """
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"project directory not found: {directory}")

    import botlab_host

    from botlab._runtime._host_runtime import LocalRuntimeSession, PooledModelRuntime
    from botlab._runtime.run import (
        _build_physics,
        _declare_project,
        _require_runtime,
        _resolve_source,
    )

    from ._control_plan import load_control_plan

    _require_runtime()
    original_directory = os.getcwd()
    original_path = list(sys.path)
    session = None
    try:
        plan = load_control_plan(directory)
        if plan is None:
            # A previous source project may have cached a controller import.
            evict_project_modules(directory)
            state = _declare_project(str(directory))
        else:
            state = botlab_host.project_state()
        manifest = state.manifest(original=True)

        def resolve(item):
            return _resolve_source(str(directory), item)

        physics = _build_physics(state, str(directory), resolve)
        session = LocalRuntimeSession(
            physics,
            models=PooledModelRuntime(path_resolver=resolve),
            control_hz=manifest["control_hz"],
            physics_hz=manifest["physics_hz"],
            path_resolver=resolve,
            preset_resolutions=state._session().preset_resolutions,
            project_directory=directory,
        )
        botlab_host.set_runtime_session(session)

        if plan is None:
            import runpy

            runpy.run_path(str(directory / "main.py"), run_name="__main__")
        else:
            session.registerPolicyController(plan)
        return HeadlessRun(
            directory, manifest, physics, session,
            original_directory=original_directory, original_path=original_path,
        )
    except BaseException:
        if session is not None:
            botlab_host.set_runtime_session(None)
            try:
                session.close()
            except Exception as cleanup_error:
                # The original error keeps propagating; surface the cleanup one.
                warnings.warn(
                    f"botlab: session cleanup after failed open_headless also failed: {cleanup_error!r}",
                    stacklevel=2,
                )
        os.chdir(original_directory)
        sys.path[:] = original_path
        raise


def load_motion(source, project=None) -> dict:
    """Read a motion asset in either layout: a ``.npz`` archive or a ``.bin``
    folder. Returns the motion data dict the runtime's ``Motion.load()``
    produces (frame/body/dof counts, fps, flat float32 channel buffers, and
    ``joint_names``/``body_names`` when the format declares them).

    Relative sources resolve against ``project`` (a project directory)
    first, then the CWD; pass ``project`` when calling outside a live run —
    :meth:`HeadlessRun.load_motion` forwards it for you.
    """
    from botlab._runtime._motion import (
        MOTION_REQUIRED_FILES,
        load_motion_directory,
        load_motion_npz,
    )

    from ._errors import BotLabError

    raw = Path(source)
    if raw.is_absolute():
        candidates = [raw]
    elif project is not None:
        candidates = [Path(project) / raw, raw]
    else:
        candidates = [raw]
    existing = [candidate for candidate in candidates if candidate.exists()]
    if not existing:
        tried = ", ".join(str(candidate) for candidate in candidates)
        raise BotLabError(
            f'[botlab] motion source "{source}" was not found (tried: {tried})'
        )
    path = existing[0]
    if path.is_dir():
        missing = [name for name in MOTION_REQUIRED_FILES if not (path / name).is_file()]
        if missing:
            raise BotLabError(
                f"[botlab] motion folder {path} is missing required file(s): "
                f"{', '.join(missing)}. Motions ship either as a single .npz "
                "archive (source ending in .npz) or as a folder with the "
                f"required .bin files ({', '.join(MOTION_REQUIRED_FILES)})."
            )
        return load_motion_directory(path, str(path))
    if path.suffix.lower() == ".npz":
        return load_motion_npz(path.read_bytes(), str(path))
    raise BotLabError(
        f'[botlab] motion source "{source}" must be an NPZ file or motion folder'
    )
