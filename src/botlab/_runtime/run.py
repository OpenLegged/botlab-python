"""Internal native runner behind ``botlab run`` and ``botlab run --headless``.

Wires the third host state before the project's own ``main.py`` executes:
compile declarations, build native MuJoCo physics from the primary robot
resource, install the local runtime session (display on when
``BOTLAB_DISPLAY=1``), then run ``main.py`` — its ``Simulation.run(...)``
registers the controller into the session — and finally drive the control
loop. ``BOTLAB_STEPS`` caps control steps (headless runs and tests);
without it the loop runs until the physics adapter stops it or Ctrl+C
(exit 130). ``BOTLAB_REPORT=<path>`` (or ``--report PATH``) writes the
machine-readable run report (see ``_report.py``) on completion, error and
interrupt alike. ``BOTLAB_RESULTS_DIR`` sends ``Simulation.write_result``'s
output to another directory: ``botlab run --native`` sets it to the real
project when this runner works on a scratch copy of it (after the editor's
Run).
"""

import os
import runpy
import signal
import sys
import threading
import time

_USAGE = """usage: botlab run <project directory> [--headless] [--report PATH]

Run a BotLab project (controller.py + main.py) with native MuJoCo and ONNX
Runtime: the runner behind `botlab run --native` and `botlab run --headless`.

environment:
  BOTLAB_STEPS=<n>          stop after n control steps (default: run until stopped)
  BOTLAB_REPORT=<path>      write the JSON run report to <path> (--report is the same;
                            a relative path resolves against the caller's directory)
  BOTLAB_REPORT_IO=1        also record every model input/output and the policy
                            action into <report stem>.io.npz (needs BOTLAB_REPORT)
  BOTLAB_DISPLAY=1          stream state to a loopback WebSocket viewer
  BOTLAB_DISPLAY_PORT=<p>   port for that viewer stream
  BOTLAB_RESULTS_DIR=<dir>  where Simulation.write_result writes (default: the project)
  BOTLAB_LOOP_SECONDS=<s>   replay the run every s seconds (<0: at the motion's length)"""


def _require_runtime():
    from ._deps import probe_runtime_deps, require_runtime_deps

    probe = probe_runtime_deps()
    require_runtime_deps(probe.available, probe.missing)


def _follow_parent(poll_seconds: float = 0.5) -> None:
    """Under ``botlab run --native`` the CLI owns this runner and interrupts it
    on Ctrl+C. A CLI that dies without the chance (SIGKILL) would leave the
    runner holding its display socket: a daemon thread notices the parent is
    gone and interrupts the main thread the way Ctrl+C would. POSIX only:
    ``os.getppid()`` on Windows keeps the creator's pid after it has exited,
    so a CLI ended outright there leaves its runner running."""
    parent = os.getppid()

    def watch():
        while os.getppid() == parent:
            time.sleep(poll_seconds)
        os.kill(os.getpid(), signal.SIGINT)

    threading.Thread(target=watch, name="botlab-parent-watch", daemon=True).start()


def _parse_args(argv):
    if len(argv) == 2 and argv[1] in ("-h", "--help"):
        print(_USAGE)
        raise SystemExit(0)
    if len(argv) < 2:
        print("usage: botlab run <project directory> [--headless] [--report PATH]",
              file=sys.stderr)
        raise SystemExit(2)
    positional = []
    report = None
    index = 1
    while index < len(argv):
        arg = argv[index]
        if arg == "--report":
            if index + 1 >= len(argv):
                print("[botlab.run] --report needs a path", file=sys.stderr)
                raise SystemExit(2)
            report = argv[index + 1]
            index += 2
            continue
        if arg == "--headless":
            index += 1
            continue
        positional.append(arg)
        index += 1
    if len(positional) != 1:
        print("usage: botlab run <project directory> [--headless] [--report PATH]",
              file=sys.stderr)
        raise SystemExit(2)
    directory = os.path.abspath(positional[0])
    if not os.path.isdir(directory):
        print(f"[botlab.run] project directory not found: {directory}", file=sys.stderr)
        raise SystemExit(2)
    for required in ("controller.py", "main.py"):
        if not os.path.isfile(os.path.join(directory, required)):
            print(
                f"[botlab.run] {directory} is not a BotLab project (no {required})",
                file=sys.stderr,
            )
            raise SystemExit(2)
    return directory, report


def _report_request(environ, directory, requested_path):
    """The run report requested through ``--report PATH`` / ``BOTLAB_REPORT``,
    validated before anything runs; a request that cannot be honored exits 2."""
    from ._report import ReportConfigError, report_from_environ

    try:
        return report_from_environ(environ, os.getcwd(), directory, requested_path)
    except ReportConfigError as error:
        print(f"[botlab.run] {error}", file=sys.stderr)
        raise SystemExit(2) from None


def _declare_project(directory):
    """Import controller.py only: declarations land in botlab_host state.

    main.py runs later, with the session installed, so its Simulation.run
    registers into the local runtime; importing controller once here means
    main.py's own import finds it cached and no resource is declared twice.
    """
    import importlib

    import botlab_host

    sys.path.insert(0, directory)
    os.chdir(directory)
    botlab_host.project_state().reset(directory)
    importlib.import_module("controller")
    return botlab_host.project_state()


def _resolve_source(directory, source):
    """Template-relative first, then the shared assets root (public/…).

    BotLab templates reference shared model trees (public/models/…) with
    paths that only resolve from the assets root; local projects keep
    everything inside their directory.
    """
    candidates = [
        source if os.path.isabs(source) else os.path.join(directory, source),
    ]
    if not os.path.isabs(source):
        assets_root = os.path.dirname(os.path.dirname(directory))
        candidates.append(os.path.join(assets_root, source))
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    raise RuntimeError(
        f"[botlab.run] robot model source \"{source}\" was not found under "
        f"{directory} or the shared assets root"
    )


def _robots(state):
    resources = [item for item in state.manifest()["resources"] if item["kind"] == "robot"]
    if not resources:
        raise RuntimeError(
            "[botlab.run] the project declares no robot resource; nothing to simulate"
        )
    return resources


def _robot_format(path):
    lower = str(path).lower()
    if lower.endswith(".mjb"):
        return "mjb"
    if lower.endswith(".urdf"):
        return "urdf"
    return "xml"


def _adapt_mjcf_schema(documents, mujoco_module):
    """Translate equivalent MJCF attributes in staged XML for older MuJoCo."""
    if not hasattr(mujoco_module.MjModel, "light_directional"):
        return
    # The light and texture schemas changed independently. Only convert
    # supported roles, leaving unknown elements for MuJoCo to diagnose.
    schema = set(mujoco_module.mj_printSchema(False, False).split())
    roles = {"rgb", "occlusion", "roughness", "metallic", "normal", "opacity",
             "emissive", "rgba", "orm"}
    if not hasattr(mujoco_module, "mjtMeshInertia") and "shellinertia" in schema:
        # Older MuJoCo sets shell inertia on each referencing geom.
        references = {}
        for document in documents:
            for geom in document.iter("geom"):
                if geom.get("mesh"):
                    references.setdefault(geom.get("mesh"), []).append(geom)
        for document in documents:
            for mesh in document.iter("mesh"):
                geoms = references.get(mesh.get("name"))
                if (mesh.get("inertia") == "shell" and geoms
                        and all("shellinertia" not in g.attrib for g in geoms)):
                    del mesh.attrib["inertia"]
                    for geom in geoms:
                        geom.set("shellinertia", "true")
    for document in documents:
        for light in document.iter("light"):
            if light.get("type") in ("directional", "spot") and "directional" not in light.attrib:
                directional = light.attrib.pop("type") == "directional"
                light.set("directional", "true" if directional else "false")
        if "layer" not in schema and "rgb" in schema:
            for material in document.iter("material"):
                for layer in material.findall("layer"):
                    if layer.get("role") in roles:
                        layer.tag = layer.attrib.pop("role")


def _load_model_with_transform(source, transform, mujoco_module, entry_transform=None, *, root=None):
    """Stage only the model dependency closure, preserving sibling directories."""
    import os
    import tempfile
    import xml.etree.ElementTree as ET
    from pathlib import Path

    from .._mjcf import mjcf_dependencies

    source = Path(os.path.abspath(source))
    documents, assets = mjcf_dependencies(
        source, root=root, transform=transform, entry_transform=entry_transform,
        model_transform=lambda docs: _adapt_mjcf_schema(docs, mujoco_module),
    )
    common = Path(os.path.commonpath([str(path.parent) for path in set(documents) | assets]))
    with tempfile.TemporaryDirectory(prefix="botlab-model-") as temporary:
        root = Path(temporary)
        for path, document in documents.items():
            target = root / path.relative_to(common)
            target.parent.mkdir(parents=True, exist_ok=True)
            ET.ElementTree(document).write(target, encoding="utf-8")
        for path in assets - set(documents):
            target = root / path.relative_to(common)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(path)
        return mujoco_module.MjModel.from_xml_path(str(root / source.relative_to(common)))


def _assert_observation_bodies(state, model, mujoco_module):
    """declared observation bodies must exist in the composed model.

    The browser bridge does this at registration with the same message; the
    native runner composes robots only and never merges ``Scene`` MJCF into the
    model, so a body that lives in a scene resource is missing here by design.
    """
    observation = state.manifest().get("observation")
    if observation is None:
        return
    for body in observation["worldBodies"]:
        if mujoco_module.mj_name2id(model, mujoco_module.mjtObj.mjOBJ_BODY, body) < 0:
            raise RuntimeError(
                f'[botlab.run] observation body "{body}" was not found in the composed '
                "scene; the native runner composes robots only and does not merge "
                "Scene resources — run the project in the browser runtime for "
                "scene bodies"
            )


def _build_physics(state, directory, path_resolver):
    import mujoco

    from ._compose import compose_entry_xml, load_extra_robot
    from ._physics import MujocoPhysics
    from ._physics_xml import inject_auto_actuators

    robots = _robots(state)
    primary = robots[0]
    primary_config = primary.get("config") or {}
    source = _resolve_source(directory, primary["source"])

    extras = []
    if len(robots) > 1:
        if _robot_format(source) != "xml":
            raise RuntimeError(
                f'[botlab.run] robot "{primary["id"]}" is not MJCF; '
                "composed projects require MJCF for every robot"
            )
        for index, robot in enumerate(robots[1:], start=1):
            extra_source = _resolve_source(directory, robot["source"])
            if _robot_format(extra_source) != "xml":
                raise RuntimeError(
                    f'[botlab.run] extra robot "{robot["id"]}" uses '
                    f'{_robot_format(extra_source).upper()}; composed robots require MJCF'
                )
            extras.append(
                load_extra_robot(
                    extra_source,
                    f"r{index}_",
                    (robot.get("config") or {}).get("autoActuators"),
                    label=robot["id"],
                )
            )

    auto_actuators = primary_config.get("autoActuators")

    def entry_transform(xml):
        return compose_entry_xml(xml, extras)

    model = _load_model_with_transform(
        source,
        lambda xml: inject_auto_actuators(xml, auto_actuators, label=source),
        mujoco,
        entry_transform=entry_transform if extras else None,
    )
    _assert_observation_bodies(state, model, mujoco)
    # 物理步长以 project(physics_hz=…) 为准（浏览器 worker 同此契约）；XML 里
    # 显式声明了不同 timestep 是配置冲突，明确报错而不是跑错速度。
    physics_hz = state.manifest()["physics_hz"]
    target_timestep = 1.0 / physics_hz
    current_timestep = float(model.opt.timestep)
    if abs(current_timestep - target_timestep) > 1e-12:
        if abs(current_timestep - 0.002) > 1e-12:
            raise RuntimeError(
                f"[botlab.run] the model declares timestep={current_timestep} but "
                f"project physics_hz={physics_hz} implies {target_timestep}; "
                "align the MJCF <option> or the project declaration"
            )
        # The asset keeps MuJoCo's default: physics_hz owns the substep (the
        # browser worker's runtimeTimestep contract), but the override is said.
        print(
            f"[botlab.run] warning: asset timestep {current_timestep} was overridden "
            f"by physics_hz={physics_hz} ({target_timestep})",
            file=sys.stderr,
        )
        model.opt.timestep = target_timestep
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    manifest_resources = state.manifest()["resources"]
    if not extras:
        return MujocoPhysics(
            model,
            data,
            mujoco,
            resources=manifest_resources,
            path_resolver=path_resolver,
            initial_qpos=primary_config.get("initialQpos"),
            initial_qvel=primary_config.get("initialQvel"),
        )
    robot_states = [
        {
            **(robot.get("config") or {}),
            "robotId": robot["id"],
            "namespace": "" if index == 0 else f"r{index}_",
        }
        for index, robot in enumerate(robots)
    ]
    return MujocoPhysics(
        model,
        data,
        mujoco,
        resources=manifest_resources,
        path_resolver=path_resolver,
        robot_states=robot_states,
    )


def _display_port(environ):
    raw = environ.get("BOTLAB_DISPLAY_PORT")
    if raw is None or raw.strip() == "":
        return None
    text = raw.strip()
    if not text.isascii() or not text.isdecimal():
        raise RuntimeError(
            "[botlab.run] BOTLAB_DISPLAY_PORT must be an integer from 1 to 65535"
        )
    port = int(text)
    if port < 1 or port > 65535:
        raise RuntimeError(
            "[botlab.run] BOTLAB_DISPLAY_PORT must be an integer from 1 to 65535"
        )
    return port


def _attach_failure(primary_error, message):
    # Exception notes arrived in Python 3.11; on 3.10 the message is printed
    # instead of being lost with the traceback.
    if hasattr(primary_error, "add_note"):
        primary_error.add_note(message)
    else:
        print(message, file=sys.stderr)


def _write_report(report, *, failure, interrupted, steps_requested, session):
    if failure is not None:
        outcome = "error"
    elif interrupted:
        outcome = "interrupted"
    else:
        outcome = "completed"
    report.write(
        outcome=outcome,
        steps_requested=steps_requested,
        steps_completed=0 if session is None else session.steps_completed,
        error=failure,
        error_step=None if session is None else session.current_step,
    )
    written = report.path if report.io_path is None else f"{report.path} (+ {report.io_path})"
    print(f"[botlab.run] report written: {written}", file=sys.stderr)


def main(argv=None):
    args = list(sys.argv if argv is None else argv)
    directory, report_path = _parse_args(args)
    report = _report_request(os.environ, directory, report_path)
    original_directory = os.getcwd()
    original_path = list(sys.path)
    display = None
    session = None
    botlab_host = None
    primary_error = None
    interrupted = False
    sigint_handler = None
    max_steps = None
    try:
        steps_env = os.environ.get("BOTLAB_STEPS", "").strip()
        max_steps = int(steps_env) if steps_env else None
        _require_runtime()
        state = _declare_project(directory)
        manifest = state.manifest()
        if report is not None:
            report.set_project(manifest)
        def resolve(resource_source):
            return _resolve_source(directory, resource_source)
        physics = _build_physics(state, directory, resolve)
        if report is not None:
            report.set_base(physics.floating_base())
            robots = [
                str(item["id"]) for item in manifest["resources"] if item["kind"] == "robot"
            ]
            if len(robots) > 1:
                report.set_robots(
                    {robot_id: physics.floating_base(robot_id) for robot_id in robots}
                )

        if os.environ.get("BOTLAB_DISPLAY", "").strip() not in ("", "0"):
            from ._display import DisplayServer

            _follow_parent()
            display = DisplayServer(
                metadata={
                    "project": manifest["name"],
                    "controlHz": manifest["control_hz"],
                    "physicsHz": manifest["physics_hz"],
                    "qposDim": int(physics.data.qpos.shape[0]),
                    "qvelDim": int(physics.data.qvel.shape[0]),
                },
                port=_display_port(os.environ),
            )
            display.start()
            # Python 3.8 buffers stderr when NativeRunner reads it through a pipe.
            print(
                f"[botlab.run] display ready: {display.url}",
                file=sys.stderr,
                flush=True,
            )

        import botlab_host as active_host

        from ._host_runtime import LocalRuntimeSession, PooledModelRuntime

        botlab_host = active_host
        session = LocalRuntimeSession(
            physics,
            display=display,
            models=PooledModelRuntime(path_resolver=resolve),
            control_hz=manifest["control_hz"],
            physics_hz=manifest["physics_hz"],
            path_resolver=resolve,
            preset_resolutions=state._session().preset_resolutions,
            project_directory=os.environ.get("BOTLAB_RESULTS_DIR") or directory,
            report=report,
        )
        botlab_host.set_runtime_session(session)

        runpy.run_path(os.path.join(directory, "main.py"), run_name="__main__")

        completed = session.run(max_steps)
        print(f"[botlab.run] completed {completed} control steps", file=sys.stderr)
        return 0
    except KeyboardInterrupt:
        # Handled here, not only under ``__main__``, so the report is written
        # and a caller of main() sees the same exit code as the shell.
        # Cleanup and the report must not be cut short by a second SIGINT:
        # ``botlab run`` forwards one right after the terminal delivers its own.
        interrupted = True
        if threading.current_thread() is threading.main_thread():
            sigint_handler = signal.signal(signal.SIGINT, signal.SIG_IGN)
        print("[botlab.run] interrupted", file=sys.stderr)
        return 130
    except BaseException as error:
        primary_error = error
        raise
    finally:
        try:
            cleanup_errors = []
            if botlab_host is not None:
                botlab_host.set_runtime_session(None)
            try:
                if session is not None:
                    try:
                        session.close()
                    except Exception as error:
                        cleanup_errors.append(error)
                if display is not None:
                    try:
                        display.stop()
                    except Exception as error:
                        cleanup_errors.append(error)
            finally:
                os.chdir(original_directory)
                sys.path[:] = original_path
            failure = primary_error
            if cleanup_errors:
                message = "[botlab.run] cleanup failed: " + "; ".join(
                    str(error) for error in cleanup_errors
                )
                if primary_error is not None:
                    _attach_failure(primary_error, message)
                elif interrupted:
                    print(message, file=sys.stderr)
                elif len(cleanup_errors) == 1:
                    failure = cleanup_errors[0]
                else:
                    failure = RuntimeError(message)
            if report is not None:
                try:
                    _write_report(
                        report,
                        failure=failure,
                        interrupted=interrupted,
                        steps_requested=max_steps,
                        session=session,
                    )
                except Exception as error:
                    message = f"[botlab.run] writing the run report failed: {error}"
                    if failure is not None:
                        _attach_failure(failure, message)
                    elif interrupted:
                        print(message, file=sys.stderr)
                    else:
                        raise
            if failure is not None and failure is not primary_error:
                raise failure
        finally:
            if sigint_handler is not None:
                signal.signal(signal.SIGINT, sigint_handler)


if __name__ == "__main__":
    raise SystemExit(main())
