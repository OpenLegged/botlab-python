"""The ``botlab`` command line interface.

- ``botlab run [PROJECT_DIR]`` — run the project in the browser: the CLI
  opens the complete BotLab editor — the same web UI as the platform, with the
  project tree, editor, Console/Watch/Metrics panels — and the browser
  executes the project from the live sources and assets of the directory, so
  edits land on reload. No zip file is written. The editor is the BotLab web
  page by default — ``https://botlab.enkeebot.com``, or ``--web-url <page>`` /
  ``BOTLAB_WEB_URL`` for another one, ``--web`` for the default — bridged to
  a local server: nothing is downloaded and the cached browser runtime
  (``botlab ui``) is not consulted. ``--local-ui`` serves that cached runtime
  from this machine instead (``--hil`` always does). ``--native`` executes
  the project locally instead (local MuJoCo +
  ONNX Runtime, needs the ``runtime`` extra): the same editor opens in
  presentation mode and drives the native process — parameters, reset,
  play/pause and input all work, physics and inference just run in CPython.
  ``--headless`` runs natively without a browser or HTTP server.
- ``botlab build [PROJECT_DIR]`` — write ``project.botlab.zip`` locally (no
  server, no upload): the project archive, the same ``botlab-project`` v1
  container the BotLab editor saves and uploads — sources and assets, no
  compiled plan. ``--site <dir>`` assembles a self-contained static site
  instead (push the directory to GitHub Pages and the demo runs from any
  sub-path) around the ``release.zip`` only the embed needs: the project
  archive plus its ``compiled.json``. Publishing does not depend on compiling:
  a project with no compiled plan (``Signal.action(modify=...)``, a ``compute()``
  node, a custom ``Controller``) still gets its archive; ``--site`` refuses it.
- ``botlab validate`` / ``botlab ui`` / ``botlab docs`` — packaging dry-run,
  the browser runtime cache tools, and the bundled docs location.

``run`` (except ``--headless``) and ``build`` mint the project identity
(``botlab.identity.json``, the file the editor mints when it installs a
workspace and every package carries) into the project directory when it is
missing; ``validate`` and ``--headless`` never write.

Any standard two-file BotLab project works; nothing here knows about a specific
robot or policy.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

from . import __version__
from ._browser_runtime import (
    browser_runtime_cache_dir,
    browser_runtime_cache_valid,
    ensure_browser_runtime,
    export_browser_runtime,
    fetch_browser_runtime,
)
from ._compat import is_relative_to
from ._errors import BotLabError
from ._native import require_native_runtime, run_native
from ._project import ensure_project_identity, load_project
from ._release import PROJECT_ARCHIVE_ENTRY, create_project_archive, create_release_zip
from ._server import DEFAULT_BOTLAB_WEB_URL, normalize_web_url, resolve_editor_target, serve_project


def _print_project_summary(project) -> None:
    summary = ", ".join(
        f"{resource['kind']}:{resource['id']}" for resource in project.manifest["resources"]
    )
    print(f"[botlab] project {project.manifest['project']['name']!r} — {summary}")
    if project.compiled_plan is not None:
        print(
            f"[botlab] plan: {len(project.compiled_plan['nodes'])} nodes, "
            f"{len(project.compiled_plan['edges'])} edges (compiled, no Python at runtime)"
        )
    else:
        print(
            "[botlab] plan: Signal.action(modify=...), a compute() node or a custom "
            "Controller.step() keeps the project in Python — the editor runs it in Pyodide, "
            "`--native` locally; the project archive is written all the same, only a site is out"
        )


def _set_verbose(args: argparse.Namespace) -> None:
    import os

    if getattr(args, "verbose", False):
        os.environ["BOTLAB_VERBOSE"] = "1"


def _requested_web_url(args: argparse.Namespace) -> str:
    """The BotLab web page a bridged ``run`` opens: ``--web-url``, else the
    default page — ``BOTLAB_WEB_URL``, or ``DEFAULT_BOTLAB_WEB_URL``
    (``--web`` spells that default out). Only asked of a bridged run:
    ``--local-ui`` and ``--hil`` serve the cached runtime instead."""
    if args.web_url:
        return args.web_url
    return os.environ.get("BOTLAB_WEB_URL") or DEFAULT_BOTLAB_WEB_URL


def _cmd_run(args: argparse.Namespace) -> int:
    _set_verbose(args)
    project_dir = Path(args.project_dir or ".").resolve()
    target = getattr(args, "hil", None)
    if target is not None and (args.native or args.headless):
        raise BotLabError("--hil requires the standard live browser run.")
    args.host = args.host or "127.0.0.1"
    loopback = args.host in ("127.0.0.1", "localhost")
    if target is not None and not loopback:
        raise BotLabError("HIL requires --host 127.0.0.1 or localhost.")
    if args.native and not loopback:
        raise BotLabError(
            "--native requires --host 127.0.0.1 or localhost: the browser drives the "
            "runner over a loopback-only socket."
        )
    # The mode-specific checks above win for --hil runs; this one covers the
    # standard paths, before the project is loaded.
    if not (args.headless or args.native) and args.report:
        raise BotLabError("--report only applies to native runs, not the editor debug loop.")
    if args.headless:
        # No editor opens, so none of the editor options apply — and the web
        # page (BOTLAB_WEB_URL included) and the --host are never looked at.
        if args.local_ui or args.web or args.web_url:
            raise BotLabError("--headless opens no editor: --local-ui, --web and --web-url do not apply.")
        from ._runtime.run import main as run_headless

        argv = ["botlab run --headless", str(project_dir)]
        if args.report:
            argv += ["--report", args.report]
        try:
            return run_headless(argv)
        except KeyboardInterrupt:
            print("[botlab.run] interrupted", file=sys.stderr)
            return 130

    # Where the editor comes from: the BotLab web page through the local
    # bridge (the default) or the cached runtime. Checked before the project
    # is loaded, like the other option conflicts.
    if args.local_ui and (args.web or args.web_url):
        raise BotLabError("--local-ui cannot be combined with --web or --web-url.")
    if target is not None and (args.web or args.web_url):
        raise BotLabError(
            "--hil needs the local editor UI: drop --web / --web-url (--hil serves the "
            "cached runtime by itself; --local-ui only spells that out)."
        )
    # `--hil` is the local UI's toolbar: like --local-ui it serves the cached
    # runtime, whatever BOTLAB_WEB_URL names. Every other run opens the web
    # page — the default, cached runtime or not (resolve_editor_target).
    local_ui = args.local_ui or target is not None
    web_url = None if local_ui else _requested_web_url(args)
    if web_url is not None:
        # Refused here, before the project's identity is minted or anything is served.
        web_url, _origin = normalize_web_url(web_url)
        if not loopback:
            raise BotLabError(
                "The local bridge requires --host 127.0.0.1 or localhost: the BotLab web "
                "page reaches this server on loopback only. To serve the cached runtime "
                "on the LAN instead, pass --local-ui."
            )

    # The editor mints the project identity when it installs a workspace; the
    # CLI does the same before the project is loaded, so the sources it serves
    # (and the HIL host compares against the browser's) carry the same file.
    ensure_project_identity(project_dir)
    project = load_project(project_dir)
    if os.environ.get("BOTLAB_VERBOSE"):
        _print_project_summary(project)

    if args.native:
        # Native execution: physics and inference run in a local CPython
        # subprocess; the editor in presentation mode drives it over the
        # loopback display socket. The editor is the web page through the
        # bridge (the default) or, with --local-ui, the cached runtime this
        # process serves — resolved here, before the native flow starts.
        require_native_runtime()
        return run_native(
            project,
            project_dir,
            host=args.host,
            port=args.port,
            open_browser=not args.no_browser,
            report_path=args.report,
            ui_dir=ensure_browser_runtime() if args.local_ui else None,
            web_url=web_url,
        )

    # Default: the browser editor debug loop (the full web UI). The editor
    # itself executes the project (MuJoCo WASM + ONNX Runtime Web); this
    # server only feeds it sources and assets so edits land on reload —
    # from its own directory, or to the BotLab web page through the bridge.
    # `--browser` spells the default out explicitly.
    from .hil import HilHost

    runtime, web_url = resolve_editor_target(
        web_url=web_url,
        local_ui=local_ui,
        ensure_runtime=ensure_browser_runtime,
    )
    if target is not None:
        import json

        try:
            capability = json.loads((runtime / "botlab-capabilities.json").read_text())
        except (OSError, ValueError):
            capability = {}
        from .hil.protocol import VERSION

        version = capability.get("hilProtocol") if isinstance(capability, dict) else None
        if type(version) is not int or version != VERSION:
            raise BotLabError(f"The cached browser runtime does not support HIL v{VERSION}. Install a matching runtime with `botlab ui fetch --archive <path>`.")
    try:
        # HIL is the local UI's toolbar; a bridged web page has none (the
        # server refuses the combination outright).
        hil = (
            HilHost(project_dir, selected_target=target)
            if web_url is None and args.host in ("127.0.0.1", "localhost")
            else None
        )
    except ValueError as error:
        raise BotLabError(str(error)) from error
    serve_project(
        project_dir,
        args.host,
        args.port,
        open_browser=not args.no_browser,
        ui_dir=runtime,
        web_url=web_url,
        hil=hil,
    )
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    """Write the project archive (``project.botlab.zip``) locally, no upload.

    ``--site`` additionally assembles the static site around the site's own
    ``release.zip``. ``--control-plan`` emits the same static manifest and
    graph for a runtime. Like the editor's save, the archive carries
    the project identity file; it is minted here when the project has none.
    """
    project_dir = Path(args.project_dir or ".").resolve()
    ensure_project_identity(project_dir)
    project = load_project(project_dir)
    package = create_project_archive(project)
    if args.control_plan:
        from ._control_plan import export_control_plan
        from ._project import PLAN_FILE

        target = Path(args.control_plan).expanduser().resolve()
        if is_relative_to(target, project_dir) and target != project_dir / PLAN_FILE:
            raise BotLabError(f"Inside a project the control plan must be written to {PLAN_FILE}")
        if args.out and Path(args.out).resolve() == target:
            raise BotLabError("--out and --control-plan require different paths")
        payload = export_control_plan(project)
        target.write_bytes(payload)
        print(f"[botlab] wrote {target} ({len(payload)} bytes)")
        if not args.out and not args.site:
            return 0
    if args.site:
        from ._site import build_site_directory

        stats = build_site_directory(create_release_zip(project), Path(args.site).resolve())
        print(
            f"[botlab] wrote {stats['out_dir']} ({stats['files']} files, "
            f"{stats['total_bytes']} bytes) for project {stats['project']!r}"
        )
        print("[botlab] serve the directory as-is (e.g. push it to GitHub Pages)")
        if not args.out:
            return 0
    output = Path(args.out).resolve() if args.out else project_dir / PROJECT_ARCHIVE_ENTRY
    if output.parent != project_dir and not output.parent.exists():
        raise BotLabError(f"output directory does not exist: {output.parent}")
    output.write_bytes(package)
    print(f"[botlab] wrote {output} ({len(package)} bytes)")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    project = load_project(Path(args.project_dir or ".").resolve())
    package = create_project_archive(project)
    print(f"OK: {project.manifest['project']['name']} — project archive would be {len(package)} bytes")
    return 0


def _botlab_checkout(args: argparse.Namespace) -> Path:
    raw = args.botlab or os.environ.get("BOTLAB_REPO")
    if not raw:
        raise BotLabError(
            f"`botlab ui {args.action}` needs a BotLab checkout: pass --botlab <path> "
            "or set BOTLAB_REPO."
        )
    return Path(raw).expanduser().resolve()


def _cmd_ui(args: argparse.Namespace) -> int:
    if args.action == "status":
        target = browser_runtime_cache_dir()
        print(f"browser runtime cache: {target}")
        print(f"installed: {browser_runtime_cache_valid(target)}")
        return 0
    if args.action == "sync":
        # A BotLab checkout's `dist/` into the version cache in one step: the
        # same archive `ui export` writes and `ui fetch --archive` installs.
        checkout = _botlab_checkout(args)
        cache_root = browser_runtime_cache_dir().parent
        cache_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".sync-", dir=cache_root) as temporary:
            archive = Path(temporary) / f"botlab-browser-runtime-{__version__}.zip"
            exported = export_browser_runtime(checkout, archive)
            runtime = fetch_browser_runtime(archive=archive)
        print(f"cached browser runtime ({exported} files) at {runtime}")
        return 0
    if args.action == "export":
        if not args.out:
            raise BotLabError("`botlab ui export` requires --out <archive.zip>.")
        archive = Path(args.out).expanduser().resolve()
        exported = export_browser_runtime(_botlab_checkout(args), archive)
        print(f"exported {exported} browser runtime files to {archive}")
        return 0
    if args.action == "fetch":
        if args.archive and args.url:
            raise BotLabError("Use only one of --archive and --url.")
        runtime = fetch_browser_runtime(
            archive=Path(args.archive).expanduser().resolve() if args.archive else None,
            url=args.url,
        )
        print(f"installed browser runtime at {runtime}")
        return 0
    raise BotLabError(f"unknown ui subcommand {args.action!r}")


def _cmd_docs(args: argparse.Namespace) -> int:
    """Print where the bundled docs live, for humans and AI coding agents."""
    package_dir = Path(__file__).resolve().parent
    # Editable checkouts keep the docs at the repo root (src/botlab/../docs);
    # wheels carry them inside the package (botlab/docs).
    docs_dir = next(
        (
            candidate
            for candidate in (package_dir / "docs", package_dir.parent.parent / "docs")
            if candidate.is_dir()
        ),
        None,
    )
    if docs_dir is None:
        raise BotLabError(
            "this install does not bundle the docs (botlab/docs/ is missing); "
            "read them at https://github.com/OpenLegged/botlab-python/tree/main/docs"
        )
    print(docs_dir)
    for path in sorted(docs_dir.glob("*.md")):
        print(f"  {path.name}")
    return 0


def _hil_result(host, result):
    """Wait for a CLI management job; the browser uses the same operations API."""
    import time
    while isinstance(result, dict) and result.get("operation"):
        operation = result["operation"]
        if operation["status"] == "failed":
            raise BotLabError(operation["error"])
        if operation["status"] == "succeeded":
            return result.get("result", result)
        time.sleep(0.2)
        result = host.handle("GET", "/hil/operations/" + operation["id"])
    return result


def _bench_target(with_host, args) -> dict:
    """Serial-inference latency report: the real-time acceptance tier.

    Functional acceptance (the model executes correctly) is covered by the
    automated suites; this measures whether the whole loop fits the wall-clock
    budget (e.g. 20 ms at control_hz=50). No receipts, no retry — inference
    frames are never re-sent.
    """
    import base64
    import hashlib
    import random
    import statistics
    if not args.model:
        raise BotLabError("target bench requires --model FILE")
    _hil_result(with_host, with_host.handle("POST", "/hil/connect", {"target": args.name}))
    session = with_host.handle("POST", "/hil/start", {})["session"]
    content = Path(args.model).read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    try:
        model = with_host.handle("POST", "/hil/models", {
            "session": session, "sha256": digest, "data": base64.b64encode(content).decode()})

        def feed():
            inputs = {}
            for spec in model["inputs"]:
                shape = [n if type(n) is int and n > 0 else 1 for n in spec["shape"]]
                size = 1
                for n in shape:
                    size *= n
                inputs[spec["name"]] = {"dtype": "float32", "shape": shape,
                                        "data": [random.uniform(-1, 1) for _ in range(size)]}
            return inputs

        rtts, inference = [], []
        for seq in range(args.iterations):
            result = with_host.handle("POST", "/hil/infer", {
                "session": session, "seq": seq, "model": digest, "inputs": feed()})
            rtts.append(result["rtt_ms"])
            inference.append(result["inference_ms"])
    finally:
        with_host.handle("POST", "/hil/stop", {"session": session})
    rtts.sort()

    def percentile(fraction):
        return round(rtts[min(len(rtts) - 1, int(fraction * len(rtts)))], 3)

    mean = statistics.fmean(rtts)
    return {"target": args.name, "model": digest, "iterations": args.iterations,
            "rtt_ms": {"p50": percentile(0.50), "p95": percentile(0.95),
                       "p99": percentile(0.99), "max": round(rtts[-1], 3)},
            "inference_ms_mean": round(statistics.fmean(inference), 3),
            "effective_hz": round(1000 / mean, 1),
            "budget_ms": args.budget_ms,
            "real_time_budget_met": mean <= args.budget_ms}


def _cmd_target(args: argparse.Namespace) -> int:
    import json

    from .hil import HilHost

    with_host = HilHost(Path.cwd())
    try:
        action = args.action
        body = {"target": args.name}
        if getattr(args, "ask_password", False):
            import getpass
            body["password"] = getpass.getpass("SSH password: ")
        if getattr(args, "host_key", None):
            body["host_key"] = args.host_key
        if action == "list":
            result = with_host.handle("GET", "/hil/state")["targets"]
        elif action == "discover":
            result = with_host.handle("POST", "/hil/devices/discover", {
                "interface": args.interface, "profile": args.profile})
        elif action == "add":
            if not args.name or not (args.endpoint or args.ssh_host or args.gateway):
                raise BotLabError("target add requires NAME and (--ssh-host HOST --user USER "
                                  "| --endpoint tcp://host:port | --gateway ws://127.0.0.1:PORT --device ID)")
            settings = {"id": args.name, "name": args.name, "backend": args.backend}
            if args.gateway:
                settings.update(transport="gateway", endpoint=args.gateway, device=args.device)
            elif args.ssh_host:
                settings.update(transport="ssh", ssh={"host": args.ssh_host, "user": args.user,
                    "port": args.ssh_port}, root=args.root, profile=args.profile or "generic-linux")
                if args.identity_file:
                    settings["ssh"]["identity_file"] = args.identity_file
                if args.host_key:
                    settings["ssh"]["host_key"] = args.host_key
            else:
                settings["endpoint"] = args.endpoint
            result = with_host.handle("POST", "/hil/targets", settings)
        else:
            if not args.name:
                raise BotLabError("target " + action + " requires NAME")
            target = next((t for t in with_host.targets if t["id"] == args.name), None)
            if action == "remove":
                result = with_host.handle("POST", "/hil/targets/remove", body)
            elif action == "provision":
                result = with_host.handle("POST", "/hil/devices/provision", body)
            elif action == "identity":
                result = with_host.handle("POST", "/hil/devices/host-key", body)
            elif action == "inspect" and target and target.get("transport") == "ssh":
                result = with_host.handle("POST", "/hil/devices/inspect", body)
            elif action == "bench":
                result = _bench_target(with_host, args)
            else:
                result = _hil_result(with_host, with_host.handle("POST", "/hil/connect", body))
                if action == "projects":
                    result = with_host.handle("GET", "/hil/projects")
        print(json.dumps(_hil_result(with_host, result), ensure_ascii=False, indent=2))
    except (ValueError, OSError) as error:
        raise BotLabError(str(error)) from error
    finally:
        with_host.close()
    return 0


def _cmd_deploy(args: argparse.Namespace) -> int:
    import json

    from .hil import HilHost
    host = HilHost(Path(args.project_dir or "."))
    body = {"target": args.target}
    if args.ask_password:
        import getpass
        body["password"] = getpass.getpass("SSH password: ")
    try:
        _hil_result(host, host.handle("POST", "/hil/connect", body))
        _hil_result(host, host.handle("POST", "/hil/build", {}))
        result = _hil_result(host, host.handle("POST", "/hil/deploy", {}))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError) as error:
        raise BotLabError(str(error)) from error
    finally:
        host.close()


def _cmd_agent(args: argparse.Namespace) -> int:
    from .hil.agent import main as agent_main

    return agent_main(args.agent_args)


def _cmd_preset(args):
    import yaml

    from ._preset_resolution import generate_preset

    try:
        preset = generate_preset(args.model, auto_actuators=args.auto_actuators)
    except ModuleNotFoundError as exc:
        if exc.name != "mujoco":
            raise
        raise BotLabError("Install botlab-python[runtime] to generate a preset") from exc
    except ValueError as exc:
        raise BotLabError(str(exc)) from exc
    output = yaml.safe_dump(preset, sort_keys=False, allow_unicode=True)
    if args.out is None:
        sys.stdout.write(output)
    else:
        with args.out.open("x", encoding="utf-8") as file:
            file.write(output)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="botlab",
        description="Compile, run, and export BotLab Python projects.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    preset = subparsers.add_parser("preset", help="generate a robot preset from a compiled MJCF model")
    preset.add_argument("model", type=Path, help="path to the robot MJCF XML file")
    preset.add_argument("--auto-actuators", action="store_true", help="inject motors for hinge and slide joints")
    preset.add_argument("--out", type=Path, help="create this YAML file instead of writing to stdout")
    preset.set_defaults(func=_cmd_preset)

    run = subparsers.add_parser(
        "run",
        help="run a project in the browser editor (the full web UI); "
        "--native executes locally, driven from the editor's presentation mode",
    )
    run.add_argument("project_dir", nargs="?", default=".", help="project directory (default: cwd)")
    execution = run.add_mutually_exclusive_group()
    execution.add_argument(
        "--browser",
        action="store_true",
        help="execute in the browser editor — the default, spelled out "
        "explicitly (MuJoCo WASM + ONNX Runtime Web)",
    )
    execution.add_argument(
        "--native",
        action="store_true",
        help="execute natively in CPython (local MuJoCo + ONNX Runtime) while the "
        "editor's presentation mode drives it over a loopback socket",
    )
    execution.add_argument(
        "--headless",
        action="store_true",
        help="run natively without a browser or HTTP server (supports custom Python controllers)",
    )
    run.add_argument(
        "--host",
        help="bind address (default: 127.0.0.1). The BotLab web page bridge, --native and "
        "--hil refuse other hosts; --local-ui serves the cached runtime on the LAN",
    )
    run.add_argument(
        "--hil", metavar="TARGET",
        help="select a registered HIL target or tcp://host:port in the browser toolbar",
    )
    run.add_argument("--port", type=int, default=0, help="bind port (default: random free port)")
    run.add_argument("--no-browser", action="store_true", help="do not auto-open the browser")
    editor = run.add_argument_group(
        "editor",
        "where the editor comes from: the BotLab web page connected to a local bridge "
        "(the default — nothing to download or cache), or, with --local-ui, the cached "
        "browser runtime served from this machine",
    )
    editor.add_argument(
        "--web",
        action="store_true",
        help="open the default BotLab web page ($BOTLAB_WEB_URL, or "
        f"{DEFAULT_BOTLAB_WEB_URL}) connected to this local server — the default, "
        "spelled out explicitly; the cached runtime is not consulted",
    )
    editor.add_argument(
        "--web-url",
        metavar="URL",
        help="open this BotLab web page instead of the default one (e.g. http://localhost:5173 "
        "or https://botlab.enkeebot.com); its origin is the only one the local bridge answers",
    )
    editor.add_argument(
        "--local-ui",
        action="store_true",
        help="serve the cached browser runtime (`botlab ui sync` / `botlab ui fetch`) from "
        "this machine instead of opening the BotLab web page; a missing runtime is the "
        "error (--hil always uses it)",
    )
    run.add_argument(
        "--report",
        metavar="PATH",
        help="write the machine-readable v1 run report (JSON: project, run outcome, "
        "the primary robot's base-pose series, resets with reasons, sim.metrics series; "
        "multi-robot projects add a base section per robot) after the run; "
        "BOTLAB_REPORT_IO=1 also records model inputs/outputs and the policy action",
    )
    run.add_argument(
        "--verbose",
        action="store_true",
        help="print the compile summary (resources, plan size, archive bytes)",
    )
    run.set_defaults(func=_cmd_run)

    build = subparsers.add_parser(
        "build",
        help="write the project as project.botlab.zip (default: <project>/project.botlab.zip)",
    )
    build.add_argument("project_dir", nargs="?", default=".", help="project directory (default: cwd)")
    build.add_argument(
        "--out",
        help="output path for the project archive (default: <project>/project.botlab.zip)",
    )
    build.add_argument(
        "--site",
        help="also assemble a self-contained static site directory at this path around "
        "the site's release.zip (the project archive plus compiled.json; serve it "
        "as-is, e.g. on GitHub Pages); without --out no separate project.botlab.zip "
        "is written",
    )
    build.add_argument(
        "--control-plan", metavar="PATH",
        help="write the static controller and manifest to PATH (control-plan.json inside the project). "
        "Resources remain separate. Use --out to write the project archive too.",
    )
    build.set_defaults(func=_cmd_build)

    validate = subparsers.add_parser("validate", help="apply a project and build its archive in memory")
    validate.add_argument("project_dir", nargs="?", default=".", help="project directory (default: cwd)")
    validate.set_defaults(func=_cmd_validate)

    ui = subparsers.add_parser("ui", help="manage the cached BotLab browser runtime (the editor is not part of the wheel)")
    ui.add_argument("action", choices=["sync", "status", "export", "fetch"])
    ui.add_argument(
        "--botlab",
        help="path to a BotLab checkout for sync/export (default: $BOTLAB_REPO)",
    )
    ui.add_argument("--out", help="versioned runtime archive output for ui export")
    ui.add_argument("--archive", help="offline runtime archive to install for ui fetch")
    ui.add_argument("--url", help="download the runtime archive from this mirror URL")
    ui.set_defaults(func=_cmd_ui)

    target = subparsers.add_parser("target", help="manage HIL target devices")
    target.add_argument("action", choices=["list", "add", "inspect", "remove", "discover", "identity", "provision", "projects", "bench"])
    target.add_argument("name", nargs="?")
    target.add_argument("--endpoint")
    target.add_argument("--gateway", help="loopback gateway origin, ws://loopback:port (SSH forwarding for remote devices)")
    target.add_argument("--device", help="device ID the board agent registered at the gateway")
    target.add_argument("--model", type=Path, help="model file for target bench")
    target.add_argument("--iterations", type=int, default=200, help="bench inference iterations")
    target.add_argument("--budget-ms", type=float, default=20.0,
                        help="wall-clock budget per inference (control_hz=50 → 20)")
    target.add_argument("--backend", default="onnxruntime")
    target.add_argument("--ssh-host")
    target.add_argument("--user")
    target.add_argument("--ssh-port", type=int, default=22)
    target.add_argument("--identity-file")
    target.add_argument("--host-key", help="explicitly trusted SSH SHA256 fingerprint")
    target.add_argument("--ask-password", action="store_true")
    target.add_argument("--root", default="~/botlab")
    target.add_argument("--interface")
    target.add_argument("--profile", choices=["generic-linux", "rdk-x5"])
    target.set_defaults(func=_cmd_target)

    deploy = subparsers.add_parser("deploy", help="build and install a HIL application without running it")
    deploy.add_argument("project_dir", nargs="?")
    deploy.add_argument("--target", required=True)
    deploy.add_argument("--ask-password", action="store_true")
    deploy.set_defaults(func=_cmd_deploy)

    agent = subparsers.add_parser("agent", help="run the target-side HIL agent")
    agent.add_argument("agent_args", nargs=argparse.REMAINDER)
    agent.set_defaults(func=_cmd_agent)

    control = subparsers.add_parser("control", help="control project middleware through the generic Control API")
    control.add_argument("control_args", nargs=argparse.REMAINDER)

    docs = subparsers.add_parser(
        "docs",
        help="print where the bundled docs (component reference, decision table, error guide) live",
    )
    docs.set_defaults(func=_cmd_docs)

    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "control":
        from .control.cli import main as control_main

        return control_main(argv[1:])
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (BotLabError, OSError) as error:
        print(f"botlab: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
