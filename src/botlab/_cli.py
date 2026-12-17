"""The ``botlab`` command line interface.

- ``botlab run [PROJECT_DIR]`` — run the project in the browser: serve the
  complete BotLab editor — the same web UI as the platform, with the project
  tree, editor, Console/Watch/Metrics panels — from live sources and assets
  straight from the directory, so edits land on reload. No zip file is
  written. ``--native`` executes the project locally instead (local MuJoCo +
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
from ._errors import BotLabError
from ._native import require_native_runtime, run_native
from ._project import ensure_project_identity, load_project
from ._release import PROJECT_ARCHIVE_ENTRY, create_project_archive, create_release_zip
from ._server import serve_project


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


def _cmd_run(args: argparse.Namespace) -> int:
    _set_verbose(args)
    project_dir = Path(args.project_dir or ".").resolve()
    args.host = args.host or "127.0.0.1"
    if args.native and args.host not in ("127.0.0.1", "localhost"):
        raise BotLabError(
            "--native requires --host 127.0.0.1 or localhost: the browser drives the "
            "runner over a loopback-only socket."
        )
    if not (args.headless or args.native) and args.report:
        raise BotLabError("--report only applies to native runs, not the editor debug loop.")
    if args.headless:
        from ._runtime.run import main as run_headless

        argv = ["botlab run --headless", str(project_dir)]
        if args.report:
            argv += ["--report", args.report]
        try:
            return run_headless(argv)
        except KeyboardInterrupt:
            print("[botlab.run] interrupted", file=sys.stderr)
            return 130

    # Use the same project identity for editor reloads and subsequent builds.
    ensure_project_identity(project_dir)
    project = load_project(project_dir)
    if os.environ.get("BOTLAB_VERBOSE"):
        _print_project_summary(project)

    if args.native:
        # Native execution: physics and inference run in a local CPython
        # subprocess; the editor in presentation mode drives it over the
        # loopback display socket.
        require_native_runtime()
        return run_native(
            project,
            project_dir,
            host=args.host,
            port=args.port,
            open_browser=not args.no_browser,
            report_path=args.report,
        )

    # Default: the browser editor debug loop (the full web UI). The editor
    # itself executes the project (MuJoCo WASM + ONNX Runtime Web); this
    # server only feeds it sources and assets so edits land on reload.
    # `--browser` spells the default out explicitly.
    serve_project(
        project_dir,
        args.host,
        args.port,
        open_browser=not args.no_browser,
        ui_dir=ensure_browser_runtime(),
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
        if target.is_relative_to(project_dir) and target != project_dir / PLAN_FILE:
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="botlab",
        description="Compile, run, and export BotLab Python projects.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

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
        "--host", help="bind address (default: 127.0.0.1). Native runs require loopback.",
    )
    run.add_argument("--port", type=int, default=0, help="bind port (default: random free port)")
    run.add_argument("--no-browser", action="store_true", help="do not auto-open the browser")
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
