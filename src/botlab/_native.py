"""The native ``botlab run`` flow: local execution driving the browser editor.

The simulation runs in a CPython subprocess — native MuJoCo physics and
ONNX Runtime inference through the package-owned ``_runtime`` runner. This
process hands the editor the runner's loopback display socket: the page
opens in presentation mode and drives the native process (parameters,
reset, play/pause, input) instead of running its browser engine.

The first child runs the project as it is on disk — what the page loads. The
page's Run then hands over the editor's current text files (``POST
native/run`` in ``_server.py``): :meth:`NativeRunner.restart` writes them
into a scratch directory under ``<project>/.botlab/`` with the project's
assets linked in and starts a fresh child there. The files on disk stay as
they are, so unsaved editor buffers run without a save.

The editor is the BotLab web page bridged to this process (``web_url`` — the
default, what a plain ``botlab run --native`` opens): the CLI opens that
page with a ``#botlab-local=`` link carrying the runner's session token and
socket, and the runner's display socket lets exactly that page's origin in
(``BOTLAB_DISPLAY_ALLOWED_ORIGIN``). With ``--local-ui`` it is the cached UI
this process serves instead (``ui_dir``).
"""

from __future__ import annotations

import errno
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from collections import deque
from collections.abc import Callable
from pathlib import Path

from ._errors import BotLabError
from ._project import is_project_text_file
from ._server import (
    DEFAULT_BOTLAB_WEB_URL,
    NativeRunnerBusyError,
    NativeRunnerStartError,
    build_web_bridge_url,
    normalize_web_url,
    start_project_server,
)

_DISPLAY_READY_MARKER = "display ready: "
_DISPLAY_STARTUP_TIMEOUT_SECONDS = 30.0
_STOP_GRACE_SECONDS = 5.0
_STDERR_TAIL_LINES = 60
# The scratch directories of the restarts of one run, ignored by the project
# walkers of both sides (the editor's ignoredDirectories and
# ``_project.walk_project_files``).
_OVERLAY_PARENT = ".botlab"
# Windows has no SIGINT to send a child: Popen.send_signal() refuses it (and a
# console Ctrl+C event cannot be aimed at one process), so the runner is
# terminated there instead of interrupted.
_TERMINATE_CHILD = os.name == "nt"


def require_native_runtime() -> None:
    """Fail up front when the runtime extras are missing — no silent fallback."""
    from ._runtime import _deps

    probe = _deps.probe_runtime_deps()
    if probe.missing:
        raise BotLabError(
            f"{_deps.describe_missing(probe.missing)} "
            "(or drop --native to run the project in the browser editor instead)"
        )


def _free_loopback_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _link_or_copy(source, target) -> None:
    """Hard-link one asset into the scratch directory; a filesystem without
    hard links (exFAT, some network shares) gets a copy — same bytes, slower."""
    try:
        os.link(source, target)
    except OSError as error:
        if error.errno not in (errno.EXDEV, errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP):
            raise
        shutil.copyfile(source, target)


def _overlay_project(project_dir: Path, files: dict[str, str]) -> Path:
    """A project directory for the runner with the editor's text files in
    place of the ones on disk.

    The editor's file set is the project: a text file it does not carry is
    not there, whatever the disk has. Assets are linked in from the real
    directory, so the scratch holds no data of its own and the runner reads
    the bytes the editor serves from ``/project/``. It lives under
    ``<project>/.botlab/``: on the assets' own filesystem, which hard links
    need, and out of both project walkers' way.
    """
    for relative in files:
        # What load_project reads as text: project text outside assets/,
        # never the legacy YAML.
        if relative.startswith("assets/") or relative == "botlab.yaml" or not is_project_text_file(relative):
            raise ValueError(f'"{relative}" is not a project text file path.')
    parent = project_dir / _OVERLAY_PARENT
    parent.mkdir(exist_ok=True)
    overlay = Path(tempfile.mkdtemp(prefix="native-", dir=parent))
    try:
        for relative, text in sorted(files.items()):
            target = overlay / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(text.encode("utf-8"))
        assets = project_dir / "assets"
        if assets.is_dir():
            shutil.copytree(assets, overlay / "assets", copy_function=_link_or_copy)
    except BaseException:
        # A half-built scratch directory is nobody's: the error that stops
        # the build here must not be replaced by the cleanup's.
        shutil.rmtree(overlay, ignore_errors=True)
        raise
    return overlay


class NativeRunner:
    """The runner subprocess of one ``botlab run --native``.

    The main thread blocks in :meth:`wait`; the page's Run reaches
    :meth:`restart` from an HTTP handler thread. Both go through one lock, so
    a restart never mistakes the exit it causes for the run ending.
    """

    def __init__(self, project_dir: Path, *, env: dict[str, str] | None = None):
        self._project_dir = project_dir
        self._env = env or {}
        # Called with the display URL after every start (the first one and
        # each restart) from whichever thread started the child.
        self.on_display: Callable[[str], None] | None = None
        self._lock = threading.Lock()
        # Notified whenever the child changes: wait() blocks on it between a
        # child stopped for a Run and the child a later Run starts.
        self._changed = threading.Condition(self._lock)
        self._process: subprocess.Popen | None = None
        self._stopped = False
        # Written under the lock, read without it: `display_url` answers a
        # page that polls while a restart holds the lock.
        self._display_url: str | None = None
        self._stderr_tail: deque[str] = deque(maxlen=_STDERR_TAIL_LINES)
        # The scratch directory behind the current child (None for the first,
        # which runs the project directory itself).
        self._overlay: Path | None = None

    @property
    def display_url(self) -> str | None:
        """The running child's display socket; None while there is none."""
        return self._display_url

    def start(self) -> str:
        with self._lock:
            url = self._start_locked(self._project_dir, results_dir=None)
        self._announce(url)
        return url

    def restart(self, files: dict[str, str]) -> str:
        """Stop the current child (if any) and start one on the editor's text
        files laid over the project's assets (``_overlay_project``); returns
        its display socket."""
        if not self._lock.acquire(blocking=False):
            raise NativeRunnerBusyError("the native runner is already starting or restarting")
        try:
            self._stop_locked()
            self._discard_overlay_locked()
            overlay = _overlay_project(self._project_dir, files)
            # Kept from here on, start failure included: the next restart or
            # stop discards it.
            self._overlay = overlay
            url = self._start_locked(overlay, results_dir=self._project_dir)
        finally:
            self._lock.release()
        self._announce(url)
        return url

    def wait(self) -> int:
        """Block until the runner exits on its own or :meth:`stop` is called;
        returns the exit code of the child that ran last."""
        with self._lock:
            process = self._process
        if process is None:
            raise RuntimeError("[botlab] the native runner is not running")
        while True:
            code = process.wait()
            with self._lock:
                # The child that exited was stopped for a Run whose own child
                # failed to start: the run is not over, the next Run starts one.
                while self._process is None and not self._stopped:
                    self._changed.wait()
                current = self._process
            if current is None or current is process:
                return code
            # A restart replaced the child that just exited; the run goes on.
            process = current

    def stop(self) -> int | None:
        """Stop the child and wait for it; its exit code, None if it had
        already exited. The scratch directory goes with it."""
        with self._lock:
            self._stopped = True
            code = self._stop_locked()
            self._discard_overlay_locked()
            self._changed.notify_all()
            return code

    def _start_locked(self, run_dir: Path, *, results_dir: Path | None) -> str:
        # Each child's own output: a failed start reports what it said, not
        # what the children before it said.
        tail: deque[str] = deque(maxlen=_STDERR_TAIL_LINES)
        self._stderr_tail = tail
        env = {
            **os.environ,
            "BOTLAB_DISPLAY": "1",
            "BOTLAB_DISPLAY_PORT": str(_free_loopback_port()),
            **self._env,
        }
        if results_dir is not None:
            # What the project writes (Simulation.write_result) lands in the
            # real directory, where the editor lists it on its next read.
            env["BOTLAB_RESULTS_DIR"] = str(results_dir)
        process = subprocess.Popen(
            [sys.executable, "-m", "botlab._runtime.run", str(run_dir)],
            env=env,
            stderr=subprocess.PIPE,
            text=True,
        )
        self._process = process
        self._changed.notify_all()
        self._display_url = None
        seen = {"url": None, "eof": False}

        def forward_stderr():
            stream = process.stderr
            assert stream is not None
            try:
                for line in stream:
                    sys.stderr.write(line)
                    sys.stderr.flush()
                    tail.append(line)
                    marker = line.find(_DISPLAY_READY_MARKER)
                    if marker >= 0 and seen["url"] is None:
                        seen["url"] = line[marker + len(_DISPLAY_READY_MARKER):].strip()
            finally:
                seen["eof"] = True

        threading.Thread(target=forward_stderr, daemon=True).start()
        deadline = time.monotonic() + _DISPLAY_STARTUP_TIMEOUT_SECONDS
        while seen["url"] is None and not seen["eof"] and time.monotonic() < deadline:
            time.sleep(0.05)
        url = seen["url"]
        if url is None:
            exit_code = process.poll()  # None: the child stayed silent
            log = "".join(tail)
            self._stop_locked()
            if exit_code is None:
                message = (
                    "the native runner did not open its display stream within "
                    f"{_DISPLAY_STARTUP_TIMEOUT_SECONDS:.0f}s"
                )
            else:
                message = (
                    "the native runner exited with code "
                    f"{exit_code} before opening its display stream"
                )
                # The page shows this one line; the child's last word is the error.
                last = next((line.strip() for line in reversed(tail) if line.strip()), "")
                if last:
                    message = f"{message}: {last}"
            raise NativeRunnerStartError(message, exit_code=exit_code, log=log)
        self._display_url = url
        return url

    def _stop_locked(self) -> int | None:
        process, self._process, self._display_url = self._process, None, None
        if process is None:
            return None
        if process.poll() is None:
            if _TERMINATE_CHILD:
                process.terminate()
            else:
                process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=_STOP_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                process.kill()
        # The stderr pump ends at EOF on its own; it is a daemon thread.
        return process.wait()

    def _discard_overlay_locked(self) -> None:
        overlay, self._overlay = self._overlay, None
        if overlay is not None:
            shutil.rmtree(overlay)

    def _announce(self, url: str) -> None:
        if self.on_display is not None:
            self.on_display(url)


def _interrupt(signum, frame) -> None:
    raise KeyboardInterrupt


def run_native(
    project,
    project_dir: Path,
    *,
    host: str,
    port: int,
    open_browser: bool,
    report_path: str | None = None,
    ui_dir: Path | None = None,
    web_url: str | None = None,
) -> int:
    """Serve the editor and drive the native runner until it exits.

    ``web_url`` bridges a BotLab web page to this process (no UI served) —
    what a plain ``botlab run --native`` does, cached runtime or not;
    ``ui_dir`` is the cached editor runtime to serve instead (``--local-ui``).
    With neither, the default web page.
    """
    # An empty --report is no request (the runner's own rule): it leaves
    # BOTLAB_REPORT alone instead of blanking it, like --headless does.
    env = {} if not report_path else {"BOTLAB_REPORT": report_path}
    if web_url is None and ui_dir is None:
        # The CLI resolves the editor (--web-url / BOTLAB_WEB_URL / --local-ui)
        # and passes exactly one of the two; anything else is the default.
        web_url = DEFAULT_BOTLAB_WEB_URL
    if web_url is not None:
        # The page is not this server's own: the runner's display socket only
        # lets that one hosted origin in.
        _page_url, web_origin = normalize_web_url(web_url)
        env["BOTLAB_DISPLAY_ALLOWED_ORIGIN"] = web_origin
    runner = NativeRunner(project_dir, env=env)
    httpd, base_url = start_project_server(
        project_dir, host, port, ui_dir=ui_dir, web_url=web_url, native_runner=runner
    )
    session = httpd.botlab_native
    local_token = httpd.botlab_local_token
    opened = []

    def announce(display_url: str) -> None:
        # flush: stdout is block-buffered when redirected — the links must be
        # visible immediately, not at process exit.
        if not opened:
            opened.append(True)
            through = ("the browser" if local_token is None
                       else "the BotLab web page, through the local bridge,")
            print(
                f"[botlab] {project.manifest['project']['name']} is running natively; "
                f"{through} drives it in presentation mode",
                flush=True,
            )
        else:
            print("[botlab] the editor restarted the native runner", flush=True)
        if local_token is None:
            target = f"{base_url}/"
            print(f"  ➜  Editor: {target}", flush=True)
        else:
            # The link carries the runner's socket: the page opens straight
            # into presentation mode instead of polling for it.
            target = build_web_bridge_url(
                httpd.botlab_web_url,
                base_url,
                local_token=local_token,
                mode="native",
                native_token=session.token,
                ws=display_url,
            )
            print(f"  ➜  Web:    {target}", flush=True)
            print(f"  ➜  Bridge: {base_url}", flush=True)
        print(f"  ➜  Stream: {display_url}", flush=True)
        if open_browser and len(opened) == 1:
            webbrowser.open(target)

    runner.on_display = announce
    server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    server_thread.start()
    # `kill <cli>` is Ctrl+C without a terminal: the handler raises in the main
    # thread, out of runner.wait(), into the same stop path.
    signal.signal(signal.SIGTERM, _interrupt)
    try:
        try:
            runner.start()
        except NativeRunnerStartError as error:
            if error.exit_code is not None:
                return error.exit_code  # the runner failed on its own; output is forwarded
            raise BotLabError(str(error)) from error
        try:
            return runner.wait()
        except KeyboardInterrupt:
            print("\n[botlab] stopping the native run", file=sys.stderr)
            runner.stop()
            # The user ended the run: 130 whatever the child exited with (its
            # own SIGINT code, or TerminateProcess's on Windows).
            return 130
    finally:
        # Every exit path stops the child: the CLI owns it.
        runner.stop()
        httpd.shutdown()
        httpd.server_close()
        server_thread.join(timeout=5.0)
