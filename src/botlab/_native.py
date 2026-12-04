"""The native ``botlab run`` flow: local execution driving the browser editor.

The simulation runs in a CPython subprocess — native MuJoCo physics and
ONNX Runtime inference through the package-owned ``_runtime`` runner. This
process serves the cached editor runtime and injects the runner's loopback
display socket into ``index.html``: the page opens in presentation mode and
drives the native process (parameters, reset, play/pause, input) instead of
running its browser engine.

The runner executes the files as they are on disk, so the page's Run is a
restart: ``POST native/run`` (``_server.py``) asks :class:`NativeRunner` for
a fresh child and answers with its new socket.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from collections.abc import Callable
from pathlib import Path

from ._browser_runtime import ensure_browser_runtime
from ._errors import BotLabError
from ._server import NativeRunnerBusyError, NativeRunnerStartError, start_project_server

_DISPLAY_READY_MARKER = "display ready: "
_DISPLAY_STARTUP_TIMEOUT_SECONDS = 30.0
_STOP_GRACE_SECONDS = 5.0
_STDERR_TAIL_LINES = 60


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
        self._process: subprocess.Popen | None = None
        # Written under the lock, read without it: `display_url` answers a
        # page that polls while a restart holds the lock.
        self._display_url: str | None = None
        self._stderr_tail: deque[str] = deque(maxlen=_STDERR_TAIL_LINES)

    @property
    def display_url(self) -> str | None:
        """The running child's display socket; None while there is none."""
        return self._display_url

    def start(self) -> str:
        with self._lock:
            url = self._start_locked()
        self._announce(url)
        return url

    def restart(self) -> str:
        """Stop the current child (if any) and start one on the files as they
        are on disk now; returns its display socket."""
        if not self._lock.acquire(blocking=False):
            raise NativeRunnerBusyError("the native runner is already starting or restarting")
        try:
            self._stop_locked()
            url = self._start_locked()
        finally:
            self._lock.release()
        self._announce(url)
        return url

    def wait(self) -> int:
        """Block until the runner exits on its own; returns its exit code."""
        with self._lock:
            process = self._process
        if process is None:
            raise RuntimeError("[botlab] the native runner is not running")
        while True:
            code = process.wait()
            with self._lock:
                current = self._process
            if current is None or current is process:
                return code
            # A restart replaced the child that just exited; the run goes on.
            process = current

    def stop(self) -> int | None:
        """Interrupt the child and wait for it; its exit code, None if it had
        already exited."""
        with self._lock:
            return self._stop_locked()

    def _start_locked(self) -> str:
        env = {
            **os.environ,
            "BOTLAB_DISPLAY": "1",
            "BOTLAB_DISPLAY_PORT": str(_free_loopback_port()),
            **self._env,
        }
        process = subprocess.Popen(
            [sys.executable, "-m", "botlab._runtime.run", str(self._project_dir)],
            env=env,
            stderr=subprocess.PIPE,
            text=True,
        )
        self._process = process
        self._display_url = None
        seen = {"url": None, "eof": False}

        def forward_stderr():
            stream = process.stderr
            assert stream is not None
            try:
                for line in stream:
                    sys.stderr.write(line)
                    sys.stderr.flush()
                    self._stderr_tail.append(line)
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
            log = "".join(self._stderr_tail)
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
            raise NativeRunnerStartError(message, exit_code=exit_code, log=log)
        self._display_url = url
        return url

    def _stop_locked(self) -> int | None:
        process, self._process, self._display_url = self._process, None, None
        if process is None:
            return None
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=_STOP_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                process.kill()
        # The stderr pump ends at EOF on its own; it is a daemon thread.
        return process.wait()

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
) -> int:
    """Serve the editor and drive the native runner until it exits."""
    env = {} if report_path is None else {"BOTLAB_REPORT": report_path}
    runner = NativeRunner(project_dir, env=env)
    httpd, base_url = start_project_server(
        project_dir, None, host, port, ui_dir=ensure_browser_runtime(), native_runner=runner
    )
    opened = []

    def announce(display_url: str) -> None:
        # flush: stdout is block-buffered when redirected — the links must be
        # visible immediately, not at process exit.
        if not opened:
            opened.append(True)
            print(
                f"[botlab] {project.manifest['project']['name']} is running natively; "
                "the browser drives it in presentation mode",
                flush=True,
            )
        else:
            print("[botlab] the editor restarted the native runner", flush=True)
        print(f"  ➜  Editor: {base_url}/", flush=True)
        print(f"  ➜  Stream: {display_url}", flush=True)
        if open_browser and len(opened) == 1:
            webbrowser.open(f"{base_url}/")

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
            code = runner.stop()
            return 130 if code is None else code
    finally:
        # Every exit path stops the child: the CLI owns it.
        runner.stop()
        httpd.shutdown()
        httpd.server_close()
        server_thread.join(timeout=5.0)
