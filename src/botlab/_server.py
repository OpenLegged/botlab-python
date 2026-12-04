"""Local UI server: serve one project with a chosen UI directory.

Browser execution passes the separately cached editor runtime as
``ui_dir``; its localized ``index.html`` loads the project through
``local-project.json`` (current source files, read from disk on every
request) and applies like any other workspace project. Project-relative
assets in the manifest resolve through ``/project/``, which this server maps
onto the directory on disk — edits land on reload, no zip round trip.

``botlab run --native`` serves the same editor and injects
``window.BOTLAB_NATIVE_DISPLAY`` into ``index.html`` responses — the runner's
loopback display socket (``null`` until the runner reports it) and the
session token; the page then drives the native process instead of its
browser engine. The same token opens two session endpoints: ``GET
native/display`` (the current socket, for a page that loaded before the
runner was up) and ``POST native/run`` (the editor's Run: a fresh runner on
the page's current text files, sent as ``{"files": {path: text}}`` in the
request body — see ``_native.NativeRunner.restart``). The embed player is
not part of a local run: ``embed.html`` answers 404 (preview published
packages with ``botlab build --site``).

Cross-origin isolation headers (COOP/COEP/CORP) are mandatory: the MuJoCo
and ONNX runtimes need ``SharedArrayBuffer``.

The release endpoint stays for callers that mount a finished
``release.zip`` on disk (``botlab build`` output, passed as
``release_zip``).
"""

from __future__ import annotations

import dataclasses
import http.server
import json
import secrets
import socketserver
import webbrowser
from pathlib import Path
from typing import TYPE_CHECKING

from ._errors import BotLabError
from ._project import is_project_text_file, read_project_text, walk_project_files
from .hil.protocol import error_details

if TYPE_CHECKING:
    from ._native import NativeRunner

CROSS_ORIGIN_ISOLATION_HEADERS = {
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
    "Cross-Origin-Resource-Policy": "same-origin",
}
# The editor's text files of one Run (``POST native/run``): sources and
# presets, never assets — a project's text is a few hundred KiB at most.
MAX_NATIVE_SOURCES_BYTES = 16 * 1024 * 1024


@dataclasses.dataclass(frozen=True)
class NativeSession:
    """``botlab run --native``: the runner this process owns, plus what the
    editor's requests have to carry (see ``BotlabUIRequestHandler._local_session_allowed``)."""

    runner: NativeRunner
    token: str
    hosts: set[str]
    origins: set[str]

    @property
    def ws(self) -> str | None:
        return self.runner.display_url


class NativeRunnerError(Exception):
    """A native-session request the server answers with an error status."""

    status = 500

    def payload(self) -> dict:
        return {"error": str(self)}


class NativeRunnerStartError(NativeRunnerError):
    """The runner exited (or stayed silent) before opening its display stream."""

    def __init__(self, message: str, *, exit_code: int | None, log: str):
        super().__init__(message)
        self.exit_code = exit_code
        self.log = log

    def payload(self) -> dict:
        return {"error": str(self), "exitCode": self.exit_code, "log": self.log}


class NativeRunnerBusyError(NativeRunnerError):
    """A restart is already in progress."""

    status = 409


def local_project_payload(project_dir: Path) -> dict:
    """Describe the local project: text sources plus every file asset.

    Read on every request so the editor sees source edits after a page
    reload, mirroring the release provider's rebuild-on-change contract.
    Files map 1:1 onto ``/project/`` URLs: the editor's asset inventory uses
    base ``project``, so every path must be relative to the project root.
    Source classification mirrors the editor's project file tree and the
    release packer: whatever ``is_project_text_file`` accepts (main.py /
    controller.py, presets, nested Python packages, ``config/*.yaml``) is a
    text file, including saved runtime results that the release collector
    excludes from compilation. Every other file (MJCF, ONNX, meshes) is an asset the
    tree shows at its real relative path. Local build noise (dot files,
    ``release.zip``, ``project.botlab.zip``, ``compiled.json``, caches,
    symlinks) stays out of the payload entirely.
    """
    files = {}
    assets = []
    for posix, entry in walk_project_files(project_dir):
        if posix != "botlab.yaml" and is_project_text_file(posix):
            files[posix] = read_project_text(posix, entry)
        else:
            assets.append(posix)
    return {
        "format": "botlab-local-project",
        "version": 1,
        "name": project_dir.name,
        "root": str(project_dir),
        "files": files,
        "assets": assets,
    }


class BotlabUIRequestHandler(http.server.SimpleHTTPRequestHandler):
    """Static site handler with isolation headers and no directory listings."""

    def end_headers(self):
        for name, value in CROSS_ORIGIN_ISOLATION_HEADERS.items():
            self.send_header(name, value)
        # A debug loop must never serve a stale release or stale sources.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        server = self.server  # type: ignore[attr-defined]
        request_path = _request_path(self.path)
        if getattr(server, "botlab_hil", None) is not None:
            if not self._hil_host_allowed():
                self.send_error(403, "Invalid Host")
                return
            if request_path.startswith("hil/"):
                self._serve_hil("GET", request_path)
                return
        if request_path == "embed.html":
            self.send_error(
                404,
                "The embed player is not part of a local botlab run; preview a "
                "published package with `botlab build --site` instead.",
            )
            return
        native = getattr(server, "botlab_native", None)
        if native is not None and request_path == "native/display":
            self._serve_native("GET")
            return
        if request_path in ("", "index.html") and (
            getattr(server, "botlab_hil", None) is not None or native is not None
        ):
            self._serve_index()
            return
        if request_path == "release.zip" and getattr(server, "botlab_release_zip", None) is None:
            self.send_error(404, "This project has no release package (no compiled controller plan)")
            return
        if request_path == "local-project.json":
            self._serve_local_project()
            return
        super().do_GET()

    def _hil_host_allowed(self) -> bool:
        return self.headers.get("Host") in self.server.botlab_hil_hosts

    def _local_session_allowed(
        self, token_header: str, token: str, hosts: set[str], origins: set[str]
    ) -> bool:
        """Loopback Host, the session token in a custom header (a cross-origin
        page cannot add one without a preflight this server never answers),
        and an Origin that is this server's own when present."""
        origin = self.headers.get("Origin")
        return (
            self.headers.get("Host") in hosts
            and secrets.compare_digest(self.headers.get(token_header, ""), token)
            and (origin is None or origin in origins)
        )

    def _send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _serve_index(self) -> None:
        """``index.html`` with the session's window-level bootstrap injected.

        HIL and the native display are mutually exclusive run modes, but both
        follow the same shape: a small JSON literal the editor reads before
        its bundle runs. ``<`` is escaped so a crafted value cannot close the
        script element early.
        """
        server = self.server
        injections = []
        if getattr(server, "botlab_hil", None) is not None:
            bootstrap = json.dumps({
                "token": server.botlab_hil_token,
                "selectedTarget": server.botlab_hil.handle("GET", "/hil/state")["selectedTarget"],
            }).replace("<", "\\u003c")
            injections.append(f"<script>window.BOTLAB_HIL={bootstrap};</script>")
        native = getattr(server, "botlab_native", None)
        if native is not None:
            bootstrap = json.dumps({"ws": native.ws, "token": native.token}).replace("<", "\\u003c")
            injections.append(f"<script>window.BOTLAB_NATIVE_DISPLAY={bootstrap};</script>")
        source = (server.botlab_ui_dir / "index.html").read_text(encoding="utf-8")
        injection = "".join(injections)
        source = source.replace("</head>", injection + "</head>") if "</head>" in source else injection + source
        data = source.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _serve_native(self, method: str) -> None:
        """The editor's handle on the runner: which socket to draw, and Run =
        a fresh child on the text files the page sends."""
        session = self.server.botlab_native  # type: ignore[attr-defined]
        if not self._local_session_allowed(
            "X-Botlab-Native-Token", session.token, session.hosts, session.origins
        ):
            self.close_connection = True
            self._send_json(403, {"error": "Native runner requests require the local session token and origin."})
            return
        try:
            ws = session.ws if method == "GET" else session.runner.restart(self._native_sources())
        except NativeRunnerError as error:
            self._send_json(error.status, error.payload())
            return
        except ValueError as error:
            # A body that is not the editor's file set (or names a file that
            # is not project text) is the page's bug, said plainly.
            self.close_connection = True
            self._send_json(400, {"error": str(error)})
            return
        self._send_json(200, {"ws": ws})

    def _native_sources(self) -> dict[str, str]:
        """The body of a ``POST native/run``: ``{"files": {path: text}}``, the
        editor's text files — no alias keys, no missing body (the files on
        disk are not what the page is showing)."""
        if self.headers.get("Transfer-Encoding"):
            raise ValueError("Chunked requests are not supported")
        if self.headers.get_content_type() != "application/json":
            raise ValueError("Expected application/json")
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= MAX_NATIVE_SOURCES_BYTES:
            raise ValueError(
                f"Expected the editor's files as a JSON body of 1..{MAX_NATIVE_SOURCES_BYTES} bytes"
            )
        self.connection.settimeout(15)
        try:
            body = json.loads(self.rfile.read(size))
        except (OSError, ValueError) as error:
            raise ValueError(f"Could not read the native run body: {error}") from error
        if not isinstance(body, dict) or set(body) != {"files"} or not isinstance(body["files"], dict):
            raise ValueError('Expected {"files": {path: text}}')
        files = body["files"]
        if not all(isinstance(text, str) for text in files.values()):
            raise ValueError('Expected {"files": {path: text}} with text contents')
        return files

    def _serve_hil(self, method: str, path: str) -> None:
        server = self.server
        if not self._local_session_allowed(
            "X-Botlab-Hil-Token", server.botlab_hil_token, server.botlab_hil_hosts, server.botlab_hil_origins
        ):
            self.close_connection = True
            self._send_json(403, {"error": "HIL requests require the local session token and origin."})
            return
        try:
            body = None
            if method == "POST":
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Expected application/json")
                if self.headers.get("Transfer-Encoding"):
                    raise ValueError("Chunked requests are not supported")
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 48 * 1024 * 1024:
                    raise ValueError("Invalid HIL request size")
                self.connection.settimeout(15)
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
            result = server.botlab_hil.handle(method, "/" + path, body)
            self._send_json(200, result)
        except Exception as error:
            self.close_connection = True
            self._send_json(400, {"error": str(error), **error_details(error)})

    def do_POST(self):
        path = _request_path(self.path)
        if getattr(self.server, "botlab_native", None) is not None and path == "native/run":
            self._serve_native("POST")
            return
        if getattr(self.server, "botlab_hil", None) is None or not path.startswith("hil/"):
            self.send_error(404, "Not found")
            return
        self._serve_hil("POST", path)

    def _serve_local_project(self) -> None:
        server = self.server  # type: ignore[attr-defined]
        project_dir = Path(server.botlab_project_dir)  # type: ignore[attr-defined]
        try:
            payload = local_project_payload(project_dir)
        except Exception as error:  # noqa: BLE001 - surface any read failure to the browser
            self.send_error(500, f"botlab local project read failed: {error}")
            return
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def translate_path(self, path: str) -> str:
        # The UI directory is the site root; the project directory is grafted
        # onto it at project/ so manifest sources resolve like a workspace
        # project, and release.zip is injected as an extra root file.
        from urllib.parse import unquote, urlparse

        url_path = unquote(urlparse(path).path)
        while url_path.startswith("/"):
            url_path = url_path[1:]
        if url_path == "release.zip":
            return str(self.server.botlab_release_zip)  # type: ignore[attr-defined]
        if url_path.startswith("project/"):
            relative = url_path[len("project/"):]
            root = Path(self.server.botlab_project_dir)  # type: ignore[attr-defined]
            candidate = (root / relative).resolve()
            if ((candidate == root or root in candidate.parents)
                    and not any(part.startswith(".") for part in Path(relative).parts)):
                return str(candidate)
            self.send_error(403, "Invalid project asset path")
            return ""
        root = Path(self.server.botlab_ui_dir).resolve()
        candidate = (root / url_path).resolve()
        if candidate == root or root in candidate.parents:
            return str(candidate)
        self.send_error(403, "Invalid UI asset path")
        return ""

    def list_directory(self, path: str):
        self.send_error(403, "Directory listings are disabled")
        return None

    def log_message(self, format: str, *args):  # noqa: A002 - stdlib signature
        import sys

        print(f"[botlab] {self.address_string()} {format % args}", file=sys.stderr)

    def log_request(self, code="-", size="-"):  # noqa: A002 - stdlib signature
        # A page load fetches a hundred JS chunks and meshes; logging each
        # one is noise. Errors still surface through send_error (log_error
        # routes to log_message) so broken assets stay visible.
        pass


def _request_path(path: str) -> str:
    from urllib.parse import unquote, urlparse

    url_path = unquote(urlparse(path).path)
    return url_path.lstrip("/")


def _run_server(host: str, port: int, handler: type) -> socketserver.BaseServer:
    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    return Server((host, port), handler)


def _terminal_link(url: str) -> str:
    # OSC 8 hyperlink: clickable in supporting terminals, plain text elsewhere.
    return f"\033]8;;{url}\007{url}\033]8;;\007"


def _lan_ip() -> str | None:
    """The host's LAN address, or None when there is no private network.

    A short-lived UDP connect() to a public address picks the outbound
    interface without sending any packet; 8.8.8.8 is the conventional probe.
    """
    import socket

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("8.8.8.8", 80))
            return probe.getsockname()[0]
    except OSError:
        return None


def print_startup_banner(project_name: str, base_url: str, entry: str, host: str = "") -> None:
    """Vite-style banner: Local link always, Network link when reachable."""
    lines = [
        f"[botlab] {project_name} ready",
        f"  ➜  Local:   {_terminal_link(f'{base_url}{entry}')}",
    ]
    if host in ("0.0.0.0", "::"):
        lan = _lan_ip()
        if lan:
            port = base_url.rsplit(":", 1)[1]
            lines.append(f"  ➜  Network: {_terminal_link(f'http://{lan}:{port}{entry}')}")
    # flush: stdout is block-buffered when redirected, and the banner must be
    # visible immediately (Vite-style) even under `botlab run | tee`.
    for line in lines:
        print(line, flush=True)


def start_project_server(
    project_dir: Path,
    release_zip: Path | None,
    host: str,
    port: int,
    *,
    ui_dir: Path,
    hil=None,
    native_runner: NativeRunner | None = None,
):
    """Build (but do not serve) the UI server; returns (httpd, base_url).

    ``ui_dir`` is the cached browser runtime (``ensure_browser_runtime``):
    the package ships no UI of its own."""
    if not (ui_dir / "index.html").is_file():
        raise FileNotFoundError(
            f"BotLab UI is missing index.html under {ui_dir}. Reinstall the "
            "browser runtime with `botlab ui sync --botlab <BotLab checkout>` "
            "or `botlab ui fetch --archive <botlab-browser-runtime.zip>`."
        )

    if hil is not None and host not in ("127.0.0.1", "localhost"):
        raise BotLabError("HIL requires --host 127.0.0.1 or localhost.")
    handler = BotlabUIRequestHandler
    handler.directory = str(ui_dir)
    httpd = _run_server(host, port, handler)
    httpd.botlab_ui_dir = ui_dir  # type: ignore[attr-defined]
    httpd.botlab_release_zip = release_zip  # type: ignore[attr-defined]
    httpd.botlab_project_dir = project_dir.resolve()  # type: ignore[attr-defined]
    bound_host, bound_port = httpd.socket.getsockname()
    hosts = {f"127.0.0.1:{bound_port}", f"localhost:{bound_port}"}
    origins = {f"http://{value}" for value in hosts}
    if hil is not None:
        httpd.botlab_hil = hil
        httpd.botlab_hil_token = secrets.token_urlsafe(32)
        httpd.botlab_hil_hosts = hosts
        httpd.botlab_hil_origins = origins
    # ``botlab run --native``: set from the start, so a page that loads before
    # the runner is up sees the token and polls ``native/display``.
    httpd.botlab_native = (  # type: ignore[attr-defined]
        None if native_runner is None else NativeSession(native_runner, secrets.token_urlsafe(32), hosts, origins)
    )
    displayed_host = "localhost" if bound_host == "0.0.0.0" else bound_host
    return httpd, f"http://{displayed_host}:{bound_port}"


def serve_project(
    project_dir: Path,
    release_zip: Path | None,
    host: str,
    port: int,
    *,
    open_browser: bool = True,
    ui_dir: Path,
    entry: str = "/",
    hil=None,
) -> str:
    httpd, base_url = start_project_server(
        project_dir,
        release_zip,
        host,
        port,
        ui_dir=ui_dir,
        hil=hil,
    )
    editor_url = f"{base_url}{entry}"
    print_startup_banner(project_dir.name, base_url, entry, host=host)
    with httpd:
        if open_browser:
            webbrowser.open(editor_url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n[botlab] stopped")
        finally:
            if hil is not None:
                hil.close()
    return editor_url
