"""Local UI server: serve one project with a chosen UI directory — or, without
any UI, as the bridge a hosted BotLab page connects to.

UI mode (``botlab run --local-ui``) passes the separately cached editor
runtime as ``ui_dir``; its localized ``index.html`` loads the project through
``local-project.json`` (current source files, read from disk on every
request) and applies like any other workspace project. Project-relative
assets in the manifest resolve through ``/project/``, which this server maps
onto the directory on disk — edits land on reload, no zip round trip.

``botlab run --native --local-ui`` serves the same editor and injects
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

Cross-origin isolation headers (COOP/COEP/CORP) are mandatory for the UI:
the MuJoCo and ONNX runtimes need ``SharedArrayBuffer``.

Bridge mode (``web_url`` instead of ``ui_dir``) serves no page at all, and is
what a plain ``botlab run`` opens (``resolve_editor_target``): the cached
runtime is served only under ``--local-ui`` / ``--hil``. The CLI opens the
BotLab web page — ``DEFAULT_BOTLAB_WEB_URL``, or the one the user names
(``--web-url`` / ``BOTLAB_WEB_URL``): the hosted site, or a Vite dev server —
with a ``#botlab-local=`` link (``build_web_bridge_url``) carrying the
loopback API, a random ``local_token``, the mode and, natively, the
runner's session token and socket. The fragment never reaches the remote
server; the page keeps it in its tab storage and clears the address bar.
That page is cross-origin and sends ``Origin``, so this server answers CORS
for exactly one origin — the ``web_url``'s — and nothing for any other:
``OPTIONS`` preflights (Chrome's Private Network Access asks before a public
https page may fetch from loopback), ``local-project.json`` and the native
endpoints behind their tokens plus the page's origin, and the project's
assets under ``/s/<local_token>/project/<relative>`` — the token in the path
is what lets the main thread and the workers fetch MJCF, meshes, ONNX and
motions with a plain ``fetch(url)``.
"""

from __future__ import annotations

import dataclasses
import http.server
import ipaddress
import json
import re
import secrets
import socketserver
import webbrowser
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote, urlencode, urlsplit

from ._errors import BotLabError
from ._project import is_project_text_file, read_project_text, walk_project_files
from .hil.protocol import error_details

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._native import NativeRunner

CROSS_ORIGIN_ISOLATION_HEADERS = {
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
    "Cross-Origin-Resource-Policy": "same-origin",
}
# The editor's text files of one Run (``POST native/run``): sources and
# presets, never assets — a project's text is a few hundred KiB at most.
MAX_NATIVE_SOURCES_BYTES = 16 * 1024 * 1024

# The BotLab web page `botlab run` opens by default (what `--web` spells out):
# the bridge, whether or not a browser runtime is cached — `--local-ui` serves
# that instead. `--web-url` / `BOTLAB_WEB_URL` name another page.
DEFAULT_BOTLAB_WEB_URL = "https://botlab.enkeebot.com"
# The bridge API address a link carries — the page accepts exactly this shape.
LOOPBACK_API_SHAPE = re.compile(r"^http://(127\.0\.0\.1|localhost):([0-9]{1,5})$")
# What the bridge lets the web page ask for: the project JSON (a token
# header), the native endpoints (a token header, JSON bodies) and assets.
BRIDGE_ALLOW_METHODS = ("GET", "POST", "OPTIONS")
BRIDGE_ALLOW_HEADERS = ("Content-Type", "X-Botlab-Native-Token", "X-Botlab-Local-Token")
BRIDGE_PREFLIGHT_MAX_AGE_SECONDS = "600"


@dataclasses.dataclass(frozen=True)
class NativeSession:
    """``botlab run --native``: the runner this process owns, plus what the
    editor's requests have to carry (see ``BotlabUIRequestHandler._local_session_allowed``)."""

    runner: NativeRunner
    token: str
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


def normalize_web_url(url: str) -> tuple[str, str]:
    """``--web-url``: the BotLab web page ``botlab run`` opens →
    ``(page_url, web_origin)``.

    ``http`` or ``https`` only; no credentials, no query, no fragment (the
    bridge link appends its own); a port of 1..65535 or none. The page URL
    keeps its path (trailing slashes dropped). The origin is what the browser
    sends as ``Origin`` and what the bridge answers with
    ``Access-Control-Allow-Origin`` — host lowercased, default port dropped,
    exactly as browsers serialize it.
    """
    problem = "The BotLab web page URL must be http:// or https://, without credentials, query or fragment"
    if not isinstance(url, str) or not url.strip():
        raise BotLabError(f"{problem}; got {url!r}.")
    text = url.strip()
    if any(character.isspace() for character in text) or "\\" in text:
        raise BotLabError(f"{problem}; got {url!r}.")
    try:
        parsed = urlsplit(text)
        port = parsed.port
    except ValueError as error:
        raise BotLabError(f"{problem}; got {url!r} ({error}).") from error
    scheme, host = parsed.scheme.lower(), parsed.hostname
    if scheme not in ("http", "https") or not host:
        raise BotLabError(f"{problem}; got {url!r}.")
    if parsed.username is not None or parsed.password is not None:
        raise BotLabError(f"{problem}; got {url!r}.")
    if port is not None and not 1 <= port <= 65535:
        raise BotLabError(f"{problem}, with a port of 1..65535; got {url!r}.")
    if parsed.query or parsed.fragment:
        raise BotLabError(f"{problem} (the bridge link appends its own #botlab-local= fragment); got {url!r}.")
    if "//" in parsed.path or any(part in (".", "..") for part in parsed.path.split("/")):
        raise BotLabError(f"{problem}, with a plain path; got {url!r}.")
    if ":" in host:  # an IPv6 literal
        host = f"[{host}]"
    default_port = 443 if scheme == "https" else 80
    suffix = "" if port is None or port == default_port else f":{port}"
    origin = f"{scheme}://{host}{suffix}"
    return origin + parsed.path.rstrip("/"), origin


def build_web_bridge_url(
    web_url: str,
    api_base_url: str,
    *,
    local_token: str,
    mode: str,
    native_token: str | None = None,
    ws: str | None = None,
) -> str:
    """The link ``botlab run`` opens: ``<web_url>#botlab-local=<URLSearchParams>``.

    ``api`` (this server's loopback origin), ``localToken`` and ``mode`` always;
    a native run adds the runner's session token and, once the runner is up,
    its display socket — the page otherwise polls ``native/display``. The
    editor's parser (BotLab ``platform/localProjectBridge.ts``) is the other
    end of this contract: the same fields, the same shapes, nothing else.
    """
    page_url, _origin = normalize_web_url(web_url)
    if mode not in ("browser", "native"):
        raise BotLabError(f"The bridge mode must be 'browser' or 'native', got {mode!r}.")
    if not LOOPBACK_API_SHAPE.match(api_base_url):
        raise BotLabError(
            "The bridge API address must be http://127.0.0.1:<port> or "
            f"http://localhost:<port>, got {api_base_url!r}."
        )
    fields = {"api": api_base_url, "localToken": local_token, "mode": mode}
    if mode == "native":
        if native_token is None:
            raise BotLabError("A native bridge link carries the runner's session token (native_token).")
        fields["nativeToken"] = native_token
        if ws is not None:
            fields["ws"] = ws
    elif native_token is not None or ws is not None:
        raise BotLabError("A browser bridge link carries neither a native token nor a display socket.")
    return f"{page_url}#botlab-local={urlencode(fields)}"


class BotlabUIRequestHandler(http.server.SimpleHTTPRequestHandler):
    """Static site handler with isolation headers and no directory listings."""

    def end_headers(self):
        for name, value in CROSS_ORIGIN_ISOLATION_HEADERS.items():
            self.send_header(name, value)
        # A debug loop must never serve a stale release or stale sources.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def parse_request(self) -> bool:
        if not super().parse_request():
            return False
        # The editor serves project files and may include HIL or native session
        # credentials. Validate the loopback Host before dispatching any method.
        hosts = self.server.botlab_hosts  # type: ignore[attr-defined]
        if hosts is not None and (
            len(self.headers.get_all("Host", [])) != 1 or self.headers["Host"] not in hosts
        ):
            self.send_error(403, "Invalid Host")
            return False
        return True

    def do_GET(self):
        server = self.server  # type: ignore[attr-defined]
        request_path = _request_path(self.path)
        if getattr(server, "botlab_hil", None) is not None and request_path.startswith("hil/"):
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
        if request_path == "local-project.json":
            self._serve_local_project()
            return
        super().do_GET()

    def _local_session_allowed(
        self, token_header: str, token: str, origins: set[str]
    ) -> bool:
        """Check the session token in a custom header (a cross-origin
        page cannot add one without a preflight this server never answers),
        and an Origin that is this server's own when present."""
        tokens = self.headers.get_all(token_header, [])
        sources = self.headers.get_all("Origin", [])
        return (
            len(tokens) == 1
            and tokens[0].isascii()
            and secrets.compare_digest(tokens[0], token)
            and (not sources or (len(sources) == 1 and sources[0] in origins))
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
            "X-Botlab-Native-Token", session.token, session.origins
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
            "X-Botlab-Hil-Token", server.botlab_hil_token, server.botlab_hil_origins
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

    def _translate_project_path(self, relative: str) -> str:
        """A project-relative path → the file it names under the project
        directory; ``""`` (after a 403) when it leaves the directory or
        names a dot directory."""
        root = Path(self.server.botlab_project_dir)  # type: ignore[attr-defined]
        candidate = (root / relative).resolve()
        if ((candidate == root or root in candidate.parents)
                and not any(part.startswith(".") for part in Path(relative).parts)):
            return str(candidate)
        self.send_error(403, "Invalid project asset path")
        return ""

    def translate_path(self, path: str) -> str:
        # The UI directory is the site root; the project directory is grafted
        # onto it at project/ so manifest sources resolve like a workspace
        # project.
        url_path = _request_path(path)
        if url_path.startswith("project/"):
            return self._translate_project_path(url_path[len("project/"):])
        root = Path(self.server.botlab_ui_dir).resolve()  # type: ignore[attr-defined]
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


class BotlabBridgeRequestHandler(BotlabUIRequestHandler):
    """Bridge mode: no page is served. The BotLab web page at
    ``server.botlab_web_origin`` — cross-origin, so every request carries
    ``Origin`` — loads the project and its assets from this loopback server.

    Exactly that origin is answered with CORS; any other gets no
    ``Access-Control-Allow-Origin`` (the browser refuses the response) and,
    where a token is checked, an explicit 403.
    """

    def end_headers(self):
        # No document comes from here, so the UI's COOP/COEP set has no place.
        # What a page under `Cross-Origin-Embedder-Policy: require-corp` needs
        # is to be allowed to read these answers: CORS for its fetch() calls,
        # CORP for anything fetched without CORS.
        self.send_header("Cross-Origin-Resource-Policy", "cross-origin")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Vary", "Origin")
        if self._page_origin():
            for name, value in self._bridge_cors_headers():
                self.send_header(name, value)
        http.server.BaseHTTPRequestHandler.end_headers(self)

    def _bridge_cors_headers(self) -> list[tuple[str, str]]:
        return [
            ("Access-Control-Allow-Origin", self.server.botlab_web_origin),
            ("Access-Control-Allow-Methods", ", ".join(BRIDGE_ALLOW_METHODS)),
            ("Access-Control-Allow-Headers", ", ".join(BRIDGE_ALLOW_HEADERS)),
            # Chrome's Private Network Access: a public https page may fetch
            # from loopback only when the preflight is granted this.
            ("Access-Control-Allow-Private-Network", "true"),
            ("Access-Control-Max-Age", BRIDGE_PREFLIGHT_MAX_AGE_SECONDS),
        ]

    def _page_origin(self) -> str | None:
        """The one Origin header of the request when it is the web page's."""
        sources = self.headers.get_all("Origin", [])
        if len(sources) == 1 and sources[0] == self.server.botlab_web_origin:
            return sources[0]
        return None

    def _require_page_origin(self, action: str) -> bool:
        if self._page_origin():
            return True
        self.close_connection = True
        self._send_json(403, {"error": f"{action} require the BotLab web page's origin (--web-url)."})
        return False

    def _local_session_allowed(
        self, token_header: str, token: str, origins: set[str]
    ) -> bool:
        """The page is cross-origin here, so a browser always sends its
        Origin: required, and it has to be the web page's."""
        return self._page_origin() is not None and super()._local_session_allowed(
            token_header, token, origins
        )

    def do_OPTIONS(self):
        """The CORS preflight. Only the web page may ask, and only for what
        the bridge offers (the UI server answers none: 501, as before)."""
        if not self._require_page_origin("Cross-origin preflights"):
            return
        method = self.headers.get("Access-Control-Request-Method")
        if method is not None and method not in BRIDGE_ALLOW_METHODS:
            self.close_connection = True
            self._send_json(403, {"error": f"The local bridge does not allow {method} requests."})
            return
        requested = self.headers.get("Access-Control-Request-Headers")
        if requested is not None:
            names = {name.strip().lower() for name in requested.split(",") if name.strip()}
            allowed = {name.lower() for name in BRIDGE_ALLOW_HEADERS}
            if not names <= allowed:
                self.close_connection = True
                self._send_json(
                    403,
                    {"error": "The local bridge does not allow the request headers "
                              + ", ".join(sorted(names - allowed)) + "."},
                )
                return
        self.send_response(204)
        self.end_headers()

    def do_GET(self):
        server = self.server  # type: ignore[attr-defined]
        request_path = _request_path(self.path)
        if request_path == "local-project.json":
            if not self._local_session_allowed(
                "X-Botlab-Local-Token", server.botlab_local_token, {server.botlab_web_origin}
            ):
                self.close_connection = True
                self._send_json(
                    403,
                    {"error": "The local project requires the local bridge token and the BotLab web page's origin."},
                )
                return
            self._serve_local_project()
            return
        if getattr(server, "botlab_native", None) is not None and request_path == "native/display":
            self._serve_native("GET")
            return
        if request_path == "s" or request_path.startswith("s/"):
            # The asset route: `s/<local_token>/project/<relative>`. The token
            # in the path is the credential — compared in constant time — so
            # the main thread and the workers need no header (no preflight per
            # asset); an Origin, when sent, still has to be the page's.
            given, separator, rest = request_path[2:].partition("/")
            if (not separator or not given.isascii()
                    or not secrets.compare_digest(given, server.botlab_local_token)
                    or not rest.startswith("project/") or len(rest) == len("project/")):
                self.close_connection = True
                self.send_error(403, "Invalid local bridge token or asset path")
                return
            sources = self.headers.get_all("Origin", [])
            if sources and sources != [server.botlab_web_origin]:
                self.close_connection = True
                self.send_error(403, "Invalid Origin")
                return
            # The stock static handler streams the file with its type and
            # size; the bridge's translate_path knows only this graft.
            self.path = "/project/" + quote(rest[len("project/"):], safe="/")
            http.server.SimpleHTTPRequestHandler.do_GET(self)
            return
        self.send_error(
            404,
            "Not found: the local bridge serves the project to the BotLab web page; "
            "no UI is served here (open the link botlab run printed)",
        )

    def translate_path(self, path: str) -> str:
        # No UI directory exists in bridge mode: only the project graft answers.
        url_path = _request_path(path)
        if not url_path.startswith("project/"):
            self.send_error(404, "Not found")
            return ""
        return self._translate_project_path(url_path[len("project/"):])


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


def print_startup_banner(project_name: str, base_url: str, host: str = "") -> None:
    """Vite-style banner: Local link always, Network link when reachable."""
    lines = [
        f"[botlab] {project_name} ready",
        f"  ➜  Local:   {_terminal_link(f'{base_url}/')}",
    ]
    if host in ("0.0.0.0", "::"):
        lan = _lan_ip()
        if lan:
            port = base_url.rsplit(":", 1)[1]
            lines.append(f"  ➜  Network: {_terminal_link(f'http://{lan}:{port}/')}")
    # flush: stdout is block-buffered when redirected, and the banner must be
    # visible immediately (Vite-style) even under `botlab run | tee`.
    for line in lines:
        print(line, flush=True)


def print_bridge_banner(project_name: str, base_url: str, bridge_url: str) -> None:
    """Bridge mode: the link to open (the web page plus the connection
    parameters) and this server's loopback address."""
    for line in (
        f"[botlab] {project_name} ready (the BotLab web page loads it through the local bridge)",
        f"  ➜  Web:     {_terminal_link(bridge_url)}",
        f"  ➜  Bridge:  {_terminal_link(base_url)}",
    ):
        print(line, flush=True)


def resolve_editor_target(
    *, web_url: str | None, local_ui: bool, ensure_runtime: Callable[[], Path]
) -> tuple[Path | None, str | None]:
    """What ``botlab run`` opens: ``(ui_dir, None)`` — the cached editor
    runtime — or ``(None, web_url)`` — the BotLab web page, bridged to this
    server (no UI of its own).

    The web page is the default, cached runtime or not: ``web_url`` names
    one, ``DEFAULT_BOTLAB_WEB_URL`` otherwise, and ``ensure_runtime`` is not
    called. Only ``local_ui`` (``--local-ui``, ``--hil``) serves the cached
    runtime, which is then required: a missing one is the error
    ``ensure_runtime`` raises, never a switch to the web page.
    """
    if local_ui:
        return ensure_runtime(), None
    return None, web_url or DEFAULT_BOTLAB_WEB_URL


def start_project_server(
    project_dir: Path,
    host: str,
    port: int,
    *,
    ui_dir: Path | None = None,
    web_url: str | None = None,
    hil=None,
    native_runner: NativeRunner | None = None,
):
    """Build (but do not serve) the server; returns (httpd, base_url).

    Exactly one of ``ui_dir`` (the cached browser runtime,
    ``ensure_browser_runtime``: the package ships no UI of its own — the
    editor is served from here) and ``web_url`` (bridge mode: no UI is
    served, a BotLab web page elsewhere loads the project cross-origin; needs
    a loopback host and no HIL) is given.
    """
    if (ui_dir is None) == (web_url is None):
        raise BotLabError(
            "Pass exactly one of ui_dir (the cached browser runtime to serve) or "
            "web_url (bridge mode: the BotLab web page loads the project cross-origin)."
        )
    loopback = host in ("127.0.0.1", "localhost")
    if native_runner is not None and not loopback:
        raise BotLabError("Native runs require --host 127.0.0.1 or localhost.")
    if hil is not None and not loopback:
        raise BotLabError("HIL requires --host 127.0.0.1 or localhost.")
    web_origin = None
    if web_url is not None:
        if not loopback:
            raise BotLabError("The local bridge requires --host 127.0.0.1 or localhost.")
        if hil is not None:
            raise BotLabError("HIL needs the local editor UI: drop --web / --web-url, or pass --local-ui.")
        web_url, web_origin = normalize_web_url(web_url)
        handler = BotlabBridgeRequestHandler
    else:
        if not (ui_dir / "index.html").is_file():
            raise FileNotFoundError(
                f"BotLab UI is missing index.html under {ui_dir}. Reinstall the "
                "browser runtime with `botlab ui sync --botlab <BotLab checkout>` "
                "or `botlab ui fetch --archive <botlab-browser-runtime.zip>`."
            )
        handler = BotlabUIRequestHandler
    httpd = _run_server(host, port, handler)
    bound_host, bound_port = httpd.socket.getsockname()
    if web_origin is not None and bound_host not in ("127.0.0.1", "localhost"):
        httpd.server_close()
        raise BotLabError(
            f"The local bridge must listen on 127.0.0.1 or localhost, not {bound_host}."
        )
    httpd.botlab_ui_dir = ui_dir  # type: ignore[attr-defined]
    httpd.botlab_project_dir = project_dir.resolve()  # type: ignore[attr-defined]
    hosts = {f"{bound_host}:{bound_port}", f"localhost:{bound_port}"}
    httpd.botlab_hosts = hosts if loopback or ipaddress.ip_address(bound_host).is_loopback else None  # type: ignore[attr-defined]
    origins = {f"http://{value}" for value in hosts}
    if hil is not None:
        httpd.botlab_hil = hil  # type: ignore[attr-defined]
        httpd.botlab_hil_token = secrets.token_urlsafe(32)  # type: ignore[attr-defined]
        httpd.botlab_hil_origins = origins  # type: ignore[attr-defined]
    # ``botlab run --native``: set from the start, so a page that loads before
    # the runner is up sees the token and polls ``native/display``. In bridge
    # mode only the web page's origin is answered, never this server's own.
    httpd.botlab_native = (  # type: ignore[attr-defined]
        None if native_runner is None else NativeSession(
            native_runner, secrets.token_urlsafe(32), {web_origin} if web_origin else origins
        )
    )
    # Bridge mode: the page the link opens and the one origin it may come from;
    # the token that authorizes it (``None`` in UI mode: no bridge).
    httpd.botlab_web_url = web_url  # type: ignore[attr-defined]
    httpd.botlab_web_origin = web_origin  # type: ignore[attr-defined]
    httpd.botlab_local_token = (  # type: ignore[attr-defined]
        None if web_origin is None else secrets.token_urlsafe(24)
    )
    displayed_host = "localhost" if bound_host == "0.0.0.0" else bound_host
    return httpd, f"http://{displayed_host}:{bound_port}"


def serve_project(
    project_dir: Path,
    host: str,
    port: int,
    *,
    open_browser: bool = True,
    ui_dir: Path | None = None,
    web_url: str | None = None,
    hil=None,
) -> str:
    """Serve until Ctrl+C; returns the URL that was opened (the editor, or
    the web page's bridge link)."""
    httpd, base_url = start_project_server(
        project_dir,
        host,
        port,
        ui_dir=ui_dir,
        web_url=web_url,
        hil=hil,
    )
    bridge_url = None
    if httpd.botlab_local_token is not None:  # type: ignore[attr-defined]
        bridge_url = build_web_bridge_url(
            httpd.botlab_web_url,  # type: ignore[attr-defined]
            base_url,
            local_token=httpd.botlab_local_token,  # type: ignore[attr-defined]
            mode="browser",
        )
        print_bridge_banner(project_dir.name, base_url, bridge_url)
    else:
        print_startup_banner(project_dir.name, base_url, host=host)
    target = bridge_url if bridge_url is not None else f"{base_url}/"
    with httpd:
        if open_browser:
            webbrowser.open(target)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n[botlab] stopped")
        finally:
            if hil is not None:
                hil.close()
    return target
