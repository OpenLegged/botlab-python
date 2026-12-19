"""Server tests: the local-project endpoint, quiet access logs, startup links.

The ``botlab run`` debug loop serves the editor at ``/?local=1``; the editor
loads the project through ``/local-project.json`` and resolves project assets
under ``/project/``. These tests pin that contract plus the log-noise
regression (per-file access logs) without starting a full server thread.

Bridge mode (``web_url`` instead of ``ui_dir``) serves no editor — it is what
a plain ``botlab run`` opens: a hosted BotLab page loads the same project
cross-origin — CORS for exactly its origin, the JSON and the native endpoints
behind their tokens, the assets under a token path — and nothing else.
"""

from __future__ import annotations

import json
import re
import socketserver
import threading
from contextlib import closing, contextmanager
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen

import pytest

from botlab import _server
from botlab._errors import BotLabError
from botlab._server import (
    DEFAULT_BOTLAB_WEB_URL,
    NativeRunnerBusyError,
    NativeRunnerStartError,
    NativeSession,
    build_web_bridge_url,
    local_project_payload,
    normalize_web_url,
    print_startup_banner,
    resolve_editor_target,
    serve_project,
    start_project_server,
)

# Harmless readable placeholders: the CLI mints real ones with
# secrets.token_urlsafe, and the editor accepts 16..128 of [A-Za-z0-9_-].
LOCAL_TOKEN = "local_token_for_bridge_tests"
NATIVE_TOKEN = "native_token_for_bridge_tests"
WEB_ORIGIN = "https://botlab.enkeebot.com"
# The editor's side of the link contract (BotLab platform/localProjectBridge.ts).
EDITOR_API_SHAPE = re.compile(r"http://(127\.0\.0\.1|localhost):([0-9]{1,5})")
EDITOR_TOKEN_SHAPE = re.compile(r"[A-Za-z0-9_-]{16,128}")
EDITOR_SOCKET_SHAPE = re.compile(
    r"ws://(127\.0\.0\.1|localhost):([0-9]{1,5})(/display/[A-Za-z0-9_-]{16,128})", re.I
)


@contextmanager
def _running_server(project_dir: Path, tmp_path: Path):
    ui_dir = tmp_path / "ui"
    ui_dir.mkdir()
    (ui_dir / "index.html").write_text(
        "<html><head><title>editor</title></head><body></body></html>", encoding="utf-8"
    )
    (ui_dir / "embed.html").write_text("<html>embed</html>", encoding="utf-8")

    server, base = start_project_server(project_dir, "127.0.0.1", 0, ui_dir=ui_dir)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, base
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


@contextmanager
def _running_bridge(project_dir: Path, web_url: str = DEFAULT_BOTLAB_WEB_URL, runner=None):
    """The bridge mode of the same server: no UI, a hosted page's origin."""
    server, base = start_project_server(
        project_dir, "127.0.0.1", 0, web_url=web_url, native_runner=runner
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, base
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _exchange(base, path, method="GET", headers=None, body=None):
    """(status, headers, body) of one request sent as given — no client-side
    normalization, so duplicate headers and ``..`` reach the server."""
    target = urlsplit(base)
    with closing(HTTPConnection(target.hostname, target.port, timeout=5)) as client:
        client.request(method, path, body=body, headers=headers or {})
        with client.getresponse() as response:
            return response.status, response.headers, response.read()


def _link_fields(link: str) -> tuple[str, dict[str, str]]:
    """A bridge link → (page URL without the fragment, its fields)."""
    page, _, fragment = link.partition("#botlab-local=")
    return page, {key: values[0] for key, values in parse_qs(fragment).items()}


def test_loopback_host_check_protects_the_editor_and_native_session(project_dir, tmp_path):
    with _running_server(project_dir, tmp_path) as (server, base):
        for path in ("/", "/local-project.json", "/project/main.py"):
            with pytest.raises(HTTPError) as error:
                urlopen(Request(base + path, headers={"Host": "other.example"}))
            assert error.value.code == 403
        port = server.server_address[1]
        server.botlab_native = _native_session(port)
        with pytest.raises(HTTPError) as error:
            urlopen(Request(base, headers={"Host": "other.example"}))
        assert error.value.code == 403
        with urlopen(Request(base, headers={"Host": f"localhost:{port}"})) as response:
            source = response.read()
            assert b"BOTLAB_NATIVE_DISPLAY" in source
            assert b"BOTLAB_HIL" not in source


def test_loopback_rejects_missing_or_duplicate_headers(project_dir, tmp_path):
    with _running_server(project_dir, tmp_path) as (server, base):
        port = server.server_address[1]
        session = server.botlab_native = _native_session(port)
        host = ("Host", f"localhost:{port}")
        origin = ("Origin", base)
        token = ("X-Botlab-Native-Token", session.token)
        for headers in ([], [host, host], [host, origin, origin], [host, token]):
            with closing(HTTPConnection("127.0.0.1", port, timeout=5)) as client:
                client.putrequest("GET", "/native/display", skip_host=True)
                for name, value in [*headers, token]:
                    client.putheader(name, value)
                client.endheaders()
                with client.getresponse() as response:
                    assert response.status == 403
                    response.read()


def test_native_server_requires_loopback(project_dir, tmp_path):
    (tmp_path / "index.html").touch()
    with pytest.raises(BotLabError, match="Native runs require"):
        start_project_server(project_dir, "0.0.0.0", 0, ui_dir=tmp_path, native_runner=_stand_in_runner())


def test_local_project_payload_splits_sources_and_assets(project_dir: Path):
    payload = local_project_payload(project_dir)
    assert payload["format"] == "botlab-local-project"
    assert payload["version"] == 1
    assert payload["name"] == project_dir.name
    assert sorted(payload["files"]) == ["controller.py", "main.py", "robot.preset.yaml"]
    assert "from botlab import Model" in payload["files"]["controller.py"]
    assert payload["assets"] == [
        "assets/models/policy.onnx",
        "assets/robot/scene.xml",
    ]


def test_local_project_payload_ignores_build_outputs_and_caches(project_dir: Path):
    (project_dir / "release.zip").write_bytes(b"stale")
    (project_dir / "project.botlab.zip").write_bytes(b"stale")
    (project_dir / ".botlab.zip").write_bytes(b"stale")
    (project_dir / "compiled.json").write_text("{}", encoding="utf-8")
    (project_dir / ".git").mkdir()
    (project_dir / ".git" / "HEAD").write_text("ref", encoding="utf-8")
    (project_dir / "__pycache__").mkdir()
    (project_dir / "__pycache__" / "controller.cpython-312.pyc").write_bytes(b"\x00")
    payload = local_project_payload(project_dir)
    assert payload["assets"] == [
        "assets/models/policy.onnx",
        "assets/robot/scene.xml",
    ]
    assert sorted(payload["files"]) == ["controller.py", "main.py", "robot.preset.yaml"]


def test_local_project_endpoint_serves_json(project_dir: Path, tmp_path: Path):
    with _running_server(project_dir, tmp_path) as (_server, base):
        with urlopen(f"{base}/local-project.json") as response:
            assert response.status == 200
            assert "application/json" in response.headers["Content-Type"]
            payload = json.loads(response.read())
        assert payload["files"]["main.py"].startswith("from botlab import Simulation")
        assert "assets/robot/scene.xml" in payload["assets"]


def test_project_urls_serve_files_from_disk(project_dir: Path, tmp_path: Path):
    with _running_server(project_dir, tmp_path) as (_server, base):
        with urlopen(f"{base}/project/assets/robot/scene.xml") as response:
            assert response.read() == b"<mujoco/>"
        with urlopen(f"{base}/project/main.py") as response:
            assert b"Simulation" in response.read()


def test_project_urls_reject_escape(project_dir: Path, tmp_path: Path):
    from urllib.error import HTTPError

    with _running_server(project_dir, tmp_path) as (_server, base):
        with pytest.raises(HTTPError):
            urlopen(f"{base}/project/../../etc/passwd")


def test_quiet_access_log(project_dir: Path, tmp_path: Path, capsys):
    with _running_server(project_dir, tmp_path) as (_server, base):
        with capsys.disabled():
            with urlopen(f"{base}/local-project.json") as response:
                response.read()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_startup_banner_prints_local_link(capsys):
    print_startup_banner("microduck-project", "http://localhost:40501")
    captured = capsys.readouterr()
    assert "[botlab] microduck-project ready" in captured.out
    assert "  ➜  Local:   " in captured.out
    assert "http://localhost:40501/" in captured.out
    assert "\x1b]8;;" in captured.out  # OSC 8 clickable links


def test_startup_banner_prints_network_link_when_lan_host(capsys, monkeypatch):
    from botlab import _server

    monkeypatch.setattr(_server, "_lan_ip", lambda: "192.168.1.42")
    print_startup_banner("duck", "http://localhost:40501", host="0.0.0.0")
    captured = capsys.readouterr()
    assert "http://localhost:40501/" in captured.out
    assert "http://192.168.1.42:40501/" in captured.out


def test_startup_banner_omits_network_without_lan(capsys, monkeypatch):
    from botlab import _server

    monkeypatch.setattr(_server, "_lan_ip", lambda: None)
    print_startup_banner("duck", "http://localhost:40501", host="0.0.0.0")
    captured = capsys.readouterr()
    assert "Network" not in captured.out


def _stand_in_runner(ws="ws://127.0.0.1:41000/display/t0ken_<x>"):
    """A runner with a socket and a restart that moves to a new one."""
    runner = SimpleNamespace(display_url=ws)

    def restart(files):
        runner.restarted_with = files
        runner.display_url = "ws://127.0.0.1:41001/display/restarted"
        return runner.display_url

    runner.restart = restart
    return runner


def _stand_in_runner_with_restart(restart):
    runner = _stand_in_runner()
    runner.restart = restart
    return runner


def _native_session(port, runner=None, ws="ws://127.0.0.1:41000/display/t0ken_<x>"):
    """A native session around a stand-in runner (or the given one)."""
    return NativeSession(
        runner=runner if runner is not None else _stand_in_runner(ws),
        token="nativesessiontoken0123456789",
        origins={f"http://127.0.0.1:{port}", f"http://localhost:{port}"},
    )


def test_native_display_is_injected_into_index_and_embed_is_refused(project_dir, tmp_path):
    """``botlab run --native``: the editor page learns the runner's socket and
    the session token from a window-level literal (``ws: null`` until the
    runner is up); the embed player is not part of a local run."""
    with _running_server(project_dir, tmp_path) as (server, base):
        with urlopen(f"{base}/") as response:
            assert response.read() == (server.botlab_ui_dir / "index.html").read_bytes()
        server.botlab_native = _native_session(server.server_address[1], ws=None)
        with urlopen(f"{base}/") as response:
            source = response.read().decode("utf-8")
        assert (
            '<script>window.BOTLAB_NATIVE_DISPLAY={"ws": null, "token": "nativesessiontoken0123456789"};</script>'
            "</head>" in source
        )
        server.botlab_native = _native_session(server.server_address[1])
        with urlopen(f"{base}/") as response:
            source = response.read().decode("utf-8")
        assert (
            '<script>window.BOTLAB_NATIVE_DISPLAY={"ws": "ws://127.0.0.1:41000/display/t0ken_\\u003cx>", '
            '"token": "nativesessiontoken0123456789"};</script>'
            "</head>" in source
        )
        with urlopen(f"{base}/index.html") as response:
            assert "BOTLAB_NATIVE_DISPLAY" in response.read().decode("utf-8")
        with pytest.raises(HTTPError) as error:
            urlopen(f"{base}/embed.html")
        assert error.value.code == 404
        assert b"embed player" in error.value.read()


def _native_request(
    base, path, method="GET", token="nativesessiontoken0123456789", origin=None, body=None
):
    """(status, JSON body or None for the HTML error pages). ``body`` is sent
    as JSON when given, with no body at all otherwise."""
    headers = {"X-Botlab-Native-Token": token} if token is not None else {}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if origin is not None:
        headers["Origin"] = origin
    request = Request(f"{base}/{path}", headers=headers, data=data, method=method)
    try:
        with urlopen(request) as response:
            status, body = response.status, response.read()
    except HTTPError as error:
        status, body = error.code, error.read()
    try:
        return status, json.loads(body)
    except ValueError:
        return status, None


EDITOR_FILES = {"files": {"main.py": "print('main')\n", "controller.py": "print('controller')\n"}}


def test_native_session_endpoints_serve_the_socket_and_restart_the_runner(project_dir, tmp_path):
    """The editor's two handles on the runner, both behind the session token;
    Run carries the page's text files to the new child."""
    with _running_server(project_dir, tmp_path) as (server, base):
        server.botlab_native = _native_session(server.server_address[1], ws=None)
        assert _native_request(base, "native/display") == (200, {"ws": None})
        assert _native_request(base, "native/run", method="POST", body=EDITOR_FILES) == (
            200,
            {"ws": "ws://127.0.0.1:41001/display/restarted"},
        )
        assert server.botlab_native.runner.restarted_with == EDITOR_FILES["files"]
        assert _native_request(base, "native/display") == (200, {"ws": "ws://127.0.0.1:41001/display/restarted"})


def test_native_run_requires_the_editor_files_as_the_body(project_dir, tmp_path):
    """No body or another shape: 400 by name, and the runner is left alone —
    the files on disk are not what the page is showing."""
    with _running_server(project_dir, tmp_path) as (server, base):
        restarts = []
        server.botlab_native = _native_session(
            server.server_address[1], runner=_stand_in_runner_with_restart(lambda files: restarts.append(files))
        )
        for body in ({}, {"sources": {}}, {"files": []}, {"files": {"main.py": 1}}, {"files": {}, "extra": 1}):
            status, payload = _native_request(base, "native/run", method="POST", body=body)
            assert status == 400, (body, payload)
            assert "Expected" in payload["error"]
        status, payload = _native_request(base, "native/run", method="POST")
        assert status == 400, payload
        assert restarts == []


@pytest.mark.parametrize(("path", "method"), [("native/display", "GET"), ("native/run", "POST")])
def test_native_session_endpoints_refuse_foreign_requests(project_dir, tmp_path, path, method):
    """No token, a wrong token or another origin's page: 403, and the runner
    is left alone."""
    with _running_server(project_dir, tmp_path) as (server, base):
        restarts = []
        server.botlab_native = _native_session(
            server.server_address[1], runner=_stand_in_runner_with_restart(lambda files: restarts.append(files))
        )
        for token, origin in [
            (None, None),
            ("wrong-token", None),
            ("non-ascii-å", None),
            ("nativesessiontoken0123456789", "http://evil.example"),
        ]:
            status, payload = _native_request(base, path, method=method, token=token, origin=origin)
            assert status == 403, (token, origin, payload)
            assert "session token" in payload["error"]
        assert restarts == []


def test_native_run_reports_a_failed_start_with_the_runner_log(project_dir, tmp_path):
    with _running_server(project_dir, tmp_path) as (server, base):
        def fail(files):
            raise NativeRunnerStartError(
                "the native runner exited with code 1 before opening its display stream",
                exit_code=1,
                log="Traceback (most recent call last): SyntaxError",
            )

        server.botlab_native = _native_session(server.server_address[1], runner=_stand_in_runner_with_restart(fail))
        assert _native_request(base, "native/run", method="POST", body=EDITOR_FILES) == (
            500,
            {
                "error": "the native runner exited with code 1 before opening its display stream",
                "exitCode": 1,
                "log": "Traceback (most recent call last): SyntaxError",
            },
        )

        def busy(files):
            raise NativeRunnerBusyError("the native runner is already starting or restarting")

        server.botlab_native = _native_session(server.server_address[1], runner=_stand_in_runner_with_restart(busy))
        assert _native_request(base, "native/run", method="POST", body=EDITOR_FILES) == (
            409,
            {"error": "the native runner is already starting or restarting"},
        )

        def not_project_text(files):
            raise ValueError('"../controller.py" is not a project text file path.')

        server.botlab_native = _native_session(
            server.server_address[1], runner=_stand_in_runner_with_restart(not_project_text)
        )
        assert _native_request(base, "native/run", method="POST", body=EDITOR_FILES) == (
            400,
            {"error": '"../controller.py" is not a project text file path.'},
        )


def test_native_session_endpoints_are_absent_outside_a_native_run(project_dir, tmp_path):
    with _running_server(project_dir, tmp_path) as (_server, base):
        assert _native_request(base, "native/display")[0] == 404
        assert _native_request(base, "native/run", method="POST")[0] == 404
        assert "BOTLAB_NATIVE_DISPLAY" not in urlopen(f"{base}/").read().decode("utf-8")


def test_local_project_endpoint_keeps_results_as_text(project_dir, tmp_path):
    from botlab._runtime._results import write_result_file

    paths = ["results/output.json", "results/run.1/output.json", "results/botlab/01.2/2-result.json"]
    content = json.dumps({"format": "botlab.runtime-result", "version": 1, "data": {"sample": 2}})
    for path in paths:
        write_result_file(project_dir, path, content)
    ordinary_path = "results/run.1/input.json"
    (project_dir / ordinary_path).write_text('{"calibration": 12}')
    with _running_server(project_dir, tmp_path) as (_server, base):
        with urlopen(f"{base}/local-project.json") as response:
            payload = json.loads(response.read())
        for path in paths:
            assert payload["files"][path] == content
            assert path not in payload["assets"]
        assert payload["files"][ordinary_path] == '{"calibration": 12}'
        assert ordinary_path not in payload["assets"]


# ---- bridge mode: the hosted BotLab page loads the project cross-origin ----


def test_normalize_web_url_accepts_pages_and_answers_the_origin_browsers_send():
    assert normalize_web_url("https://botlab.enkeebot.com") == (
        "https://botlab.enkeebot.com", "https://botlab.enkeebot.com"
    )
    assert normalize_web_url("http://localhost:5173") == (
        "http://localhost:5173", "http://localhost:5173"
    )
    assert normalize_web_url(" https://Example.COM:443/BotLab/ \n") == (
        "https://example.com/BotLab", "https://example.com"
    )
    # Default ports are dropped: `Origin` never carries them.
    assert normalize_web_url("http://127.0.0.1:80/") == ("http://127.0.0.1", "http://127.0.0.1")
    assert normalize_web_url("http://[::1]:5173") == ("http://[::1]:5173", "http://[::1]:5173")


@pytest.mark.parametrize(
    "url",
    [
        "", "   ", "localhost:5173", "botlab.enkeebot.com", "ftp://botlab.example",
        "http://user:pw@botlab.example", "http://botlab.example/?x=1", "http://botlab.example/#frag",
        "http://botlab.example:0", "http://botlab.example:65536", "http://botlab.example:70000",
        "http://botlab.example:-1", "http://botlab.example/a/../b", "http://botlab.example//b",
        "http://bot lab.example", "http://botlab.example\\@evil.example", 42,
    ],
)
def test_normalize_web_url_refuses_anything_else(url):
    with pytest.raises(BotLabError, match="BotLab web page URL"):
        normalize_web_url(url)


def test_start_project_server_needs_exactly_one_of_ui_dir_and_web_url(project_dir, tmp_path):
    with pytest.raises(BotLabError, match="exactly one of ui_dir"):
        start_project_server(project_dir, "127.0.0.1", 0)
    with pytest.raises(BotLabError, match="exactly one of ui_dir"):
        start_project_server(project_dir, "127.0.0.1", 0, ui_dir=tmp_path, web_url=DEFAULT_BOTLAB_WEB_URL)
    with pytest.raises(BotLabError, match="bridge requires --host 127.0.0.1"):
        start_project_server(project_dir, "0.0.0.0", 0, web_url=DEFAULT_BOTLAB_WEB_URL)
    with pytest.raises(BotLabError, match="HIL needs the local editor UI"):
        start_project_server(project_dir, "127.0.0.1", 0, web_url=DEFAULT_BOTLAB_WEB_URL, hil=object())
    with pytest.raises(BotLabError, match="BotLab web page URL"):
        start_project_server(project_dir, "127.0.0.1", 0, web_url="ftp://botlab.example")
    with pytest.raises(BotLabError, match="Native runs require"):
        start_project_server(project_dir, "0.0.0.0", 0, web_url=DEFAULT_BOTLAB_WEB_URL,
                             native_runner=_stand_in_runner())


def test_bridge_serves_the_project_json_to_the_web_page_alone(project_dir):
    with _running_bridge(project_dir) as (server, base):
        token = server.botlab_local_token
        assert server.botlab_web_origin == WEB_ORIGIN
        assert server.botlab_ui_dir is None and token is not None
        status, headers, body = _exchange(
            base, "/local-project.json",
            headers={"X-Botlab-Local-Token": token, "Origin": WEB_ORIGIN},
        )
        assert status == 200
        assert json.loads(body)["files"]["main.py"].startswith("from botlab import Simulation")
        # What a page under COEP require-corp needs to read the answer, for its origin only.
        assert headers["Access-Control-Allow-Origin"] == WEB_ORIGIN
        assert headers["Access-Control-Allow-Methods"] == "GET, POST, OPTIONS"
        assert headers["Access-Control-Allow-Headers"] == "Content-Type, X-Botlab-Native-Token, X-Botlab-Local-Token"
        assert headers["Access-Control-Allow-Private-Network"] == "true"
        assert headers["Vary"] == "Origin"
        assert headers["Cross-Origin-Resource-Policy"] == "cross-origin"
        assert headers["Cache-Control"] == "no-store"
        # No document is served, so the UI's isolation set has no place here.
        assert "Cross-Origin-Embedder-Policy" not in headers
        assert "Cross-Origin-Opener-Policy" not in headers

        for headers in (
            {},  # no token, no origin
            {"Origin": WEB_ORIGIN},  # no token
            {"X-Botlab-Local-Token": "wrong_token_for_bridge_tests", "Origin": WEB_ORIGIN},
            {"X-Botlab-Local-Token": token},  # a non-browser caller: no origin
            {"X-Botlab-Local-Token": token, "Origin": "https://evil.example"},
            {"X-Botlab-Local-Token": token, "Origin": "https://botlab.enkeebot.com.evil.example"},
            {"X-Botlab-Local-Token": token, "Origin": base},  # this server's own origin is no longer the page
        ):
            status, refused, _ = _exchange(base, "/local-project.json", headers=headers)
            assert status == 403, headers
            # The web page itself can read why it was refused; any other origin
            # gets no CORS grant at all.
            assert ("Access-Control-Allow-Origin" in refused) == (headers.get("Origin") == WEB_ORIGIN)
            assert "Vary" in refused

        # Duplicate headers are not an origin either.
        port = server.server_address[1]
        with closing(HTTPConnection("127.0.0.1", port, timeout=5)) as client:
            client.putrequest("GET", "/local-project.json", skip_host=True)
            client.putheader("Host", f"localhost:{port}")
            client.putheader("X-Botlab-Local-Token", token)
            for _ in range(2):
                client.putheader("Origin", WEB_ORIGIN)
            client.endheaders()
            with client.getresponse() as response:
                assert response.status == 403
                response.read()


def test_bridge_answers_preflights_for_the_web_page_and_only_for_what_it_offers(project_dir):
    with _running_bridge(project_dir) as (_server, base):
        # Chrome's Private Network Access: a public https page asks before it
        # may fetch from loopback.
        status, headers, body = _exchange(
            base, "/native/run", method="OPTIONS",
            headers={
                "Origin": WEB_ORIGIN,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type, x-botlab-native-token",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        assert (status, body) == (204, b"")
        assert headers["Access-Control-Allow-Origin"] == WEB_ORIGIN
        assert headers["Access-Control-Allow-Methods"] == "GET, POST, OPTIONS"
        assert headers["Access-Control-Allow-Headers"] == "Content-Type, X-Botlab-Native-Token, X-Botlab-Local-Token"
        assert headers["Access-Control-Allow-Private-Network"] == "true"
        assert headers["Vary"] == "Origin"

        for headers in (
            {},  # no origin
            {"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
            {"Origin": WEB_ORIGIN, "Access-Control-Request-Method": "DELETE"},
            {"Origin": WEB_ORIGIN, "Access-Control-Request-Method": "POST",
             "Access-Control-Request-Headers": "Content-Type, X-Not-Allowed"},
        ):
            status, refused, _ = _exchange(base, "/native/run", method="OPTIONS", headers=headers)
            assert status == 403, headers
            assert ("Access-Control-Allow-Origin" in refused) == (headers.get("Origin") == WEB_ORIGIN)


def test_bridge_serves_project_assets_under_the_token_path_to_a_plain_fetch(project_dir):
    (project_dir / ".git").mkdir()
    (project_dir / ".git" / "config").write_text("[core]", encoding="utf-8")
    with _running_bridge(project_dir) as (server, base):
        token = server.botlab_local_token
        status, headers, body = _exchange(
            base, f"/s/{token}/project/assets/robot/scene.xml", headers={"Origin": WEB_ORIGIN}
        )
        assert (status, body) == (200, b"<mujoco/>")
        assert headers["Access-Control-Allow-Origin"] == WEB_ORIGIN
        assert headers["Cross-Origin-Resource-Policy"] == "cross-origin"
        assert "xml" in headers["Content-Type"]
        # A client that sends no Origin at all is not a browser page; the token in
        # the path is the credential.
        status, _, body = _exchange(base, f"/s/{token}/project/main.py")
        assert (status, b"Simulation" in body) == (200, True)

        for path in (
            "/project/assets/robot/scene.xml",  # the same-origin UI's route: not here
            "/s/not_the_token_for_tests/project/assets/robot/scene.xml",
            f"/s/{token}/project/../pyproject.toml",
            f"/s/{token}/project/../../etc/passwd",
            f"/s/{token}/project/.git/config",
            f"/s/{token}/project/assets/",  # a directory
            f"/s/{token}/project/",  # the project directory itself
            f"/s/{token}",
            "/s",
        ):
            assert _exchange(base, path)[0] in (403, 404), path
        assert _exchange(base, f"/s/{token}/project/assets/missing.xml")[0] == 404
        # Another page's Origin is refused even with the right token, and gets no
        # CORS grant to read anything.
        status, headers, _ = _exchange(
            base, f"/s/{token}/project/assets/robot/scene.xml", headers={"Origin": "https://evil.example"}
        )
        assert (status, "Access-Control-Allow-Origin" in headers) == (403, False)


def test_bridge_serves_no_ui(project_dir):
    with _running_bridge(project_dir) as (_server, base):
        for path in ("/", "/index.html", "/embed.html", "/assets/app.js"):
            status, _, body = _exchange(base, path, headers={"Origin": WEB_ORIGIN})
            assert status == 404, path
            assert b"no UI is served" in body


def test_bridge_native_endpoints_belong_to_the_web_page(project_dir):
    with _running_bridge(project_dir, runner=_stand_in_runner()) as (server, base):
        session = server.botlab_native
        assert session.origins == {WEB_ORIGIN}
        headers = {"X-Botlab-Native-Token": session.token, "Origin": WEB_ORIGIN}
        status, _, body = _exchange(base, "/native/display", headers=headers)
        assert (status, json.loads(body)) == (200, {"ws": "ws://127.0.0.1:41000/display/t0ken_<x>"})

        body = json.dumps(EDITOR_FILES).encode("utf-8")
        status, _, payload = _exchange(
            base, "/native/run", method="POST", body=body,
            headers={**headers, "Content-Type": "application/json", "Content-Length": str(len(body))},
        )
        assert (status, json.loads(payload)) == (200, {"ws": "ws://127.0.0.1:41001/display/restarted"})
        assert session.runner.restarted_with == EDITOR_FILES["files"]

        for refused in (
            {"X-Botlab-Native-Token": session.token},
            {"X-Botlab-Native-Token": session.token, "Origin": base},
            {"X-Botlab-Native-Token": session.token, "Origin": "https://evil.example"},
            {"Origin": WEB_ORIGIN},
            {"X-Botlab-Local-Token": server.botlab_local_token, "Origin": WEB_ORIGIN},
        ):
            for path, method in (("native/display", "GET"), ("native/run", "POST")):
                assert _exchange(base, "/" + path, method=method, headers=refused)[0] == 403, (refused, path)


def test_bridge_without_a_native_runner_has_no_native_endpoints(project_dir):
    with _running_bridge(project_dir) as (server, base):
        assert server.botlab_native is None
        headers = {"X-Botlab-Native-Token": NATIVE_TOKEN, "Origin": WEB_ORIGIN}
        assert _exchange(base, "/native/display", headers=headers)[0] == 404
        assert _exchange(base, "/native/run", method="POST", headers=headers)[0] == 404


def test_bridge_link_matches_the_editor_parser():
    link = build_web_bridge_url(
        "https://botlab.enkeebot.com/", "http://127.0.0.1:40501", local_token=LOCAL_TOKEN, mode="browser"
    )
    assert link == (
        "https://botlab.enkeebot.com#botlab-local="
        f"api=http%3A%2F%2F127.0.0.1%3A40501&localToken={LOCAL_TOKEN}&mode=browser"
    )
    socket = "ws://127.0.0.1:41000/display/t0ken_abcdefghijklmnop"
    link = build_web_bridge_url(
        "http://localhost:5173", "http://localhost:40501", local_token=LOCAL_TOKEN, mode="native",
        native_token=NATIVE_TOKEN, ws=socket,
    )
    page, fields = _link_fields(link)
    # The parameters travel in the fragment only: nothing reaches the web
    # page's server, its logs or a Referer.
    assert page == "http://localhost:5173"
    assert "?" not in link and "#" not in link[len(page) + 1:]
    assert set(fields) == {"api", "localToken", "mode", "nativeToken", "ws"}
    # ... and in the shapes the editor's parser accepts, and no other.
    assert EDITOR_API_SHAPE.fullmatch(fields["api"]) and 1 <= int(EDITOR_API_SHAPE.fullmatch(fields["api"]).group(2)) <= 65535
    assert EDITOR_TOKEN_SHAPE.fullmatch(fields["localToken"])
    assert fields["mode"] == "native"
    assert EDITOR_TOKEN_SHAPE.fullmatch(fields["nativeToken"])
    assert EDITOR_SOCKET_SHAPE.fullmatch(fields["ws"])
    assert fields["ws"] == socket

    page, fields = _link_fields(build_web_bridge_url(
        "http://localhost:5173", "http://127.0.0.1:40501", local_token=LOCAL_TOKEN, mode="browser"
    ))
    assert fields == {"api": "http://127.0.0.1:40501", "localToken": LOCAL_TOKEN, "mode": "browser"}


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"mode": "desktop"}, "bridge mode must be 'browser' or 'native'"),
        ({"mode": "native"}, "native bridge link carries the runner's session token"),
        ({"mode": "browser", "native_token": NATIVE_TOKEN}, "browser bridge link carries neither"),
        ({"mode": "browser", "ws": "ws://127.0.0.1:41000/display/t0ken_abcdefghijklmnop"}, "browser bridge link carries neither"),
    ],
)
def test_bridge_link_refuses_what_the_editor_would_refuse(fields, message):
    fields.setdefault("mode", "browser")
    with pytest.raises(BotLabError, match=message):
        build_web_bridge_url("http://localhost:5173", "http://127.0.0.1:40501", local_token=LOCAL_TOKEN, **fields)
    with pytest.raises(BotLabError, match="bridge API address must be"):
        build_web_bridge_url("http://localhost:5173", "https://127.0.0.1:40501", local_token=LOCAL_TOKEN, mode="browser")
    with pytest.raises(BotLabError, match="BotLab web page URL"):
        build_web_bridge_url("http://localhost:5173/?x=1", "http://127.0.0.1:40501", local_token=LOCAL_TOKEN, mode="browser")


def test_resolve_editor_target_opens_the_web_page_by_default_and_the_runtime_only_on_demand(tmp_path, capsys):
    calls = []

    def installed():
        calls.append(1)
        return tmp_path

    def missing():
        raise BotLabError("Browser runtime v0 is not installed and no download source is configured.")

    # The web page is the bridge — the one named, or the default — and the
    # cache is never consulted for it, installed or not.
    assert resolve_editor_target(web_url="http://localhost:5173", local_ui=False, ensure_runtime=missing) == (
        None, "http://localhost:5173"
    )
    assert resolve_editor_target(web_url=None, local_ui=False, ensure_runtime=installed) == (
        None, DEFAULT_BOTLAB_WEB_URL
    )
    assert resolve_editor_target(web_url=None, local_ui=False, ensure_runtime=missing) == (
        None, DEFAULT_BOTLAB_WEB_URL
    )
    assert calls == []
    # The default, not a fallback: nothing is announced.
    assert capsys.readouterr().out == ""
    # The local UI is the cached runtime, and it is required: a missing one is
    # the cache's own error, never a switch to the web page.
    assert resolve_editor_target(web_url=None, local_ui=True, ensure_runtime=installed) == (tmp_path, None)
    with pytest.raises(BotLabError, match="not installed"):
        resolve_editor_target(web_url=None, local_ui=True, ensure_runtime=missing)
    assert calls == [1]
    assert capsys.readouterr().out == ""


def test_serve_project_in_bridge_mode_prints_and_opens_the_link(project_dir, monkeypatch, capsys):
    opened = []
    monkeypatch.setattr(socketserver.BaseServer, "serve_forever", lambda self: None)
    monkeypatch.setattr(_server.webbrowser, "open", opened.append)
    link = serve_project(project_dir, "127.0.0.1", 0, web_url=DEFAULT_BOTLAB_WEB_URL)
    assert opened == [link]
    page, fields = _link_fields(link)
    assert page == DEFAULT_BOTLAB_WEB_URL
    assert fields["mode"] == "browser"
    assert EDITOR_API_SHAPE.fullmatch(fields["api"])
    assert fields["localToken"] != LOCAL_TOKEN  # minted per run, never a constant
    assert EDITOR_TOKEN_SHAPE.fullmatch(fields["localToken"])
    out = capsys.readouterr().out
    assert "ready (the BotLab web page loads it through the local bridge)" in out
    assert f"  ➜  Web:     \x1b]8;;{link}\x07" in out
    assert f"  ➜  Bridge:  \x1b]8;;{fields['api']}\x07" in out
    assert f"Bridge:  \x1b]8;;{fields['api']}\x07" in out
    assert "Local:" not in out
    with pytest.raises(BotLabError, match="bridge requires --host 127.0.0.1"):
        serve_project(project_dir, "0.0.0.0", 0, open_browser=False, web_url=DEFAULT_BOTLAB_WEB_URL)
