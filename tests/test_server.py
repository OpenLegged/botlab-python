"""Server tests: the local-project endpoint, quiet access logs, startup links.

The ``botlab run`` debug loop serves the editor at ``/?local=1``; the editor
loads the project through ``/local-project.json`` and resolves project assets
under ``/project/``. These tests pin that contract plus the log-noise
regression (per-file access logs) without starting a full server thread.
"""

from __future__ import annotations

import json
import threading
from contextlib import closing, contextmanager
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from botlab._errors import BotLabError
from botlab._server import (
    NativeRunnerBusyError,
    NativeRunnerStartError,
    NativeSession,
    local_project_payload,
    print_startup_banner,
    start_project_server,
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
