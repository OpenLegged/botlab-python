"""CLI tests for build/validate/run argument handling (project logic is
covered by test_project.py)."""

from __future__ import annotations

import io
import json
import zipfile

import pytest

from botlab._cli import main
from botlab._host import BotLabError
from botlab._site import read_project_archive
from tests.conftest import unpack_project_archive


def test_version_reports_package_version(capsys):
    from botlab import __version__

    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"botlab {__version__}"


def test_build_writes_default_project_archive(project_dir, capsys, monkeypatch):
    """`botlab build` writes the editor's botlab-project v1 package — sources and
    assets, no compiled.json — whatever the project could compile."""
    monkeypatch.chdir(project_dir)
    assert main(["build"]) == 0
    output = project_dir / "project.botlab.zip"
    assert output.is_file()
    out = capsys.readouterr().out
    assert "project.botlab.zip" in out
    assert "no compiled plan" not in out
    with zipfile.ZipFile(io.BytesIO(output.read_bytes())) as archive:
        assert {"botlab.project.json", "botlab.identity.json", "main.py", "controller.py"} <= set(archive.namelist())
        assert "compiled.json" not in archive.namelist()
    release = unpack_project_archive(output.read_bytes())
    assert release["compiled"] is None
    assert (release["workspace"]["format"], release["workspace"]["version"]) == ("botlab-project", 1)
    with pytest.raises(BotLabError, match="carries no compiled plan"):
        read_project_archive(output.read_bytes())


def test_build_mints_the_project_identity_once_and_validate_never_writes(project_dir, tmp_path_factory):
    """Every package carries botlab.identity.json like the editor's packages do:
    `build` (and `run`) mint it into the project folder once, so two builds of
    one project are the same bytes; `validate` only reports."""
    from botlab._project import PROJECT_IDENTITY_FILE

    assert main(["validate", str(project_dir)]) == 0
    assert not (project_dir / PROJECT_IDENTITY_FILE).exists()
    out = tmp_path_factory.mktemp("out")
    first, second = out / "first.zip", out / "second.zip"
    assert main(["build", str(project_dir), "--out", str(first)]) == 0
    identity = json.loads((project_dir / PROJECT_IDENTITY_FILE).read_text(encoding="utf-8"))
    assert set(identity) == {"id"} and len(identity["id"]) == 36
    assert main(["build", str(project_dir), "--out", str(second)]) == 0
    assert first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(io.BytesIO(first.read_bytes())) as archive:
        assert archive.read(PROJECT_IDENTITY_FILE) == (project_dir / PROJECT_IDENTITY_FILE).read_bytes()


def test_run_and_build_refuse_a_folder_that_is_not_a_project_and_write_nothing(tmp_path, capsys):
    """Minting the identity never touches a folder that is not a project: `run`
    and `build` refuse it with load_project's message and leave it as it was."""
    empty = tmp_path / "empty"
    empty.mkdir()
    for command in (["run", str(empty)], ["build", str(empty)]):
        assert main(command) == 2
        assert 'A BotLab project requires "main.py".' in capsys.readouterr().err
        assert list(empty.iterdir()) == []
    missing = tmp_path / "missing"
    assert main(["build", str(missing)]) == 2
    assert "Project directory does not exist" in capsys.readouterr().err
    assert not missing.exists()


def test_build_supports_explicit_out_path(project_dir, tmp_path):
    target = tmp_path / "exports" / "my-archive.zip"
    target.parent.mkdir()
    assert main(["build", str(project_dir), "--out", str(target)]) == 0
    assert target.is_file()
    assert (project_dir / "project.botlab.zip").exists() is False


def test_build_rejects_missing_output_directory(project_dir):
    target = project_dir / "nope" / "project.botlab.zip"
    assert main(["build", str(project_dir), "--out", str(target)]) == 2


def test_only_site_build_enforces_the_release_size_limit(project_dir, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("botlab._release.MAX_PYTHON_RELEASE_PACKAGE_BYTES", 1)
    assert main(["build", str(project_dir)]) == 0
    assert (project_dir / "project.botlab.zip").stat().st_size > 1
    assert main(["validate", str(project_dir)]) == 0

    site = tmp_path / "site"
    assert main(["build", str(project_dir), "--site", str(site)]) == 2
    assert "outside the 1..1-byte range" in capsys.readouterr().err
    assert not site.exists()


def test_validate_reports_archive_size(project_dir, capsys):
    assert main(["validate", str(project_dir)]) == 0
    assert "project archive would be" in capsys.readouterr().out
    assert not (project_dir / "project.botlab.zip").exists()


@pytest.mark.parametrize("execution", ["--browser", "--native"])
def test_run_headless_rejects_other_execution_flags(execution):
    with pytest.raises(SystemExit) as error:
        main(["run", "--headless", execution])
    assert error.value.code == 2


def test_docs_prints_bundled_docs_location(capsys):
    assert main(["docs"]) == 0
    out = capsys.readouterr().out
    assert "component-reference.md" in out
    assert "decision-table.md" in out
    assert "error-guide.md" in out


def test_run_rejects_a_report_outside_native_runs(project_dir, capsys):
    assert main(["run", str(project_dir), "--report", "r.json"]) == 2
    assert "not the editor debug loop" in capsys.readouterr().err


def test_run_reports_option_conflicts_before_loading_the_project(tmp_path, capsys):
    # Not a project: loading it would fail first unless the conflict check runs before load.
    assert main(["run", str(tmp_path / "missing"), "--report", "r.json"]) == 2
    assert "not the editor debug loop" in capsys.readouterr().err


def test_main_reports_oserror_subclasses_without_traceback(project_dir, capsys, monkeypatch):
    def deny(*_args, **_kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr("botlab._cli.create_project_archive", deny)
    assert main(["validate", str(project_dir)]) == 2
    assert capsys.readouterr().err == "botlab: error: denied\n"


@pytest.mark.parametrize("project_fixture", ["modify_project_dir", "custom_controller_project_dir"])
def test_build_and_validate_write_a_planless_project_archive(request, project_fixture, tmp_path_factory, capsys):
    """Publishing does not depend on compiling: a modify= or custom-Controller project
    gets the same package as any other — and build/validate need not apologize for
    it, since the package is the deliverable and only a site is out."""
    project_dir = request.getfixturevalue(project_fixture)
    target = tmp_path_factory.mktemp("exports") / "planless.zip"
    assert main(["build", str(project_dir), "--out", str(target)]) == 0
    assert "no compiled plan" not in capsys.readouterr().out
    with zipfile.ZipFile(io.BytesIO(target.read_bytes())) as archive:
        names = archive.namelist()
        assert names[0] == "botlab.project.json"
        assert "compiled.json" not in names
        assert json.loads(archive.read("botlab.project.json"))["version"] == 1
    assert main(["validate", str(project_dir)]) == 0
    assert "project archive would be" in capsys.readouterr().out


def test_build_site_refuses_a_planless_project(modify_project_dir, tmp_path, monkeypatch, capsys):
    """A site is assembled around a release.zip, which a project without a plan
    cannot have: refused before anything is written, package included."""
    from botlab import _site

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "embed.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(_site, "ensure_browser_runtime", lambda: snapshot)
    site = tmp_path / "site"
    target = tmp_path / "planless.zip"
    assert main(["build", str(modify_project_dir), "--site", str(site), "--out", str(target)]) == 2
    assert "carries no compiled plan" in capsys.readouterr().err
    assert not site.exists()
    assert not target.exists()


@pytest.fixture
def editor_run(monkeypatch, tmp_path):
    """A standard `run` that stops where the server would start: the runtime
    cache and the server are stubbed; everything before them (identity, load,
    compile, verbose summary) is real."""
    from botlab import _cli

    monkeypatch.setattr(_cli, "ensure_browser_runtime", lambda: tmp_path)
    monkeypatch.setattr(_cli, "serve_project", lambda *args, **kwargs: "http://127.0.0.1:0/")


def test_run_writes_no_zip(editor_run, project_dir, capsys):
    assert main(["run", str(project_dir)]) == 0
    assert list(project_dir.glob("*.zip")) == []
    out = capsys.readouterr().out
    assert "plan:" not in out


def test_run_verbose_prints_compile_summary(editor_run, project_dir, capsys, monkeypatch):
    monkeypatch.setenv("BOTLAB_VERBOSE", "1")
    assert main(["run", str(project_dir)]) == 0
    out = capsys.readouterr().out
    assert "plan:" in out
    assert "project" in out


def test_run_verbose_summarizes_a_planless_project(editor_run, modify_project_dir, capsys, monkeypatch):
    monkeypatch.setenv("BOTLAB_VERBOSE", "1")
    assert main(["run", str(modify_project_dir)]) == 0
    out = capsys.readouterr().out
    assert "plan:" in out
    assert "project archive is written all the same" in out


@pytest.mark.parametrize("action", ["sync", "export"])
def test_ui_requires_botlab_checkout(action, capsys, monkeypatch):
    monkeypatch.delenv("BOTLAB_REPO", raising=False)
    args = ["ui", action] + (["--out", "a.zip"] if action == "export" else [])
    assert main(args) == 2
    assert "BOTLAB_REPO" in capsys.readouterr().err


def test_ui_reads_checkout_from_env(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("BOTLAB_REPO", str(tmp_path / "missing"))
    seen = {}

    def fake_export(checkout, archive):
        seen["checkout"] = checkout
        return 0

    monkeypatch.setattr("botlab._cli.export_browser_runtime", fake_export)
    assert main(["ui", "export", "--out", str(tmp_path / "a.zip")]) == 0
    assert seen["checkout"] == (tmp_path / "missing").resolve()


# ---- where the editor comes from: the BotLab web page, or the cached runtime ----
# `botlab run` opens the BotLab web page bridged to the local server — by
# default, cached runtime or not; the cache is not even consulted. `--web`
# spells the default out, `--web-url` and `BOTLAB_WEB_URL` name another page.
# `--local-ui` (and `--hil`) serve the cached runtime instead and never bridge.


@pytest.fixture
def served(monkeypatch):
    """A standard `run` that stops where the server would start, recording how
    the server was asked to serve (the editor flags end up here)."""
    from botlab import _cli

    calls = []

    def serve(project_dir, host, port, **kwargs):
        calls.append({"host": host, "port": port, **kwargs})
        return "http://127.0.0.1:0/"

    monkeypatch.setattr(_cli, "serve_project", serve)
    monkeypatch.delenv("BOTLAB_WEB_URL", raising=False)
    return calls


@pytest.fixture
def runtime_installed(tmp_path, monkeypatch):
    """A cached browser runtime at `tmp_path`."""
    from botlab import _cli

    monkeypatch.setattr(_cli, "ensure_browser_runtime", lambda: tmp_path)


@pytest.fixture
def runtime_missing(monkeypatch):
    """No cached browser runtime and no download source: a fresh install."""
    from botlab import _cli

    def missing():
        raise BotLabError("Browser runtime vX is not installed and no download source is configured.")

    monkeypatch.setattr(_cli, "ensure_browser_runtime", missing)


@pytest.fixture
def native_run(monkeypatch):
    """`--native` stopped where the runner flow would start."""
    from botlab import _cli

    calls = []
    monkeypatch.setattr(_cli, "require_native_runtime", lambda: None)
    monkeypatch.setattr(_cli, "run_native", lambda project, project_dir, **kwargs: calls.append(kwargs) or 0)
    return calls


def test_run_editor_flags_parse():
    from botlab._cli import build_parser

    args = build_parser().parse_args(["run", "."])
    assert (args.web, args.web_url, args.local_ui) == (False, None, False)
    assert build_parser().parse_args(["run", ".", "--web"]).web is True
    assert build_parser().parse_args(["run", ".", "--local-ui"]).local_ui is True
    assert build_parser().parse_args(["run", ".", "--web-url", "http://localhost:5173"]).web_url == (
        "http://localhost:5173"
    )


@pytest.mark.parametrize("flag", ["--web", "--web-url http://localhost:5173"])
def test_run_refuses_local_ui_together_with_a_web_page(project_dir, capsys, flag):
    assert main(["run", str(project_dir), "--local-ui", *flag.split()]) == 2
    assert "--local-ui cannot be combined with --web or --web-url" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--web", "--web-url http://localhost:5173", "--local-ui"])
def test_run_refuses_editor_flags_with_headless(project_dir, capsys, flag):
    assert main(["run", str(project_dir), "--headless", *flag.split()]) == 2
    assert "--headless opens no editor" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--web", "--web-url http://localhost:5173"])
def test_run_hil_needs_the_local_editor_ui(project_dir, monkeypatch, capsys, flag):
    """HIL runs on the local UI: a flag asking for the web page contradicts it
    (BOTLAB_WEB_URL alone does not — `--hil` just ignores it, see test_hil_http)."""
    monkeypatch.setenv("BOTLAB_WEB_URL", "http://localhost:5173")
    assert main(["run", str(project_dir), "--hil", "x5", *flag.split()]) == 2
    err = capsys.readouterr().err
    assert "--hil needs the local editor UI" in err and "--local-ui" in err


def test_run_web_opens_the_default_page_without_consulting_the_cache(project_dir, served, monkeypatch):
    from botlab import _cli
    from botlab._server import DEFAULT_BOTLAB_WEB_URL

    def never():
        raise AssertionError("an explicit web page never consults the cached runtime")

    monkeypatch.setattr(_cli, "ensure_browser_runtime", never)
    assert main(["run", str(project_dir), "--web"]) == 0
    assert served == [{
        "host": "127.0.0.1", "port": 0, "open_browser": True,
        "ui_dir": None, "web_url": DEFAULT_BOTLAB_WEB_URL,
    }]


def test_run_web_url_opens_that_page_normalized(project_dir, served, monkeypatch):
    monkeypatch.setenv("BOTLAB_WEB_URL", "https://botlab.internal.example")
    assert main(["run", str(project_dir), "--web-url", "http://LOCALHOST:5173/", "--no-browser"]) == 0
    # --web-url beats the environment's page.
    assert served == [{
        "host": "127.0.0.1", "port": 0, "open_browser": False,
        "ui_dir": None, "web_url": "http://localhost:5173",
    }]


def test_run_web_prefers_the_configured_default_page(project_dir, served, monkeypatch):
    monkeypatch.setenv("BOTLAB_WEB_URL", "https://botlab.internal.example")
    assert main(["run", str(project_dir), "--web"]) == 0
    assert served[-1]["web_url"] == "https://botlab.internal.example"


@pytest.mark.parametrize("named_by", ["--web-url", "BOTLAB_WEB_URL"])
def test_run_refuses_an_invalid_web_url_before_touching_the_project(project_dir, served, capsys, monkeypatch, named_by):
    """The page is named by the flag or by the environment — which the default
    run honours too. Either way: refused before the identity is minted."""
    from botlab._project import PROJECT_IDENTITY_FILE

    flags = ["--web-url", "ftp://botlab.example"]
    if named_by == "BOTLAB_WEB_URL":
        monkeypatch.setenv("BOTLAB_WEB_URL", "ftp://botlab.example")
        flags = []
    assert main(["run", str(project_dir), *flags]) == 2
    assert "BotLab web page URL must be http:// or https://" in capsys.readouterr().err
    assert served == []
    assert not (project_dir / PROJECT_IDENTITY_FILE).exists()


def test_run_bridge_requires_a_loopback_host_and_names_the_way_out(project_dir, served, capsys):
    """The default run is the bridge, which only listens on loopback: a
    non-loopback --host is refused before the project is loaded — for a named
    page as for the default one — and the message says how to serve the LAN."""
    for flags in ([], ["--web"], ["--web-url", "http://localhost:5173"]):
        assert main(["run", str(project_dir), "--host", "0.0.0.0", *flags]) == 2
        err = capsys.readouterr().err
        assert "bridge requires --host 127.0.0.1 or localhost" in err and "--local-ui" in err
    assert served == []


def test_run_local_ui_serves_the_cached_runtime_on_the_lan(project_dir, tmp_path, served, runtime_installed):
    """`--host 0.0.0.0 --local-ui` is the LAN run: the cached runtime served
    as a static UI (HIL stays loopback-only), no bridge involved."""
    assert main(["run", str(project_dir), "--host", "0.0.0.0", "--local-ui", "--no-browser"]) == 0
    assert served == [{
        "host": "0.0.0.0", "port": 0, "open_browser": False,
        "ui_dir": tmp_path, "web_url": None,
    }]


def test_run_reads_the_web_page_from_the_environment_unless_local_ui(project_dir, tmp_path, served, runtime_installed, monkeypatch):
    monkeypatch.setenv("BOTLAB_WEB_URL", "http://localhost:5173")
    assert main(["run", str(project_dir)]) == 0
    assert (served[-1]["ui_dir"], served[-1]["web_url"]) == (None, "http://localhost:5173")
    assert main(["run", str(project_dir), "--local-ui"]) == 0
    assert (served[-1]["ui_dir"], served[-1]["web_url"]) == (tmp_path, None)


@pytest.mark.parametrize("runtime_fixture", ["runtime_installed", "runtime_missing"])
def test_run_opens_the_web_page_by_default_whatever_the_cache(project_dir, served, request, capsys, runtime_fixture):
    """`botlab run` opens the default BotLab web page through the bridge —
    on an install with a cached runtime exactly as on a fresh one. The cache
    is not consulted (so a missing one is no error) and nothing is announced:
    the web page is the default, not a fallback."""
    from botlab._server import DEFAULT_BOTLAB_WEB_URL

    request.getfixturevalue(runtime_fixture)
    assert main(["run", str(project_dir)]) == 0
    assert served == [{
        "host": "127.0.0.1", "port": 0, "open_browser": True,
        "ui_dir": None, "web_url": DEFAULT_BOTLAB_WEB_URL,
    }]
    assert capsys.readouterr().out == ""


def test_run_local_ui_without_a_cached_runtime_is_the_error(project_dir, served, runtime_missing, capsys):
    assert main(["run", str(project_dir), "--local-ui"]) == 2
    assert "botlab: error: Browser runtime vX is not installed" in capsys.readouterr().err
    assert served == []


def test_run_hil_without_a_cached_runtime_is_the_error(project_dir, served, runtime_missing, capsys):
    assert main(["run", str(project_dir), "--hil", "x5"]) == 2
    assert "Browser runtime vX is not installed" in capsys.readouterr().err
    assert served == []


def test_run_local_ui_serves_the_installed_runtime(project_dir, tmp_path, served, runtime_installed):
    """Only --local-ui opens the cached runtime; a plain run leaves it alone."""
    assert main(["run", str(project_dir), "--local-ui"]) == 0
    assert served == [{
        "host": "127.0.0.1", "port": 0, "open_browser": True,
        "ui_dir": tmp_path, "web_url": None,
    }]


def test_run_native_takes_the_web_page_or_the_local_ui(project_dir, tmp_path, native_run, runtime_installed, monkeypatch):
    from botlab import _cli
    from botlab._server import DEFAULT_BOTLAB_WEB_URL

    monkeypatch.delenv("BOTLAB_WEB_URL", raising=False)
    assert main(["run", str(project_dir), "--native", "--web-url", "http://localhost:5173/"]) == 0
    assert (native_run[-1]["ui_dir"], native_run[-1]["web_url"]) == (None, "http://localhost:5173")
    assert main(["run", str(project_dir), "--native", "--local-ui"]) == 0
    assert (native_run[-1]["ui_dir"], native_run[-1]["web_url"]) == (tmp_path, None)

    # A plain native run is the default like any other: the web page, with
    # the cached runtime left alone. The CLI resolves it and hands the native
    # flow exactly one of the two.
    def never():
        raise AssertionError("a plain native run opens the BotLab web page; the cached runtime is not consulted")

    monkeypatch.setattr(_cli, "ensure_browser_runtime", never)
    assert main(["run", str(project_dir), "--native"]) == 0
    assert (native_run[-1]["ui_dir"], native_run[-1]["web_url"]) == (None, DEFAULT_BOTLAB_WEB_URL)


def test_run_native_web_page_needs_no_cached_runtime(project_dir, native_run, runtime_missing, monkeypatch):
    monkeypatch.setenv("BOTLAB_WEB_URL", "http://localhost:5173")
    assert main(["run", str(project_dir), "--native", "--web", "--no-browser", "--port", "0"]) == 0
    assert native_run == [{
        "host": "127.0.0.1", "port": 0, "open_browser": False, "report_path": None,
        "ui_dir": None, "web_url": "http://localhost:5173",
    }]
