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
    for command in (["run", str(empty), "--no-server"], ["build", str(empty)]):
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


def test_validate_reports_archive_size(project_dir, capsys):
    assert main(["validate", str(project_dir)]) == 0
    assert "project archive would be" in capsys.readouterr().out
    assert not (project_dir / "project.botlab.zip").exists()


def test_run_no_server_writes_out(project_dir, tmp_path_factory):
    """--out is the project archive `botlab build` writes, plan or no plan. The
    outputs go outside the project folder: a zip left inside it is a file the
    package cannot carry, and the next command refuses it."""
    out = tmp_path_factory.mktemp("out")
    target = out / "exported.zip"
    assert main(["run", str(project_dir), "--no-server", "--out", str(target)]) == 0
    assert target.is_file()
    release = unpack_project_archive(target.read_bytes())
    assert release["compiled"] is None
    assert (release["workspace"]["format"], release["workspace"]["version"]) == ("botlab-project", 1)
    assert release["entries"]["controller.py"] == (project_dir / "controller.py").read_bytes()
    built = out / "built.zip"
    assert main(["build", str(project_dir), "--out", str(built)]) == 0
    assert target.read_bytes() == built.read_bytes()


def test_run_out_writes_the_archive_without_the_editor_runtime(project_dir, tmp_path, monkeypatch):
    """--out is packaging, not a run: it needs neither the browser runtime nor
    the server — a local run has no embed surface to preview the package on
    (`botlab build --site` builds one for any static server)."""
    from botlab import _cli

    def unexpected(*_args, **_kwargs):
        raise AssertionError("--out must not serve")

    monkeypatch.setattr(_cli, "serve_project", unexpected)
    monkeypatch.setattr(_cli, "ensure_browser_runtime", unexpected)
    target = tmp_path / "frozen.zip"
    assert main(["run", str(project_dir), "--out", str(target)]) == 0
    assert target.is_file()
    assert "compiled.json" not in unpack_project_archive(target.read_bytes())["entries"]


@pytest.mark.parametrize("execution", ["--browser", "--native"])
def test_run_headless_rejects_other_execution_flags(execution):
    with pytest.raises(SystemExit) as error:
        main(["run", "--headless", execution])
    assert error.value.code == 2


@pytest.mark.parametrize("option", [["--out", "release.zip"], ["--no-server"]])
def test_run_headless_rejects_release_only_options(option, tmp_path, capsys):
    assert main(["run", str(tmp_path), "--headless", *option]) == 2
    assert "--headless cannot be combined" in capsys.readouterr().err
    assert not (tmp_path / "release.zip").exists()


def test_docs_prints_bundled_docs_location(capsys):
    assert main(["docs"]) == 0
    out = capsys.readouterr().out
    assert "component-reference.md" in out
    assert "decision-table.md" in out
    assert "error-guide.md" in out


@pytest.mark.parametrize(
    "flags, message",
    [
        (["--headless", "--out", "x.zip"], "--headless cannot be combined"),
        (["--headless", "--no-server"], "--headless cannot be combined"),
        (["--out", "x.zip", "--report", "r.json"], "not --out"),
        (["--report", "r.json"], "not the editor debug loop"),
    ],
)
def test_run_rejects_conflicting_options(project_dir, capsys, flags, message):
    assert main(["run", str(project_dir), *flags]) == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags, message",
    [
        (["--out", "x.zip", "--report", "r.json"], "not --out"),
        (["--report", "r.json"], "not the editor debug loop"),
    ],
)
def test_run_reports_option_conflicts_before_loading_the_project(tmp_path, capsys, flags, message):
    # Not a project: loading it would fail first unless the conflict check runs before load.
    assert main(["run", str(tmp_path / "missing"), *flags]) == 2
    assert message in capsys.readouterr().err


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


def test_run_out_freezes_the_package_and_serves_nothing(modify_project_dir, tmp_path, capsys):
    """--out writes the project archive and stops: a local run has no embed
    surface to preview it on, so a planless project is as freezable as any
    other — only a site (`botlab build --site`) needs the plan."""
    target = tmp_path / "planless.zip"
    assert main(["run", str(modify_project_dir), "--out", str(target)]) == 0
    assert "compiled.json" not in unpack_project_archive(target.read_bytes())["entries"]
    out = capsys.readouterr().out
    assert f"wrote {target}" in out
    assert "no compiled plan" not in out


def test_run_no_server_writes_no_zip(project_dir, capsys):
    assert main(["run", str(project_dir), "--no-server"]) == 0
    assert list(project_dir.glob("*.zip")) == []
    out = capsys.readouterr().out
    assert "plan:" not in out


def test_run_verbose_prints_compile_summary(project_dir, capsys, monkeypatch):
    monkeypatch.setenv("BOTLAB_VERBOSE", "1")
    assert main(["run", str(project_dir), "--no-server"]) == 0
    out = capsys.readouterr().out
    assert "plan:" in out
    assert "project" in out


def test_run_verbose_summarizes_a_planless_project(modify_project_dir, capsys, monkeypatch):
    monkeypatch.setenv("BOTLAB_VERBOSE", "1")
    assert main(["run", str(modify_project_dir), "--no-server"]) == 0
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
