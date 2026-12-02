"""CLI tests for build/validate/run argument handling (project logic is
covered by test_project.py)."""

from __future__ import annotations

import pytest

from botlab._cli import main
from tests.conftest import read_release_package


def test_version_reports_package_version(capsys):
    from botlab import __version__

    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"botlab {__version__}"


def test_build_writes_default_release_zip(project_dir, capsys, monkeypatch):
    monkeypatch.chdir(project_dir)
    assert main(["build"]) == 0
    output = project_dir / "release.zip"
    assert output.is_file()
    assert "release.zip" in capsys.readouterr().out
    release = read_release_package(output.read_bytes())
    assert release["export"]["format"] == "botlab-export"
    assert release["compiled"]["manifest"]["project"]["name"] == "Test Duck"


def test_build_supports_explicit_out_path(project_dir, tmp_path):
    target = tmp_path / "exports" / "my-release.zip"
    target.parent.mkdir()
    assert main(["build", str(project_dir), "--out", str(target)]) == 0
    assert target.is_file()
    assert (project_dir / "release.zip").exists() is False


def test_build_rejects_missing_output_directory(project_dir):
    target = project_dir / "nope" / "release.zip"
    assert main(["build", str(project_dir), "--out", str(target)]) == 2


def test_validate_reports_package_size(project_dir, capsys):
    assert main(["validate", str(project_dir)]) == 0
    assert "bytes" in capsys.readouterr().out


def test_run_no_server_writes_out(project_dir, tmp_path):
    target = tmp_path / "exported.zip"
    assert main(["run", str(project_dir), "--no-server", "--out", str(target)]) == 0
    assert target.is_file()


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

    monkeypatch.setattr("botlab._cli.create_release_package", deny)
    assert main(["validate", str(project_dir)]) == 2
    assert capsys.readouterr().err == "botlab: error: denied\n"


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
