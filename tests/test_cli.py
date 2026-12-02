"""CLI tests for build/validate/run argument handling (project logic is
covered by test_project.py)."""

from __future__ import annotations

import io
import zipfile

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


@pytest.mark.parametrize("project_fixture", ["modify_project_dir", "custom_controller_project_dir"])
def test_build_and_validate_report_a_planless_package(request, project_fixture, tmp_path, capsys):
    """Publishing does not depend on compiling: a modify= or custom-Controller project
    still exports (import-only), and build/validate say what the package cannot do."""
    project_dir = request.getfixturevalue(project_fixture)
    target = tmp_path / "exports" / "planless.zip"
    target.parent.mkdir()
    assert main(["build", str(project_dir), "--out", str(target)]) == 0
    assert "no compiled plan" in capsys.readouterr().out
    with zipfile.ZipFile(io.BytesIO(target.read_bytes())) as outer:
        assert set(outer.namelist()) == {"export.json", "project.botlab.zip"}
    assert main(["validate", str(project_dir)]) == 0
    assert "no compiled plan" in capsys.readouterr().out


def test_validate_prints_no_planless_note_for_a_compiled_project(project_dir, capsys):
    assert main(["validate", str(project_dir)]) == 0
    assert "no compiled plan" not in capsys.readouterr().out


def test_build_site_refuses_a_planless_package(modify_project_dir, tmp_path, monkeypatch, capsys):
    from botlab import _site

    # The site builder only checks embed.html exists before reading the package.
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "embed.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(_site, "ensure_browser_runtime", lambda: snapshot)
    site = tmp_path / "site"
    assert main(["build", str(modify_project_dir), "--site", str(site)]) == 2
    assert "carries no compiled plan" in capsys.readouterr().err
    assert not site.exists()


def test_run_out_refuses_to_serve_a_planless_package(modify_project_dir, tmp_path):
    """--out reviews the frozen package through /embed.html, which cannot play a
    project with no plan: refused before anything is written. --no-server writes
    the importable package alone."""
    target = tmp_path / "planless.zip"
    assert main(["run", str(modify_project_dir), "--out", str(target)]) == 2
    assert not target.exists()
    assert main(["run", str(modify_project_dir), "--no-server", "--out", str(target)]) == 0
    assert target.is_file()


def test_run_verbose_summarizes_a_planless_project(modify_project_dir, capsys, monkeypatch):
    monkeypatch.setenv("BOTLAB_VERBOSE", "1")
    assert main(["run", str(modify_project_dir), "--no-server"]) == 0
    out = capsys.readouterr().out
    assert "plan:" in out
    assert "no compiled plan" in out
