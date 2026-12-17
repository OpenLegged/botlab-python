"""The candidate gate must reject incomplete wheels before installing them."""

from __future__ import annotations

import runpy
import zipfile
from pathlib import Path

import pytest

VERIFY = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/verify_wheel.py"))


def _wheel(tmp_path: Path, *, missing_doc: bool = False) -> Path:
    wheel = tmp_path / "candidate.whl"
    names = ["botlab/_cli.py", "botlab/sdk/__init__.py", "botlab/_control_plan.py",
             "botlab/_runtime/run.py", "botlab/control/serve_service.py"]
    names.extend(f"botlab/docs/{name}" for name in VERIFY["DOCS"])
    if missing_doc:
        names.remove("botlab/docs/error-guide.md")
    with zipfile.ZipFile(wheel, "w") as archive:
        for name in names:
            archive.writestr(name, "fixture")
    return wheel


def test_gate_requires_bundled_docs(tmp_path):
    with pytest.raises(ValueError, match="error-guide.md"):
        VERIFY["verify_archive"](_wheel(tmp_path, missing_doc=True))


def test_gate_refuses_a_ui_snapshot_in_the_wheel(tmp_path):
    wheel = _wheel(tmp_path)
    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr("botlab/ui/index.html", "<html></html>")
    with pytest.raises(ValueError, match="ships no UI snapshot"):
        VERIFY["verify_archive"](wheel)


@pytest.mark.parametrize("name", ["hil.py", "hil/agent.py", "hil/gateway.py", "hil/protocol.py"])
def test_gate_refuses_leftover_hil_modules(tmp_path, name):
    wheel = _wheel(tmp_path)
    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr(f"botlab/{name}", "")
    with pytest.raises(ValueError, match="botlab.hil"):
        VERIFY["verify_archive"](wheel)


def test_candidate_acceptance_needs_the_browser_runtime(tmp_path):
    with pytest.raises(SystemExit) as error:
        VERIFY["main"]([str(_wheel(tmp_path)), "--out", str(tmp_path / "acceptance")])
    assert error.value.code == 2


def test_existing_output_environment_is_protected(tmp_path):
    out = tmp_path / "existing"
    out.mkdir()
    marker = out / "keep"
    marker.write_text("existing environment")
    with pytest.raises(SystemExit) as error:
        VERIFY["main"]([str(_wheel(tmp_path)), "--source-wheel", "--out", str(out)])
    assert error.value.code == 2
    assert marker.read_text() == "existing environment"


@pytest.mark.parametrize("name", ["assets/ort.wasm", "runtime/mujoco.wasm.br", "ui/pyodide.wasm.gz"])
def test_core_wheel_rejects_bundled_wasm(tmp_path, name):
    wheel = _wheel(tmp_path)
    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr(f"botlab/{name}", b"\x00asm")
    with pytest.raises(ValueError, match="must not contain WASM"):
        VERIFY["verify_archive"](wheel)


def test_core_wheel_without_wasm_passes(tmp_path):
    VERIFY["verify_archive"](_wheel(tmp_path))
