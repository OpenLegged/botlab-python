"""Unit tests for scripts/sync_botlab_data.py: BotLab-generated data, verbatim."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

# BotLab generates these; this repository replays them (tests/fixtures/).
SYNTHETIC_DATA = {
    "src/domain/python/golden/processors.json": '{"version": 1, "cases": [], "pendingTypes": []}\n',
    "scripts/fixtures/site-runtime-cases.json": '{"cases": [], "components": {}}\n',
    "scripts/fixtures/project-digest-vectors.json": '{"cases": []}\n',
    "scripts/fixtures/display-protocol.json": '{"meta": "", "downstream": [], "frame": {}, "upstream": []}\n',
    "scripts/fixtures/command-input.json": '{"gamepads": [], "nodes": [], "steps": []}\n',
}


@pytest.fixture()
def upstream(tmp_path: Path) -> Path:
    for relative, text in SYNTHETIC_DATA.items():
        path = tmp_path / "BotLab" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return tmp_path / "BotLab"


@pytest.fixture()
def dist_root(tmp_path: Path) -> Path:
    """A checkout whose SDK and runner are authored here, plus a stale fixture."""
    root = tmp_path / "dist"
    sdk = root / "src" / "botlab" / "sdk"
    sdk.mkdir(parents=True)
    (sdk / "_signal.py").write_text("# authored in this repository\n", encoding="utf-8")
    native = root / "src" / "botlab" / "_runtime" / "run.py"
    native.parent.mkdir(parents=True)
    native.write_text("# independent native runner\n", encoding="utf-8")
    stale = root / "tests" / "fixtures" / "processors.json"
    stale.parent.mkdir(parents=True)
    stale.write_text('{"stale": true}\n', encoding="utf-8")
    return root


def run_sync(upstream: Path, dist_root: Path) -> subprocess.CompletedProcess[str]:
    scripts = dist_root / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        Path(__file__).resolve().parent.parent / "scripts" / "sync_botlab_data.py",
        scripts / "sync_botlab_data.py",
    )
    return subprocess.run(
        [sys.executable, str(scripts / "sync_botlab_data.py"), "--botlab", str(upstream)],
        capture_output=True,
        text=True,
        timeout=30,
    )


def snapshot(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*") if path.is_file()
    }


def test_mirrors_botlab_generated_data_verbatim(upstream, dist_root):
    result = run_sync(upstream, dist_root)
    assert result.returncode == 0, result.stderr
    for relative in SYNTHETIC_DATA:
        assert (dist_root / "tests" / "fixtures" / Path(relative).name).read_bytes() == (
            upstream / relative
        ).read_bytes()
    # The stale golden copy was replaced, not merged.
    assert (dist_root / "tests" / "fixtures" / "processors.json").read_text(
        encoding="utf-8"
    ) == SYNTHETIC_DATA["src/domain/python/golden/processors.json"]


def test_never_touches_the_sdk_or_the_runner(upstream, dist_root):
    before = snapshot(dist_root / "src")
    assert run_sync(upstream, dist_root).returncode == 0
    assert snapshot(dist_root / "src") == before
    assert list((dist_root / "src" / "botlab" / "sdk").iterdir()) == [
        dist_root / "src" / "botlab" / "sdk" / "_signal.py"
    ]


def test_a_missing_source_fails_before_writing_anything(upstream, dist_root):
    (upstream / "scripts" / "fixtures" / "display-protocol.json").unlink()
    before = snapshot(dist_root)
    result = run_sync(upstream, dist_root)
    assert result.returncode == 1
    assert "display-protocol.json" in result.stderr
    # 输入不全时什么都不写：旧夹具原样保留。
    assert snapshot(dist_root) == {**before, "scripts/sync_botlab_data.py": snapshot(dist_root)["scripts/sync_botlab_data.py"]}


def test_the_botlab_sdk_directory_is_not_read(upstream, dist_root):
    # SDK 的真源在本仓：BotLab 那边有没有 python 包目录与同步无关。
    shutil.rmtree(upstream / "src" / "domain" / "python" / "botlab", ignore_errors=True)
    assert run_sync(upstream, dist_root).returncode == 0
    assert (dist_root / "tests" / "fixtures" / "processors.json").read_text(
        encoding="utf-8"
    ) == SYNTHETIC_DATA["src/domain/python/golden/processors.json"]
