#!/usr/bin/env python3
"""Mirror BotLab's browser Python SDK into this distribution.

The ``botlab`` package BotLab serves in the browser
(``src/domain/python/botlab/`` in the BotLab repository) is vendored verbatim
as this distribution's ``sdk`` subpackage. Only the flat browser SDK modules
are mirrored; the native ``botlab._runtime`` is owned by this repository and
must never be copied from BotLab. Re-sync after BotLab-side changes:

    python scripts/sync_sdk.py --botlab ../BotLab

The SDK copy is byte-for-byte with no local edits: the top-level
``botlab_host`` module the mirror imports is aliased to ``botlab._host`` at
import time in ``src/botlab/__init__.py``.

The conformance fixtures BotLab's own tests run against are mirrored the same
way: ``scripts/fixtures/<name>`` → ``tests/fixtures/<name>``. Both repositories
replay them (project digest, site runtime selection, display socket wire
format) so the two implementations cannot drift apart.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_SUBDIR = Path("src/domain/python/botlab")
TARGET_DIR = REPO_ROOT / "src" / "botlab" / "sdk"
FIXTURES_SUBDIR = Path("scripts/fixtures")
# BotLab scripts/fixtures/ file name → this repository's tests/fixtures/ path.
SHARED_FIXTURES = {
    "site-runtime-cases.json": Path("tests/fixtures/site-runtime-cases.json"),
    "project-digest-vectors.json": Path("tests/fixtures/project-digest-vectors.json"),
    "display-protocol.json": Path("tests/fixtures/display-protocol.json"),
    "command-input.json": Path("tests/fixtures/command-input.json"),
}


def fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--botlab",
        default=str(REPO_ROOT.parent / "BotLab"),
        help="BotLab monorepo checkout (default: sibling ../BotLab)",
    )
    args = parser.parse_args()

    source_root = Path(args.botlab).expanduser().resolve()
    source = source_root / PACKAGE_SUBDIR
    if not (source / "__init__.py").is_file():
        return fail(
            f"{source} is not the BotLab python package (missing __init__.py); "
            "pass --botlab <BotLab checkout>"
        )

    files = sorted(source.glob("*.py"))
    if not files or "__init__.py" not in {p.name for p in files}:
        return fail(f"{source} contains no SDK modules")

    unexpected = [
        p
        for p in source.iterdir()
        # _runtime 是旧原生 runner 的滞留副本——归 botlab-python 所有，不镜像；
        # 本仓移除它之前 sync 不应被它卡住（见 docs/local-python-runtime.md 迁移约定）。
        if not (p.name in ("__pycache__", "_runtime") and p.is_dir())
        and ((p.is_file() and p.suffix != ".py") or p.is_dir())
    ]
    if unexpected:
        names = ", ".join(sorted(p.name for p in unexpected))
        return fail(
            f"{source} contains non-module entries ({names}); the mirror ships "
            "only .py files — give data files a packaging story on the BotLab "
            "side first"
        )

    fixtures = source_root / FIXTURES_SUBDIR
    missing = [name for name in SHARED_FIXTURES if not (fixtures / name).is_file()]
    if missing:
        return fail(
            f"{fixtures} is missing {', '.join(missing)}; a shared conformance fixture "
            "moved on the BotLab side — update SHARED_FIXTURES in this script"
        )

    if TARGET_DIR.exists():
        shutil.rmtree(TARGET_DIR)
    TARGET_DIR.mkdir(parents=True)
    for path in files:
        shutil.copy2(path, TARGET_DIR / path.name)
    for name, target in SHARED_FIXTURES.items():
        (REPO_ROOT / target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fixtures / name, REPO_ROOT / target)

    print(f"synced {len(files)} SDK modules: {source} -> {TARGET_DIR}")
    print(f"synced {len(SHARED_FIXTURES)} conformance fixtures: {fixtures} -> {REPO_ROOT / 'tests/fixtures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
