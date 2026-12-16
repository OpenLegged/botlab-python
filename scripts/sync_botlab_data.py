#!/usr/bin/env python3
"""Mirror the data BotLab generates into this repository's test fixtures.

The Python SDK is authored in this repository: ``src/botlab/sdk/`` is the
single source of the flat modules BotLab serves in the browser, which it
references through its ``vendor/botlab-python`` submodule. Nothing in this
script touches it.

What flows the other way is data BotLab's own tests generate and this
repository replays:

- ``src/domain/python/golden/processors.json`` -> ``tests/fixtures/processors.json``:
  the processor-level golden traces ``processorGoldenExport.test.ts`` exports
  from the TypeScript engine. ``botlab._runtime.golden_check`` and
  ``tests/runtime/test_golden_replay.py`` replay them natively.
- ``scripts/fixtures/<name>`` -> ``tests/fixtures/<name>``: the shared
  conformance vectors (project digest, site runtime selection, display socket
  wire format, command input) that both repositories replay.

Never copy or edit these files by hand. A new or changed plan node travels
in three steps: commit the SDK and the native runner here; upgrade the
submodule in BotLab and add the TypeScript side of the node together with its
golden case; then bring the golden back with:

    python scripts/sync_botlab_data.py --botlab ../BotLab

Every source is checked before anything is written, so a moved or missing
file on the BotLab side leaves this repository untouched.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# BotLab checkout path -> this repository's path, mirrored byte for byte.
SHARED_DATA = {
    "src/domain/python/golden/processors.json": "tests/fixtures/processors.json",
    "scripts/fixtures/site-runtime-cases.json": "tests/fixtures/site-runtime-cases.json",
    "scripts/fixtures/project-digest-vectors.json": "tests/fixtures/project-digest-vectors.json",
    "scripts/fixtures/display-protocol.json": "tests/fixtures/display-protocol.json",
    "scripts/fixtures/command-input.json": "tests/fixtures/command-input.json",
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

    botlab = Path(args.botlab).expanduser().resolve()
    missing = [source for source in SHARED_DATA if not (botlab / source).is_file()]
    if missing:
        return fail(
            f"{botlab} is missing {', '.join(missing)}; a file BotLab generates "
            "moved — update SHARED_DATA in this script"
        )

    for source, target in SHARED_DATA.items():
        destination = REPO_ROOT / target
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(botlab / source, destination)
        print(f"synced {source} -> {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
