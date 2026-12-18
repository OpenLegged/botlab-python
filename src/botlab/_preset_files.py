"""Resolve a resource preset id to its ``(kind, config)`` from a project ``*.preset.yaml`` file."""

from __future__ import annotations

import os
from pathlib import Path

import yaml

from ._contract import PRESET_FILE_SUFFIX, RESOURCE_KINDS
from ._errors import BotLabError
from ._json import json_value


def _parse_preset_file(preset_path: Path) -> tuple[str, dict]:
    with preset_path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise BotLabError(f"A BotLab resource preset must be a mapping: {preset_path}")
    kind = data.pop("kind", None)
    if not isinstance(kind, str) or kind not in RESOURCE_KINDS:
        raise BotLabError(
            f"Resource preset kind must be one of: {', '.join(sorted(RESOURCE_KINDS))} "
            f"in {preset_path}"
        )
    return kind, data


def _preset_lookup(project_dir: Path):
    cache: dict[str, tuple[str, dict, bool]] = {}

    def lookup(preset_id: str):
        if preset_id in cache:
            return cache[preset_id]
        if preset_id.endswith(PRESET_FILE_SUFFIX):
            # Project-relative like the browser host's os.path.join(directory,
            # name): config/*.preset.yaml works, escapes do not.
            if os.path.isabs(preset_id) or ".." in preset_id.replace("\\", "/").split("/"):
                raise BotLabError(
                    f'BotLab resource preset "{preset_id}" must stay inside the project directory.'
                )
            preset_path = project_dir / preset_id
            if not preset_path.is_file():
                raise BotLabError(
                    f'BotLab resource preset file "{preset_id}" is not part of this project.'
                )
            kind, config = _parse_preset_file(preset_path)
            entry = (kind, json_value(config, f"preset {preset_id}"), True)
        else:
            raise BotLabError(
                f'resource preset "{preset_id}" must be a project-local '
                f"{PRESET_FILE_SUFFIX} file"
            )
        cache[preset_id] = entry
        return entry

    return lookup
