"""Read a deployed static controller without importing or running any project code."""

from __future__ import annotations

import json
from pathlib import Path

from ._errors import BotLabError
from ._host import HostSession
from ._json import json_value
from ._project import (
    PLAN_FILE,
    POLICY_CONTROLLER_PLAN_VERSION,
    LoadedProject,
    _is_safe_archive_path,
    _plan_entries,
    _plan_has_computation,
    _project_relative_assets,
    _requires_scene_callbacks,
    compiled_controller_envelope,
    is_standard_python_main,
    python_release_project_digest,
    walk_project_files,
)
from ._release import _compiled_plan
from ._runtime._results import is_runtime_result_file

MAX_PLAN_BYTES = 8 * 1024 * 1024


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise BotLabError(f"Duplicate Control Plan field {key!r}")
        result[key] = value
    return result


def _declarations(host: HostSession, manifest: dict) -> None:
    """Recreate host declarations from the *resolved* manifest, without rereading presets."""
    runtime = manifest["runtime"]
    project = manifest["project"]
    if (type(manifest["botlab"]) is not int or manifest["botlab"] != 1 or project["entry"] != "main.py"
            or runtime["language"] != "python" or runtime["simulator"] != "mujoco" or runtime["version"] != "3"):
        raise BotLabError("Unsupported Control Plan project or runtime")
    if runtime["controlHz"] is None or runtime["physicsHz"] is None:
        raise BotLabError("A Control Plan must declare both controlHz and physicsHz")
    parameters = {}
    for name, spec in manifest["parameters"].items():
        parameter = dict(spec)
        if parameter.pop("type") != "number":
            raise BotLabError(f"Unsupported parameter {name!r}")
        if "min" in parameter or "max" in parameter:
            parameter["range"] = [parameter.pop("min"), parameter.pop("max")]
        parameters[name] = parameter
    host.declare_project(
        project["name"], runtime["controlHz"], runtime["physicsHz"], parameters,
        manifest.get("respawn"), manifest.get("panels"),
    )
    if "observation" in manifest:
        obs = manifest["observation"]
        host.declare_observation({"schema": obs["schema"], "bodies": obs["worldBodies"]})
    for item in manifest["resources"]:
        source = item["source"]
        procedural = item["kind"] == "scene" and source.startswith("procedural://")
        if item["kind"] != "sensor" and not procedural and not _is_safe_archive_path(source):
            raise BotLabError(f"Control Plan resource must be local to the project: {source!r}")
        host.declare_resource(item["kind"], item["id"], source, None, item.get("provider"), item["config"])
        if "preset" in item:
            if not _is_safe_archive_path(item["preset"]):
                raise BotLabError("Invalid resource preset path")
            host.require_resource(item["id"], item["kind"])["preset"] = item["preset"]


def validate_control_plan(raw: bytes, files: dict[str, str], *, expected_digest: str | None = None) -> dict:
    """Verify the v1 ABI, graph and project text. Archive integrity belongs to the deployment."""
    if len(raw) > MAX_PLAN_BYTES:
        raise BotLabError("Control Plan exceeds 8 MiB")
    if not is_standard_python_main(files.get("main.py")) or not files.get("controller.py"):
        raise BotLabError("A static Control Plan requires controller.py and the standard main.py")
    try:
        document = json_value(json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys), "Control Plan")
        if not isinstance(document, dict) or set(document) != {"manifest", "compiledController"}:
            raise BotLabError("Expected a manifest and compiledController")
        manifest = document["manifest"]
        controller = document["compiledController"]
        plan = controller["plan"]
        if any(type(graph["version"]) is not int or graph["version"] != POLICY_CONTROLLER_PLAN_VERSION
               for graph in [plan, *_plan_entries(plan)]):
            raise BotLabError("Unsupported Control Plan version")
        if _plan_has_computation(plan) or _requires_scene_callbacks(manifest):
            raise BotLabError("A static Control Plan cannot execute compute() or Python scene effects")
        host = HostSession(None)
        _declarations(host, manifest)
        expected = compiled_controller_envelope(plan, manifest, files)
        # The CLI reads text using Python's universal newlines. An unpacked
        # local folder may still have CRLF. Deployment checks always require
        # the exact incoming text and the digest pinned in the build manifest.
        if (expected_digest is None and controller["projectDigest"] != expected["projectDigest"]
                and any("\r" in text for text in files.values())):
            normalized = {name: text.replace("\r\n", "\n").replace("\r", "\n") for name, text in files.items()}
            expected["projectDigest"] = python_release_project_digest(manifest, normalized)
        if (controller["projectDigest"] != expected["projectDigest"]
                or expected_digest is not None and expected_digest != expected["projectDigest"]):
            raise BotLabError("Control Plan projectDigest differs from the deployment or its sources")
        if (type(controller["version"]) is not int or type(controller["runtime"]["abi"]) is not int
                or controller != expected):
            raise BotLabError("Control Plan version, ABI or requiredNodeTypes do not match the graph")
        # Check the host's registration rules too (respawn conflicts, sensor widths).
        host.register_policy_controller(plan)
        if host.policy_controller_plan != plan:
            raise BotLabError("Control Plan has incomplete sensor dimensions")
        return document
    except (ValueError, KeyError, IndexError, AttributeError, TypeError, OverflowError, RecursionError) as error:
        raise BotLabError(f"Invalid Control Plan: {error}") from error


def load_control_plan(directory: Path) -> dict | None:
    """A plan's presence selects the static path. Never fall back to Python on error."""
    import botlab_host

    path = directory / PLAN_FILE
    if path.is_symlink():
        raise BotLabError("Control Plan must be a project file")
    if not path.exists():
        return None
    if not path.is_file() or path.stat().st_size > MAX_PLAN_BYTES:
        raise BotLabError("Expected a Control Plan file of at most 8 MiB")
    files = {}
    for name, entry in walk_project_files(directory):
        if name.startswith("assets/"):
            continue
        text = entry.read_bytes().decode("utf-8")
        if not is_runtime_result_file(name, text):
            files[name] = text
    document = validate_control_plan(path.read_bytes(), files)
    manifest = document["manifest"]
    _project_relative_assets(directory, files, manifest)
    state = botlab_host.project_state()
    state.reset(str(directory))
    _declarations(state._session(), manifest)
    botlab_host.finish_declaration()
    return document["compiledController"]["plan"]


def export_control_plan(project: LoadedProject) -> bytes:
    """Return the same UTF-8 document as compiled.json, with external resources."""
    artifact = _compiled_plan(project)
    if artifact is None:
        raise BotLabError(
            "A static control plan cannot run scene effects, compute(), Signal.action(modify=...) "
            "or a custom Controller.step(). Use the source project instead."
        )
    return artifact[1]
