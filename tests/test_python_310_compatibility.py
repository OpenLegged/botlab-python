"""Python 3.8 is the supported floor: keep the sources importable there.

The CI matrix runs the whole suite on 3.10, which catches the code paths the
tests reach. This guard is the second net: it parses every packaged module and
script with the 3.8 grammar (newer syntax fails on any interpreter) and flags
stdlib names that only exist on 3.11+ where they are used unguarded, and the
3.10-only keyword arguments that fail only where they run.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOTS = ("src/botlab", "scripts")

# Bare names that are 3.11+ and have no 3.10 fallback worth guarding.
NEWER_NAMES = {
    "StrEnum": (3, 11), "TaskGroup": (3, 11), "ExceptionGroup": (3, 11),
    "BaseExceptionGroup": (3, 11), "LiteralString": (3, 11), "TypeVarTuple": (3, 11),
    "Unpack": (3, 11), "NotRequired": (3, 11), "Self": (3, 11), "assert_never": (3, 11),
    "dataclass_transform": (3, 11), "async_timeout": (3, 11),
    "override": (3, 12), "batched": (3, 12), "TypeAliasType": (3, 12), "Buffer": (3, 12),
    "deprecated": (3, 13), "ReadOnly": (3, 13), "TypeIs": (3, 13),
}
# attribute calls that need a guard in the same file
GUARDED_CALLS = {
    "add_note": "hasattr(",  # BaseException.add_note is 3.11+
}
# modules only imported with a fallback import next to them
GUARDED_IMPORTS = {"tomllib": "tomli"}
# keyword arguments that only exist from 3.10, and what to write instead
NEWER_KEYWORDS = {
    "zip": ("strict", "import `zip` from botlab._compat in this module"),
    "dataclass": ("slots", "import `SLOTS` from botlab._compat and write `@dataclass(**SLOTS)`"),
}
# where the compat layer is imported from: botlab._compat, or its public face botlab.compat
COMPAT_MODULES = {"_compat", "compat"}


def _sources():
    for root in SOURCE_ROOTS:
        yield from sorted((REPO_ROOT / root).rglob("*.py"))


def test_sources_parse_with_the_3_8_grammar():
    failures = []
    for path in _sources():
        text = path.read_text(encoding="utf-8")
        try:
            ast.parse(text, filename=str(path), feature_version=(3, 8))
        except SyntaxError as error:
            failures.append(f"{path.relative_to(REPO_ROOT)}:{error.lineno}: {error.msg}")
    assert not failures, "syntax newer than Python 3.8:\n" + "\n".join(failures)


def _module_name(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def test_sources_avoid_unguarded_3_11_plus_stdlib_names():
    problems = []
    for path in _sources():
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(path))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
                for alias in node.names:
                    imported.add(alias.name)
            elif isinstance(node, ast.Attribute):
                owner = _module_name(node.value)
                if owner == "datetime" and node.attr == "UTC":
                    problems.append(
                        f"{path.relative_to(REPO_ROOT)}:{node.lineno}: datetime.UTC is 3.11+; "
                        "use datetime.timezone.utc"
                    )
                if node.attr in GUARDED_CALLS and GUARDED_CALLS[node.attr] not in text:
                    problems.append(
                        f"{path.relative_to(REPO_ROOT)}:{node.lineno}: .{node.attr}() is 3.11+; "
                        f"guard it with `{GUARDED_CALLS[node.attr]}...)`"
                    )
            elif isinstance(node, ast.Name) and node.id in NEWER_NAMES:
                if node.id in imported:
                    problems.append(
                        f"{path.relative_to(REPO_ROOT)}:{node.lineno}: {node.id} is "
                        f"{NEWER_NAMES[node.id][0]}.{NEWER_NAMES[node.id][1]}+"
                    )
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "timeout" and _module_name(node.func.value) == "asyncio":
                    problems.append(
                        f"{path.relative_to(REPO_ROOT)}:{node.lineno}: asyncio.timeout is 3.11+"
                    )
        for module, fallback in GUARDED_IMPORTS.items():
            if module in imported and fallback not in imported:
                problems.append(
                    f"{path.relative_to(REPO_ROOT)}: imports {module} (3.11+) without the "
                    f"`{fallback}` fallback"
                )
    assert not problems, "\n".join(problems)


def test_sources_take_the_3_10_only_keywords_from_the_compat_layer():
    """``slots`` and ``strict`` raise TypeError on 3.8 and 3.9, and only where they run: as a
    module imports, or when a loop is first reached. ``botlab._compat`` has a ``zip`` for every
    supported interpreter and a ``SLOTS`` that is empty before 3.10."""
    problems = []
    for path in _sources():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        shimmed = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[-1] in COMPAT_MODULES:
                    shimmed.update(alias.name for alias in node.names)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            called = _module_name(node.func)
            for owner, (keyword, advice) in NEWER_KEYWORDS.items():
                if called not in (owner, f"builtins.{owner}", f"dataclasses.{owner}"):
                    continue
                if not any(argument.arg == keyword for argument in node.keywords):
                    continue
                if called == owner and owner in shimmed:
                    continue  # the bare name is bound to the compat layer's
                problems.append(
                    f"{path.relative_to(REPO_ROOT)}:{node.lineno}: {owner}({keyword}=...) is "
                    f"3.10+; {advice}"
                )
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("knows_legacy", [False, True])
def test_gateway_dial_passes_legacy_only_where_websockets_knows_it(monkeypatch, knows_legacy):
    """websockets 16.x (the Python 3.10 line) rejects ``legacy``; 17.1+ needs it."""
    import sys
    import types

    from botlab.hil import wsstream

    seen = {}

    def connect(url, **options):
        seen.update(options)
        if "legacy" in options and not knows_legacy:
            raise TypeError("connect() got an unexpected keyword argument 'legacy'")
        return "websocket"

    # The dial reads the flag off the signature, exactly like websockets publishes it.
    connect.__signature__ = inspect.Signature([
        inspect.Parameter("url", inspect.Parameter.VAR_POSITIONAL),
        inspect.Parameter("proxy", inspect.Parameter.KEYWORD_ONLY),
        inspect.Parameter("ping_interval", inspect.Parameter.KEYWORD_ONLY),
        *([inspect.Parameter("legacy", inspect.Parameter.KEYWORD_ONLY)] if knows_legacy else []),
    ])
    fake = types.ModuleType("websockets.sync.client")
    fake.connect = connect
    for name in ("websockets", "websockets.sync", "websockets.sync.client"):
        monkeypatch.setitem(sys.modules, name, fake)
    stream = wsstream.connect_gateway("ws://127.0.0.1:50060", "agent", "board", "token")
    assert stream.websocket == "websocket"
    assert ("legacy" in seen) is knows_legacy
    assert seen["compression"] is None and seen["proxy"] is None
    assert seen["additional_headers"] == [("Authorization", "Bearer token")]
