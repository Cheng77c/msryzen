"""Static guards on the toolpack channel's import graph.

A new service->runtime edge: `specs.py` currently touches neither
`topdown_agent.runtime` nor the `topdown_agent.service` package top level,
which is the only reason the existing service<->runtime cycle can be
resolved by importing `topdown_agent.runtime` first (~30 call sites do
exactly that). If `toolpacks.py` or `hookkit.py` reaches for either, that
priming stops working and the failure surfaces as an unrelated ImportError.

These read source with `ast` rather than importing, so a violation is reported
as a test failure naming the offending line.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
LEAF_MODULES = [
    REPO / "topdown_agent" / "service" / "toolpacks.py",
    REPO / "topdown_agent" / "service" / "hookkit.py",
]

# Modules a leaf may not pull in, directly or as a `from` source.
FORBIDDEN_FOR_LEAVES = ("topdown_agent.runtime", "topdown_agent.service.specs")


def _imports(path: Path) -> list[tuple[int, str, bool]]:
    """Yield (lineno, module, is_bare_dotted_import) for every import."""
    out: list[tuple[int, str, bool]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                out.append((node.lineno, alias.name, "." in alias.name and alias.asname is None))
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # relative import
                out.append((node.lineno, "." * node.level + (node.module or ""), False))
            else:
                out.append((node.lineno, node.module or "", False))
    return out


@pytest.mark.parametrize("path", LEAF_MODULES, ids=lambda p: p.name)
def test_leaf_modules_stay_leaves(path: Path):
    for lineno, module, _ in _imports(path):
        for banned in FORBIDDEN_FOR_LEAVES:
            assert not module.startswith(banned), (
                f"{path.name}:{lineno} imports {module!r}. This module must stay a leaf — "
                "see the module docstring on the service<->runtime cycle."
            )
        assert module != "topdown_agent.service", (
            f"{path.name}:{lineno} imports the service package top level, which runs "
            "service/__init__.py and re-enters the cycle."
        )


@pytest.mark.parametrize("path", LEAF_MODULES, ids=lambda p: p.name)
def test_leaf_relative_imports_are_siblings_only(path: Path):
    # `.models` / `.limits` are fine; `..runtime` would climb into the package
    # that closes the cycle.
    for lineno, module, _ in _imports(path):
        if module.startswith("."):
            assert not module.startswith(".."), f"{path.name}:{lineno} imports {module!r}"
