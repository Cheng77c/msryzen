"""Static guards on the toolpack channel's import graph.

Two failure modes are cheap to prevent statically and expensive to debug at
runtime:

1. **A new service->runtime edge.** `specs.py` currently touches neither
   `topdown_agent.runtime` nor the `topdown_agent.service` package top level,
   which is the only reason the existing service<->runtime cycle can be
   resolved by importing `topdown_agent.runtime` first (~30 call sites do
   exactly that). If `toolpacks.py` or `hookkit.py` reaches for either, that
   priming stops working and the failure surfaces as an unrelated ImportError.

2. **Dotted imports inside hooks.** A builtin tool's `hooks.py` is exec'd while
   `topdown_agent.service` is only partially initialised. `from X.Y import Z`
   and `import X.Y as Z` both work; a bare `import topdown_agent.service.hookkit`
   followed by dotted attribute access raises AttributeError instead.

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
HOOK_FILES = sorted((REPO / "topdown_agent" / "service" / "tooldefs").glob("*/hooks.py"))

# Modules a leaf may not pull in, directly or as a `from` source.
FORBIDDEN_FOR_LEAVES = ("topdown_agent.runtime", "topdown_agent.service.specs")
# What a builtin tool's hooks may not import (L2b 3.4): the layers above the tool
# definitions, and the service modules that run them.
HOOK_FORBIDDEN_PROJECT_MODULES = (
    "topdown_agent.runtime", "topdown_agent.agent", "topdown_agent.api",
    "topdown_agent.service.runner", "topdown_agent.service.store", "topdown_agent.service.job_manager",
)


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


@pytest.mark.skipif(not HOOK_FILES, reason="no toolpack hooks present")
@pytest.mark.parametrize("path", HOOK_FILES, ids=lambda p: p.parent.name)
def test_hooks_import_no_layer_above_them(path: Path):
    for lineno, module, _ in _imports(path):
        assert not module.startswith(HOOK_FORBIDDEN_PROJECT_MODULES), (
            f"{path.parent.name}/hooks.py:{lineno} imports {module!r}; builtin hooks may not "
            f"import {HOOK_FORBIDDEN_PROJECT_MODULES} (L2b 3.4)."
        )


@pytest.mark.skipif(not HOOK_FILES, reason="no toolpack hooks present")
@pytest.mark.parametrize("path", HOOK_FILES, ids=lambda p: p.parent.name)
def test_hooks_avoid_bare_dotted_imports(path: Path):
    # The partial-initialisation trap is the project's own packages; a stdlib
    # `import importlib.util` is complete when the hook body runs.
    for lineno, module, bare_dotted in _imports(path):
        assert not (bare_dotted and module.startswith("topdown_agent")), (
            f"{path.parent.name}/hooks.py:{lineno}: `import {module}` binds the top-level package, "
            "and hooks are exec'd while it is only partially initialised — dotted access then "
            f"raises AttributeError. Use `from {module} import ...` or `import {module} as ...`."
        )


@pytest.mark.skipif(not HOOK_FILES, reason="no toolpack hooks present")
@pytest.mark.parametrize("path", HOOK_FILES, ids=lambda p: p.parent.name)
def test_hooks_have_no_relative_imports(path: Path):
    # Hooks are loaded via spec_from_file_location under a synthetic parent
    # package that has no __path__, so relative imports cannot resolve.
    for lineno, module, _ in _imports(path):
        assert not module.startswith("."), (
            f"{path.parent.name}/hooks.py:{lineno} uses a relative import ({module!r}); "
            "toolpack hooks have no real parent package."
        )
