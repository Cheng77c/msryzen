"""Retired workspace names must not reappear in product Python code."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[2] / "topdown_agent"
RETIRED = (
    ".tool-results",
    ".bash_output",
    ".tool-registry",
    "/tmp/topdown_workspace",
    "state/" "tool-results",
    ".subagents",
    ".artifacts",
    "autosearch_runs",
)


def _exempt_preview_key_ids(tree: ast.AST, rel: str) -> set[int]:
    """Allow the preview dict API key ``"autosearch_runs"`` in ``session_data.py``."""
    if rel != "runtime/session_data.py":
        return set()
    dicts = (n for n in ast.walk(tree) if isinstance(n, ast.Dict))
    return {
        id(k)
        for d in dicts
        for k in d.keys
        if isinstance(k, ast.Constant) and k.value == "autosearch_runs"
    }


def retired_literals(source: str, *, rel: str = "") -> list[str]:
    """Return retired strings present in Python string literals."""
    tree = ast.parse(source)
    exempt = _exempt_preview_key_ids(tree, rel)
    return sorted({
        old
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in exempt
        for old in RETIRED
        if old in node.value
    })


@pytest.mark.parametrize("literal", RETIRED)
def test_scanner_detects_retired_literal(literal: str) -> None:
    assert retired_literals(f"path = {literal!r}") == [literal]


def test_product_modules_do_not_use_retired_layout_literals() -> None:
    found = {}
    for path in PACKAGE.rglob("*.py"):
        rel = path.relative_to(PACKAGE)
        if rel.as_posix() == "workspace/layout.py" or (
            len(rel.parts) >= 3 and rel.parts[0] == "skills" and "scripts" in rel.parts[2:]
        ):
            continue
        hits = retired_literals(path.read_text(encoding="utf-8"), rel=rel.as_posix())
        if hits:
            found[rel.as_posix()] = hits
    assert not found, found


def test_presets_dir_is_registered_ro_non_session_and_not_hardcoded() -> None:
    from topdown_agent.workspace import layout

    assert layout.PRESETS_DIR == ".msryzen/presets"
    entry = next((d for d in layout.DIRS if d.rel == "presets"), None)
    assert entry is not None
    assert entry.bash is layout.Mount.RO
    assert entry.deleted_with_session is False
    assert layout.PRESETS_DIR in layout.bash_deny_write()

    hardcoded = []
    for path in PACKAGE.rglob("*.py"):
        rel = path.relative_to(PACKAGE).as_posix()
        if rel == "workspace/layout.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and ".msryzen/presets" in node.value:
                hardcoded.append(rel)
                break
    assert hardcoded == []
