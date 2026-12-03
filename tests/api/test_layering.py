"""Layer boundary enforcement for topdown_agent/api/.

The api/ layer is a frontend-facing HTTP facade. It imports from runtime/ and
visualization/, never the reverse. A reverse import would (a) create a cycle
risk, and (b) leak HTTP concerns into business logic.

This test walks every .py file under topdown_agent/ that is NOT inside api/
and asserts that none of them import from topdown_agent.api.* — catching
accidental reverse imports before they land.
"""
from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2] / "topdown_agent"


def _collect_api_imports(py: Path) -> list[str]:
    tree = ast.parse(py.read_text(), filename=str(py))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "topdown_agent.api" or mod.startswith("topdown_agent.api."):
                hits.append(f"{py}:{node.lineno}: from {mod} import ...")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "topdown_agent.api" or alias.name.startswith(
                    "topdown_agent.api."
                ):
                    hits.append(f"{py}:{node.lineno}: import {alias.name}")
    return hits


def test_no_reverse_imports_from_api() -> None:
    violations: list[str] = []
    for py in ROOT.rglob("*.py"):
        if "api" in py.parts:
            continue
        violations.extend(_collect_api_imports(py))
    assert not violations, (
        "Reverse imports from topdown_agent.api detected — the api layer is a "
        "frontend HTTP facade and must not be depended on by runtime/, agent/, "
        "service/, or visualization/:\n  " + "\n  ".join(violations)
    )
