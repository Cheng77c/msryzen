"""Attack P6 (L2b §2): origin has three values, and every judgement on it keeps its meaning.

`in_tree` and `toolpack` became `builtin` (L2b §4.3). Each row below is one place that
decides something by origin, with what it decides for each of the three values; a
judgement that still spelled an old value would read a builtin tool as unknown.
"""
from __future__ import annotations

import ast
import dataclasses
import re
from pathlib import Path

import pytest

from topdown_agent.service import tool_settings, toolsandbox, trust
from topdown_agent.service.packs import ORIGINS
from topdown_agent.service.specs import TOOL_SPECS, ToolSpec

ROOT = Path(__file__).resolve().parents[2]
SPEC = TOOL_SPECS["topfd"]


def _as(origin: str, **kw) -> ToolSpec:
    return dataclasses.replace(SPEC, origin=origin, **kw)


def _sandbox(origin: str) -> bool:
    return toolsandbox.should_sandbox(_as(origin))[0]


def _pack_dir(origin: str, tmp_path: Path) -> str:
    pack = SPEC.pack
    if origin == "user" and pack is not None:
        suite_dir = tmp_path / "reg" / "toolpacks" / "toppic-suite" / "1.0"
        pack = dataclasses.replace(pack, suite_dir=suite_dir, tool_dir=suite_dir / "tools" / SPEC.name)
    elif origin == "workspace" and pack is not None:
        suite_dir = tmp_path / "ws" / ".msryzen" / "toolpacks" / "toppic-suite" / "1.0"
        pack = dataclasses.replace(pack, suite_dir=suite_dir, tool_dir=suite_dir / "tools" / SPEC.name)
    got = trust.pack_dir_for(_as(origin, registry_root=str(tmp_path / "reg"), pack=pack), tmp_path / "ws")
    return "none" if got is None else ("workspace" if "ws" in got.parts else "registry")


#: (site, judgement, {origin: expected})
TABLE = [
    ("trust.pack_dir_for", lambda o, t: _pack_dir(o, t),
     {"builtin": "none", "user": "registry", "workspace": "workspace"}),
]


@pytest.mark.parametrize("site,judge,expected", TABLE, ids=[row[0] for row in TABLE])
@pytest.mark.parametrize("origin", ORIGINS)
def test_p6_each_judgement_by_origin(site, judge, expected, origin, tmp_path, monkeypatch):
    monkeypatch.setattr(tool_settings, "user_packs_dir", lambda root=None: tmp_path / "reg" / "packs")
    assert judge(origin, tmp_path) == expected[origin], site


@pytest.mark.parametrize("origin,sandboxed", [("builtin", False), ("user", True), ("workspace", True)])
def test_p6_the_tool_sandbox_follows_origin(origin, sandboxed, monkeypatch):
    monkeypatch.setattr(toolsandbox, "disabled", lambda: False)
    assert _sandbox(origin) is sandboxed


def test_p6_every_loaded_tool_has_one_of_three_origins():
    assert {s.origin for s in TOOL_SPECS.values()} == {"builtin"}
    assert ToolSpec.__dataclass_fields__["origin"].default == "builtin"


_OLD = re.compile(r"""["'](in_tree|toolpack)["']""")


def _names_old_origin(node: ast.AST) -> bool:
    if isinstance(node, ast.Compare) and "origin" in ast.unparse(node.left):
        return any(_OLD.search(ast.unparse(c)) for c in node.comparators)
    return (isinstance(node, ast.Call) and ast.unparse(node.func).endswith("getattr")
            and len(node.args) == 3 and bool(_OLD.search(ast.unparse(node.args[2]))))


def _origin_literals(tree: ast.AST) -> list[int]:
    """Lines comparing something named origin with an old value."""
    return [node.lineno for node in ast.walk(tree) if _names_old_origin(node)]


def test_p6_no_judgement_still_names_an_old_origin():
    found = []
    for f in sorted((ROOT / "topdown_agent").rglob("*.py")):
        found += [f"{f.relative_to(ROOT)}:{n}" for n in _origin_literals(ast.parse(f.read_text()))]
    assert found == []


def test_p6_the_scan_catches_an_old_value(tmp_path):
    """Rule 17: the scan goes red on each spelling it guards."""
    for src in ('if spec.origin == "in_tree": pass\n',
                'x = getattr(spec, "origin", "toolpack")\n',
                'ok = origin in ("in_tree", "user")\n'):
        assert _origin_literals(ast.parse(src)), src


def test_p6_sage_and_decoy_database_are_judged_like_every_builtin_tool(monkeypatch):
    """The two former repo packs are builtin now (D-068): not sandboxed, like the rest."""
    monkeypatch.setattr(toolsandbox, "disabled", lambda: False)
    verdicts = {name: toolsandbox.should_sandbox(spec) for name, spec in TOOL_SPECS.items()}
    assert verdicts["sage"] == verdicts["decoy-database"] == verdicts["topfd"] == (False, "builtin tool")
    assert set(verdicts.values()) == {(False, "builtin tool")}
