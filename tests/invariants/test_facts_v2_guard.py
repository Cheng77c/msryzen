"""Guards for facts v2 (P4-A1): every fact says what it read, and no decoy is told by substring.

Both are enumerated, not listed by hand: the first from ``TOOL_FACTS`` (every in-tree tool that
configures facts, run over its own healthy output), the second by walking every module under
``service/``. Each guard is shown to fire on a made-up violation (rule ⑰) in the same file, in
more than one way of writing it, so that it does not pass only because it looks for one spelling.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from topdown_agent.service import facts as facts_mod
from topdown_agent.service.specs import TOOL_SPECS

TOOL_FACTS = {n: s.facts for n, s in TOOL_SPECS.items() if s.facts and s.invocation == ()}

from tests.service.test_facts import _case_facts

SERVICE = Path(facts_mod.__file__).parent
_KNOWN_MODES = {"stream", "index"}
_NOT_FACTS = {"schema", "facts_status", "identification_rate"}


def _bad_v2_fields(name: str, fact: dict) -> list[str]:
    bad = []
    cov = fact.get("coverage")
    if not isinstance(cov, dict) or cov.get("mode") not in _KNOWN_MODES:
        bad.append(f"{name}: no coverage with a known mode ({cov!r})")
    elif cov.get("complete") is False and not cov.get("why"):
        bad.append(f"{name}: incomplete coverage without a why")
    if not (isinstance(fact.get("basis"), str) and fact["basis"]):
        bad.append(f"{name}: no basis")
    src = fact.get("source")
    if not (isinstance(src, dict) and isinstance(src.get("files"), list) and src["files"]):
        bad.append(f"{name}: no source files")
    return bad


@pytest.mark.parametrize("tool", sorted(TOOL_FACTS))
def test_every_fact_of_every_tool_says_what_it_read(tool: str, tmp_path: Path) -> None:
    got = _case_facts(tool, tmp_path)
    assert got["schema"] == 2 and got["facts_status"] == "ok", tool
    facts = {k: v for k, v in got.items() if k not in _NOT_FACTS}
    assert facts, f"{tool}: the healthy output produced no fact at all"
    bad = [m for name, fact in facts.items() for m in _bad_v2_fields(f"{tool}.{name}", fact)]
    assert not bad, bad


def test_the_coverage_guard_fires_on_a_fact_without_one() -> None:
    fact = {"count": 1, "basis": "x", "source": {"files": [{"path": "a"}]}}
    assert _bad_v2_fields("t.f", fact)                                    # no coverage
    assert _bad_v2_fields("t.f", {**fact, "coverage": {"mode": "unknown", "complete": None}})
    assert _bad_v2_fields("t.f", {**fact, "coverage": {"mode": "stream", "complete": False}})
    ok = {**fact, "coverage": {"mode": "stream", "complete": True}}
    assert not _bad_v2_fields("t.f", ok)
    assert _bad_v2_fields("t.f", {**ok, "basis": ""}) and _bad_v2_fields("t.f", {**ok, "source": {}})


def test_an_extractor_that_forgets_coverage_is_caught(monkeypatch: pytest.MonkeyPatch,
                                                      tmp_path: Path) -> None:
    """⑰ on the real path: drop `coverage` from one real extractor and the guard reports it."""
    real = facts_mod._table_rows

    def forgetful(*a, **k):
        fact = real(*a, **k)
        fact and fact.pop("coverage")
        return fact

    monkeypatch.setitem(facts_mod._EXTRACTORS, "table_rows", forgetful)
    got = _case_facts("abacus", tmp_path)
    assert any("no coverage" in m for m in _bad_v2_fields("abacus.proteins", got["proteins"]))


# ── no decoy by substring ───────────────────────────────────────────────────────

_TAGISH = {"tag", "decoy_tag", "decoy_prefix", "prefix", "decoy_label", "decoy_marker"}
_SEARCHES = {"find", "rfind", "count", "index", "rindex", "contains"}


def _tagish(node: ast.AST) -> bool:
    name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ""
    return name.lower() in _TAGISH


def _decoy_substring_hits(source: str) -> list[int]:
    """Line numbers where a decoy tag is looked for *inside* a value instead of at its declared end:
    ``tag in x`` / ``tag not in x`` (any ``x``: a cell, ``str(row)``, ``r[idx]``), or ``x.find(tag)``
    and the like. Accession matching must go through ``declarative.is_decoy``."""
    hits = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Compare) and any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
            if _tagish(node.left):
                hits.append(node.lineno)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr in _SEARCHES and node.args and _tagish(node.args[0])):
            hits.append(node.lineno)
    return hits


#: Where a name like `tag` is not a decoy tag. Each entry is (file, line count expected), with the reason.
ALLOWED: dict[str, tuple[int, str]] = {
    "hookkit.py": (1, "_count_tag counts an XML element name in an mzML, not a decoy tag"),
}


def test_no_module_under_service_looks_for_a_decoy_tag_by_substring() -> None:
    found = {}
    for path in sorted(SERVICE.rglob("*.py")):
        hits = _decoy_substring_hits(path.read_text(encoding="utf-8"))
        if hits:
            found[str(path.relative_to(SERVICE))] = hits
    unexpected = {f: h for f, h in found.items() if f not in ALLOWED or len(h) != ALLOWED[f][0]}
    assert not unexpected, f"decoy tag found by substring (use declarative.is_decoy): {unexpected}"


@pytest.mark.parametrize("snippet", [
    "def f(cell, tag):\n    return tag in cell\n",
    "def f(row, tag):\n    return tag in str(row)\n",
    "def f(r, idx, tag):\n    return sum(1 for r in rows if tag in r[idx])\n",
    "def f(cell, decoy_prefix):\n    return decoy_prefix not in cell\n",
    "def f(cell, tag):\n    return cell.find(tag) >= 0\n",
    "def f(rule, cell):\n    return rule.tag in cell\n",
    "def f(cell, prefix):\n    return cell.count(prefix) > 0\n",
])
def test_the_substring_guard_fires_on_each_way_of_writing_it(snippet: str) -> None:
    assert _decoy_substring_hits(snippet)


@pytest.mark.parametrize("snippet", [
    "def f(cell, tag):\n    return cell.startswith(tag)\n",
    "def f(cell, tag):\n    return all(x.endswith(tag) for x in cell.split(','))\n",
    "def f(name, allowed):\n    return name in allowed\n",
])
def test_the_substring_guard_leaves_the_declared_ends_alone(snippet: str) -> None:
    assert not _decoy_substring_hits(snippet)
