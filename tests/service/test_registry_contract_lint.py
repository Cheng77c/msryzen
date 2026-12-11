"""E0: registry contract lint over the builtin tools (one rule x one tool = one case).

Existing violations are recorded in ``registry_lint_baseline.json`` (each with the
task that will clear it). The baseline can only shrink:
  * a violation that is not in the baseline        -> red ("new violation");
  * a baseline entry whose violation is gone       -> red ("remove it from the baseline").
Scope: origin == "builtin" (every builtin tool under packs/).
Prototype: /share/jubao/c2-logs/core-plan/lane6/lint_proto.py
"""
from __future__ import annotations

import dataclasses
import fnmatch
import inspect
import json
from pathlib import Path

import pytest

from topdown_agent.service import artifact_types, input_rules_checks, registry

_BASELINE_PATH = Path(__file__).with_name("registry_lint_baseline.json")

_TYPES = set(artifact_types.load().keys())


def _req_pats(s) -> list[str]:
    return [o.pattern for o in s.outputs if o.required] + [p for g in s.required_any for p in g]


RULES: dict[str, tuple[str, callable]] = {}


def rule(rid: str, why: str):
    def deco(fn):
        RULES[rid] = (why, fn)
        return fn
    return deco


@rule("L1", "judge needs evidence: without a required output, success rests on exit code alone (C11)")
def _l1(s):
    return [] if _req_pats(s) else ["no required output"]


@rule("L2", "accepting non-zero exit is only safe when a required output proves the run produced something")
def _l2(s):
    return (["accept_nonzero without required"]
            if s.accept_nonzero_exit_if_output_valid and not _req_pats(s) else [])


@rule("L3", "a required pattern that matches the tool's own staged input would be satisfied by the input (false success)")
def _l3(s):
    # Only a tool whose inputs are staged INTO the output directory can have one
    # satisfy a required pattern. msconvert deliberately stages nothing (its
    # products share its inputs' extensions; see its spec), so an input of the
    # same extension is never in the directory the verdict reads (P0-4).
    if not (s.staged_input_indexes or s.copy_reason == "writes_beside_inputs"
            or any(r.stage_as for r in s.inputs)):
        return []
    exts = {e for r in s.inputs for e in r.extensions} | set(s.supported_input_extensions)
    return [f"{p} matches input sample{e}" for p in _req_pats(s) for e in sorted(exts)
            if "/" not in p and fnmatch.fnmatchcase("sample" + e, p)]


@rule("L4", "slot/output types must exist in packs/_formats/types.yaml or typing and wiring silently degrade")
def _l4(s):
    t = [r.type for r in s.inputs] + [o.type for o in s.outputs]
    return [f"unknown type {x}" for x in sorted(set(t)) if x not in _TYPES and x != "file"]


@rule("L5", "a tool whose input slots are all optional can be submitted with no input and fail late")
def _l5(s):
    # Multi-format tools declare format-specific slots optional and require the group
    # via input_rules.groups (or legacy required_groups); binding and preflight enforce both.
    if any(r.required for r in s.inputs) or input_rules_checks.declared_required_groups(s):
        return []
    return ["all input slots optional"]


@rule("L6", "an unbounded primary numeric param lets the UI/agent submit nonsense that preflight cannot catch")
def _l6(s):
    return [n for n, p in s.param_defs.items()
            if p.primary and p.type in ("int", "float")
            and p.min_value is None and p.max_value is None and not p.enum_values]


@rule("L7", "every param needs a description: it is the only documentation the agent and the form show")
def _l7(s):
    return [n for n, p in s.param_defs.items() if not p.description.strip()]


@rule("L8", "preflight checks only int/enum: a str param with enum_values is not validated")
def _l8(s):
    return [n for n, p in s.param_defs.items() if p.type == "str" and p.enum_values]


@rule("L9", "JVM heap must come from one runtime declaration, not a literal -Xmx in each builder")
def _l9(s):
    try:
        return ["literal Xmx in builder"] if "Xmx" in inspect.getsource(s.build_command) else []
    except (OSError, TypeError):
        return []


@rule("L11", "expected_output_patterns must equal the OutputDecl patterns, or two sources of truth drift "
              "(meta.yml states outputs only; test_pack_builder_contracts checks it cannot state both)")
def _l11(s):
    a, b = set(s.expected_output_patterns), {o.pattern for o in s.outputs}
    if a - b:
        return [f"only in expected: {sorted(a - b)}"]
    return [f"only in outputs: {sorted(b - a)}"] if b - a else []


@rule("L12", "supported_input_extensions must cover every slot extension, or valid inputs are rejected")
def _l12(s):
    sup = {e.lower() for e in s.supported_input_extensions}
    miss = {e for r in s.inputs for e in r.extensions if e.lower() not in sup}
    return [f"slot ext not in supported: {sorted(miss)}"] if miss else []


@rule("L14", "facts must be configured, or the run summary/agent get no structured result")
def _l14(s):
    return [] if s.facts else ["no facts"]


def _tools() -> dict:
    return {n: s for n, s in registry.view(None).tools.items() if s.origin == "builtin"}


def _baseline() -> dict:
    return json.loads(_BASELINE_PATH.read_text())["rules"]


def lint_diff(rid: str, tool: str, violations: list[str], baseline: dict) -> tuple[list[str], list[str]]:
    """(new violations, stale baseline entries) for one rule x tool."""
    base = set(baseline.get(rid, {}).get(tool, {}).get("violations", []))
    got = set(violations)
    return sorted(got - base), sorted(base - got)


def _check(rid: str, tool: str, violations: list[str], baseline: dict) -> None:
    new, stale = lint_diff(rid, tool, violations, baseline)
    assert not new, f"{rid} {tool}: 新增违规 {new}（{RULES[rid][0]}）"
    assert not stale, (f"{rid} {tool}: 违规已修好，请从基线删除 {stale} "
                       f"(tests/service/registry_lint_baseline.json)")


_TOOLS = _tools()
_CASES = [(rid, n) for rid in RULES for n in sorted(_TOOLS)]


@pytest.mark.parametrize("rid,tool", _CASES, ids=[f"{r}-{n}" for r, n in _CASES])
def test_registry_lint(rid: str, tool: str) -> None:
    _check(rid, tool, RULES[rid][1](_TOOLS[tool]), _baseline())


def test_rule_count() -> None:
    assert len(RULES) == 12


def _assert_scope(tools: dict) -> None:
    """The lint's scope guard: scoped by an origin value, a renamed value must not leave
    it with no case."""
    assert len(tools) >= 30, f"the lint covers {len(tools)} builtin tools"


def test_the_scope_is_not_empty() -> None:
    _assert_scope(_TOOLS)
    assert len(_CASES) == len(RULES) * len(_TOOLS)


def test_an_empty_scope_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule 17 for the guard above: no builtin tool at all is red, not a quiet pass."""
    class _View:
        tools = {n: dataclasses.replace(s, origin="user") for n, s in _TOOLS.items()}
    monkeypatch.setattr(registry, "view", lambda workspace: _View())
    with pytest.raises(AssertionError, match="covers 0 builtin tools"):
        _assert_scope(_tools())


def test_baseline_entries_are_owned_and_known() -> None:
    """Every baseline entry names a task that clears it and refers to a real rule/tool."""
    base = _baseline()
    for rid, tools in base.items():
        assert rid in RULES, f"unknown rule {rid} in baseline"
        for tool, ent in tools.items():
            assert tool in _TOOLS, f"{rid}: baseline names unknown/non-in-tree tool {tool}"
            assert ent.get("owner", "").strip(), f"{rid} {tool}: baseline entry has no owner task"
            assert ent.get("violations"), f"{rid} {tool}: empty baseline entry, delete it"


# Rule 17: the lint must demonstrably go red on a fresh violation, and prompt on a stale entry.
def test_new_violation_is_caught() -> None:
    spec = dataclasses.replace(_TOOLS["toppic"], outputs=[
        dataclasses.replace(o, required=False) for o in _TOOLS["toppic"].outputs], required_any=())
    got = RULES["L1"][1](spec)
    assert got == ["no required output"]
    with pytest.raises(AssertionError, match="新增违规"):
        _check("L1", "toppic", got, {})


def test_fixed_but_still_in_baseline_is_flagged() -> None:
    fake = {"L1": {"toppic": {"owner": "P0-4", "violations": ["no required output"]}}}
    with pytest.raises(AssertionError, match="请从基线删除"):
        _check("L1", "toppic", RULES["L1"][1](_TOOLS["toppic"]), fake)


# Rule 17 for L3 after it learned about staging: still red where inputs are staged
# in, and silent where they are not.
def test_l3_flags_a_staged_input_that_would_satisfy_a_required_pattern() -> None:
    ms = _TOOLS["msconvert"]
    assert RULES["L3"][1](ms) == []                      # stages nothing: not flagged
    staged = dataclasses.replace(ms, staged_input_indexes=(0,))
    got = RULES["L3"][1](staged)
    assert any("*.mzML matches input sample.mzML" in v for v in got)


def test_l5_flags_tool_with_no_required_slot_or_group() -> None:
    # A multi-format tool passes L5 via its declared required input group; removing both
    # required slots and declared required groups must still trigger L5.
    topfd = _TOOLS["topfd"]
    assert RULES["L5"][1](topfd) == []
    unrequired = dataclasses.replace(topfd, required_groups=(), pack=None)
    assert RULES["L5"][1](unrequired) == ["all input slots optional"]
