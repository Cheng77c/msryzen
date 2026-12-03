"""The generic steps a tool declaration drives: progress lines and parameter rules.

Callers go through :func:`parse_progress` and :func:`validate_inputs`, never through a
tool's callables directly, so a declared step and a hook are interchangeable:

* ``progress.patterns`` (tool.yaml): regular expressions tried in order on each log line.
  The first match is the progress; named groups ``percent``, ``current`` and ``total``
  fill those fields (``percent`` from ``current``/``total`` when only those are named).
  A line no pattern matches carries no progress. A tool without patterns uses its
  ``parse_progress`` hook, or the run executor's own parser.
* ``validate`` (tool.yaml): rules on parameter values. ``file_exists`` is checked after the
  tool's own input validation (its ``validate_inputs`` hook or the run executor's slot
  check): each named param, stripped, must be empty or an existing path. ``requires`` and
  ``conflicts`` are checked by the graph preflight, per step (:func:`rule_message`):
  ``requires`` refuses a step none of whose params is set (nor the run-level input the rule
  names), ``conflicts`` one any of whose params is set; both only ``when`` the condition
  holds, and ``at: submit`` only when the graph is submitted. A value in ``unset`` counts as
  not set. Messages are English and name ``{param}``, ``{step}`` and ``{context.labeling}``.

This module may import stdlib, ``.models`` and ``.hookkit`` only: the tool loader builds
:class:`ParamRule` while ``specs`` is being imported.
"""
from __future__ import annotations

import re
import string
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from .hookkit import build_progress_snapshot
from .models import ParamError, ToolProgress

if TYPE_CHECKING:
    from .specs import ToolSpec

#: The named groups a progress pattern may use.
PROGRESS_GROUPS = frozenset({"percent", "current", "total"})
#: The rule kinds a ``validate`` entry may name.
RULES = ("file_exists", "requires", "conflicts")
#: The ones the graph preflight checks (with an issue code), not the run.
PREFLIGHT_RULES = ("requires", "conflicts")
#: Names a message may use besides the rule's params.
MESSAGE_NAMES = ("step", "context.labeling")


@dataclass(frozen=True, slots=True)
class ParamRule:
    """One ``validate`` entry: ``rule`` over ``params``; ``message`` names them as ``{param}``."""
    rule: str
    params: tuple[str, ...]
    message: str
    code: str = ""
    when: tuple[str, str, Any] | None = None     # (param, "equals" | "truthy", value)
    on: str = "always"                           # always | submit
    run_input: str = ""                          # a run-level input that satisfies ``requires``
    unset: tuple[str, ...] = ("",)               # values (stripped) that count as not set


def parse_progress(spec: ToolSpec, line: str, params: dict[str, Any], started_at: str,
                   elapsed: float) -> ToolProgress | None:
    """The progress one log line of ``spec``'s program reports, or None."""
    if spec.progress_patterns:
        return _matched(spec.name, spec.progress_patterns, line, elapsed)
    fn = spec.hook("parse_progress")
    return None if fn is None else fn(line, params, started_at, elapsed)


def validate_inputs(spec: ToolSpec, inputs: tuple[Path, ...], params: dict[str, Any]) -> None:
    """Refuse a call ``spec`` cannot run. Raises the tool's own error, or ParamError for a rule."""
    fn = spec.hook("validate_inputs")
    if fn is not None:
        fn(inputs, params)
    for rule in (r for r in spec.validate_rules if r.rule == "file_exists"):
        failure = _file_exists(rule, params)
        if failure is not None:
            raise ParamError(failure)


def pattern_problems(regex: str) -> str | None:
    """Why ``regex`` cannot be a progress pattern, or None."""
    try:
        compiled = re.compile(regex)
    except re.error as exc:
        return f"not a regular expression: {exc}"
    unknown = sorted(set(compiled.groupindex) - PROGRESS_GROUPS)
    if unknown:
        return f"named groups {unknown}; a pattern names only {sorted(PROGRESS_GROUPS)}"
    return None


def rule_problems(rule: ParamRule, declared: set[str]) -> str | None:
    """Why ``rule`` cannot run on a tool declaring the params ``declared``, or None."""
    if rule.rule not in RULES:
        return f"rule {rule.rule!r} is not one of {list(RULES)}"
    undeclared = sorted((set(rule.params) | ({rule.when[0]} if rule.when else set())) - declared)
    if undeclared:
        return f"params {undeclared} are not declared"
    if (rule.rule in PREFLIGHT_RULES) != bool(rule.code):
        return "a requires or conflicts rule has a code; a file_exists rule has none"
    try:
        named = {field for _, field, _, _ in string.Formatter().parse(rule.message) if field is not None}
    except ValueError as exc:
        return f"message is not a format string: {exc}"
    allowed = set(rule.params) | (set(MESSAGE_NAMES) if rule.rule in PREFLIGHT_RULES else set())
    stray = sorted(named - allowed)
    if stray:
        return f"message names {stray}, which the rule does not check"
    try:
        # The values a rule formats are strings: a conversion or spec they cannot take fails here.
        rule.message.format_map(_message_values(rule, {}, "step", {}))
    except (ValueError, IndexError, KeyError, AttributeError) as exc:
        return f"message cannot be formatted with string values: {exc}"
    return None


def rule_message(rule: ParamRule, values: dict[str, Any], *, step: str, context: dict[str, Any],
                 run_inputs: dict[str, Any], submitting: bool) -> str | None:
    """The refusal a ``requires``/``conflicts`` rule gives a step with these ``values``, or None."""
    if rule.on == "submit" and not submitting:
        return None
    if rule.when is not None and not _holds(rule.when, values):
        return None
    given = [p for p in rule.params if str(values.get(p) or "").strip() not in rule.unset]
    failed = (not given and not run_inputs.get(rule.run_input)) if rule.rule == "requires" else bool(given)
    return rule.message.format_map(_message_values(rule, values, step, context)) if failed else None


def _holds(when: tuple[str, str, Any], values: dict[str, Any]) -> bool:
    param, op, expected = when
    if op == "truthy":
        return bool(values.get(param))
    return str(values.get(param)).lower() == str(expected).lower()


def _message_values(rule: ParamRule, values: dict[str, Any], step: str,
                    context: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {name: str(values.get(name) or "") for name in rule.params}
    return {**out, "step": step, "context": SimpleNamespace(labeling=str(context.get("labeling") or ""))}


def _matched(tool: str, patterns: tuple[str, ...], line: str, elapsed: float) -> ToolProgress | None:
    for pattern in patterns:
        found = re.search(pattern, line)
        if found is None:
            continue
        groups = found.groupdict()
        current = _int(groups.get("current"))
        total = _int(groups.get("total"))
        if groups.get("percent") is not None:
            percent: float | None = float(groups["percent"])
        elif current is not None and total:
            percent = round((current / total) * 100, 2)
        else:
            percent = None
        return build_progress_snapshot(tool, line, current, total, percent, elapsed)
    return None


def _int(text: str | None) -> int | None:
    return None if text is None else int(text)


def _file_exists(rule: ParamRule, params: dict[str, Any]) -> str | None:
    values = {name: str(params.get(name) or "").strip() for name in rule.params}
    for value in values.values():
        if value and not Path(value).exists():
            return rule.message.format_map(values)
    return None
