"""Declarative evaluator for meta.yml ``inputs[].where`` and ``graph_requires`` rules.

Evaluates closed, schema-validated graph constraints over a :class:`GraphView` without any
expression evaluator or tool-name branching. Only tools declaring ``where`` or ``graph_requires``
on ``ToolSpec.pack.meta`` trigger these checks.
"""
from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from . import input_rules_checks, message_templates
from .packs import schema_common
from .packs.graph import Binding, GraphView, Issue, StepView

_LEADING_NUM_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)(?:\s|$|[,:])")
_TAGGED_NUM_RE = re.compile(r"(?::|\()\s*([+-]?\d+(?:\.\d+)?)\s*\)?")
_ALLOWED_PLACEHOLDERS: frozenset[str] = frozenset({
    "step", "step_id", "rule", "role", "upstream", "upstream_step", "ancestor",
    "param", "upstream_param", "value", "count", "spectra_count", "offenders",
})


@dataclass(frozen=True, slots=True)
class _IssueContext:
    step_id: str
    rule_label: str
    default_field: str
    rule: Mapping[str, Any]
    default_code: str
    graph: GraphView
    role: str = ""


@dataclass(frozen=True, slots=True)
class _SlotContext:
    role: str
    optional: bool
    connected: bool
    explicit: tuple[Binding, ...]
    direct_parents: tuple[str, ...]
    ancestors: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _ClauseOutcome:
    passed: bool
    offenders: tuple[tuple[str, str], ...] = ()
    detail: str = ""


def _bool_coerced(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1"):
            return True
        if low in ("false", "0"):
            return False
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    return None


def _scalar_equals(actual: Any, expected: Any) -> bool:
    if isinstance(expected, bool):
        return _bool_coerced(actual) is expected
    if isinstance(expected, (int, float)):
        return not isinstance(actual, bool) and isinstance(actual, (int, float)) and actual == expected
    return actual == expected


def _in_allowed(actual: Any, allowed: Sequence[Any]) -> bool:
    if isinstance(actual, str):
        norm = actual.strip().lower()
        return any(
            (isinstance(item, str) and norm == item.strip().lower()) or _scalar_equals(actual, item)
            for item in allowed
        )
    return any(_scalar_equals(actual, item) for item in allowed)


def _param_matches(actual: Any, matcher: Any) -> bool:
    if not isinstance(matcher, Mapping):
        return _scalar_equals(actual, matcher)
    if "truthy" in matcher:
        return bool(actual) is bool(matcher["truthy"])
    if "equals" in matcher:
        return _scalar_equals(actual, matcher["equals"])
    if "not_equals" in matcher:
        return not _scalar_equals(actual, matcher["not_equals"])
    if "in" in matcher:
        return _in_allowed(actual, matcher["in"])
    return False


def _step_matches_params(graph: GraphView, step_id: str, expected: Mapping[str, Any]) -> tuple[bool, str]:
    first_key = next(iter(expected))
    for name, matcher in expected.items():
        if not _param_matches(graph.param_value(step_id, name), matcher):
            return False, name
    return True, first_key


def _when_holds(when: Mapping[str, Any] | None, step: StepView, graph: GraphView) -> bool:
    if not when:
        return True
    if when.get("at") == "submit" and not graph.submitting:
        return False
    min_spectra = when.get("min_spectra")
    if min_spectra is not None and len(graph.spectra) < int(min_spectra):
        return False
    anc_cap = when.get("ancestor_capability")
    if anc_cap is not None and not any(graph.capable(a, str(anc_cap)) for a in graph.ancestors(step.step_id)):
        return False
    par_cap = when.get("parent_capability")
    if par_cap is not None and not any(graph.capable(p, str(par_cap)) for p in graph.parents(step.step_id)):
        return False
    param_map = when.get("param")
    if isinstance(param_map, Mapping):
        matched, _ = _step_matches_params(graph, step.step_id, param_map)
        if not matched:
            return False
    return True


def _extract_str_masses(text: str) -> list[float]:
    masses: list[float] = []
    for entry in re.split(r"[;\n]+", text):
        chunk = entry.strip()
        if not chunk:
            continue
        lead = _LEADING_NUM_RE.match(chunk)
        if lead is not None:
            masses.append(float(lead.group(1)))
            continue
        for match in _TAGGED_NUM_RE.finditer(chunk):
            masses.append(float(match.group(1)))
    return masses


def _extract_mod_masses(value: Any) -> list[float]:
    if value is None or isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, str):
        return _extract_str_masses(value)
    if isinstance(value, Mapping):
        if "mass" in value and isinstance(value["mass"], (int, float)) and not isinstance(value["mass"], bool):
            return [float(value["mass"])]
        return [m for item in value.values() for m in _extract_mod_masses(item)]
    if isinstance(value, Sequence):
        return [m for item in value for m in _extract_mod_masses(item)]
    return []


def _has_mass(value: Any, target: float, tolerance: float) -> bool:
    return any(abs(mass - target) <= tolerance for mass in _extract_mod_masses(value))


def _merge_param(step_id: str, graph: GraphView) -> str | None:
    step = graph.steps.get(step_id)
    if step is None:
        return None
    for param in step.fanout_blocked_by:
        if _bool_coerced(graph.param_value(step_id, param, False)) is True:
            return param
    return None


def _types_compatible(produced: str, expected: str) -> bool:
    return produced == expected or produced.startswith(f"{expected}.")


def _any_upstream_matches_type(slot_type: str, upstream_ids: Collection[str], graph: GraphView) -> bool:
    typed_steps = [graph.steps[s] for s in upstream_ids if s in graph.steps and graph.steps[s].output_types]
    if not typed_steps:
        return bool(upstream_ids)
    return any(_types_compatible(out_t, slot_type) for st in typed_steps for out_t in st.output_types)


def _resolve_slot(
    slot: Mapping[str, Any],
    required_groups: Collection[str],
    step: StepView,
    graph: GraphView,
) -> _SlotContext:
    role = str(slot["role"])
    optional = bool(slot.get("optional")) or (slot.get("required") is False and role not in required_groups)
    explicit = tuple(b for b in step.inputs if b.name == role)
    if explicit:
        direct = tuple(sorted({b.step_source for b in explicit if b.step_source and b.step_source in graph.steps}))
        anc: set[str] = set(direct)
        for parent_id in direct:
            anc.update(graph.ancestors(parent_id))
        return _SlotContext(role, optional, True, explicit, direct, tuple(sorted(anc)))

    parents = tuple(sorted({p for p in graph.parents(step.step_id) if p in graph.steps}))
    ancestors = tuple(sorted(a for a in graph.ancestors(step.step_id) if a in graph.steps))
    if not optional:
        return _SlotContext(role, False, bool(parents), (), parents, ancestors)
    slot_type = slot.get("type")
    connected = (
        _any_upstream_matches_type(str(slot_type), ancestors, graph)
        if slot_type
        else bool(parents)
    )
    return _SlotContext(role, True, connected, (), parents, ancestors)


def _placeholder_values(
    ctx: _IssueContext,
    outcome: _ClauseOutcome,
    offender: tuple[str, str] | None = None,
) -> dict[str, str]:
    sid, pname = offender if offender is not None else (outcome.offenders[0] if outcome.offenders else ("", ""))
    raw_val: Any = None
    if not pname:
        when = ctx.rule.get("when")
        when_param = when.get("param") if isinstance(when, Mapping) else None
        if isinstance(when_param, Mapping) and len(when_param) == 1:
            pname = str(next(iter(when_param)))
            raw_val = ctx.graph.param_value(ctx.step_id, pname)
    elif sid:
        raw_val = ctx.graph.param_value(sid, pname)
    else:
        raw_val = ctx.graph.param_value(ctx.step_id, pname)
    count = str(len(ctx.graph.spectra))
    val_str = "" if raw_val is None else str(raw_val)
    return {
        "step": ctx.step_id, "step_id": ctx.step_id, "rule": ctx.rule_label, "role": ctx.role,
        "upstream": sid, "upstream_step": sid, "ancestor": sid, "param": pname, "upstream_param": pname,
        "value": val_str, "count": count, "spectra_count": count,
        "offenders": ", ".join(s for s, _ in outcome.offenders),
    }


def _format_message(
    step_id: str,
    rule_label: str,
    custom: str | None,
    detail: str,
    placeholders: Mapping[str, str] | None = None,
) -> str:
    if custom and custom.strip():
        body = custom.strip()
        if placeholders is not None:
            body = message_templates.render_template(body, placeholders, allowed=_ALLOWED_PLACEHOLDERS)
    else:
        body = detail
    return f"step '{step_id}' [{rule_label}]: {body}"


def _eval_capability_only(
    cap: str,
    match: str,
    allow_empty: bool,
    candidates: Sequence[str],
    graph: GraphView,
) -> _ClauseOutcome:
    capable_ids = [sid for sid in candidates if graph.capable(sid, cap)]
    if match == "any":
        if capable_ids:
            return _ClauseOutcome(True)
        return _ClauseOutcome(False, detail=f"requires at least one step with capability '{cap}'")
    if match == "none":
        if not capable_ids:
            return _ClauseOutcome(True)
        offenders = tuple((sid, "") for sid in capable_ids)
        return _ClauseOutcome(
            False,
            offenders=offenders,
            detail=f"forbids capability '{cap}' (found {', '.join(capable_ids)})",
        )
    if not candidates:
        return _ClauseOutcome(allow_empty, detail=f"no candidate steps found for capability '{cap}'")
    missing = [sid for sid in candidates if sid not in capable_ids]
    if not missing:
        return _ClauseOutcome(True)
    return _ClauseOutcome(
        False,
        offenders=tuple((sid, "") for sid in missing),
        detail=f"all candidate steps must have capability '{cap}' (missing on {', '.join(missing)})",
    )


def _eval_capability_params(
    clause: Mapping[str, Any],
    candidates: Sequence[str],
    graph: GraphView,
) -> _ClauseOutcome:
    cap = str(clause["capability"])
    match = str(clause.get("match", "any"))
    allow_empty = bool(clause.get("allow_empty", False))
    param_map = clause["param"]
    capable_ids = [sid for sid in candidates if graph.capable(sid, cap)]
    good: list[tuple[str, str]] = []
    bad: list[tuple[str, str]] = []
    for sid in capable_ids:
        ok, key = _step_matches_params(graph, sid, param_map)
        (good if ok else bad).append((sid, key))

    if match == "any":
        if good:
            return _ClauseOutcome(True)
        return _ClauseOutcome(False, detail=f"requires a '{cap}' step matching params {dict(param_map)}")
    if match == "none":
        if not good:
            return _ClauseOutcome(True)
        names = ", ".join(sid for sid, _ in good)
        return _ClauseOutcome(
            False,
            offenders=tuple(good),
            detail=f"forbids '{cap}' step(s) {names} matching params {dict(param_map)}",
        )
    if not capable_ids:
        return _ClauseOutcome(allow_empty, detail=f"no '{cap}' step found to satisfy params {dict(param_map)}")
    if not bad:
        return _ClauseOutcome(True)
    names = ", ".join(sid for sid, _ in bad)
    return _ClauseOutcome(
        False,
        offenders=tuple(bad),
        detail=f"'{cap}' step(s) {names} do not satisfy params {dict(param_map)}",
    )


def _eval_node_clause(clause: Mapping[str, Any], candidates: Sequence[str], graph: GraphView) -> _ClauseOutcome:
    if "param" in clause:
        return _eval_capability_params(clause, candidates, graph)
    return _eval_capability_only(
        str(clause["capability"]),
        str(clause.get("match", "any")),
        bool(clause.get("allow_empty", False)),
        candidates,
        graph,
    )


def _eval_ancestor_mods(clause: Mapping[str, Any], step: StepView, graph: GraphView) -> _ClauseOutcome:
    target = float(clause["contains_mass"])
    tol = float(clause.get("tolerance", 0.01))
    cap = str(clause.get("capability", "psm_search"))
    param_name = str(clause.get("param", "variable_mods"))
    scope = str(clause.get("scope", "ancestor"))
    match = str(clause["match"])

    pool = sorted(graph.steps) if scope == "graph" else sorted(graph.ancestors(step.step_id))
    capable_ids = [sid for sid in pool if graph.capable(sid, cap)]
    if not capable_ids:
        return _ClauseOutcome(False, detail=f"no {scope} step with capability '{cap}' found for mass {target}")

    matched = [sid for sid in capable_ids if _has_mass(graph.param_value(sid, param_name), target, tol)]
    if match == "any":
        if matched:
            return _ClauseOutcome(True)
        return _ClauseOutcome(
            False,
            detail=(
                f"no {scope} '{cap}' step ({', '.join(capable_ids)}) "
                f"defines mass {target} (+/-{tol}) in '{param_name}'"
            ),
        )
    missing = [sid for sid in capable_ids if sid not in matched]
    if not missing:
        return _ClauseOutcome(True)
    return _ClauseOutcome(
        False,
        offenders=tuple((sid, param_name) for sid in missing),
        detail=f"{scope} '{cap}' step(s) {', '.join(missing)} do not define mass {target} (+/-{tol}) in '{param_name}'",
    )


def _eval_input_binding(clause: Mapping[str, Any], step: StepView, graph: GraphView) -> _ClauseOutcome:
    role = clause.get("role")
    excluded = set(clause.get("exclude_roles") or ())
    bindings = [b for b in step.inputs if (role is None or b.name == role) and b.name not in excluded]
    if clause.get("required") and not bindings:
        return _ClauseOutcome(False, detail="missing required explicit input binding")
    want_source = clause.get("source")
    if want_source is not None and not any(b.source == want_source for b in bindings):
        return _ClauseOutcome(False, detail=f"requires an input binding from '{want_source}'")
    forbid_cap = clause.get("not_from_capability")
    if forbid_cap is not None:
        bad = sorted(
            {b.step_source for b in bindings if b.step_source and graph.capable(b.step_source, str(forbid_cap))},
        )
        if bad:
            return _ClauseOutcome(
                False,
                offenders=tuple((sid, "") for sid in bad),
                detail=f"input binding must not come from step(s) {', '.join(bad)} with capability '{forbid_cap}'",
            )
    return _ClauseOutcome(True)


def _eval_any_of(subclauses: Sequence[Mapping[str, Any]], step: StepView, graph: GraphView) -> _ClauseOutcome:
    details: list[str] = []
    for sub in subclauses:
        outcome = _eval_clause(sub, step, graph)
        if outcome.passed:
            return _ClauseOutcome(True)
        if outcome.detail:
            details.append(outcome.detail)
    return _ClauseOutcome(False, detail="none of the alternatives held: " + "; ".join(details))


def _eval_clause(clause: Mapping[str, Any], step: StepView, graph: GraphView) -> _ClauseOutcome:
    if "ancestor_capability" in clause:
        cap = str(clause["ancestor_capability"])
        return _eval_capability_only(cap, "any", False, sorted(graph.ancestors(step.step_id)), graph)
    if "ancestor" in clause:
        return _eval_node_clause(clause["ancestor"], sorted(graph.ancestors(step.step_id)), graph)
    if "parent" in clause:
        return _eval_node_clause(clause["parent"], sorted(set(graph.parents(step.step_id))), graph)
    if "graph_has" in clause:
        return _eval_node_clause(clause["graph_has"], sorted(graph.steps), graph)
    if "ancestor_mods" in clause:
        return _eval_ancestor_mods(clause["ancestor_mods"], step, graph)
    if "input_binding" in clause:
        return _eval_input_binding(clause["input_binding"], step, graph)
    if "any_of" in clause:
        return _eval_any_of(clause["any_of"], step, graph)
    return _ClauseOutcome(True)


def _issues_from_outcome(outcome: _ClauseOutcome, ctx: _IssueContext) -> list[Issue]:
    if outcome.passed:
        return []
    severity = str(ctx.rule.get("severity", "error"))
    code = str(ctx.rule.get("code") or ctx.default_code)
    late = bool(ctx.rule.get("late", False))
    custom_msg = ctx.rule.get("message")
    explicit_field = ctx.rule.get("field")
    if explicit_field:
        field_name = f"steps.{ctx.step_id}.{explicit_field}"
        msg = _format_message(
            ctx.step_id, ctx.rule_label, custom_msg, outcome.detail, _placeholder_values(ctx, outcome),
        )
        return [Issue(severity, code, field_name, msg, late=late)]

    param_offenders = [(sid, pname) for sid, pname in outcome.offenders if pname]
    if param_offenders:
        return [
            Issue(
                severity,
                code,
                f"steps.{sid}.params.{pname}",
                _format_message(
                    ctx.step_id,
                    ctx.rule_label,
                    custom_msg,
                    f"upstream step '{sid}' param '{pname}' violates rule",
                    _placeholder_values(ctx, outcome, (sid, pname)),
                ),
                late=late,
            )
            for sid, pname in param_offenders
        ]
    msg = _format_message(
        ctx.step_id, ctx.rule_label, custom_msg, outcome.detail, _placeholder_values(ctx, outcome),
    )
    return [Issue(severity, code, ctx.default_field, msg, late=late)]


def _check_where_merged(where: Mapping[str, Any], ctx: _SlotContext, graph: GraphView) -> _ClauseOutcome:
    want_merged = bool(where["merged"])
    converters = [
        (aid, param)
        for aid in ctx.ancestors
        if graph.capable(aid, "format_converter") and (param := _merge_param(aid, graph)) is not None
    ]
    is_merged = bool(converters) and len(graph.spectra) >= 2
    if is_merged is want_merged:
        return _ClauseOutcome(True)
    if not want_merged:
        first_id, first_param = converters[0]
        return _ClauseOutcome(
            False,
            offenders=((first_id, first_param),),
            detail=f"slot '{ctx.role}' receives merged spectra from '{first_id}.{first_param}'",
        )
    return _ClauseOutcome(False, detail=f"slot '{ctx.role}' requires merged spectra input")


def _collect_where_outcomes(
    where: Mapping[str, Any],
    ctx: _SlotContext,
    graph: GraphView,
) -> list[_ClauseOutcome]:
    outcomes: list[_ClauseOutcome] = []
    if "merged" in where:
        outcomes.append(_check_where_merged(where, ctx, graph))
    if "source" in where:
        want = str(where["source"])
        if not any(b.source == want for b in ctx.explicit):
            outcomes.append(_ClauseOutcome(False, detail=f"slot '{ctx.role}' must bind from '{want}'"))
    if "not_from_capability" in where:
        cap = str(where["not_from_capability"])
        bad = [p for p in ctx.direct_parents if graph.capable(p, cap)]
        if bad:
            detail = f"slot '{ctx.role}' forbids direct upstream {', '.join(bad)} with capability '{cap}'"
            outcomes.append(_ClauseOutcome(False, offenders=tuple((p, "") for p in bad), detail=detail))
    if "upstream" in where:
        up = where["upstream"]
        pool = ctx.direct_parents if up.get("scope") == "parent" else ctx.ancestors
        outcomes.append(_eval_node_clause(up, pool, graph))
    return outcomes


def _eval_where_slot(
    slot: Mapping[str, Any],
    required_groups: Collection[str],
    step: StepView,
    graph: GraphView,
) -> list[Issue]:
    where = slot.get("where")
    if not isinstance(where, Mapping):
        return []
    if where.get("skip_reused", True) and step.reused:
        return []
    if not _when_holds(where.get("when"), step, graph):
        return []
    ctx = _resolve_slot(slot, required_groups, step, graph)
    if ctx.optional and not ctx.connected:
        return []

    rule_label = str(where.get("id") or where.get("code") or f"inputs.{ctx.role}.where")
    issue_ctx = _IssueContext(
        step_id=step.step_id,
        rule_label=rule_label,
        default_field=f"steps.{step.step_id}.inputs.{ctx.role}",
        rule=where,
        default_code="INPUT_WHERE_FAILED",
        graph=graph,
        role=ctx.role,
    )
    issues: list[Issue] = []
    for outcome in _collect_where_outcomes(where, ctx, graph):
        issues.extend(_issues_from_outcome(outcome, issue_ctx))
    return issues


def _eval_graph_rule(rule: Mapping[str, Any], index: int, step: StepView, graph: GraphView) -> list[Issue]:
    if rule.get("skip_reused", False) and step.reused:
        return []
    if not _when_holds(rule.get("when"), step, graph):
        return []
    rule_label = str(rule.get("id") or rule.get("code") or f"graph_requires[{index}]")
    ib = rule.get("input_binding")
    role = str(ib["role"]) if isinstance(ib, Mapping) and isinstance(ib.get("role"), str) else ""
    outcome = _eval_clause(rule, step, graph)
    issue_ctx = _IssueContext(
        step_id=step.step_id,
        rule_label=rule_label,
        default_field=f"steps.{step.step_id}",
        rule=rule,
        default_code="GRAPH_RULE_FAILED",
        graph=graph,
        role=role,
    )
    return _issues_from_outcome(outcome, issue_ctx)


def evaluate_declarations(
    inputs: Sequence[Mapping[str, Any]],
    graph_requires: Sequence[Mapping[str, Any]],
    step: StepView,
    graph: GraphView,
    *,
    required_groups: Collection[str] = (),
) -> list[Issue]:
    """Evaluate raw ``inputs[].where`` and ``graph_requires`` declarations for ``step``."""
    out: list[Issue] = []
    for slot in inputs:
        out.extend(_eval_where_slot(slot, required_groups, step, graph))
    for idx, rule in enumerate(graph_requires):
        out.extend(_eval_graph_rule(rule, idx, step, graph))
    return out


def evaluate_step(spec: Any, step: StepView, graph: GraphView) -> list[Issue]:
    """Evaluate declarative pack graph rules attached to ``spec.pack.meta`` for ``step``."""
    pack = getattr(spec, "pack", None)
    if pack is None:
        return []
    meta = pack.meta
    inputs = meta.get("inputs") or ()
    graph_requires = meta.get("graph_requires") or ()
    if not graph_requires and not any(isinstance(slot, Mapping) and "where" in slot for slot in inputs):
        return []
    return evaluate_declarations(
        inputs,
        graph_requires,
        step,
        graph,
        required_groups=input_rules_checks.declared_required_groups(spec),
    )


def _check_when_params(
    when: Any,
    declared_params: set[str],
    *,
    path: str,
    rule_label: str,
) -> list[str]:
    if not isinstance(when, Mapping):
        return []
    param_map = when.get("param")
    if not isinstance(param_map, Mapping):
        return []
    out: list[str] = []
    for pname in param_map:
        if pname not in declared_params:
            out.append(
                f"{path}.when.param.{pname}: rule '{rule_label}' references unknown param "
                f"{pname!r} (declared: {sorted(declared_params)})",
            )
    return out


def _check_binding_roles(
    clause: Mapping[str, Any],
    declared_roles: set[str],
    *,
    path: str,
    rule_label: str,
) -> list[str]:
    ib = clause.get("input_binding")
    if not isinstance(ib, Mapping):
        return []
    out: list[str] = []
    role = ib.get("role")
    if isinstance(role, str) and role not in declared_roles:
        out.append(
            f"{path}.input_binding.role: rule '{rule_label}' references unknown input role "
            f"{role!r} (declared: {sorted(declared_roles)})",
        )
    for excluded in ib.get("exclude_roles") or ():
        if isinstance(excluded, str) and excluded not in declared_roles:
            out.append(
                f"{path}.input_binding.exclude_roles: rule '{rule_label}' references unknown "
                f"input role {excluded!r} (declared: {sorted(declared_roles)})",
            )
    return out


def _message_format_problems(path: str, rule_label: str, message: Any) -> list[str]:
    if not isinstance(message, str):
        return []
    return message_templates.validate_template(
        message, _ALLOWED_PLACEHOLDERS, field_path=f"{path}.message (rule '{rule_label}')",
    )


def self_rule_problems(meta: Mapping[str, Any]) -> list[str]:
    """Validate same-tool param, input-role, and message-placeholder references in graph rules."""
    declared_params = {
        str(p["name"]) for p in (meta.get("params") or ()) if isinstance(p, Mapping) and isinstance(p.get("name"), str)
    }
    declared_roles = {
        str(s["role"]) for s in schema_common.projected_input_slots(meta) if isinstance(s.get("role"), str)
    }
    errors: list[str] = []
    for idx, slot in enumerate(meta.get("inputs") or ()):
        if not isinstance(slot, Mapping) or not isinstance(slot.get("where"), Mapping):
            continue
        where = slot["where"]
        label = str(where.get("id") or where.get("code") or f"inputs.{slot.get('role', idx)}.where")
        path = f"inputs[{idx}].where"
        errors.extend(_check_when_params(where.get("when"), declared_params, path=path, rule_label=label))
        errors.extend(_message_format_problems(path, label, where.get("message")))
    for idx, rule in enumerate(meta.get("graph_requires") or ()):
        if not isinstance(rule, Mapping):
            continue
        label = str(rule.get("id") or rule.get("code") or f"graph_requires[{idx}]")
        base = f"graph_requires[{idx}]"
        errors.extend(_check_when_params(rule.get("when"), declared_params, path=base, rule_label=label))
        errors.extend(_check_binding_roles(rule, declared_roles, path=base, rule_label=label))
        errors.extend(_message_format_problems(base, label, rule.get("message")))
        for sub_idx, sub in enumerate(rule.get("any_of") or ()):
            if isinstance(sub, Mapping):
                sub_path = f"{base}.any_of[{sub_idx}]"
                errors.extend(_check_binding_roles(sub, declared_roles, path=sub_path, rule_label=label))
    return errors


def _capability_param_union(specs: Mapping[str, Any]) -> dict[str, set[str]]:
    union: dict[str, set[str]] = {}
    for spec in specs.values():
        pnames = set(getattr(spec, "param_defs", {}).keys())
        for cap in getattr(spec, "capabilities", ()):
            union.setdefault(str(cap), set()).update(pnames)
    return union


def _check_clause_cross_params(
    clause: Mapping[str, Any],
    cap_params: Mapping[str, set[str]],
    *,
    prefix: str,
    rule_label: str,
) -> list[str]:
    errors: list[str] = []
    for key in ("ancestor", "parent", "graph_has"):
        sub = clause.get(key)
        if not isinstance(sub, Mapping) or not isinstance(sub.get("param"), Mapping):
            continue
        cap = str(sub["capability"])
        allowed = cap_params.get(cap, set())
        for pname in sub["param"]:
            if pname not in allowed:
                errors.append(
                    f"{prefix}.{key}.param.{pname}: rule '{rule_label}' references unknown param "
                    f"{pname!r} for capability {cap!r}",
                )
    mods = clause.get("ancestor_mods")
    if isinstance(mods, Mapping):
        cap = str(mods.get("capability", "psm_search"))
        pname = str(mods.get("param", "variable_mods"))
        if pname not in cap_params.get(cap, set()):
            errors.append(
                f"{prefix}.ancestor_mods.param: rule '{rule_label}' references unknown param "
                f"{pname!r} for capability {cap!r}",
            )
    return errors


def _validate_tool_cross_rules(
    tool_name: str,
    meta: Mapping[str, Any],
    cap_params: Mapping[str, set[str]],
) -> list[str]:
    errors: list[str] = []
    for idx, slot in enumerate(meta.get("inputs") or ()):
        if not isinstance(slot, Mapping) or not isinstance(slot.get("where"), Mapping):
            continue
        where = slot["where"]
        up = where.get("upstream")
        if not isinstance(up, Mapping) or not isinstance(up.get("param"), Mapping):
            continue
        label = str(where.get("id") or where.get("code") or f"inputs.{slot.get('role', idx)}.where")
        cap = str(up["capability"])
        allowed = cap_params.get(cap, set())
        for pname in up["param"]:
            if pname not in allowed:
                errors.append(
                    f"{tool_name}: inputs[{idx}].where.upstream.param.{pname}: rule '{label}' "
                    f"references unknown param {pname!r} for capability {cap!r}",
                )
    for idx, rule in enumerate(meta.get("graph_requires") or ()):
        if not isinstance(rule, Mapping):
            continue
        label = str(rule.get("id") or rule.get("code") or f"graph_requires[{idx}]")
        base = f"{tool_name}: graph_requires[{idx}]"
        errors.extend(_check_clause_cross_params(rule, cap_params, prefix=base, rule_label=label))
        for sub_idx, sub in enumerate(rule.get("any_of") or ()):
            if isinstance(sub, Mapping):
                errors.extend(
                    _check_clause_cross_params(sub, cap_params, prefix=f"{base}.any_of[{sub_idx}]", rule_label=label),
                )
    return errors


def validate_registry_rules(specs: Mapping[str, Any]) -> list[str]:
    """Validate cross-tool capability param references across the merged tool registry."""
    cap_params = _capability_param_union(specs)
    errors: list[str] = []
    for name in sorted(specs):
        pack = getattr(specs[name], "pack", None)
        if pack is not None:
            errors.extend(_validate_tool_cross_rules(name, pack.meta, cap_params))
    return errors
