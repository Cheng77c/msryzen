"""Declarative parameter defaults and inter-parameter rules for tool packs.

Evaluates pack-native ``params[].default_when`` and ``param_rules``
(``requires``, ``conflicts``, ``constraints``, ``required_alt_when``) directly
from ``ToolSpec.pack.meta`` without modifying legacy adapters.

This module imports stdlib only so ``packs/schema.py``, ``service/checks.py``,
and ``service/input_rules.py`` can use it without circular imports during spec
loading.
"""
from __future__ import annotations

import contextlib
import copy
import math
from collections.abc import Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import beneath_read, message_templates
from .fields import hatch_alias_settings, hatch_alias_values
from .schema_common import projected_input_slots

_REASON_TOOL_ADJUSTED = "TOOL_ADJUSTED"
_BY_SYSTEM = "system"
_DERIVED_DETAIL = "follows from the step's other parameters"
_MESSAGE_EXTRAS = frozenset({"step", "context.labeling"})
_CONSTRAINT_EXTRAS = frozenset({"step", "context.labeling", "value", "split_count"})
_DEFAULT_HEAD_BYTES = 4096
_STAGED_SOURCE_MAP: ContextVar[Mapping[Path, Path] | None] = ContextVar("_staged_source_map", default=None)
_MAX_HEAD_BYTES = 1 << 20
_DEFAULT_WHEN_META_KEYS = frozenset({"value", "override", "input_head"})
_INPUT_HEAD_KEYS = frozenset({"role", "contains", "first_line", "max_bytes"})


@dataclass(frozen=True, slots=True)
class ResolvedDefaults:
    """Result of applying declarative ``default_when`` rules to a parameter mapping."""

    params: dict[str, Any]
    effective: dict[str, Any]
    applied: dict[str, Any]
    trace: tuple[dict[str, Any], ...]

    def record(self) -> dict[str, Any]:
        """Serialize into the standard ``param_record`` metadata layout."""
        return {"effective": dict(self.effective), "overrides": list(self.trace)}


@dataclass(frozen=True, slots=True)
class ParamRuleViolation:
    """One violated ``requires``, ``conflicts``, or ``constraints`` rule."""

    code: str
    field: str
    message: str
    rule: str
    error_type: str = "param"


def _same(a: Any, b: Any) -> bool:
    return a == b and isinstance(a, bool) == isinstance(b, bool)


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, str) and value.strip():
        try:
            num = float(value.strip())
        except ValueError:
            return None
        return num if math.isfinite(num) else None
    return None


def scalar_equal(actual: Any, expected: Any) -> bool:
    """Compare a parameter value against a scalar target (case-insensitive for strings)."""
    if expected is None:
        return actual is None
    if actual is None:
        return False
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual is expected
    if isinstance(actual, bool):
        return False
    if isinstance(expected, (int, float)):
        num = _as_number(actual)
        return num is not None and num == float(expected)
    if isinstance(expected, str):
        return isinstance(actual, str) and actual.lower() == expected.lower()
    return actual == expected


def _split_count_value(actual: Any, cfg: Mapping[str, Any]) -> int:
    parts = str(actual).split(str(cfg["sep"]))
    if cfg.get("ignore_empty"):
        parts = [p for p in parts if p.strip()]
    return len(parts)


def _split_count_matches(count: int, cfg: Mapping[str, Any], values: Mapping[str, Any]) -> bool:
    if "equals_param" in cfg:
        ref = values.get(str(cfg["equals_param"]))
        if ref is not None:
            ref_num = _as_number(ref)
            if ref_num is None or count != int(ref_num):
                return False
    if "exact" in cfg and count != int(cfg["exact"]):
        return False
    if "min" in cfg and count < int(cfg["min"]):
        return False
    return not ("max" in cfg and count > int(cfg["max"]))


def _compare_numeric(actual: Any, op: str, bound: Any) -> bool:
    num = _as_number(actual)
    ref = _as_number(bound)
    if num is None or ref is None:
        return False
    if op == "gt":
        return num > ref
    if op == "lt":
        return num < ref
    if op == "gte":
        return num >= ref
    return num <= ref


_SIMPLE_OPS: dict[str, Any] = {
    "set": lambda actual, target: (actual is not None) is bool(target),
    "truthy": lambda actual, target: bool(actual) is bool(target),
    "non_blank": lambda actual, target: (actual is not None and bool(str(actual).strip())) is bool(target),
    "equals": scalar_equal,
    "not_equals": lambda actual, target: not scalar_equal(actual, target),
    "in": lambda actual, target: any(scalar_equal(actual, item) for item in target),
    "not_in": lambda actual, target: not any(scalar_equal(actual, item) for item in target),
}


def _op_matches(op: str, actual: Any, target: Any, values: Mapping[str, Any]) -> bool:
    simple = _SIMPLE_OPS.get(op)
    if simple is not None:
        return bool(simple(actual, target))
    if op in ("gt", "lt", "gte", "lte"):
        return _compare_numeric(actual, op, target)
    if op == "split_count" and actual is not None and isinstance(target, Mapping):
        return _split_count_matches(_split_count_value(actual, target), target, values)
    return False


def predicate_matches(
    actual: Any,
    expected: Any,
    values: Mapping[str, Any] | None = None,
) -> bool:
    """Return True when ``actual`` matches scalar or operator-map predicate ``expected``."""
    if not isinstance(expected, Mapping):
        return scalar_equal(actual, expected)
    if not expected:
        return False
    ctx = values if values is not None else {}
    return all(_op_matches(op, actual, target, ctx) for op, target in expected.items())


def matches_condition(condition: Mapping[str, Any], values: Mapping[str, Any]) -> bool:
    """True when every ``param -> predicate`` entry in ``condition`` holds on ``values``."""
    return all(predicate_matches(values.get(key), expected, values) for key, expected in condition.items())


def _is_rule_value_set(value: Any, unset: tuple[str, ...]) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (list, tuple)):
        return len(value) > 0
    return str(value).strip() not in unset


def _static_defaults(spec: Any) -> dict[str, Any]:
    defs = getattr(spec, "param_defs", None) or {}
    return {name: pdef.default for name, pdef in defs.items() if pdef.default is not None}


def _pack_meta(spec: Any) -> Mapping[str, Any] | None:
    pack = getattr(spec, "pack", None)
    meta = getattr(pack, "meta", None) if pack is not None else None
    return meta if isinstance(meta, Mapping) else None


def _default_when_entries(raw: Any) -> list[Mapping[str, Any]]:
    if isinstance(raw, Mapping):
        return [raw]
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, Mapping)]
    return []


@contextlib.contextmanager
def staged_source_scope(mapping: Mapping[Path, Path]) -> Iterator[None]:
    """Bind platform-staged paths to their validated original inputs during command build."""
    tok = _STAGED_SOURCE_MAP.set(mapping)
    try:
        yield
    finally:
        _STAGED_SOURCE_MAP.reset(tok)


def _resolve_staged_source(path: Path) -> Path:
    mapping = _STAGED_SOURCE_MAP.get()
    if mapping is None:
        return path
    return mapping.get(path, path)


def read_regular_head(
    path: Path,
    max_bytes: int = _DEFAULT_HEAD_BYTES,
    *,
    first_line: bool = False,
    workspace_root: str | Path | None = None,
) -> str:
    """Read up to ``max_bytes`` from a regular file using the shared ``beneath_read`` reader.

    Resolves platform-staged inputs back to their validated source path when
    ``staged_source_scope`` is active, then delegates no-follow, host-policy,
    ``O_NONBLOCK`` and ``S_ISREG`` enforcement to :mod:`beneath_read`.
    """
    target = _resolve_staged_source(path)
    head, err = beneath_read.read_regular_head_bytes(
        target, max_bytes, workspace_root=workspace_root, max_limit=_MAX_HEAD_BYTES + 1,
    )
    if err is not None or head is None:
        raise OSError(err or beneath_read.READ_ERROR_MSG)
    text = head.decode("utf-8", errors="replace")
    return text.split("\n", 1)[0] if first_line else text


def _input_head_matches(
    spec: Any,
    spec_head: Any,
    inputs: Sequence[Path] | None,
    *,
    workspace_root: str | Path | None = None,
) -> bool:
    if not inputs or not isinstance(spec_head, Mapping):
        return False
    role = spec_head.get("role")
    needle = spec_head.get("contains")
    if not isinstance(role, str) or not isinstance(needle, str) or not needle:
        return False
    from .. import input_rules

    max_bytes = int(spec_head.get("max_bytes", _DEFAULT_HEAD_BYTES))
    first_line = bool(spec_head.get("first_line", False))
    paths = input_rules.bind_inputs(spec, tuple(inputs), include_validate_only=False).get(role, ())
    for path in paths:
        try:
            if needle in read_regular_head(path, max_bytes, first_line=first_line, workspace_root=workspace_root):
                return True
        except OSError:
            continue
    return False


def apply_default_when(
    spec: Any,
    params: Mapping[str, Any],
    *,
    inputs: Sequence[Path] | None = None,
) -> ResolvedDefaults:
    """Apply pack ``params[].default_when`` rules in declaration order (single pass).

    Explicit parameter values — including ``0``, ``False``, and ``""`` — are
    never overwritten unless a branch declares ``override: true``. Only missing
    keys or keys set to ``None`` count as unset. A value an argv escape hatch sets
    through a declared alias is explicit too: the hatch carries it to the program,
    so it is never defaulted over and every rule sees it.
    """
    explicit = {k: v for k, v in params.items() if v is not None}
    explicit = {**hatch_alias_values(spec, params), **explicit}
    effective = {**_static_defaults(spec), **explicit}
    out_params = dict(params)
    meta = _pack_meta(spec)
    if meta is None:
        return ResolvedDefaults(out_params, effective, {}, ())

    ws_raw = params.get("_workspace_root")
    ws_root = ws_raw if isinstance(ws_raw, (str, Path)) and str(ws_raw) else None
    applied: dict[str, Any] = {}
    trace: list[dict[str, Any]] = []
    state = _DefaultWhenState(spec, explicit, out_params, effective, applied, trace, inputs, ws_root)
    for entry in meta.get("params") or ():
        if not isinstance(entry, Mapping) or "default_when" not in entry:
            continue
        name = entry.get("name")
        if not isinstance(name, str):
            continue
        _apply_param_default_when(name, entry["default_when"], state)
    return ResolvedDefaults(out_params, effective, applied, tuple(trace))


@dataclass(slots=True)
class _DefaultWhenState:
    spec: Any
    explicit: Mapping[str, Any]
    out_params: dict[str, Any]
    effective: dict[str, Any]
    applied: dict[str, Any]
    trace: list[dict[str, Any]]
    inputs: Sequence[Path] | None
    workspace_root: str | Path | None = None


def _branch_matches(branch: Mapping[str, Any], state: _DefaultWhenState) -> bool:
    param_cond = {k: v for k, v in branch.items() if k not in _DEFAULT_WHEN_META_KEYS}
    has_head = "input_head" in branch
    if not param_cond and not has_head:
        return False
    if param_cond and not matches_condition(param_cond, state.effective):
        return False
    return not (
        has_head
        and not _input_head_matches(
            state.spec, branch["input_head"], state.inputs, workspace_root=state.workspace_root,
        )
    )


def _apply_param_default_when(name: str, raw_dw: Any, state: _DefaultWhenState) -> None:
    is_explicit = name in state.explicit
    for branch in _default_when_entries(raw_dw):
        if is_explicit and not branch.get("override", False):
            continue
        if not _branch_matches(branch, state):
            continue
        val = copy.deepcopy(branch["value"])
        prev = state.effective.get(name)
        state.out_params[name] = val
        state.effective[name] = val
        state.applied[name] = val
        if not _same(prev, val):
            state.trace.append({
                "k": name,
                "from": prev,
                "to": val,
                "reason": _REASON_TOOL_ADJUSTED,
                "by": _BY_SYSTEM,
                "detail": _DERIVED_DETAIL,
            })
        return


def _message_values(
    rule_params: tuple[str, ...],
    when_keys: tuple[str, ...],
    values: Mapping[str, Any],
    step: str,
    context: Mapping[str, Any],
) -> dict[str, Any]:
    names = dict.fromkeys((*rule_params, *when_keys))
    out: dict[str, Any] = {
        name: "" if values.get(name) is None else str(values[name])
        for name in names
    }
    out["step"] = step
    out["context.labeling"] = str(context.get("labeling") or "")
    return out


def _wrap_message(step: str, code: str, body: str) -> str:
    return f"step '{step}' [{code}]: {body}"


@dataclass(frozen=True, slots=True)
class _EvalContext:
    step: str
    context: Mapping[str, Any]
    run_inputs: Mapping[str, Any] | None
    submitting: bool


def _satisfied_by_input(raw: Mapping[str, Any], run_inputs: Mapping[str, Any]) -> bool:
    sat = raw.get("satisfied_by_input")
    if isinstance(sat, str):
        roles: tuple[str, ...] = (sat,)
    elif isinstance(sat, (list, tuple)):
        roles = tuple(str(r) for r in sat)
    else:
        return False
    return any(bool(run_inputs.get(role)) for role in roles)


def _evaluate_one_rule(
    kind: str,
    raw: Mapping[str, Any],
    effective: Mapping[str, Any],
    eval_ctx: _EvalContext,
) -> ParamRuleViolation | None:
    if raw.get("at", "always") == "submit" and not eval_ctx.submitting:
        return None
    when = raw.get("when")
    if isinstance(when, Mapping) and not matches_condition(when, effective):
        return None
    rule_params = tuple(raw["params"])
    unset = tuple(raw.get("unset") or ("",))
    given = [p for p in rule_params if _is_rule_value_set(effective.get(p), unset)]
    if kind == "requires":
        if raw.get("satisfied_by_input") is not None and eval_ctx.run_inputs is None:
            return None
        run_inputs = eval_ctx.run_inputs or {}
        run_input = str(raw.get("run_input") or "")
        has_run_input = bool(run_input and run_inputs.get(run_input))
        failed = not given and not has_run_input and not _satisfied_by_input(raw, run_inputs)
    else:
        failed = bool(given) if isinstance(when, Mapping) else len(given) >= 2
    if not failed:
        return None
    when_keys = tuple(when) if isinstance(when, Mapping) else ()
    code = str(raw["code"])
    body = message_templates.render_template(
        str(raw["message"]),
        _message_values(rule_params, when_keys, effective, eval_ctx.step, eval_ctx.context),
    )
    field = given[0] if kind == "conflicts" and given else rule_params[0]
    err_type = str(raw.get("error_type") or "param")
    return ParamRuleViolation(
        code=code, field=field, message=_wrap_message(eval_ctx.step, code, body), rule=kind, error_type=err_type,
    )


_CONSTRAINT_OPS = ("in", "not_in", "gt", "lt", "gte", "lte", "split_count")


def _evaluate_one_constraint(
    raw: Mapping[str, Any],
    effective: Mapping[str, Any],
    eval_ctx: _EvalContext,
) -> ParamRuleViolation | None:
    if raw.get("at", "always") == "submit" and not eval_ctx.submitting:
        return None
    when = raw.get("when")
    if isinstance(when, Mapping) and not matches_condition(when, effective):
        return None
    pname = str(raw["param"])
    actual = effective.get(pname)
    if raw.get("skip_unset", True) and (actual is None or actual == ""):
        return None
    ops = {k: raw[k] for k in _CONSTRAINT_OPS if k in raw}
    if predicate_matches(actual, ops, effective):
        return None
    split_cfg = raw.get("split_count")
    split_n = _split_count_value(actual, split_cfg) if isinstance(split_cfg, Mapping) and actual is not None else 0
    extra_keys = list(when) if isinstance(when, Mapping) else []
    if isinstance(split_cfg, Mapping) and isinstance(split_cfg.get("equals_param"), str):
        extra_keys.append(split_cfg["equals_param"])
    vals = _message_values((pname,), tuple(extra_keys), effective, eval_ctx.step, eval_ctx.context)
    vals["value"] = actual
    vals["split_count"] = split_n
    code = str(raw["code"])
    body = message_templates.render_template(str(raw["message"]), vals)
    msg = _wrap_message(eval_ctx.step, code, body)
    err_type = str(raw.get("error_type") or "param")
    return ParamRuleViolation(code=code, field=pname, message=msg, rule="constraint", error_type=err_type)


_HATCH_CONFLICT = "HATCH_ALIAS_CONFLICT"


def hatch_alias_conflicts(spec: Any, params: Mapping[str, Any], *, step: str = "") -> list[ParamRuleViolation]:
    """A param given both directly and through its escape-hatch alias reaches the program
    twice with possibly different values; refuse rather than pick one. ``params`` must be
    what the caller wrote: once defaults are filled in, every defaulted param looks set."""
    step = step or str(getattr(spec, "name", "") or "step")
    out: list[ParamRuleViolation] = []
    for name, (hatch, flag, _) in sorted(hatch_alias_settings(spec, params).items()):
        if params.get(name) is None:
            continue
        body = f"{name} is set both as a parameter and through {hatch} ({flag}); set it in one place"
        out.append(ParamRuleViolation(code=_HATCH_CONFLICT, field=name, rule="conflicts", error_type="param",
                                      message=_wrap_message(step, _HATCH_CONFLICT, body)))
    return out


def evaluate_param_rules(
    spec: Any,
    params: Mapping[str, Any],
    *,
    step: str = "",
    context: Mapping[str, Any] | None = None,
    run_inputs: Mapping[str, Any] | None = None,
    submitting: bool = False,
) -> list[ParamRuleViolation]:
    """Evaluate pack ``param_rules`` (``requires`` / ``conflicts`` / ``constraints``) after ``default_when``."""
    meta = _pack_meta(spec)
    if meta is None:
        return []
    section = meta.get("param_rules")
    if not isinstance(section, Mapping):
        return []
    step_label = step or str(getattr(spec, "name", "") or meta.get("id") or "step")
    violations: list[ParamRuleViolation] = []
    resolved = apply_default_when(spec, params)
    eval_ctx = _EvalContext(step=step_label, context=context or {}, run_inputs=run_inputs, submitting=submitting)
    for kind in ("requires", "conflicts"):
        entries = (r for r in (section.get(kind) or ()) if isinstance(r, Mapping))
        violations.extend(
            v for raw in entries if (v := _evaluate_one_rule(kind, raw, resolved.effective, eval_ctx)) is not None
        )
    constraint_entries = (r for r in (section.get("constraints") or ()) if isinstance(r, Mapping))
    violations.extend(
        v
        for raw in constraint_entries
        if (v := _evaluate_one_constraint(raw, resolved.effective, eval_ctx)) is not None
    )
    return violations


def required_alt_patterns(spec: Any, params: Mapping[str, Any]) -> tuple[str, ...]:
    """Evaluate pack ``param_rules.required_alt_when`` against effective parameters."""
    meta = _pack_meta(spec)
    section = meta.get("param_rules") if meta is not None else None
    raw_rules = section.get("required_alt_when") if isinstance(section, Mapping) else None
    if not isinstance(raw_rules, list):
        return ()
    resolved = apply_default_when(spec, params)
    patterns: list[str] = []
    for raw in raw_rules:
        if not isinstance(raw, Mapping):
            continue
        when = raw.get("when")
        if not isinstance(when, Mapping) or not matches_condition(when, resolved.effective):
            continue
        for pat in raw.get("patterns") or ():
            if pat not in patterns:
                patterns.append(str(pat))
    return tuple(patterns)


def has_declared_required_alt_when(spec: Any) -> bool:
    """True when ``spec.pack.meta`` explicitly declares ``param_rules.required_alt_when``."""
    meta = _pack_meta(spec)
    section = meta.get("param_rules") if meta is not None else None
    return isinstance(section, Mapping) and "required_alt_when" in section


def has_param_rules(spec: Any) -> bool:
    """True when ``spec.pack.meta`` declares any ``default_when`` or ``param_rules``."""
    meta = _pack_meta(spec)
    if meta is None:
        return False
    section = meta.get("param_rules")
    if isinstance(section, Mapping) and any(
        section.get(k) for k in ("requires", "conflicts", "constraints", "required_alt_when")
    ):
        return True
    return any(isinstance(entry, Mapping) and "default_when" in entry for entry in (meta.get("params") or ()))


# ── Load-time semantic validation ────────────────────────────────────────────


def _validate_message_format(
    where: str,
    message: Any,
    allowed_names: set[str],
) -> list[str]:
    if not isinstance(message, str):
        return []
    return message_templates.validate_template(message, allowed_names, field_path=f"{where}.message")


def _input_head_role_error(
    where: str, role: Any, projected_roles: set[str], validate_only_roles: set[str],
) -> str | None:
    if not isinstance(role, str) or not role:
        return f"{where}.input_head.role: must be a non-empty string"
    if role in validate_only_roles:
        return f"{where}.input_head.role: cannot reference validate_only input role {role!r}"
    if (projected_roles or validate_only_roles) and role not in projected_roles:
        return f"{where}.input_head.role: references undeclared input role {role!r}"
    return None


def _default_when_input_head_problems(
    where: str,
    spec_head: Any,
    projected_roles: set[str],
    validate_only_roles: set[str],
) -> list[str]:
    if not isinstance(spec_head, Mapping):
        return [f"{where}.input_head: must be a mapping"]
    errors: list[str] = []
    unknown = sorted(set(spec_head) - _INPUT_HEAD_KEYS)
    if unknown:
        errors.append(f"{where}.input_head: unknown key(s) {unknown}")
    role_err = _input_head_role_error(where, spec_head.get("role"), projected_roles, validate_only_roles)
    if role_err:
        errors.append(role_err)
    contains = spec_head.get("contains")
    if not isinstance(contains, str) or not contains:
        errors.append(f"{where}.input_head.contains: must be a non-empty string")
    if "first_line" in spec_head and not isinstance(spec_head["first_line"], bool):
        errors.append(f"{where}.input_head.first_line: must be a boolean")
    max_b = spec_head.get("max_bytes", _DEFAULT_HEAD_BYTES)
    if isinstance(max_b, bool) or not isinstance(max_b, int) or not (1 <= max_b <= _MAX_HEAD_BYTES):
        errors.append(f"{where}.input_head.max_bytes: must be an integer in 1..{_MAX_HEAD_BYTES}")
    return errors


def _default_when_problems(
    params: list[Any],
    declared: set[str],
    projected_roles: set[str],
    validate_only_roles: set[str],
) -> list[str]:
    errors: list[str] = []
    for idx, entry in enumerate(params):
        if not isinstance(entry, Mapping) or "default_when" not in entry:
            continue
        pname = entry.get("name", f"params[{idx}]")
        for b_idx, branch in enumerate(_default_when_entries(entry["default_when"])):
            where = f"params.{pname}.default_when[{b_idx}]"
            if "value" not in branch:
                errors.append(f"{where}: missing required 'value'")
            cond_keys = [k for k in branch if k not in ("value", "override")]
            if not cond_keys:
                errors.append(f"{where}: must declare at least one condition")
            unknown = sorted(k for k in branch if k not in _DEFAULT_WHEN_META_KEYS and k not in declared)
            if unknown:
                errors.append(f"{where}: references undeclared param(s) {unknown}")
            if "input_head" in branch:
                errors.extend(
                    _default_when_input_head_problems(
                        where, branch["input_head"], projected_roles, validate_only_roles,
                    ),
                )
    return errors


def _rule_entry_problems(
    kind: str,
    idx: int,
    entry: Mapping[str, Any],
    declared: set[str],
    declared_roles: set[str],
) -> list[str]:
    where = f"param_rules.{kind}[{idx}]"
    errors: list[str] = []
    rule_params = tuple(p for p in (entry.get("params") or ()) if isinstance(p, str))
    when = entry.get("when")
    when_keys = tuple(when) if isinstance(when, Mapping) else ()
    unknown_params = sorted(set(rule_params) - declared)
    if unknown_params:
        errors.append(f"{where}.params: references undeclared param(s) {unknown_params}")
    unknown_when = sorted(set(when_keys) - declared)
    if unknown_when:
        errors.append(f"{where}.when: references undeclared param(s) {unknown_when}")
    sat = entry.get("satisfied_by_input")
    if sat is not None:
        sat_roles = [sat] if isinstance(sat, str) else [r for r in sat if isinstance(r, str)]
        unknown_roles = sorted(set(sat_roles) - declared_roles)
        if unknown_roles:
            errors.append(f"{where}.satisfied_by_input: references undeclared input role(s) {unknown_roles}")
    if kind == "conflicts" and not isinstance(when, Mapping) and len(set(rule_params)) < 2:
        errors.append(f"{where}: conflicts without 'when' requires at least 2 distinct params")
    allowed = set(rule_params) | set(when_keys) | _MESSAGE_EXTRAS
    errors.extend(_validate_message_format(where, entry.get("message"), allowed))
    return errors


def _constraint_entry_problems(idx: int, entry: Mapping[str, Any], declared: set[str]) -> list[str]:
    where = f"param_rules.constraints[{idx}]"
    errors: list[str] = []
    pname = entry.get("param")
    if isinstance(pname, str) and pname not in declared:
        errors.append(f"{where}.param: references undeclared param {pname!r}")
    when = entry.get("when")
    when_keys = tuple(when) if isinstance(when, Mapping) else ()
    unknown_when = sorted(set(when_keys) - declared)
    if unknown_when:
        errors.append(f"{where}.when: references undeclared param(s) {unknown_when}")
    extra_keys = list(when_keys)
    split_cfg = entry.get("split_count")
    if isinstance(split_cfg, Mapping) and isinstance(split_cfg.get("equals_param"), str):
        ep = split_cfg["equals_param"]
        if ep not in declared:
            errors.append(f"{where}.split_count.equals_param: references undeclared param {ep!r}")
        extra_keys.append(ep)
    if isinstance(pname, str):
        allowed = {pname, *extra_keys, *_CONSTRAINT_EXTRAS}
        errors.extend(_validate_message_format(where, entry.get("message"), allowed))
    return errors


def _alt_entry_problems(section: Mapping[str, Any], declared: set[str]) -> list[str]:
    errors: list[str] = []
    for idx, entry in enumerate(section.get("required_alt_when") or ()):
        when = entry.get("when") if isinstance(entry, Mapping) else None
        if isinstance(when, Mapping):
            unknown = sorted(set(when) - declared)
            if unknown:
                errors.append(f"param_rules.required_alt_when[{idx}].when: references undeclared param(s) {unknown}")
    return errors


def meta_param_rule_problems(data: Mapping[str, Any]) -> list[str]:
    """Validate cross-parameter and input-role references in ``default_when`` and ``param_rules``."""
    raw_params = data.get("params")
    if not isinstance(raw_params, list):
        return []
    declared = {p["name"] for p in raw_params if isinstance(p, Mapping) and isinstance(p.get("name"), str)}
    raw_inputs = data.get("inputs") or ()
    declared_roles = {
        s["role"] for s in raw_inputs if isinstance(s, Mapping) and isinstance(s.get("role"), str)
    }
    projected_roles = {
        s["role"] for s in projected_input_slots(data) if isinstance(s.get("role"), str)
    }
    validate_only_roles = declared_roles - projected_roles
    errors = _default_when_problems(raw_params, declared, projected_roles, validate_only_roles)

    section = data.get("param_rules")
    if not isinstance(section, Mapping):
        return errors
    for kind in ("requires", "conflicts"):
        for idx, entry in enumerate(section.get(kind) or ()):
            if isinstance(entry, Mapping):
                errors.extend(_rule_entry_problems(kind, idx, entry, declared, declared_roles))
    for idx, entry in enumerate(section.get("constraints") or ()):
        if isinstance(entry, Mapping):
            errors.extend(_constraint_entry_problems(idx, entry, declared))
    errors.extend(_alt_entry_problems(section, declared))
    return errors
