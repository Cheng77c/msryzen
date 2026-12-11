"""The generic steps a tool declaration drives: progress lines and parameter rules.

Callers go through :func:`parse_progress` and :func:`validate_inputs`:

* ``resources.progress.patterns`` (meta.yml): regular expressions tried in order on
  each log line. The first match is the progress; named groups ``percent``, ``current``
  and ``total`` fill those fields (``percent`` from ``current``/``total`` when only those
  are named). A line no pattern matches carries no progress. A tool without patterns uses
  :func:`default_line_progress`.
* ``validate`` / ``input_rules`` & ``param_rules`` (meta.yml): declarative
  input and parameter rules checked before running. ``file_exists`` checks each named
  param, stripped, is empty or an existing path. ``requires`` and ``conflicts`` are
  checked by the graph preflight, per step (:func:`rule_message`): ``requires`` refuses
  a step none of whose params is set (nor the run-level input the rule names),
  ``conflicts`` one any of whose params is set; both only ``when`` the condition holds,
  and ``at: submit`` only when the graph is submitted. A value in ``unset`` counts as
  not set. Messages are English and name ``{param}``, ``{step}`` and ``{context.labeling}``.

This module may import stdlib, ``.models`` and ``.hookkit`` only: the tool loader builds
:class:`ParamRule` while ``specs`` is being imported.
"""
from __future__ import annotations

import re
import string
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from . import message_templates
from .hookkit import build_progress_snapshot, require_file, utcnow, workspace_scope
from .models import FieldError, InputError, ParamError, ToolProgress

if TYPE_CHECKING:
    from .specs import ToolSpec

#: The named groups a progress pattern may use.
PROGRESS_GROUPS = frozenset({"percent", "current", "total", "message"})
#: The placeholders a progress pattern's ``message`` template may reference.
_PROGRESS_MSG_FIELDS = frozenset({"percent", "current", "total", "message", "line"})
#: The rule kinds a ``validate`` entry may name.
RULES = ("file_exists", "requires", "conflicts")
#: The ones the graph preflight checks (with an issue code), not the run.
PREFLIGHT_RULES = ("requires", "conflicts")
#: Names a message may use besides the rule's params.
MESSAGE_NAMES = ("step", "context.labeling")
#: Artifact type ids whose input slots expect directories rather than regular files.
DIRECTORY_SLOT_TYPES: frozenset[str] = frozenset({"bruker_d", "directory"})


def _slot_attr(slot: Any, key: str, default: Any = None) -> Any:
    return slot.get(key, default) if isinstance(slot, Mapping) else getattr(slot, key, default)


def is_param_slot(slot: Any) -> bool:
    """True when an input slot is delivered via ``params`` (``as: param:*``) rather than ``inputs``."""
    as_val = _slot_attr(slot, "as_", None)
    if as_val is None:
        as_val = _slot_attr(slot, "as", None)
    return isinstance(as_val, str) and as_val.startswith("param:")


def is_directory_slot(slot: Any) -> bool:
    """True when an input slot declares a directory artifact type (never guessed from extension)."""
    raw_type = str(_slot_attr(slot, "type", "") or "").strip().lower()
    base_type = raw_type.split(".", 1)[0] if raw_type else ""
    return base_type in DIRECTORY_SLOT_TYPES or bool(_slot_attr(slot, "directory", False))


def match_slot_extensions(extensions: Sequence[str], path: Path) -> bool:
    """Return True when ``path`` matches one of ``extensions``; empty ``extensions`` matches nothing."""
    exts = tuple(str(e).lower() for e in extensions if e)
    if not exts:
        return False
    return path.suffix.lower() in exts or path.name.lower().endswith(exts)


def bind_spec_inputs(spec: Any, inputs: Sequence[Path]) -> dict[str, tuple[Path, ...]]:
    """Group ``inputs`` by non-param ``spec.inputs`` role using declared extensions."""
    grouped: dict[str, tuple[Path, ...]] = {}
    for slot in getattr(spec, "inputs", ()):
        role = _slot_attr(slot, "role", None)
        if not role or is_param_slot(slot):
            continue
        exts = _slot_attr(slot, "extensions", ()) or ()
        matched: list[Path] = []
        for path in inputs:
            if match_slot_extensions(exts, path) and path not in matched:
                matched.append(path)
        grouped[str(role)] = tuple(matched)
    return grouped


def _slot_group_of(slots: Sequence[Any]) -> dict[str, str]:
    roles = {str(_slot_attr(s, "role", "")) for s in slots}
    group: dict[str, str] = {}
    for slot in slots:
        role = str(_slot_attr(slot, "role", ""))
        stype = str(_slot_attr(slot, "type", "") or "")
        suffix = f"_{stype}" if stype else ""
        base = role[: -len(suffix)] if suffix and role.endswith(suffix) else None
        group[role] = base if base in roles else role
    return group


def _require_directory(path: Path, field: str, errors: list[FieldError]) -> None:
    if not path.exists():
        errors.append(FieldError(field=field, code="FILE_NOT_FOUND", message=f"{path} does not exist"))
        return
    if not path.is_dir():
        errors.append(FieldError(field=field, code="NOT_A_DIR", message=f"{path} is not a directory"))


def validate_bound_paths(
    tool_name: str,
    bound: Mapping[str, Sequence[Path]],
    *,
    dir_roles: Collection[str] = (),
) -> None:
    """Validate every bound input path as a non-empty file or existing directory per slot declaration."""
    dir_set = set(dir_roles)
    errors: list[FieldError] = []
    for role, paths in bound.items():
        check_fn = _require_directory if role in dir_set else require_file
        for idx, path in enumerate(paths):
            check_fn(path, f"{role}[{idx}]", errors)
    if errors:
        raise InputError(f"{tool_name} input validation failed: " + "; ".join(e.message for e in errors))


def validate_spec_inputs(spec: Any, inputs: Sequence[Path]) -> dict[str, tuple[Path, ...]]:
    """Validate ``inputs`` against ``spec.inputs`` and ``spec.required_groups`` (skipping ``as: param:*``)."""
    active_slots = [s for s in getattr(spec, "inputs", ()) if _slot_attr(s, "role", None) and not is_param_slot(s)]
    bound = bind_spec_inputs(spec, inputs)
    missing = [
        str(_slot_attr(s, "role"))
        for s in active_slots
        if _slot_attr(s, "required", True) and not bound.get(str(_slot_attr(s, "role")))
    ]
    group_of = _slot_group_of(active_slots)
    for grp in getattr(spec, "required_groups", ()) or ():
        members = [
            str(_slot_attr(s, "role"))
            for s in active_slots
            if group_of.get(str(_slot_attr(s, "role"))) == grp
            or str(_slot_attr(s, "role")) == grp
            or str(_slot_attr(s, "role")).startswith(f"{grp}_")
        ]
        if not any(bound.get(role) for role in members) and grp not in missing:
            missing.append(str(grp))
    if missing:
        raise InputError(f"{spec.name} needs input(s) for {missing}, got {[Path(p).name for p in inputs]}")
    dir_roles = {str(_slot_attr(s, "role")) for s in active_slots if is_directory_slot(s)}
    validate_bound_paths(spec.name, bound, dir_roles=dir_roles)
    return bound


def default_line_progress(tool: str, line: str, elapsed: float) -> ToolProgress | None:
    """Default executor progress fallback when no ``progress.patterns`` are declared."""
    text = line.strip()
    if not text:
        return None
    return build_progress_snapshot(tool, text[:200], None, None, None, elapsed)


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


def _pack_progress_patterns(spec: ToolSpec) -> list[Mapping[str, Any]]:
    pack = getattr(spec, "pack", None)
    meta = getattr(pack, "meta", None) if pack is not None else None
    resources = meta.get("resources") if isinstance(meta, Mapping) else None
    progress = resources.get("progress") if isinstance(resources, Mapping) else None
    patterns = progress.get("patterns") if isinstance(progress, Mapping) else None
    if not isinstance(patterns, list):
        return []
    return [entry for entry in patterns if isinstance(entry, Mapping) and isinstance(entry.get("regex"), str)]


def parse_progress(spec: ToolSpec, line: str, params: dict[str, Any], started_at: str,
                   elapsed: float) -> ToolProgress | None:
    """The progress one log line of ``spec``'s program reports, or None."""
    del params, started_at
    pack_patterns = _pack_progress_patterns(spec)
    if pack_patterns:
        return _matched_entries(spec.name, pack_patterns, line, elapsed)
    if spec.progress_patterns:
        return _matched(spec.name, spec.progress_patterns, line, elapsed)
    return default_line_progress(spec.name, line, elapsed)


def has_param_rules(spec: Any) -> bool:
    """True when ``spec`` declares pack ``default_when`` or ``param_rules``."""
    from .packs import param_rules

    return param_rules.has_param_rules(spec)


def apply_default_when(
    spec: Any, params: Mapping[str, Any], *, inputs: tuple[Path, ...] | None = None,
) -> Any:
    """Apply pack-declared ``default_when`` defaults without overwriting explicit values."""
    from .packs import param_rules

    return param_rules.apply_default_when(spec, params, inputs=inputs)


def hatch_alias_conflicts(spec: Any, raw_params: Mapping[str, Any], *, step: str = "") -> list[Any]:
    """Params the caller set both directly and through an escape-hatch alias (raw params only)."""
    from .packs import param_rules

    return param_rules.hatch_alias_conflicts(spec, raw_params, step=step)


def evaluate_param_rules(
    spec: Any,
    params: Mapping[str, Any],
    *,
    step: str = "",
    context: Mapping[str, Any] | None = None,
    run_inputs: Mapping[str, Any] | None = None,
    submitting: bool = False,
) -> list[Any]:
    """Evaluate pack-declared ``requires``/``conflicts`` rules after ``default_when``."""
    from .packs import param_rules

    return param_rules.evaluate_param_rules(
        spec, params, step=step, context=context, run_inputs=run_inputs, submitting=submitting,
    )


def required_alt_patterns(spec: Any, params: Mapping[str, Any]) -> tuple[str, ...]:
    """Resolve ``required_alt_when`` output patterns from declarative pack rules."""
    from .packs import param_rules

    if param_rules.has_declared_required_alt_when(spec):
        return param_rules.required_alt_patterns(spec, params)
    return ()


def preflight_pack_params(
    spec: Any,
    params: Mapping[str, Any],
    validator: Any,
    *,
    submitting: bool = False,
) -> tuple[Any, list[dict[str, str]]]:
    """Apply pack ``default_when``, schema-check derived values, and enforce ``param_rules``."""
    resolved = apply_default_when(spec, params)
    field_errors: list[dict[str, str]] = []
    if resolved.applied:
        derived_errs = sorted(validator.iter_errors(resolved.params), key=lambda e: list(e.absolute_path))
        for err in derived_errs:
            path = ".".join(str(p) for p in err.absolute_path) or "$"
            if path in resolved.applied or path == "$":
                field_errors.append({"field": path, "message": err.message})
    violations = [*hatch_alias_conflicts(spec, params, step=getattr(spec, "name", "")),
                  *evaluate_param_rules(spec, resolved.params, step=getattr(spec, "name", ""),
                                        submitting=submitting)]
    for v in violations:
        field_errors.append({"field": v.field, "code": v.code, "message": v.message})
    return resolved, field_errors


def _validate_input_roles(spec: ToolSpec, inputs: tuple[Path, ...]) -> None:
    bound: dict[str, list[Path]] = {}
    for slot in spec.input_roles:
        bound[slot.role] = [
            p for p in inputs if (not slot.extensions or match_slot_extensions(slot.extensions, p))
        ]
    missing = [slot.role for slot in spec.input_roles if slot.required and not bound[slot.role]]
    if missing:
        raise InputError(f"{spec.name} needs input(s) for {missing}, got {[Path(p).name for p in inputs]}")
    dir_roles = {slot.role for slot in (*spec.input_roles, *spec.inputs) if is_directory_slot(slot)}
    pack = getattr(spec, "pack", None)
    meta = getattr(pack, "meta", None) if pack is not None else None
    run = meta.get("run") if isinstance(meta, Mapping) else None
    argv_inputs = (run.get("argv") or {}).get("inputs") if isinstance(run, Mapping) else None
    if isinstance(argv_inputs, list):
        dir_roles |= {str(s["role"]) for s in argv_inputs if isinstance(s, Mapping) and is_directory_slot(s)}
    validate_bound_paths(spec.name, bound, dir_roles=dir_roles)


def _validate_declared_inputs(spec: ToolSpec, inputs: tuple[Path, ...]) -> None:
    pack = getattr(spec, "pack", None)
    meta = getattr(pack, "meta", None) if pack is not None else None
    run = meta.get("run") if isinstance(meta, Mapping) else None
    groups: Any = None
    if isinstance(run, Mapping) and isinstance(run.get("steps"), Mapping):
        groups = run["steps"].get("inputs")
    if not isinstance(groups, Mapping):
        groups = getattr(spec.build_command, "_step_input_groups", None)
    if isinstance(groups, Mapping):
        from .executors.steps import validate_step_inputs

        validate_step_inputs(spec.name, dict(groups), inputs)
        return
    if spec.input_roles:
        _validate_input_roles(spec, inputs)
        return
    if spec.inputs:
        validate_spec_inputs(spec, inputs)


def validate_inputs(spec: ToolSpec, inputs: tuple[Path, ...], params: dict[str, Any]) -> None:
    """Refuse a call ``spec`` cannot run. Raises InputError/ParamError for declared rules.

    Declarative only: the preview calls this before approval, so a wrapper's own
    ``run.validate`` script runs later, in the run (``execution.engine``)."""
    ws_root = params.get("_workspace_root") if isinstance(params, Mapping) else None
    with workspace_scope(ws_root):
        _validate_inputs_scoped(spec, inputs, params)


def _validate_inputs_scoped(spec: ToolSpec, inputs: tuple[Path, ...], params: dict[str, Any]) -> None:
    effective_params = params
    ran_input_rules = False
    pack = getattr(spec, "pack", None)
    if pack is not None:
        from . import input_rules

        resolved = apply_default_when(spec, params, inputs=inputs)
        if resolved.applied:
            effective_params = resolved.params
        if input_rules.has_input_rules(spec):
            bound_inputs = input_rules.validate_pack_inputs(spec, inputs, effective_params, step=spec.name)
            ran_input_rules = True
        else:
            bound_inputs = input_rules.bind_inputs(spec, inputs)
        violations = evaluate_param_rules(
            spec, effective_params, step=spec.name, run_inputs=bound_inputs, submitting=True,
        )
        if violations:
            exc_cls = InputError if violations[0].error_type == "input" else ParamError
            raise exc_cls(violations[0].message)
    if not ran_input_rules:
        _validate_declared_inputs(spec, inputs)
    for rule in (r for r in spec.validate_rules if r.rule == "file_exists"):
        failure = _file_exists(rule, effective_params)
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


def meta_progress_problems(data: Mapping[str, Any]) -> list[str]:
    """Validate ``resources.progress.patterns`` regexes and message templates at load time."""
    resources = data.get("resources")
    progress = resources.get("progress") if isinstance(resources, Mapping) else None
    patterns = progress.get("patterns") if isinstance(progress, Mapping) else None
    if not isinstance(patterns, list):
        return []
    errors: list[str] = []
    for idx, entry in enumerate(patterns):
        if not isinstance(entry, Mapping):
            continue
        regex = entry.get("regex")
        if isinstance(regex, str):
            problem = pattern_problems(regex)
            if problem:
                errors.append(f"resources.progress.patterns[{idx}].regex: {problem}")
        tmpl = entry.get("message")
        if isinstance(tmpl, str):
            errors.extend(_progress_message_problems(f"resources.progress.patterns[{idx}].message", tmpl))
    return errors


def _progress_message_problems(where: str, template: str) -> list[str]:
    return message_templates.validate_template(template, _PROGRESS_MSG_FIELDS, field_path=where)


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


def _resolve_progress_numbers(
    groups: Mapping[str, str | None],
    entry: Mapping[str, Any],
) -> tuple[int | None, int | None, float | None]:
    current = _int(groups.get("current"))
    raw_total = groups.get("total")
    fixed_total = entry.get("total")
    total = _int(raw_total) if raw_total is not None else (int(fixed_total) if fixed_total is not None else None)
    if groups.get("percent") is not None:
        percent: float | None = float(groups["percent"])  # type: ignore[arg-type]  # reason: checked not None
    elif entry.get("percent") is not None:
        percent = float(entry["percent"])
    elif current is not None and total:
        percent = round((current / total) * 100, 2)
    else:
        percent = None
    if percent is not None and entry.get("max_percent") is not None:
        percent = min(percent, float(entry["max_percent"]))
    return current, total, percent


def _matched_entries(
    tool: str,
    entries: list[Mapping[str, Any]],
    line: str,
    elapsed: float,
) -> ToolProgress | None:
    for entry in entries:
        flags = re.IGNORECASE if entry.get("ignore_case") else 0
        found = re.search(str(entry["regex"]), line, flags)
        if found is None:
            continue
        groups = found.groupdict()
        current, total, percent = _resolve_progress_numbers(groups, entry)
        stripped = line.strip()
        captured_msg = groups.get("message")
        tmpl = entry.get("message")
        if isinstance(tmpl, str):
            try:
                msg = message_templates.render_template(tmpl, {
                    "current": "" if current is None else current,
                    "total": "" if total is None else total,
                    "percent": "" if percent is None else percent,
                    "message": stripped if captured_msg is None else captured_msg,
                    "line": stripped,
                })
            except ValueError:
                msg = line
        elif captured_msg is not None:
            msg = captured_msg
        elif entry.get("max_message_len") is not None:
            msg = stripped
        else:
            msg = line
        if entry.get("max_message_len") is not None:
            msg = msg[: int(entry["max_message_len"])]
        last_line = stripped[: int(entry["max_log_line"])] if entry.get("max_log_line") is not None else line
        status = entry.get("status") or "running"
        return ToolProgress(
            tool=tool,
            status=status,
            message=msg,
            timestamp=utcnow(),
            elapsed_seconds=round(elapsed, 3),
            current=current,
            total=total,
            percent=percent,
            last_log_line=last_line,
        )
    return None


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
