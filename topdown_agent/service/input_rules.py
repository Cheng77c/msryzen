"""Declarative input validation rules and content prechecker registry for tool packs.

Evaluates pack-native ``inputs[]`` rules (cardinality, existence/emptiness,
directory constraints, conditional requirements, and content precheckers) plus
top-level ``input_rules`` directly from ``ToolSpec.pack.meta``.

Every validation refusal raises :class:`InputError` (or :class:`ParamError` for
parameter-backed modification tables), formatted with the unified
``step '<id>' [<rule>]: <body>`` wrapper while preserving the declared rule
``message`` body verbatim.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import input_rules_checks as checks_mod
from . import input_rules_lists as lists_mod
from . import input_rules_refs as refs
from .input_rules_checks import (
    CONTENT_CHECKS as CONTENT_CHECKS,
)
from .input_rules_checks import (
    MSALIGN_PREFLIGHT_MAX_BYTES as MSALIGN_PREFLIGHT_MAX_BYTES,
)
from .input_rules_checks import (
    RuleCtx as _RuleCtx,
)
from .input_rules_checks import (
    format_rule_message as format_rule_message,
)
from .input_rules_checks import (
    msalign_has_ion_blocks as msalign_has_ion_blocks,
)
from .input_rules_checks import raise_rule as _raise_rule
from .input_rules_checks import render as _render
from .input_rules_meta import meta_input_rule_problems as meta_input_rule_problems
from .packs import param_rules
from .packs.schema_common import projected_input_slots


def _pack_meta(spec: Any) -> Mapping[str, Any] | None:
    pack = getattr(spec, "pack", None)
    meta = getattr(pack, "meta", None) if pack is not None else None
    return meta if isinstance(meta, Mapping) else None


def has_input_rules(spec: Any) -> bool:
    """True when ``spec.pack.meta`` declares pack-native input validation rules."""
    meta = _pack_meta(spec)
    return meta is not None and checks_mod.meta_has_input_rules(meta)


_GROUP_SELECTOR_KEYS = frozenset({"names", "name_contains", "match_extensions", "exclude_names"})


def _selector_checks(name: str, cfg: Mapping[str, Any], *, case_sensitive: bool) -> list[bool]:
    names = cfg.get("names") or ()
    exts = cfg.get("extensions") or ()
    match_exts = cfg.get("match_extensions") or ()
    needles = cfg.get("name_contains") or ()
    checks: list[bool] = []
    if names:
        checks.append(name in {n if case_sensitive else n.lower() for n in names})
    if exts:
        checks.append(name.endswith(tuple(e if case_sensitive else e.lower() for e in exts)))
    if match_exts:
        checks.append(name.endswith(tuple(e if case_sensitive else e.lower() for e in match_exts)))
    if needles:
        checks.append(any((n if case_sensitive else n.lower()) in name for n in needles))
    return checks


def _path_matches_selector(
    path: Path,
    cfg: Mapping[str, Any],
    *,
    default_match_all: bool,
    allow_empty_positive: bool,
) -> bool:
    case_sensitive = bool(cfg.get("case_sensitive", False))
    name = path.name if case_sensitive else path.name.lower()
    excluded = cfg.get("exclude_names") or ()
    if excluded and name in {e if case_sensitive else e.lower() for e in excluded}:
        return False

    checks = _selector_checks(name, cfg, case_sensitive=case_sensitive)
    if not checks:
        return allow_empty_positive
    match_all = default_match_all if "match_all" not in cfg else bool(cfg["match_all"])
    return all(checks) if match_all else any(checks)


def _path_matches_slot(path: Path, slot: Mapping[str, Any]) -> bool:
    return _path_matches_selector(path, slot, default_match_all=False, allow_empty_positive=False)


def bind_inputs(
    spec: Any,
    inputs: tuple[Path, ...],
    *,
    include_validate_only: bool = True,
) -> dict[str, tuple[Path, ...]]:
    """Bind each positional input path to matching non-param slots in ``spec.pack.meta``."""
    meta = _pack_meta(spec)
    if meta is None:
        return {}
    slots = (meta.get("inputs") or ()) if include_validate_only else projected_input_slots(meta)
    bound: dict[str, tuple[Path, ...]] = {}
    for slot in slots:
        if not isinstance(slot, Mapping) or checks_mod.slot_param_name(slot) is not None:
            continue
        role = str(slot["role"])
        matched = tuple(p for p in inputs if _path_matches_slot(p, slot))
        bound[role] = matched
    return bound


def _bounds_violated(n: int, cfg: Mapping[str, Any]) -> bool:
    exact, min_n, max_n = cfg.get("exact"), cfg.get("min"), cfg.get("max")
    return (
        (exact is not None and n != int(exact))
        or (min_n is not None and n < int(min_n))
        or (max_n is not None and n > int(max_n))
    )


def _slot_is_currently_required(slot: Mapping[str, Any], params: Mapping[str, Any]) -> bool:
    if isinstance(slot.get("count"), Mapping):
        return checks_mod.count_requires_nonzero(slot["count"])
    if not slot.get("optional") and slot.get("required") is not False and "distinct_parents" not in slot:
        return True
    req_when = slot.get("required_when")
    return isinstance(req_when, Mapping) and param_rules.matches_condition(req_when["when"], params)


def _group_member_roles(
    slots: tuple[Mapping[str, Any], ...],
    entry: Mapping[str, Any],
) -> tuple[str, tuple[str, ...]]:
    if isinstance(entry.get("roles"), list):
        members = tuple(str(r) for r in entry["roles"])
        return str(entry.get("id") or ",".join(members)), members
    label = str(entry["group"])
    return label, checks_mod.slot_group_members(slots, label)


def _group_paths(
    ctx: _RuleCtx,
    slots: tuple[Mapping[str, Any], ...],
    entry: Mapping[str, Any],
) -> tuple[str, tuple[Path, ...]]:
    group_id, members = _group_member_roles(slots, entry)
    member_paths = {p for r in members for p in ctx.bound.get(r, ())}
    candidates = tuple(p for p in ctx.all_inputs if p in member_paths)
    if any(k in entry for k in _GROUP_SELECTOR_KEYS):
        candidates = tuple(
            p for p in candidates
            if _path_matches_selector(p, entry, default_match_all=True, allow_empty_positive=True)
        )
    return group_id, candidates


def _missing_required_labels(ctx: _RuleCtx) -> list[str]:
    slots = checks_mod.non_param_slots(ctx.meta)
    top = ctx.meta.get("input_rules")
    groups = top.get("groups") if isinstance(top, Mapping) else None
    grouped_roles: set[str] = set()
    group_missing: list[str] = []
    if isinstance(groups, list):
        for entry in groups:
            if not isinstance(entry, Mapping):
                continue
            when = entry.get("when")
            if isinstance(when, Mapping) and not param_rules.matches_condition(when, ctx.params):
                continue
            if not checks_mod.count_requires_nonzero(entry.get("count")):
                continue
            group_id, members = _group_member_roles(slots, entry)
            grouped_roles.update(members)
            _, matched = _group_paths(ctx, slots, entry)
            if not matched:
                group_missing.append(str(entry.get("label") or group_id))
    slot_missing = [
        str(slot.get("label") or slot["role"])
        for slot in slots
        if str(slot["role"]) not in grouped_roles
        and _slot_is_currently_required(slot, ctx.params)
        and not ctx.bound.get(str(slot["role"]))
    ]
    return list(dict.fromkeys([*group_missing, *slot_missing]))


def _received_list(ctx: _RuleCtx) -> str:
    slot_by_path = _slot_by_path(ctx)
    items = [
        f"{p} (role={slot_by_path[p]['role'] if p in slot_by_path else 'unknown'})"
        for p in ctx.all_inputs
    ]
    return f"[{checks_mod.few_names(items)}]"


def _missing_required_roles(ctx: _RuleCtx) -> list[str]:
    slots = checks_mod.non_param_slots(ctx.meta)
    missing: list[str] = [
        str(slot["role"])
        for slot in slots
        if _slot_is_currently_required(slot, ctx.params) and not ctx.bound.get(str(slot["role"]))
    ]
    top = ctx.meta.get("input_rules")
    groups = top.get("groups") if isinstance(top, Mapping) else None
    if isinstance(groups, list):
        for entry in groups:
            if not isinstance(entry, Mapping):
                continue
            when = entry.get("when")
            if isinstance(when, Mapping) and not param_rules.matches_condition(when, ctx.params):
                continue
            if not checks_mod.count_requires_nonzero(entry.get("count")):
                continue
            label, matched = _group_paths(ctx, slots, entry)
            if not matched:
                missing.append(label)
    return list(dict.fromkeys(missing))


def _role_counts(ctx: _RuleCtx) -> dict[str, int]:
    counts = {f"count_{role}": len(paths) for role, paths in ctx.bound.items()}
    top = ctx.meta.get("input_rules")
    groups = top.get("groups") if isinstance(top, Mapping) else None
    if isinstance(groups, list):
        slots = checks_mod.non_param_slots(ctx.meta)
        for entry in groups:
            if isinstance(entry, Mapping) and isinstance(entry.get("group"), str):
                label, matched = _group_paths(ctx, slots, entry)
                counts[f"count_{label}"] = len(matched)
    return counts


def _check_count(
    ctx: _RuleCtx,
    paths: tuple[Path, ...],
    count_cfg: Mapping[str, Any],
    *,
    role: str,
    default_rule: str,
    label: str | None = None,
) -> None:
    n = len(paths)
    if not _bounds_violated(n, count_cfg):
        return
    vals: dict[str, Any] = {
        "role": role,
        "label": label or role,
        "count": n,
        "exact": count_cfg.get("exact"),
        "min": count_cfg.get("min"),
        "max": count_cfg.get("max"),
        "names": [p.name for p in paths],
        "all_names": [p.name for p in ctx.all_inputs],
        "paths": [str(p) for p in paths],
        "missing_roles": _missing_required_roles(ctx),
        "missing_labels": _missing_required_labels(ctx),
        "received": _received_list(ctx),
        "tool": ctx.tool,
        "step": ctx.step,
        **_role_counts(ctx),
    }
    tmpl = count_cfg.get("missing_message") if n == 0 and count_cfg.get("missing_message") else count_cfg.get("message")
    default = f"{role} input count {n} violates declared count constraint"
    _raise_rule(ctx, count_cfg, default_rule, _render(tmpl, default, vals))


def _missing_input_matches(ctx: _RuleCtx, target: str) -> bool:
    slots = checks_mod.non_param_slots(ctx.meta)
    members = checks_mod.slot_group_members(slots, target) or (target,)
    return not any(ctx.bound.get(r) for r in members)


def _format_unmatched_error(
    ctx: _RuleCtx,
    path: Path,
    unmatched: list[Path],
    cfg_map: Mapping[str, Any],
) -> tuple[Mapping[str, Any], str]:
    vals = {
        "name": path.name,
        "path": str(path),
        "suffix": path.suffix,
        "suffix_lower": path.suffix.lower(),
        "names": [p.name for p in unmatched],
        "all_names": [p.name for p in ctx.all_inputs],
        "paths": [str(p) for p in unmatched],
        "tool": ctx.tool,
        "step": ctx.step,
    }
    selected_cfg: Mapping[str, Any] = cfg_map
    for entry in cfg_map.get("cases") or ():
        if not isinstance(entry, Mapping):
            continue
        when = entry.get("when")
        target = when.get("missing_input") if isinstance(when, Mapping) else None
        if isinstance(target, str) and _missing_input_matches(ctx, target):
            selected_cfg = entry
            break
    default = f"unmatched input {path.name!r} does not fit any declared slot"
    return selected_cfg, _render(selected_cfg.get("message"), default, vals)


def _check_reject_unmatched(ctx: _RuleCtx, cfg: Any) -> None:
    if not cfg:
        return
    matched_set = {p for paths in ctx.bound.values() for p in paths}
    unmatched = [p for p in ctx.all_inputs if p not in matched_set]
    if not unmatched:
        return
    cfg_map = cfg if isinstance(cfg, Mapping) else {}
    selected_cfg, body = _format_unmatched_error(ctx, unmatched[0], unmatched, cfg_map)
    _raise_rule(ctx, selected_cfg, "inputs.reject_unmatched", body)


def _check_unique_basenames(
    ctx: _RuleCtx, paths: tuple[Path, ...], cfg: Any, *, role: str, default_rule: str,
) -> None:
    if not cfg or len(paths) < 2:
        return
    cfg_map = cfg if isinstance(cfg, Mapping) else {}
    allow_same = bool(cfg_map.get("allow_same_path", False))
    ci = bool(cfg_map.get("case_insensitive", False))
    seen: dict[str, Path] = {}
    dupes: list[str] = []
    for p in paths:
        key = p.name.lower() if ci else p.name
        prev = seen.get(key)
        if prev is None:
            seen[key] = p
        elif not (allow_same and prev == p) and p.name not in dupes:
            dupes.append(p.name)
    if not dupes:
        return
    vals = {"role": role, "name": dupes[0], "duplicates": dupes, "tool": ctx.tool, "step": ctx.step}
    default = f"duplicate input basename(s): {', '.join(dupes)}"
    _raise_rule(ctx, cfg_map, default_rule, _render(cfg_map.get("message"), default, vals))


def _check_distinct_parents(
    ctx: _RuleCtx, paths: tuple[Path, ...], cfg: Mapping[str, Any], *, role: str, default_rule: str,
) -> None:
    parents = list(dict.fromkeys(p.parent for p in paths))
    n = len(parents)
    if not _bounds_violated(n, cfg):
        return
    vals = {
        "role": role,
        "count": n,
        "parents": [str(d) for d in parents],
        "exact": cfg.get("exact"),
        "min": cfg.get("min"),
        "max": cfg.get("max"),
        "tool": ctx.tool,
        "step": ctx.step,
    }
    default = f"{role} inputs span {n} parent directory(ies), violating distinct_parents constraint"
    _raise_rule(ctx, cfg, default_rule, _render(cfg.get("message"), default, vals))


def _check_sibling_dir(
    ctx: _RuleCtx, paths: tuple[Path, ...], cfg: Any, *, role: str, default_rule: str,
) -> None:
    if not paths:
        return
    cfg_map = {"name": cfg} if isinstance(cfg, str) else cfg
    sibling_name = str(cfg_map["name"])
    scope = str(cfg_map.get("scope") or "all")
    parents = list(dict.fromkeys(p.parent for p in paths))
    targets = parents[:1] if scope == "first" else parents
    for parent in targets:
        target = parent / sibling_name
        if not target.is_dir():
            vals = {
                "role": role, "dir": str(parent), "path": str(target),
                "name": sibling_name, "tool": ctx.tool, "step": ctx.step,
            }
            default = f"required sibling directory {target} not found"
            _raise_rule(ctx, cfg_map, default_rule, _render(cfg_map.get("message"), default, vals))


def _check_exists(ctx: _RuleCtx, paths: tuple[Path, ...], slot: Mapping[str, Any]) -> None:
    for p in paths:
        failure = refs.existence_failure(ctx, p, slot, {})
        if failure is not None:
            _raise_rule(ctx, failure[0], failure[1], failure[2])


def _slots_by_path(ctx: _RuleCtx) -> dict[Path, list[Mapping[str, Any]]]:
    slots_by_path: dict[Path, list[Mapping[str, Any]]] = {}
    for slot in checks_mod.non_param_slots(ctx.meta):
        for p in ctx.bound.get(str(slot["role"]), ()):
            slots_by_path.setdefault(p, []).append(slot)
    return slots_by_path


def _slot_by_path(ctx: _RuleCtx) -> dict[Path, Mapping[str, Any]]:
    slot_by_path: dict[Path, Mapping[str, Any]] = {}
    for slot in checks_mod.non_param_slots(ctx.meta):
        for p in ctx.bound.get(str(slot["role"]), ()):
            slot_by_path.setdefault(p, slot)
    return slot_by_path


def _check_all_exists(ctx: _RuleCtx, top_rules: Mapping[str, Any]) -> None:
    slot_by_path = _slot_by_path(ctx)
    for p in ctx.all_inputs:
        failure = refs.existence_failure(ctx, p, slot_by_path.get(p), top_rules)
        if failure is not None:
            cfg_map, rule, body = failure
            _raise_rule(ctx, cfg_map, rule, body)


def _should_run_collect_checks(
    path: Path, failure: tuple[Mapping[str, Any], str, str, str] | None,
) -> bool:
    """Short-circuit slot checks only on missing/wrong_kind; 0-byte regular files still run checks."""
    if failure is None:
        return True
    return failure[3] == "empty" and path.is_file()


def _collect_slot_checks_for_path(
    ctx: _RuleCtx, path: Path, slots: list[Mapping[str, Any]],
) -> list[str]:
    out: list[str] = []
    for slot in slots:
        for _, _, body in refs.collect_slot_check_failures(ctx, (path,), slot):
            out.append(body)
    return out


def _collect_path_errors(
    ctx: _RuleCtx,
    path: Path,
    slots_by_path: Mapping[Path, list[Mapping[str, Any]]],
    unmatched: list[Path],
    top_rules: Mapping[str, Any],
) -> list[str]:
    errors: list[str] = []
    matched = slots_by_path.get(path)
    primary = matched[0] if matched else None
    failure = refs.existence_failure_with_reason(ctx, path, primary, top_rules)
    if failure is not None:
        errors.append(failure[2])
    reject_cfg = top_rules.get("reject_unmatched")
    if reject_cfg and not matched:
        reject_map = reject_cfg if isinstance(reject_cfg, Mapping) else {}
        _, body = _format_unmatched_error(ctx, path, unmatched, reject_map)
        errors.append(body)
    raw_collect = top_rules.get("collect")
    include_checks = isinstance(raw_collect, Mapping) and bool(raw_collect.get("include_checks"))
    if include_checks and matched and _should_run_collect_checks(path, failure):
        errors.extend(_collect_slot_checks_for_path(ctx, path, matched))
    return errors


def _run_collect(ctx: _RuleCtx, top_rules: Mapping[str, Any]) -> tuple[bool, bool]:
    raw_collect = top_rules.get("collect")
    if not raw_collect:
        return False, False
    collect_cfg = raw_collect if isinstance(raw_collect, Mapping) else {}
    include_checks = bool(collect_cfg.get("include_checks"))
    slots_by_path = _slots_by_path(ctx)
    unmatched = [p for p in ctx.all_inputs if p not in slots_by_path]
    errors: list[str] = []
    for p in ctx.all_inputs:
        errors.extend(_collect_path_errors(ctx, p, slots_by_path, unmatched, top_rules))
    if errors:
        joiner = "; " if collect_cfg.get("join") is None else str(collect_cfg["join"])
        joined = joiner.join(errors)
        vals = {"errors": joined, "count": len(errors), "tool": ctx.tool, "step": ctx.step}
        body = _render(collect_cfg.get("message"), f"{ctx.tool} input validation failed: {joined}", vals)
        _raise_rule(ctx, collect_cfg, "inputs.collect", body)
    return True, include_checks


def _check_requires_param(ctx: _RuleCtx, paths: tuple[Path, ...], slot: Mapping[str, Any]) -> None:
    raw = slot.get("requires_param")
    if not paths or not raw:
        return
    first = paths[0]
    role = str(slot["role"])
    entries = raw if isinstance(raw, list) else [raw]
    for entry in entries:
        if not isinstance(entry, Mapping) or not refs.condition_holds(entry, ctx.params):
            continue
        pname, allowed = str(entry["param"]), entry["in"]
        actual = ctx.params.get(pname)
        if param_rules.predicate_matches(actual, {"in": allowed}, ctx.params):
            continue
        allowed_str = ", ".join(str(x) for x in allowed)
        vals = {
            "role": role, "name": first.name, "path": str(first), "suffix": first.suffix,
            "suffix_lower": first.suffix.lower(), "param": pname,
            "value": "" if actual is None else str(actual), "allowed": allowed_str,
            "tool": ctx.tool, "step": ctx.step,
        }
        default = f"{role} input {first.name} requires {pname} in [{allowed_str}], got {actual!r}"
        _raise_rule(ctx, entry, f"inputs.{role}.requires_param.{pname}", _render(entry.get("message"), default, vals))


def _check_slot_cardinality(ctx: _RuleCtx, slot: Mapping[str, Any], matched: tuple[Path, ...]) -> None:
    role = str(slot["role"])
    label = str(slot.get("label") or role)
    if isinstance(slot.get("count"), Mapping):
        _check_count(ctx, matched, slot["count"], role=role, default_rule=f"inputs.{role}.count", label=label)
    elif (
        not slot.get("optional")
        and slot.get("required") is not False
        and "distinct_parents" not in slot
        and not matched
    ):
        _raise_rule(ctx, None, f"inputs.{role}.required", f"{ctx.tool} requires at least one {role} input")
    req_when = slot.get("required_when")
    if isinstance(req_when, Mapping) and param_rules.matches_condition(req_when["when"], ctx.params) and not matched:
        vals = {"role": role, "tool": ctx.tool, "step": ctx.step, "all_names": [p.name for p in ctx.all_inputs]}
        body = _render(req_when.get("message"), f"{role} input is required for the current parameters", vals)
        _raise_rule(ctx, req_when, f"inputs.{role}.required_when", body)


def _check_slot_structure(ctx: _RuleCtx, slot: Mapping[str, Any], matched: tuple[Path, ...]) -> None:
    role = str(slot["role"])
    if "unique_basenames" in slot:
        _check_unique_basenames(
            ctx, matched, slot["unique_basenames"], role=role, default_rule=f"inputs.{role}.unique_basenames",
        )
    if isinstance(slot.get("distinct_parents"), Mapping):
        _check_distinct_parents(
            ctx, matched, slot["distinct_parents"], role=role, default_rule=f"inputs.{role}.distinct_parents",
        )
    if "sibling_dir" in slot:
        _check_sibling_dir(ctx, matched, slot["sibling_dir"], role=role, default_rule=f"inputs.{role}.sibling_dir")


def _validate_slot(
    ctx: _RuleCtx,
    slot: Mapping[str, Any],
    matched: tuple[Path, ...],
    *,
    skip_exists: bool = False,
    skip_checks: bool = False,
) -> None:
    _check_slot_cardinality(ctx, slot, matched)
    if not skip_exists:
        _check_exists(ctx, matched, slot)
    _check_slot_structure(ctx, slot, matched)
    _check_requires_param(ctx, matched, slot)
    if not skip_checks:
        refs.run_slot_checks(ctx, matched, slot)


def _merged_group_count_cfg(entry: Mapping[str, Any]) -> dict[str, Any]:
    count_cfg = dict(entry["count"])
    for key in ("id", "code", "message", "missing_message", "error_type"):
        if key not in count_cfg and key in entry:
            count_cfg[key] = entry[key]
    return count_cfg


def _check_groups(ctx: _RuleCtx, groups_raw: Any) -> None:
    if not isinstance(groups_raw, list):
        return
    slots = checks_mod.non_param_slots(ctx.meta)
    for entry in groups_raw:
        if not isinstance(entry, Mapping):
            continue
        when = entry.get("when")
        if isinstance(when, Mapping) and not param_rules.matches_condition(when, ctx.params):
            continue
        group_id, matched = _group_paths(ctx, slots, entry)
        label = str(entry.get("label") or group_id)
        _check_count(
            ctx,
            matched,
            _merged_group_count_cfg(entry),
            role=group_id,
            default_rule=f"inputs.groups.{group_id}",
            label=label,
        )


def _check_top_structure(ctx: _RuleCtx, top_rules: Mapping[str, Any], inputs: tuple[Path, ...]) -> None:
    if "unique_basenames" in top_rules:
        _check_unique_basenames(
            ctx, inputs, top_rules["unique_basenames"], role="inputs", default_rule="inputs.unique_basenames",
        )
    if isinstance(top_rules.get("distinct_parents"), Mapping):
        _check_distinct_parents(
            ctx, inputs, top_rules["distinct_parents"], role="inputs", default_rule="inputs.distinct_parents",
        )
    if "sibling_dir" in top_rules:
        _check_sibling_dir(ctx, inputs, top_rules["sibling_dir"], role="inputs", default_rule="inputs.sibling_dir")


def _check_unmatched_input(
    ctx: _RuleCtx,
    path: Path,
    unmatched: list[Path],
    top_rules: Mapping[str, Any],
) -> None:
    reject_cfg = top_rules.get("reject_unmatched")
    if reject_cfg:
        reject_map = reject_cfg if isinstance(reject_cfg, Mapping) else {}
        selected_cfg, body = _format_unmatched_error(ctx, path, unmatched, reject_map)
        _raise_rule(ctx, selected_cfg, "inputs.reject_unmatched", body)
    if "exists" in top_rules:
        failure = refs.existence_failure(ctx, path, None, top_rules)
        if failure is not None:
            _raise_rule(ctx, failure[0], failure[1], failure[2])


def _run_per_input_checks(ctx: _RuleCtx, top_rules: Mapping[str, Any]) -> None:
    slots_by_path = _slots_by_path(ctx)
    unmatched = [p for p in ctx.all_inputs if p not in slots_by_path]
    for p in ctx.all_inputs:
        matched_slots = slots_by_path.get(p)
        if not matched_slots:
            _check_unmatched_input(ctx, p, unmatched, top_rules)
            continue
        for slot in matched_slots:
            failure = refs.existence_failure(ctx, p, slot, top_rules)
            if failure is not None:
                _raise_rule(ctx, failure[0], failure[1], failure[2])
            _check_requires_param(ctx, (p,), slot)
            refs.run_slot_checks(ctx, (p,), slot)


def _validate_per_input(ctx: _RuleCtx, top_rules: Mapping[str, Any], inputs: tuple[Path, ...]) -> None:
    if isinstance(top_rules.get("count"), Mapping):
        _check_count(ctx, inputs, top_rules["count"], role="inputs", default_rule="inputs.count")
    _run_per_input_checks(ctx, top_rules)
    _check_groups(ctx, top_rules.get("groups"))
    pos_slots = checks_mod.non_param_slots(ctx.meta)
    for slot in pos_slots:
        _check_slot_cardinality(ctx, slot, ctx.bound.get(str(slot["role"]), ()))
    _check_top_structure(ctx, top_rules, inputs)
    for slot in pos_slots:
        _check_slot_structure(ctx, slot, ctx.bound.get(str(slot["role"]), ()))
    refs.check_sibling_files(ctx, top_rules.get("sibling_files"))
    refs.check_param_paths_and_slots(ctx, top_rules)
    refs.check_ptm_params(ctx, top_rules.get("ptm_params"))
    lists_mod.check_list_params(ctx, top_rules)


def _reject_after_slots(top_rules: Mapping[str, Any] | None) -> bool:
    if not isinstance(top_rules, Mapping):
        return False
    cfg = top_rules.get("reject_unmatched")
    return isinstance(cfg, Mapping) and bool(cfg.get("after_slots"))


def _validate_top_rules(
    ctx: _RuleCtx, top_rules: Mapping[str, Any], inputs: tuple[Path, ...],
) -> tuple[bool, bool]:
    if isinstance(top_rules.get("count"), Mapping):
        _check_count(ctx, inputs, top_rules["count"], role="inputs", default_rule="inputs.count")
    collected, checks_done = _run_collect(ctx, top_rules)
    if not collected and "exists" in top_rules:
        _check_all_exists(ctx, top_rules)
    if not collected and not _reject_after_slots(top_rules):
        _check_reject_unmatched(ctx, top_rules.get("reject_unmatched"))
    _check_groups(ctx, top_rules.get("groups"))
    _check_top_structure(ctx, top_rules, inputs)
    return (collected or "exists" in top_rules), checks_done


def validate_pack_inputs(
    spec: Any,
    inputs: tuple[Path, ...],
    params: Mapping[str, Any],
    *,
    step: str = "",
) -> dict[str, tuple[Path, ...]]:
    """Evaluate all pack-native input rules and return bound ``{role: paths}``."""
    meta = _pack_meta(spec)
    if meta is None:
        return {}
    resolved = param_rules.apply_default_when(spec, params, inputs=inputs)
    effective = resolved.effective
    param_decls = {
        str(p["name"]): p
        for p in (meta.get("params") or ())
        if isinstance(p, Mapping) and isinstance(p.get("name"), str)
    }
    tool_name = str(getattr(spec, "name", "") or meta.get("id") or "")
    bound = bind_inputs(spec, inputs)
    ctx = _RuleCtx(
        tool=tool_name,
        step=step or tool_name,
        meta=meta,
        all_inputs=inputs,
        bound=bound,
        params=effective,
        param_decls=param_decls,
    )

    top_rules = meta.get("input_rules")
    if isinstance(top_rules, Mapping) and top_rules.get("order") == "per_input":
        _validate_per_input(ctx, top_rules, inputs)
        return bound
    exists_done, checks_done = (
        _validate_top_rules(ctx, top_rules, inputs) if isinstance(top_rules, Mapping) else (False, False)
    )

    for slot in checks_mod.non_param_slots(ctx.meta):
        _validate_slot(
            ctx, slot, bound.get(str(slot["role"]), ()), skip_exists=exists_done, skip_checks=checks_done,
        )

    top_map = top_rules if isinstance(top_rules, Mapping) else None
    if top_map is not None:
        if not top_map.get("collect") and _reject_after_slots(top_map):
            _check_reject_unmatched(ctx, top_map.get("reject_unmatched"))
        refs.check_sibling_files(ctx, top_map.get("sibling_files"))
    refs.check_param_paths_and_slots(ctx, top_map)
    if top_map is not None:
        refs.check_ptm_params(ctx, top_map.get("ptm_params"))
        lists_mod.check_list_params(ctx, top_map)
    return bound
