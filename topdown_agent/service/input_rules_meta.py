"""Load-time semantic validation for pack-native ``inputs[]`` and ``input_rules``.

Split from ``service/input_rules.py`` so static reference and message-template
checks stay isolated from runtime input evaluation.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from . import input_rules_checks as checks_mod
from . import message_templates, safe_regex
from .packs.schema_common import validate_only_inputs_problems

_COUNT_FIELDS = frozenset({
    "role", "label", "count", "exact", "min", "max",
    "names", "all_names", "paths", "missing_roles", "missing_labels", "received",
    "tool", "step",
})
_GROUP_SELECTOR_KEYS = frozenset({"names", "name_contains", "match_extensions", "exclude_names"})
_PARENTS_FIELDS = frozenset({"role", "count", "parents", "exact", "min", "max", "tool", "step"})
_UNMATCHED_FIELDS = frozenset({"name", "path", "suffix", "suffix_lower", "names", "all_names", "paths", "tool", "step"})
_COLLECT_FIELDS = frozenset({"errors", "count", "tool", "step"})
_UNIQUE_FIELDS = frozenset({"role", "name", "duplicates", "tool", "step"})
_SIBLING_FIELDS = frozenset({"role", "dir", "path", "name", "tool", "step"})
_EXISTS_FIELDS = frozenset({"role", "path", "name", "detail", "tool", "step"})
_REQUIRED_WHEN_FIELDS = frozenset({"role", "tool", "step", "all_names"})
_PTM_MISSING_FIELDS = frozenset({"param", "value", "path", "name", "tool", "step"})
_PTM_FORMAT_FIELDS = frozenset({"param", "value", "path", "name", "detail", "tool", "step"})
_PATH_PARAM_FIELDS = frozenset({"param", "value", "path", "name", "detail", "tool", "step"})
_KEYED_PATH_PARAM_FIELDS = _PATH_PARAM_FIELDS | frozenset({"key", "entry"})
_KEYED_FORMAT_FIELDS = frozenset({"param", "entry", "value", "tool", "step"})
_UNIQUE_COLUMN_FIELDS = frozenset({
    "param", "value", "first_path", "second_path", "first_name", "second_name", "column", "tool", "step",
})
_LIST_FORMAT_FIELDS = _KEYED_FORMAT_FIELDS
_LIST_COVERAGE_FIELDS = frozenset({
    "param", "role", "unmatched", "entries", "input_count", "entry_count", "tool", "step",
})
_REQUIRES_PARAM_FIELDS = frozenset({
    "role", "name", "path", "suffix", "suffix_lower", "param", "value", "allowed", "tool", "step",
})
_SIBLING_FILE_FIELDS = frozenset({"role", "path", "name", "from_path", "from_name", "tool", "step"})
_CHECK_BASE_FIELDS = frozenset({"role", "path", "name", "files", "tool", "step"})
_CHECK_FIELDS: dict[str, frozenset[str]] = {
    "fasta.header": _CHECK_BASE_FIELDS,
    "fasta.has_decoys": _CHECK_BASE_FIELDS | {"prefix"},
    "fasta.no_decoys": _CHECK_BASE_FIELDS | {"prefixes", "decoys", "total", "ratio"},
    "pepxml.closed": _CHECK_BASE_FIELDS,
    "msalign.ion_blocks": _CHECK_BASE_FIELDS | {"sample_size"},
    "xml.header": _CHECK_BASE_FIELDS | {"prefix"},
    "ptm.table": _CHECK_BASE_FIELDS | {"detail"},
    "mzml.ion_mobility": _CHECK_BASE_FIELDS,
    "head.contains_any": _CHECK_BASE_FIELDS | {"markers"},
}


def _msg_problems(where: str, cfg: Any, allowed: frozenset[str], *, key: str = "message") -> list[str]:
    if not isinstance(cfg, Mapping):
        return []
    msg = cfg.get(key)
    if not isinstance(msg, str):
        return []
    return message_templates.validate_template(msg, allowed, field_path=f"{where}.{key}")


def _count_bounds_problems(where: str, cfg: Any) -> list[str]:
    if not isinstance(cfg, Mapping):
        return []
    errors: list[str] = []
    exact, min_n, max_n = cfg.get("exact"), cfg.get("min"), cfg.get("max")
    if exact is not None and (min_n is not None or max_n is not None):
        errors.append(f"{where}: 'exact' cannot combine with 'min' or 'max'")
    if min_n is not None and max_n is not None and int(min_n) > int(max_n):
        errors.append(f"{where}: min ({min_n}) must be <= max ({max_n})")
    return errors


def _count_problems(where: str, cfg: Any, allowed: frozenset[str]) -> list[str]:
    if not isinstance(cfg, Mapping):
        return []
    return [
        *_count_bounds_problems(where, cfg),
        *_msg_problems(where, cfg, allowed),
        *_msg_problems(where, cfg, allowed, key="missing_message"),
    ]


def _allowed_count_fields(
    slots: tuple[Mapping[str, Any], ...],
    top_rules: Mapping[str, Any] | None,
) -> frozenset[str]:
    extra = {f"count_{s['role']}" for s in slots}
    groups = top_rules.get("groups") if isinstance(top_rules, Mapping) else None
    if isinstance(groups, list):
        for entry in groups:
            if isinstance(entry, Mapping) and isinstance(entry.get("group"), str):
                extra.add(f"count_{entry['group']}")
    return _COUNT_FIELDS | frozenset(extra)


def _sibling_dir_problems(where: str, cfg: Any) -> list[str]:
    errors = _msg_problems(where, cfg, _SIBLING_FIELDS)
    name = cfg if isinstance(cfg, str) else (cfg.get("name") if isinstance(cfg, Mapping) else None)
    if isinstance(name, str) and (
        not name.strip() or name in (".", "..") or "/" in name or "\\" in name or ".." in name
    ):
        errors.append(f"{where}: sibling_dir must be a single relative directory name without path separators or '..'")
    return errors


def _when_problems(where: str, entry: Mapping[str, Any], declared_params: set[str]) -> list[str]:
    when = entry.get("when")
    if not isinstance(when, Mapping):
        return []
    unknown = sorted(set(when) - declared_params)
    return [f"{where}.when: references undeclared param(s) {unknown}"] if unknown else []


def _exists_problems(where: str, cfg: Any) -> list[str]:
    errors = _msg_problems(where, cfg, _EXISTS_FIELDS)
    errors.extend(_msg_problems(where, cfg, _EXISTS_FIELDS, key="missing_message"))
    errors.extend(_msg_problems(where, cfg, _EXISTS_FIELDS, key="wrong_kind_message"))
    if isinstance(cfg, Mapping):
        mode = cfg.get("mode")
        if mode == "none" and "missing_message" in cfg:
            errors.append(f"{where}.missing_message: cannot combine with mode 'none'")
        if mode in ("path", "none") and "wrong_kind_message" in cfg:
            errors.append(f"{where}.wrong_kind_message: requires mode 'file' or 'dir'")
    return errors


def _head_contains_problems(where: str, cid: str, entry: Mapping[str, Any]) -> list[str]:
    if cid == "head.contains_any":
        if not entry.get("markers"):
            return [f"{where}.markers: head.contains_any requires non-empty markers"]
        return []
    return [
        f"{where}.{key}: only head.contains_any accepts {key}"
        for key in ("markers", "max_bytes")
        if key in entry
    ]


def _check_entry_problems(where: str, entry: Mapping[str, Any], declared_params: set[str]) -> list[str]:
    errors: list[str] = []
    for key in ("prefix_param", "sample_param", "param"):
        pname = entry.get(key)
        if isinstance(pname, str) and pname not in declared_params:
            errors.append(f"{where}.{key}: references undeclared param {pname!r}")
    cid = str(entry.get("id") or "")
    errors.extend(_head_contains_problems(where, cid, entry))
    if "when" in entry and cid not in checks_mod.CONTENT_CHECKS:
        content_ids = sorted(checks_mod.CONTENT_CHECKS)
        errors.append(f"{where}.when: only content checks {content_ids} take when")
    errors.extend(_when_problems(where, entry, declared_params))
    allowed = _CHECK_FIELDS.get(cid, _EXISTS_FIELDS)
    errors.extend(_msg_problems(where, entry, allowed))
    return errors


def _slot_check_problems(where: str, checks_raw: Any, declared_params: set[str]) -> list[str]:
    errors: list[str] = []
    for idx, entry in enumerate(checks_raw or ()):
        item_where = f"{where}.checks[{idx}]"
        if entry == "head.contains_any":
            errors.append(f"{item_where}: head.contains_any requires a mapping with non-empty 'markers'")
        elif isinstance(entry, Mapping):
            errors.extend(_check_entry_problems(item_where, entry, declared_params))
    return errors


def _requires_param_problems(where: str, slot: Mapping[str, Any], declared_params: set[str]) -> list[str]:
    if "requires_param" not in slot:
        return []
    if checks_mod.slot_param_name(slot) is not None:
        return [
            f"{where}.requires_param: only supported on positional input slots "
            "(use param_rules.constraints for param-backed slots)",
        ]
    raw = slot["requires_param"]
    entries = raw if isinstance(raw, list) else [raw]
    errors: list[str] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            continue
        item_where = f"{where}.requires_param[{idx}]" if isinstance(raw, list) else f"{where}.requires_param"
        pname = entry.get("param")
        if isinstance(pname, str) and pname not in declared_params:
            errors.append(f"{item_where}.param: references undeclared param {pname!r}")
        errors.extend(_when_problems(item_where, entry, declared_params))
        errors.extend(_msg_problems(item_where, entry, _REQUIRES_PARAM_FIELDS))
    return errors


def _slot_problems(
    idx: int,
    slot: Mapping[str, Any],
    declared_params: set[str],
    allowed_count: frozenset[str],
    path_param_names: frozenset[str] = frozenset(),
) -> list[str]:
    where = f"inputs[{idx}]"
    errors: list[str] = []
    errors.extend(_count_problems(f"{where}.count", slot.get("count"), allowed_count))
    errors.extend(_count_problems(f"{where}.distinct_parents", slot.get("distinct_parents"), _PARENTS_FIELDS))
    errors.extend(_sibling_dir_problems(f"{where}.sibling_dir", slot.get("sibling_dir")))
    errors.extend(_exists_problems(f"{where}.exists", slot.get("exists")))
    pname = checks_mod.slot_param_name(slot)
    if pname is not None and "exists" in slot and pname in path_param_names:
        errors.append(
            f"{where}.exists: param {pname!r} is already checked by input_rules.path_params; "
            "declare existence in one place",
        )
    errors.extend(_msg_problems(f"{where}.unique_basenames", slot.get("unique_basenames"), _UNIQUE_FIELDS))
    errors.extend(_requires_param_problems(where, slot, declared_params))
    errors.extend(_slot_check_problems(where, slot.get("checks"), declared_params))
    req_when = slot.get("required_when")
    if isinstance(req_when, Mapping):
        if isinstance(req_when.get("when"), Mapping):
            unknown = sorted(set(req_when["when"]) - declared_params)
            if unknown:
                errors.append(f"{where}.required_when.when: references undeclared param(s) {unknown}")
        errors.extend(_msg_problems(f"{where}.required_when", req_when, _REQUIRED_WHEN_FIELDS))
    return errors


def _group_selector_problems(where: str, entry: Mapping[str, Any]) -> list[str]:
    if (entry.get("case_sensitive") or "match_all" in entry) and not any(
        k in entry for k in _GROUP_SELECTOR_KEYS
    ):
        return [
            f"{where}: case_sensitive/match_all requires at least one selector ({sorted(_GROUP_SELECTOR_KEYS)})"
        ]
    return []


def _group_entry_problems(
    where: str,
    entry: Mapping[str, Any],
    slots: tuple[Mapping[str, Any], ...],
    declared_roles: set[str],
    declared_params: set[str],
    allowed_count: frozenset[str],
) -> list[str]:
    errors: list[str] = []
    if isinstance(entry.get("roles"), list):
        unknown_roles = sorted(set(entry["roles"]) - declared_roles)
        if unknown_roles:
            errors.append(f"{where}.roles: references undeclared input role(s) {unknown_roles}")
    elif isinstance(entry.get("group"), str) and not checks_mod.slot_group_members(slots, entry["group"]):
        errors.append(f"{where}.group: unknown input group {entry['group']!r}")
    errors.extend(_when_problems(where, entry, declared_params))
    errors.extend(_group_selector_problems(where, entry))
    errors.extend(_count_problems(f"{where}.count", entry.get("count"), allowed_count))
    errors.extend(_msg_problems(where, entry, allowed_count))
    errors.extend(_msg_problems(where, entry, allowed_count, key="missing_message"))
    bases = checks_mod.group_entry_bases(slots, entry)
    if not entry.get("when") and checks_mod.count_requires_nonzero(entry.get("count")) and len(bases) > 1:
        errors.append(
            f"{where}.roles: a required roles entry must stay within one input group, got groups {list(bases)}; "
            "binding cannot require one of several groups"
        )
    return errors


def _groups_problems(
    groups_raw: Any,
    slots: tuple[Mapping[str, Any], ...],
    declared_params: set[str],
    allowed_count: frozenset[str],
) -> list[str]:
    if not isinstance(groups_raw, list):
        return []
    declared_roles = {str(s["role"]) for s in slots}
    errors: list[str] = []
    for idx, entry in enumerate(groups_raw):
        if isinstance(entry, Mapping):
            errors.extend(
                _group_entry_problems(
                    f"input_rules.groups[{idx}]", entry, slots, declared_roles, declared_params, allowed_count,
                )
            )
    return errors


def _slot_always_required(slot: Mapping[str, Any]) -> bool:
    if isinstance(slot.get("count"), Mapping):
        return checks_mod.count_requires_nonzero(slot["count"])
    return not slot.get("optional") and slot.get("required") is not False and "distinct_parents" not in slot


def _positional_coverage_problems(data: Mapping[str, Any], slots: tuple[Mapping[str, Any], ...]) -> list[str]:
    top = data.get("input_rules")
    if isinstance(top, Mapping) and checks_mod.count_requires_nonzero(top.get("count")):
        return []
    required = set(checks_mod.input_rules_required_bases(data))
    errors: list[str] = []
    for role in data.get("positional_roles") or ():
        members = checks_mod.slot_group_members(slots, str(role))
        if str(role) in required or any(_slot_always_required(s) for s in slots if str(s["role"]) in members):
            continue
        errors.append(
            f"positional_roles: input group {role!r} has no required slot, no input_rules.groups entry and no "
            "input_rules.count with min/exact >= 1, so validation would accept zero inputs"
        )
    return errors


def _reject_unmatched_problems(cfg: Any, slots: tuple[Mapping[str, Any], ...]) -> list[str]:
    if not isinstance(cfg, Mapping):
        return []
    errors = _msg_problems("input_rules.reject_unmatched", cfg, _UNMATCHED_FIELDS)
    declared_roles = {str(s["role"]) for s in slots}
    cases = cfg.get("cases")
    if not isinstance(cases, list):
        return errors
    for idx, entry in enumerate(cases):
        if not isinstance(entry, Mapping):
            continue
        where = f"input_rules.reject_unmatched.cases[{idx}]"
        when = entry.get("when")
        target = when.get("missing_input") if isinstance(when, Mapping) else None
        known = isinstance(target, str) and (target in declared_roles or checks_mod.slot_group_members(slots, target))
        if isinstance(target, str) and not known:
            errors.append(f"{where}.when.missing_input: unknown input role or group {target!r}")
        errors.extend(_msg_problems(where, entry, _UNMATCHED_FIELDS))
    return errors


def _top_rules_problems(
    top_rules: Mapping[str, Any],
    slots: tuple[Mapping[str, Any], ...],
    declared_params: set[str],
    allowed_count: frozenset[str],
    param_types: Mapping[str, Any],
) -> list[str]:
    errors: list[str] = []
    errors.extend(_count_problems("input_rules.count", top_rules.get("count"), allowed_count))
    errors.extend(_groups_problems(top_rules.get("groups"), slots, declared_params, allowed_count))
    errors.extend(_msg_problems("input_rules.collect", top_rules.get("collect"), _COLLECT_FIELDS))
    errors.extend(_count_problems("input_rules.distinct_parents", top_rules.get("distinct_parents"), _PARENTS_FIELDS))
    errors.extend(_sibling_dir_problems("input_rules.sibling_dir", top_rules.get("sibling_dir")))
    errors.extend(_reject_unmatched_problems(top_rules.get("reject_unmatched"), slots))
    errors.extend(_msg_problems("input_rules.unique_basenames", top_rules.get("unique_basenames"), _UNIQUE_FIELDS))
    errors.extend(_exists_problems("input_rules.exists", top_rules.get("exists")))
    if top_rules.get("order") == "per_input":
        if top_rules.get("collect"):
            errors.append("input_rules.order: 'per_input' cannot combine with 'collect'")
        rej = top_rules.get("reject_unmatched")
        if isinstance(rej, Mapping) and rej.get("after_slots"):
            errors.append("input_rules.order: 'per_input' cannot combine with 'reject_unmatched.after_slots'")
    errors.extend(_path_params_problems(top_rules.get("path_params"), declared_params, param_types))
    errors.extend(_list_params_problems(top_rules.get("list_params"), slots, declared_params, param_types))
    errors.extend(_sibling_files_problems(top_rules.get("sibling_files"), slots, declared_params))
    errors.extend(_ptm_params_problems(top_rules.get("ptm_params"), declared_params))
    return errors


def _ptm_params_problems(raw: Any, declared_params: set[str]) -> list[str]:
    entries = [(f"input_rules.ptm_params[{i}]", e) for i, e in enumerate(raw)] if isinstance(raw, list) else [
        ("input_rules.ptm_params", raw)
    ]
    errors: list[str] = []
    for where, ptm in entries:
        if not isinstance(ptm, Mapping):
            continue
        if isinstance(ptm.get("params"), list):
            unknown_ptm = sorted(set(ptm["params"]) - declared_params)
            if unknown_ptm:
                errors.append(f"{where}.params: references undeclared param(s) {unknown_ptm}")
        errors.extend(_msg_problems(where, ptm, _PTM_MISSING_FIELDS, key="missing_message"))
        errors.extend(_msg_problems(where, ptm, _PTM_FORMAT_FIELDS))
    return errors


def _uses_placeholder(template: str, name: str) -> bool:
    return any(match.group(1) == name for match in message_templates._BRACE_TOKEN_RE.finditer(template))


def _path_param_entry_problems(
    where: str,
    entry: Mapping[str, Any],
    declared_params: set[str],
    param_types: Mapping[str, Any],
) -> list[str]:
    errors: list[str] = []
    pname = entry.get("param")
    if isinstance(pname, str) and pname not in declared_params:
        errors.append(f"{where}.param: references undeclared param {pname!r}")
    keyed = bool(entry.get("keyed"))
    if keyed and isinstance(pname, str) and pname in param_types and param_types[pname] != "str_list":
        errors.append(f"{where}.keyed: requires param {pname!r} to have type 'str_list', got {param_types[pname]!r}")
    if "format_message" in entry:
        if not keyed:
            errors.append(f"{where}.format_message: requires keyed: true")
        else:
            errors.extend(_msg_problems(where, entry, _KEYED_FORMAT_FIELDS, key="format_message"))
    errors.extend(_when_problems(where, entry, declared_params))
    base_fields = _KEYED_PATH_PARAM_FIELDS if keyed else _PATH_PARAM_FIELDS
    has_rel = "relative_note" in entry
    if has_rel:
        errors.extend(_msg_problems(where, entry, base_fields, key="relative_note"))
        msg = entry.get("message")
        if isinstance(msg, str) and not _uses_placeholder(msg, "relative_note"):
            errors.append(f"{where}.relative_note: custom message must reference '{{relative_note}}'")
    msg_fields = base_fields | (frozenset({"relative_note"}) if has_rel else frozenset())
    errors.extend(_msg_problems(where, entry, msg_fields))
    errors.extend(_unique_column_problems(where, entry, keyed))
    return errors


def _unique_column_problems(where: str, entry: Mapping[str, Any], keyed: bool) -> list[str]:
    if "unique_column" not in entry:
        return []
    errors: list[str] = []
    if not keyed:
        errors.append(f"{where}.unique_column: requires keyed: true")
    if entry.get("mode") == "dir":
        errors.append(f"{where}.unique_column: cannot combine with mode 'dir'")
    ucfg = entry["unique_column"]
    if not isinstance(ucfg, Mapping):
        return errors
    col, max_split = ucfg.get("column"), ucfg.get("max_split")
    if isinstance(col, int) and isinstance(max_split, int) and max_split < col:
        errors.append(f"{where}.unique_column.max_split: must be >= column ({col}), got {max_split}")
    errors.extend(_msg_problems(f"{where}.unique_column", ucfg, _UNIQUE_COLUMN_FIELDS))
    return errors


def _hint_when_problems(where: str, when: Any, declared_params: set[str]) -> list[str]:
    if not isinstance(when, Mapping):
        return []
    errors: list[str] = []
    for key in ("input_count", "entry_count", "unmatched_count"):
        errors.extend(_count_bounds_problems(f"{where}.when.{key}", when.get(key)))
    pcond = when.get("params")
    if isinstance(pcond, Mapping):
        unknown = sorted(set(pcond) - declared_params)
        if unknown:
            errors.append(f"{where}.when.params: references undeclared param(s) {unknown}")
    return errors


def _coverage_hints_problems(cov_where: str, hints: Any, declared_params: set[str]) -> list[str]:
    if not isinstance(hints, list):
        return []
    errors: list[str] = []
    for idx, hint in enumerate(hints):
        if not isinstance(hint, Mapping):
            continue
        where = f"{cov_where}.hints[{idx}]"
        errors.extend(_hint_when_problems(where, hint.get("when"), declared_params))
        errors.extend(_msg_problems(where, hint, _LIST_COVERAGE_FIELDS, key="text"))
    return errors


def _list_coverage_problems(
    cov_where: str,
    cov: Mapping[str, Any],
    slots: tuple[Mapping[str, Any], ...],
    declared_params: set[str],
    compiled_entry_re: Any,
    has_entry_regex: bool,
) -> list[str]:
    errors: list[str] = []
    declared_roles = {str(s["role"]) for s in slots}
    if isinstance(cov.get("role"), str) and cov["role"] not in declared_roles:
        errors.append(f"{cov_where}.role: references undeclared input role {cov['role']!r}")
    if isinstance(cov.get("group"), str) and not checks_mod.slot_group_members(slots, cov["group"]):
        errors.append(f"{cov_where}.group: unknown input group {cov['group']!r}")
    pgroup = cov.get("pattern_group")
    if isinstance(pgroup, str):
        if not has_entry_regex:
            errors.append(f"{cov_where}.pattern_group: requires entry_regex")
        elif compiled_entry_re is not None and pgroup not in compiled_entry_re.groupindex:
            errors.append(f"{cov_where}.pattern_group: group {pgroup!r} not found in entry_regex")
    raw_suf_re = cov.get("strip_suffix_regex")
    if isinstance(raw_suf_re, str):
        try:
            safe_regex.compile_safe_suffix_regex(raw_suf_re)
        except safe_regex.UnsafePatternError as exc:
            errors.append(f"{cov_where}.strip_suffix_regex: {exc}")
    errors.extend(_coverage_hints_problems(cov_where, cov.get("hints"), declared_params))
    has_hints = isinstance(cov.get("hints"), list) and bool(cov["hints"])
    msg = cov.get("message")
    if has_hints and isinstance(msg, str) and not _uses_placeholder(msg, "hint"):
        errors.append(f"{cov_where}.hints: custom message must reference '{{hint}}'")
    allowed = _LIST_COVERAGE_FIELDS | (frozenset({"hint"}) if has_hints else frozenset())
    errors.extend(_msg_problems(cov_where, cov, allowed))
    return errors


def _list_param_entry_problems(
    where: str,
    entry: Mapping[str, Any],
    slots: tuple[Mapping[str, Any], ...],
    declared_params: set[str],
    param_types: Mapping[str, Any],
) -> list[str]:
    errors: list[str] = []
    pname = entry.get("param")
    if isinstance(pname, str) and pname not in declared_params:
        errors.append(f"{where}.param: references undeclared param {pname!r}")
    if isinstance(pname, str) and pname in param_types and param_types[pname] != "str_list":
        errors.append(f"{where}.param: requires param {pname!r} to have type 'str_list', got {param_types[pname]!r}")
    errors.extend(_when_problems(where, entry, declared_params))
    errors.extend(_msg_problems(where, entry, _LIST_FORMAT_FIELDS, key="format_message"))
    has_regex = isinstance(entry.get("entry_regex"), str)
    if "ignore_case" in entry and not has_regex:
        errors.append(f"{where}.ignore_case: requires entry_regex")
    compiled_re: Any = None
    if has_regex:
        try:
            compiled_re = safe_regex.compile_safe_regex(
                str(entry["entry_regex"]), ignore_case=bool(entry.get("ignore_case", False)),
            )
        except safe_regex.UnsafePatternError as exc:
            errors.append(f"{where}.entry_regex: {exc}")
    cov = entry.get("coverage")
    if isinstance(cov, Mapping):
        errors.extend(
            _list_coverage_problems(f"{where}.coverage", cov, slots, declared_params, compiled_re, has_regex)
        )
    return errors


def _list_params_problems(
    raw: Any,
    slots: tuple[Mapping[str, Any], ...],
    declared_params: set[str],
    param_types: Mapping[str, Any],
) -> list[str]:
    errors: list[str] = []
    for idx, entry in enumerate(raw if isinstance(raw, list) else ()):
        if isinstance(entry, Mapping):
            where = f"input_rules.list_params[{idx}]"
            errors.extend(_list_param_entry_problems(where, entry, slots, declared_params, param_types))
    return errors


def _path_params_problems(
    raw: Any,
    declared_params: set[str],
    param_types: Mapping[str, Any],
) -> list[str]:
    errors: list[str] = []
    for idx, entry in enumerate(raw if isinstance(raw, list) else ()):
        if isinstance(entry, Mapping):
            where = f"input_rules.path_params[{idx}]"
            errors.extend(_path_param_entry_problems(where, entry, declared_params, param_types))
    return errors


def _unsafe_suffix(suffix: Any) -> bool:
    return isinstance(suffix, str) and (
        not suffix.startswith(".") or "/" in suffix or "\\" in suffix or ".." in suffix
    )


def _sibling_files_problems(
    raw: Any, slots: tuple[Mapping[str, Any], ...], declared_params: set[str],
) -> list[str]:
    declared_roles = {str(s["role"]) for s in slots}
    errors: list[str] = []
    for idx, entry in enumerate(raw if isinstance(raw, list) else ()):
        if not isinstance(entry, Mapping):
            continue
        where = f"input_rules.sibling_files[{idx}]"
        for key in ("from_role", "or_role"):
            role = entry.get(key)
            if isinstance(role, str) and role not in declared_roles:
                errors.append(f"{where}.{key}: references undeclared input role {role!r}")
        if _unsafe_suffix(entry.get("suffix")):
            errors.append(f"{where}.suffix: must start with '.' and contain no path separators or '..'")
        errors.extend(_when_problems(where, entry, declared_params))
        errors.extend(_msg_problems(where, entry, _SIBLING_FILE_FIELDS))
    return errors


def meta_input_rule_problems(data: Mapping[str, Any]) -> list[str]:
    """Validate pack-native ``inputs[]`` and ``input_rules`` semantics at load time."""
    raw_params = data.get("params")
    param_types = {
        p["name"]: p.get("type")
        for p in (raw_params or ())
        if isinstance(p, Mapping) and isinstance(p.get("name"), str)
    }
    declared_params = set(param_types)
    errors: list[str] = []
    if "required_groups" in data and checks_mod.meta_has_input_rules(data):
        errors.append(
            "required_groups: cannot be combined with pack-native input rules; "
            "declare cross-slot requirements in input_rules.groups instead"
        )
    slots = checks_mod.non_param_slots(data)
    top_rules = data.get("input_rules")
    raw_pp = top_rules.get("path_params") if isinstance(top_rules, Mapping) else None
    path_param_names = frozenset(
        str(e["param"]) for e in (raw_pp if isinstance(raw_pp, list) else ())
        if isinstance(e, Mapping) and isinstance(e.get("param"), str)
    )
    allowed_count = _allowed_count_fields(slots, top_rules if isinstance(top_rules, Mapping) else None)
    for idx, slot in enumerate(data.get("inputs") or ()):
        if isinstance(slot, Mapping):
            errors.extend(_slot_problems(idx, slot, declared_params, allowed_count, path_param_names))
    errors.extend(validate_only_inputs_problems(data.get("inputs")))
    if isinstance(top_rules, Mapping):
        errors.extend(_top_rules_problems(top_rules, slots, declared_params, allowed_count, param_types))
    if checks_mod.meta_has_input_rules(data):
        errors.extend(_positional_coverage_problems(data, slots))
    return errors
