"""Declarative cross-file column uniqueness and list-parameter coverage rules.

Split from ``service/input_rules.py`` to keep each module focused and within size
limits. File reads reuse ``packs.param_rules.read_regular_head`` so no-follow,
``S_ISREG``, ``O_NONBLOCK``, workspace confinement, and registered external data
roots stay unified with the host read policy.
"""
from __future__ import annotations

import fnmatch
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import regex

from topdown_agent.runtime.sharding import has_key_prefix

from . import input_rules_checks as checks_mod
from . import safe_regex
from .packs import param_rules

_GLOB_CHARS = frozenset("*?[")

MAX_LIST_ENTRIES: int = 1024
MAX_LIST_ENTRY_CHARS: int = 512
MAX_GLOB_PATTERN_CHARS: int = 256
MAX_COVERAGE_INPUTS: int = 4096
MAX_COVERAGE_COMPARISONS: int = 200_000
LIST_VALIDATION_BUDGET_SECONDS: float = 0.5
MAX_UNIQUE_COLUMN_FILES: int = 256
MAX_UNIQUE_COLUMN_TOTAL_BYTES: int = 8 << 20
_MAX_ECHO_VALUE_CHARS: int = 128

_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
_SPACE_CTRL_RE = re.compile(r"[\t\r\n]+")
_OTHER_CTRL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


@dataclass(frozen=True, slots=True)
class _ColumnSpec:
    column: int
    sep: str | None
    max_split: int | None
    comment_prefix: str
    strip_val: bool
    case_sensitive: bool
    max_bytes: int


@dataclass(frozen=True, slots=True)
class _ColumnCtx:
    ctx: checks_mod.RuleCtx
    ucfg: Mapping[str, Any]
    spec: _ColumnSpec
    rule: str
    default_error: str


@dataclass(frozen=True, slots=True)
class _CoverageCtx:
    ctx: checks_mod.RuleCtx
    cov: Mapping[str, Any]
    pname: str
    rule: str
    default_error: str
    deadline: float


@dataclass(frozen=True, slots=True)
class _EntryMatchSpec:
    compiled: Any
    pattern_group: str | None
    strip_entry: bool
    has_coverage: bool
    deadline: float


def _sanitize_echo_value(val: str, max_chars: int = _MAX_ECHO_VALUE_CHARS) -> str:
    """Strip ANSI escapes and C0/C1 control characters and cap length for error echoes."""
    cleaned = _ANSI_ESCAPE_RE.sub("", val)
    cleaned = _OTHER_CTRL_RE.sub("", _SPACE_CTRL_RE.sub(" ", cleaned))
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3] + "..."


def _parse_column_spec(ucfg: Mapping[str, Any]) -> _ColumnSpec:
    raw_sep = ucfg.get("sep")
    raw_max = ucfg.get("max_split")
    return _ColumnSpec(
        column=int(ucfg["column"]),
        sep=str(raw_sep) if isinstance(raw_sep, str) else None,
        max_split=int(raw_max) if raw_max is not None else None,
        comment_prefix="#" if "comment_prefix" not in ucfg else str(ucfg["comment_prefix"]),
        strip_val=bool(ucfg.get("strip", True)),
        case_sensitive=bool(ucfg.get("case_sensitive", True)),
        max_bytes=int(ucfg.get("max_bytes") or checks_mod.HEAD_CONTAINS_MAX_BYTES),
    )


def _extract_column_value(line: str, spec: _ColumnSpec) -> str | None:
    raw = line.rstrip("\r\n")
    stripped = raw.strip()
    if not stripped or (spec.comment_prefix and stripped.startswith(spec.comment_prefix)):
        return None
    if spec.sep is None:
        cols = stripped.split(None, spec.max_split) if spec.max_split is not None else stripped.split()
    else:
        cols = raw.split(spec.sep, spec.max_split) if spec.max_split is not None else raw.split(spec.sep)
    if spec.column >= len(cols):
        return None
    val = cols[spec.column].strip() if spec.strip_val else cols[spec.column]
    return val or None


def _read_column_file(cctx: _ColumnCtx, path: Path, remaining_total: int) -> tuple[list[str], int]:
    ws_raw = cctx.ctx.params.get("_workspace_root") if isinstance(cctx.ctx.params, Mapping) else None
    ws_root = ws_raw if isinstance(ws_raw, (str, Path)) and str(ws_raw).strip() else None
    probe_limit = min(cctx.spec.max_bytes, remaining_total) + 1
    try:
        text = param_rules.read_regular_head(path, probe_limit, workspace_root=ws_root)
    except OSError as exc:
        checks_mod.raise_rule(
            cctx.ctx,
            cctx.ucfg,
            cctx.rule,
            f"cannot inspect '{path.name}': {exc}",
            default_error=cctx.default_error,
        )
        return [], 0
    nbytes = len(text.encode("utf-8"))
    if nbytes > cctx.spec.max_bytes:
        checks_mod.raise_rule(
            cctx.ctx,
            cctx.ucfg,
            cctx.rule,
            f"cannot inspect '{path.name}': file exceeds max_bytes limit ({cctx.spec.max_bytes})",
            default_error=cctx.default_error,
        )
        return [], 0
    if nbytes > remaining_total:
        checks_mod.raise_rule(
            cctx.ctx,
            cctx.ucfg,
            cctx.rule,
            f"total bytes scanned across files exceeds limit ({MAX_UNIQUE_COLUMN_TOTAL_BYTES} bytes)",
            default_error=cctx.default_error,
        )
        return [], 0
    values = [val for line in text.splitlines() if (val := _extract_column_value(line, cctx.spec)) is not None]
    return values, nbytes


def check_unique_column(
    ctx: checks_mod.RuleCtx,
    entry: Mapping[str, Any],
    resolved: tuple[Path, ...],
    *,
    default_error: str,
) -> None:
    """Refuse duplicate values in a declared column across distinct resolved files."""
    ucfg = entry["unique_column"]
    pname = str(entry["param"])
    spec = _parse_column_spec(ucfg)
    rule = f"path_params.{pname}.unique_column"
    cctx = _ColumnCtx(ctx=ctx, ucfg=ucfg, spec=spec, rule=rule, default_error=default_error)
    unique_paths = tuple(dict.fromkeys(resolved))
    if len(unique_paths) > MAX_UNIQUE_COLUMN_FILES:
        checks_mod.raise_rule(
            ctx,
            ucfg,
            rule,
            f"{pname}: too many files ({len(unique_paths)} > {MAX_UNIQUE_COLUMN_FILES}) for unique_column check",
            default_error=default_error,
        )
    owner: dict[str, Path] = {}
    total_bytes = 0
    for path in unique_paths:
        values, nbytes = _read_column_file(cctx, path, MAX_UNIQUE_COLUMN_TOTAL_BYTES - total_bytes)
        total_bytes += nbytes
        for val in values:
            key = val if spec.case_sensitive else val.casefold()
            first = owner.setdefault(key, path)
            if first == path:
                continue
            safe_val = _sanitize_echo_value(val)
            vals = {
                "param": pname,
                "value": safe_val,
                "first_path": str(first),
                "second_path": str(path),
                "first_name": first.name,
                "second_name": path.name,
                "column": spec.column,
                "tool": ctx.tool,
                "step": ctx.step,
            }
            default_body = f"{pname}: value {safe_val!r} appears in both {first} and {path}"
            body = checks_mod.render(ucfg.get("message"), default_body, vals)
            checks_mod.raise_rule(ctx, ucfg, rule, body, default_error=default_error)


def _condition_holds(entry: Mapping[str, Any], params: Mapping[str, Any]) -> bool:
    when = entry.get("when")
    return not isinstance(when, Mapping) or param_rules.matches_condition(when, params)


def _raise_format_error(ctx: checks_mod.RuleCtx, entry: Mapping[str, Any], pname: str, item: Any) -> None:
    vals = {"param": pname, "entry": str(item), "value": str(item), "tool": ctx.tool, "step": ctx.step}
    default = f"{pname} entry {item!r} does not match required format"
    body = checks_mod.render(entry.get("format_message"), default, vals)
    checks_mod.raise_rule(ctx, entry, f"list_params.{pname}.format", body, default_error="param")


def _extract_entry_pattern(
    ctx: checks_mod.RuleCtx,
    entry: Mapping[str, Any],
    pname: str,
    item: Any,
    mspec: _EntryMatchSpec,
) -> str:
    if not isinstance(item, str):
        _raise_format_error(ctx, entry, pname, item)
        return ""
    if len(item) > MAX_LIST_ENTRY_CHARS:
        checks_mod.raise_rule(
            ctx,
            entry,
            f"list_params.{pname}.format",
            f"{pname}: entry length ({len(item)}) exceeds limit ({MAX_LIST_ENTRY_CHARS} chars)",
            default_error="param",
        )
        return ""
    candidate = item.strip() if mspec.strip_entry else item
    if mspec.compiled is None:
        if not candidate:
            _raise_format_error(ctx, entry, pname, item)
        return candidate
    remaining = mspec.deadline - time.monotonic()
    if remaining <= 0:
        checks_mod.raise_rule(
            ctx, entry, f"list_params.{pname}.format", f"{pname}: entry format check exceeded time budget",
            default_error="param",
        )
    timeout_s = min(safe_regex.DEFAULT_REGEX_TIMEOUT_SECONDS, remaining)
    try:
        match = mspec.compiled.fullmatch(candidate, timeout=timeout_s)
    except TimeoutError:
        checks_mod.raise_rule(
            ctx, entry, f"list_params.{pname}.format", f"{pname}: entry format check timed out",
            default_error="param",
        )
        return ""
    if match is None:
        _raise_format_error(ctx, entry, pname, item)
        return ""
    raw_pat = match.group(mspec.pattern_group) if mspec.pattern_group is not None else match.group(0)
    pat = (raw_pat.strip() if mspec.strip_entry else raw_pat) if isinstance(raw_pat, str) else ""
    if mspec.has_coverage and not pat:
        _raise_format_error(ctx, entry, pname, item)
    return pat


def _validate_and_extract_patterns(
    ctx: checks_mod.RuleCtx,
    entry: Mapping[str, Any],
    pname: str,
    raw: Sequence[Any],
    deadline: float,
) -> list[str]:
    regex_text = entry.get("entry_regex")
    compiled = (
        safe_regex.compile_safe_regex(str(regex_text), ignore_case=bool(entry.get("ignore_case", False)))
        if isinstance(regex_text, str)
        else None
    )
    cov = entry.get("coverage")
    explicit_group = cov.get("pattern_group") if isinstance(cov, Mapping) else None
    if isinstance(explicit_group, str):
        pattern_group: str | None = explicit_group
    elif compiled is not None and "pattern" in compiled.groupindex:
        pattern_group = "pattern"
    else:
        pattern_group = None
    mspec = _EntryMatchSpec(
        compiled=compiled,
        pattern_group=pattern_group,
        strip_entry=bool(entry.get("strip", True)),
        has_coverage=isinstance(cov, Mapping),
        deadline=deadline,
    )
    return [_extract_entry_pattern(ctx, entry, pname, item, mspec) for item in raw]


def _coverage_target_paths(ctx: checks_mod.RuleCtx, cov: Mapping[str, Any]) -> tuple[str, tuple[Path, ...]]:
    if isinstance(cov.get("role"), str):
        role = str(cov["role"])
        return role, ctx.bound.get(role, ())
    group = str(cov["group"])
    slots = checks_mod.non_param_slots(ctx.meta)
    members = checks_mod.slot_group_members(slots, group)
    member_paths = {p for r in members for p in ctx.bound.get(r, ())}
    return group, tuple(p for p in ctx.all_inputs if p in member_paths)


def _derive_stem(cov_ctx: _CoverageCtx, path: Path, suffix_re: Any) -> str:
    name = path.name
    suffixes = cov_ctx.cov.get("strip_suffixes")
    if isinstance(suffixes, list) and suffixes:
        low = name.lower()
        for suf in suffixes:
            if low.endswith(str(suf).lower()):
                name = name[: -len(str(suf))]
                break
    else:
        name = path.stem
    for prefix in cov_ctx.cov.get("strip_prefixes") or ():
        if name.startswith(str(prefix)):
            name = name[len(str(prefix)) :]
            break
    if suffix_re is None:
        return name
    remaining = cov_ctx.deadline - time.monotonic()
    if remaining <= 0:
        checks_mod.raise_rule(
            cov_ctx.ctx, cov_ctx.cov, cov_ctx.rule,
            f"stem normalization exceeded time budget for '{path.name}'",
            default_error=cov_ctx.default_error,
        )
    try:
        return safe_regex.sub_bounded(
            suffix_re, "", name, timeout_s=min(safe_regex.DEFAULT_REGEX_TIMEOUT_SECONDS, remaining), count=1,
        )
    except safe_regex.RegexTimeoutError:
        checks_mod.raise_rule(
            cov_ctx.ctx, cov_ctx.cov, cov_ctx.rule,
            f"stem normalization timed out for '{path.name}'",
            default_error=cov_ctx.default_error,
        )
        return name


def _compile_glob_patterns(
    cov_ctx: _CoverageCtx,
    folded_patterns: list[str],
) -> tuple[tuple[regex.Pattern[str], ...], tuple[str, ...]]:
    unique = tuple(dict.fromkeys(folded_patterns))
    compiled: list[regex.Pattern[str]] = []
    for pat in unique:
        if len(pat) > MAX_GLOB_PATTERN_CHARS:
            checks_mod.raise_rule(
                cov_ctx.ctx,
                cov_ctx.cov,
                cov_ctx.rule,
                f"{cov_ctx.pname}: glob pattern length ({len(pat)}) exceeds limit ({MAX_GLOB_PATTERN_CHARS} chars)",
                default_error=cov_ctx.default_error,
            )
        if time.monotonic() > cov_ctx.deadline:
            checks_mod.raise_rule(
                cov_ctx.ctx,
                cov_ctx.cov,
                cov_ctx.rule,
                f"{cov_ctx.pname}: coverage check exceeded time budget",
                default_error=cov_ctx.default_error,
            )
        compiled.append(regex.compile(fnmatch.translate(pat)))
    prefixes = tuple(pat for pat in unique if not _GLOB_CHARS.intersection(pat))
    return tuple(compiled), prefixes


def _stem_covered(
    cov_ctx: _CoverageCtx,
    stem: str,
    compiled_globs: tuple[regex.Pattern[str], ...],
    literal_prefixes: tuple[str, ...],
) -> bool:
    case_sensitive = bool(cov_ctx.cov.get("case_sensitive", False))
    prefix_boundary = bool(cov_ctx.cov.get("prefix_boundary", False))
    target = stem if case_sensitive else stem.casefold()
    for glob_re in compiled_globs:
        remaining = cov_ctx.deadline - time.monotonic()
        if remaining <= 0:
            checks_mod.raise_rule(
                cov_ctx.ctx, cov_ctx.cov, cov_ctx.rule,
                f"{cov_ctx.pname}: coverage check exceeded time budget",
                default_error=cov_ctx.default_error,
            )
        try:
            if glob_re.match(target, timeout=min(safe_regex.DEFAULT_REGEX_TIMEOUT_SECONDS, remaining)) is not None:
                return True
        except TimeoutError:
            checks_mod.raise_rule(
                cov_ctx.ctx, cov_ctx.cov, cov_ctx.rule,
                f"{cov_ctx.pname}: coverage glob match timed out",
                default_error=cov_ctx.default_error,
            )
    if not prefix_boundary:
        return False
    for prefix in literal_prefixes:
        if time.monotonic() > cov_ctx.deadline:
            checks_mod.raise_rule(
                cov_ctx.ctx, cov_ctx.cov, cov_ctx.rule,
                f"{cov_ctx.pname}: coverage check exceeded time budget",
                default_error=cov_ctx.default_error,
            )
        if has_key_prefix(target, prefix):
            return True
    return False


def _bounds_match(n: int, cfg: Mapping[str, Any]) -> bool:
    exact, min_n, max_n = cfg.get("exact"), cfg.get("min"), cfg.get("max")
    if exact is not None and n != int(exact):
        return False
    if min_n is not None and n < int(min_n):
        return False
    return not (max_n is not None and n > int(max_n))


def _hint_when_matches(
    when: Mapping[str, Any],
    counts: Mapping[str, int],
    params: Mapping[str, Any],
) -> bool:
    for key in ("input_count", "entry_count", "unmatched_count"):
        bound = when.get(key)
        if isinstance(bound, Mapping) and not _bounds_match(counts[key], bound):
            return False
    param_cond = when.get("params")
    return not (isinstance(param_cond, Mapping) and not param_rules.matches_condition(param_cond, params))


def _select_hint(
    cov: Mapping[str, Any],
    counts: Mapping[str, int],
    params: Mapping[str, Any],
    base_vals: Mapping[str, Any],
) -> str:
    for hint in cov.get("hints") or ():
        if not isinstance(hint, Mapping):
            continue
        when = hint.get("when")
        if isinstance(when, Mapping) and _hint_when_matches(when, counts, params):
            return checks_mod.render(str(hint["text"]), "", base_vals)
    return ""


def _check_coverage_limits(cov_ctx: _CoverageCtx, paths: tuple[Path, ...], patterns: list[str]) -> None:
    if len(paths) > MAX_COVERAGE_INPUTS:
        checks_mod.raise_rule(
            cov_ctx.ctx,
            cov_ctx.cov,
            cov_ctx.rule,
            f"{cov_ctx.pname}: too many inputs ({len(paths)} > {MAX_COVERAGE_INPUTS}) for coverage check",
            default_error=cov_ctx.default_error,
        )
    comparisons = len(paths) * len(patterns)
    if comparisons > MAX_COVERAGE_COMPARISONS:
        checks_mod.raise_rule(
            cov_ctx.ctx,
            cov_ctx.cov,
            cov_ctx.rule,
            f"{cov_ctx.pname}: coverage comparison limit exceeded "
            f"({len(paths)} inputs x {len(patterns)} entries > {MAX_COVERAGE_COMPARISONS})",
            default_error=cov_ctx.default_error,
        )


def _collect_unmatched_stems(cov_ctx: _CoverageCtx, paths: tuple[Path, ...], patterns: list[str]) -> list[str]:
    raw_suf_re = cov_ctx.cov.get("strip_suffix_regex")
    suffix_re = safe_regex.compile_safe_suffix_regex(str(raw_suf_re)) if isinstance(raw_suf_re, str) else None
    case_sensitive = bool(cov_ctx.cov.get("case_sensitive", False))
    folded = [p if case_sensitive else p.casefold() for p in patterns]
    compiled_globs, literal_prefixes = _compile_glob_patterns(cov_ctx, folded)
    unmatched: list[str] = []
    for path in paths:
        if time.monotonic() > cov_ctx.deadline:
            checks_mod.raise_rule(
                cov_ctx.ctx, cov_ctx.cov, cov_ctx.rule,
                f"coverage check exceeded time budget at '{path.name}'",
                default_error=cov_ctx.default_error,
            )
        stem = _derive_stem(cov_ctx, path, suffix_re)
        if not _stem_covered(cov_ctx, stem, compiled_globs, literal_prefixes):
            unmatched.append(stem)
    return unmatched


def _check_list_coverage(
    ctx: checks_mod.RuleCtx,
    entry: Mapping[str, Any],
    cov: Mapping[str, Any],
    raw_entries: Sequence[Any],
    patterns: list[str],
    deadline: float,
) -> None:
    pname = str(entry["param"])
    parent_err = str(entry.get("error_type") or "param")
    rule = f"list_params.{pname}.coverage"
    target_label, paths = _coverage_target_paths(ctx, cov)
    if not paths:
        return
    cov_ctx = _CoverageCtx(
        ctx=ctx, cov=cov, pname=pname, rule=rule, default_error=parent_err, deadline=deadline,
    )
    _check_coverage_limits(cov_ctx, paths, patterns)
    unmatched = _collect_unmatched_stems(cov_ctx, paths, patterns)
    if not unmatched:
        return
    unmatched_sorted = sorted(set(unmatched))
    entries_list = list(raw_entries)
    base_vals: dict[str, Any] = {
        "param": pname,
        "role": target_label,
        "unmatched": unmatched_sorted,
        "entries": entries_list,
        "input_count": len(paths),
        "entry_count": len(raw_entries),
        "tool": ctx.tool,
        "step": ctx.step,
    }
    counts = {
        "input_count": len(paths),
        "entry_count": len(raw_entries),
        "unmatched_count": len(unmatched_sorted),
    }
    has_hints = isinstance(cov.get("hints"), list) and bool(cov["hints"])
    hint_text = _select_hint(cov, counts, ctx.params, base_vals) if has_hints else ""
    render_vals = {**base_vals, "hint": hint_text} if has_hints else base_vals
    default_body = f"{pname}: no entry matches input(s) {unmatched_sorted}; entries are {entries_list}.{hint_text}"
    body = checks_mod.render(cov.get("message"), default_body, render_vals)
    checks_mod.raise_rule(ctx, cov, rule, body, default_error=parent_err)


def _check_list_param_entry(ctx: checks_mod.RuleCtx, entry: Mapping[str, Any]) -> None:
    pname = str(entry["param"])
    raw = ctx.params.get(pname)
    if raw is None or raw == [] or raw == () or not _condition_holds(entry, ctx.params):
        return
    if not isinstance(raw, (list, tuple)):
        checks_mod.raise_rule(
            ctx,
            entry,
            f"list_params.{pname}.format",
            f"{pname}: expected a list of entries",
            default_error="param",
        )
    if len(raw) > MAX_LIST_ENTRIES:
        checks_mod.raise_rule(
            ctx,
            entry,
            f"list_params.{pname}.format",
            f"{pname}: too many entries ({len(raw)} > {MAX_LIST_ENTRIES}); reduce the list size",
            default_error="param",
        )
    deadline = time.monotonic() + LIST_VALIDATION_BUDGET_SECONDS
    patterns = _validate_and_extract_patterns(ctx, entry, pname, raw, deadline)
    cov = entry.get("coverage")
    if isinstance(cov, Mapping):
        _check_list_coverage(ctx, entry, cov, raw, patterns, deadline)


def check_list_params(ctx: checks_mod.RuleCtx, top_rules: Mapping[str, Any] | None) -> None:
    """Evaluate ``input_rules.list_params`` entry format and input stem coverage checks."""
    raw = top_rules.get("list_params") if isinstance(top_rules, Mapping) else None
    for entry in raw if isinstance(raw, list) else ():
        if isinstance(entry, Mapping):
            _check_list_param_entry(ctx, entry)
