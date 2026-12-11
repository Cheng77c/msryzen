"""L4 tool-specific check runner, bounded log/artifact scanners, and sandboxed script checks."""
from __future__ import annotations

import contextlib
import fnmatch
import json
import logging
import os
import re
import stat
import time
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, BinaryIO

import regex
import yaml

from topdown_agent import yaml_fast

from .. import beneath_io, failure_words, toolsandbox_host
from ..message_templates import render_template
from ..packs import param_rules, schema_checks
from ..packs import schema as pack_schema
from ..safe_regex import MAX_REGEX_LENGTH as MAX_REGEX_LENGTH
from ..safe_regex import RegexTimeoutError as _RegexTimeoutError
from ..safe_regex import UnsafePatternError as _UnsafePatternError
from ..safe_regex import compile_safe_regex as _compile_safe_regex
from . import l4_scan
from .l4_scan import ArtifactRules as _ArtifactRules
from .l4_scan import apply_extractors as _apply_extractors
from .l4_scan import search_bounded as _search_bounded
from .l4_scan import stream_lines as _stream_lines
from .l4_script import run_script_check
from .models import (
    DEFAULT_L4_LIMITS,
    CheckStatus,
    L4CheckResult,
    L4EffectiveParamBinding,
    L4EffectiveParamConflictError,
    L4Input,
    L4KeyParamBinding,
    L4Limits,
    L4RunResult,
    l4_res,
    resolve_pack_check_file,
    stat_regular_beneath,
)
from .models import (
    PLATFORM_FACT_KEYS as PLATFORM_FACT_KEYS,
)

logger = logging.getLogger(__name__)
_MAX_YAML_BYTES = 256 << 10
_MAX_KEY_PARAM_DEPTH = 4
_MAX_KEY_PARAM_ITEMS = 64
_MAX_KEY_PARAM_VALUE_BYTES = 2048
_POSIX_ABS_PATH = re.compile(r"(?<![\w.~:/])/[^\s'\",;:)\]]+")
_WIN_ABS_PATH = re.compile(r"(?<![\w.])[A-Za-z]:\\[^\s'\",;:)\]]+")
_MOD_SECTIONS = ("Variable", "Fixed", "Localization")


@dataclass(slots=True)
class _RunCarryState:
    l4_outcome: L4RunResult | None = None
    facts_doc: dict[str, Any] | None = None
    facts_key: tuple[tuple[str, ...], str | None] | None = None


_PRECOMPUTED_L4: ContextVar[L4RunResult | None] = ContextVar("_precomputed_l4", default=None)
_L4_CARRY: ContextVar[_RunCarryState | None] = ContextVar("_l4_carry", default=None)


@contextmanager
def precomputed_l4_scope(outcome: L4RunResult | None) -> Iterator[None]:
    """Share an already-evaluated ``L4RunResult`` with ``compute_facts`` to avoid double runs."""
    tok = _PRECOMPUTED_L4.set(outcome)
    try:
        yield
    finally:
        _PRECOMPUTED_L4.reset(tok)


@contextmanager
def l4_carry_scope() -> Iterator[None]:
    """Capture judge-phase L4 results and analyzer-phase facts for reuse by the outer runner."""
    tok = _L4_CARRY.set(_RunCarryState())
    try:
        yield
    finally:
        _L4_CARRY.reset(tok)


def publish_l4_outcome(outcome: L4RunResult | None) -> None:
    if (slot := _L4_CARRY.get()) is not None:
        slot.l4_outcome = outcome


def current_l4_outcome() -> L4RunResult | None:
    return slot.l4_outcome if (slot := _L4_CARRY.get()) is not None else None


def publish_computed_facts(
    facts_doc: dict[str, Any], *, output_files: Sequence[str], run_id: str | None,
) -> None:
    """Record analyzer-phase ``compute_facts`` output so the outer runner does not recompute it."""
    if (slot := _L4_CARRY.get()) is not None:
        slot.facts_doc = facts_doc
        slot.facts_key = (tuple(output_files), run_id)


def current_computed_facts(*, output_files: Sequence[str], run_id: str | None) -> dict[str, Any] | None:
    """Return carried facts when the final run outputs and ``run_id`` still match."""
    slot = _L4_CARRY.get()
    if slot is None or slot.facts_doc is None or slot.facts_key != (tuple(output_files), run_id):
        return None
    return slot.facts_doc


def _reserved_fact_keys(spec: Any) -> frozenset[str]:
    declared = getattr(spec, "facts", None)
    return PLATFORM_FACT_KEYS | ({str(k) for k in declared} if isinstance(declared, Mapping) else set())


def has_l4_checks(spec: Any) -> bool:
    """Return True when ``spec.pack`` declares at least one L4 check."""
    pack = getattr(spec, "pack", None)
    checks = pack.meta.get("checks") if pack is not None else None
    return isinstance(checks, Sequence) and not isinstance(checks, (str, bytes)) and len(checks) > 0


def _l4_res(name: str, status: CheckStatus, reason: str, *, target: str | None = None,
            facts: Mapping[str, Any] | None = None) -> L4CheckResult:
    return l4_res(name, status, reason, target=target, facts=facts)


@contextmanager
def _open_confined_regular(root: Path, raw: Path) -> Iterator[tuple[BinaryIO | None, str | None]]:
    rel, pre_st, err = stat_regular_beneath(root, raw)
    if err is not None or pre_st is None:
        yield None, err or "path is not a regular file"
        return
    try:
        fd = beneath_io.open_read(root, rel)
    except (FileNotFoundError, beneath_io.BeneathPathError, IsADirectoryError, NotADirectoryError, OSError) as exc:
        yield None, f"unable to open file: {exc}"
        return
    try:
        if not stat.S_ISREG(beneath_io.fstat_fd(fd).st_mode):
            os.close(fd)
            yield None, "path is not a regular file"
            return
    except BaseException:
        os.close(fd)
        raise
    with os.fdopen(fd, "rb") as fh:
        yield fh, None


def _load_yaml_check(
    suite_dir: Path,
    rel_path: str,
    override_id: str | None,
    *,
    declared_params: Collection[str] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    path, err = resolve_pack_check_file(suite_dir, rel_path)
    if err is not None or path is None:
        return None, err
    with _open_confined_regular(suite_dir, path) as (fh, open_err):
        if open_err is not None or fh is None:
            return None, open_err
        raw = fh.read(_MAX_YAML_BYTES + 1)
    if len(raw) > _MAX_YAML_BYTES:
        return None, f"check declaration {rel_path!r} exceeds size limit"
    try:
        data = yaml_fast.safe_load(raw.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        return None, f"invalid YAML in {rel_path!r}: {exc}"
    if problems := pack_schema.check_decl_problems(data, declared_params=declared_params):
        return None, f"invalid check declaration {rel_path!r}: {'; '.join(problems)}"
    return ({**data, "id": override_id} if override_id else dict(data)), None


def _resolve_file_ref_entry(
    suite_dir: Path,
    entry: Any,
    idx: int,
    *,
    declared_params: Collection[str] | None = None,
) -> tuple[dict[str, Any] | None, L4CheckResult | None]:
    rel = entry if isinstance(entry, str) else str(entry["file"])
    override = None if isinstance(entry, str) else entry.get("id")
    decl, err = _load_yaml_check(suite_dir, rel, override, declared_params=declared_params)
    if err is not None or decl is None:
        cid = str(override or f"l4.{idx}")
        fr = bool(entry.get("fail_run", False)) if isinstance(entry, Mapping) else False
        return None, replace(_l4_res(cid, CheckStatus.FAILED, err or "failed to load check", target=rel), fail_run=fr)
    is_map = isinstance(entry, Mapping)
    if is_map and "fail_run" in entry:
        decl = {**decl, "fail_run": bool(entry["fail_run"])}
    if is_map and "key_parameters" in entry:
        decl = {**decl, "key_parameters": entry["key_parameters"]}
    if is_map and "effective_params" in entry:
        decl = {**decl, "effective_params": entry["effective_params"]}
    cid = str(decl.get("id") or override or f"l4.{idx}")
    if decl.get("advisory") and decl.get("fail_run"):
        return None, replace(
            _l4_res(cid, CheckStatus.FAILED, "advisory check cannot set fail_run", target=rel), fail_run=True,
        )
    if is_map and ("key_parameters" in entry or "effective_params" in entry) and (
        problems := pack_schema.check_decl_problems(decl, declared_params=declared_params)
    ):
        return None, replace(
            _l4_res(cid, CheckStatus.FAILED, "; ".join(problems), target=rel), fail_run=bool(decl.get("fail_run")),
        )
    return decl, None


def _resolve_decl_entry(
    suite_dir: Path,
    entry: Any,
    idx: int,
    *,
    declared_params: Collection[str] | None = None,
) -> tuple[dict[str, Any] | None, L4CheckResult | None]:
    if isinstance(entry, str) or (isinstance(entry, Mapping) and "file" in entry):
        return _resolve_file_ref_entry(suite_dir, entry, idx, declared_params=declared_params)
    if isinstance(entry, Mapping) and "kind" in entry:
        return dict(entry), None
    return None, _l4_res(f"l4.{idx}", CheckStatus.FAILED, "unsupported L4 check entry")


def _compile_extractors(decl: Mapping[str, Any]) -> tuple[tuple[regex.Pattern[str], Mapping[str, str]], ...]:
    return tuple((_compile_safe_regex(i["pattern"], ignore_case=bool(i.get("ignore_case"))), dict(i.get("types") or {}))
                 for i in (decl.get("extract") or ()))


def _declared_param_names(spec: Any) -> frozenset[str]:
    if isinstance(pdefs := getattr(spec, "param_defs", None), Mapping) and pdefs:
        return frozenset(str(k) for k in pdefs)
    pack = getattr(spec, "pack", None)
    raw = pack.meta.get("params") if pack is not None else None
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return frozenset(str(p["name"]) for p in raw if isinstance(p, Mapping) and isinstance(p.get("name"), str))
    return frozenset()


def _render_static_facts(decl: Mapping[str, Any], inp: L4Input) -> dict[str, Any]:
    raw = decl.get("static_facts")
    if not isinstance(raw, Mapping) or not raw:
        return {}
    if not any(isinstance(v, str) and ("{" in v or "}" in v) for v in raw.values()):
        return dict(raw)
    declared = _declared_param_names(inp.spec)
    effective = param_rules.apply_default_when(inp.spec, inp.params).effective
    # Restrict placeholders to declared params so internal keys (_workspace_root, binary_path) never leak.
    safe_values = {k: effective.get(k) for k in declared}
    return {
        k: (render_template(v, safe_values, allowed=declared) if isinstance(v, str) else v)
        for k, v in raw.items()
    }


def _build_fact_payload(decl: Mapping[str, Any], extracted: Mapping[str, Any], inp: L4Input) -> dict[str, Any]:
    return {str(fk): {**_render_static_facts(decl, inp), **extracted}} if (fk := decl.get("fact_key")) else {}


def _log_root_for(output_root: Path, log_file: Path) -> Path:
    with contextlib.suppress(beneath_io.BeneathPathError):
        beneath_io.rel_from_path(output_root, log_file)
        return output_root
    return log_file.parent


def _run_log_regex(decl: Mapping[str, Any], inp: L4Input) -> L4CheckResult:
    cid = str(decl["id"])
    if inp.log_file is None:
        return _l4_res(cid, CheckStatus.SKIPPED, "no log file provided")
    log_path = Path(inp.log_file)
    mode = str(decl.get("mode") or ("facts_only" if decl.get("fact_key") else "require_match"))
    stream_forbid = mode == "forbid_match" and decl.get("max_bytes") is None
    try:
        main_re = _compile_safe_regex(
            str(decl["pattern"]), ignore_case=bool(decl.get("ignore_case", False)), multiline=stream_forbid,
        )
        extractors = _compile_extractors(decl)
    except _UnsafePatternError as exc:
        return _l4_res(cid, CheckStatus.FAILED, str(exc), target=str(log_path))
    with _open_confined_regular(_log_root_for(inp.output_root, log_path), log_path) as (fh, err):
        if err is not None or fh is None:
            return _l4_res(cid, CheckStatus.SKIPPED, f"log unavailable: {err}", target=str(log_path))
        if stream_forbid:
            return l4_scan.scan_forbid_log_stream(fh, decl, main_re, inp)
        return _scan_log_stream(fh, decl, main_re, extractors, inp)


def _scan_log_stream(fh: BinaryIO, decl: Mapping[str, Any], main_re: regex.Pattern[str],
                     extractors: Sequence[tuple[regex.Pattern[str], Mapping[str, str]]], inp: L4Input) -> L4CheckResult:
    max_bytes = min(int(decl.get("max_bytes", inp.limits.max_log_bytes)), inp.limits.max_log_bytes)
    matched, truncated, extracted = False, False, {}
    t_s, deadline = inp.limits.regex_timeout_seconds, time.monotonic() + inp.limits.regex_total_budget_seconds
    try:
        for line, was_truncated in _stream_lines(fh, max_bytes=max_bytes, max_line_bytes=inp.limits.max_line_bytes):
            if was_truncated:
                truncated = True
                break
            matched = matched or bool(_search_bounded(main_re, line, timeout_s=t_s, deadline=deadline))
            if extractors:
                _apply_extractors(line, extractors, extracted, timeout_s=t_s, deadline=deadline)
        return _judge_log_match(decl, str(inp.log_file), matched, truncated, extracted, inp)
    except (_RegexTimeoutError, ValueError) as exc:
        return _l4_res(str(decl["id"]), CheckStatus.FAILED, str(exc), target=str(inp.log_file))


def _judge_log_match(decl: Mapping[str, Any], target: str, matched: bool,
                     truncated: bool, extracted: Mapping[str, Any], inp: L4Input) -> L4CheckResult:
    cid, msg = str(decl["id"]), str(decl.get("message") or "")
    mode = str(decl.get("mode") or ("facts_only" if decl.get("fact_key") else "require_match"))
    if mode == "forbid_match":
        if matched:
            return _l4_res(cid, CheckStatus.FAILED, msg or "forbidden log pattern matched", target=target)
        if truncated:
            why = "log truncated at read limit; cannot confirm absence of forbidden pattern"
            return _l4_res(cid, CheckStatus.SKIPPED, why, target=target)
        return _l4_res(cid, CheckStatus.PASSED, "no forbidden log pattern matched", target=target)
    if mode == "require_match":
        if matched:
            return _l4_res(cid, CheckStatus.PASSED, "required log pattern matched", target=target,
                           facts=_build_fact_payload(decl, extracted, inp))
        why = "required log pattern not found within log read limit (truncated)" if truncated else (
            msg or "required log pattern not found")
        return _l4_res(cid, CheckStatus.FAILED, why, target=target)
    note = ("matched log pattern and extracted facts" if matched else "log pattern not present") + (
        " (log truncated at read limit)" if truncated else "")
    facts = _build_fact_payload(decl, extracted, inp) if matched else {}
    return _l4_res(cid, CheckStatus.PASSED, note, target=target, facts=facts)


def _discover_artifacts(inp: L4Input, pattern: str) -> list[tuple[Path, str]]:
    found, seen = [], set()
    cands: list[Path | str] = list(inp.output_files)
    if not cands and inp.output_root.is_dir():
        cands = [Path(dp) / fn for dp, _, fns in os.walk(inp.output_root, followlinks=False) for fn in sorted(fns)]
    for cand in cands:
        if len(found) >= inp.limits.max_artifact_files:
            break
        rel, st, err = stat_regular_beneath(inp.output_root, cand)
        rel_p = rel.replace("\\", "/")
        key = rel_p if "/" in pattern else Path(rel_p).name
        if err is None and st is not None and rel_p not in seen and fnmatch.fnmatch(key, pattern):
            seen.add(rel_p)
            found.append((Path(cand), rel))
    return found


def _compile_artifact_rules(decl: Mapping[str, Any], limits: L4Limits) -> _ArtifactRules:
    ic = bool(decl.get("ignore_case", False))
    req_re = _compile_safe_regex(decl["require_regex"], ignore_case=ic) if decl.get("require_regex") else None
    forb_re = _compile_safe_regex(decl["forbid_regex"], ignore_case=ic) if decl.get("forbid_regex") else None
    max_b = min(int(decl.get("max_bytes", limits.max_artifact_bytes)), limits.max_artifact_bytes)
    tail_b = int(decl["tail_bytes"]) if decl.get("tail_bytes") is not None else None
    match_mode = str(decl.get("match") or "lines")
    if match_mode == "tail_block" and tail_b is None:
        raise _UnsafePatternError("artifact check match='tail_block' requires tail_bytes")
    return _ArtifactRules(
        decl.get("require_contains"), decl.get("forbid_contains"), req_re, forb_re,
        _compile_extractors(decl), bool(decl.get("non_empty", False)), max_b, tail_b, match_mode,
    )


def _check_single_artifact(output_root: Path, path: Path, rules: _ArtifactRules,
                           limits: L4Limits) -> tuple[CheckStatus, str, dict[str, Any]]:
    _, st, err = stat_regular_beneath(output_root, path)
    if err is not None or st is None:
        return CheckStatus.FAILED, err or "artifact is not a regular file", {}
    if rules.non_empty and st.st_size == 0:
        return CheckStatus.FAILED, "artifact is empty (0 bytes)", {}
    if not any((rules.require_contains, rules.forbid_contains, rules.require_re, rules.forbid_re, rules.extractors)):
        return CheckStatus.PASSED, "artifact exists", {}
    with _open_confined_regular(output_root, path) as (fh, open_err):
        if open_err is not None or fh is None:
            return CheckStatus.FAILED, open_err or "unable to open artifact", {}
        return l4_scan.scan_artifact_stream(fh, rules, limits)


def _few_names(paths: Sequence[Path], limit: int = 5) -> str:
    # A file name is tool output: escape control characters so it cannot forge lines in a message.
    names = [p.name if p.name.isprintable() else p.name.encode("unicode_escape").decode("ascii")
             for p in paths]
    shown = ", ".join(names[:limit])
    return shown + (f" and {len(names) - limit} more" if len(names) > limit else "")


def _render_artifact_message(decl: Mapping[str, Any], paths: Sequence[Path]) -> str:
    return render_template(
        str(decl.get("message") or ""), {"files": _few_names(paths)}, allowed=pack_schema.ARTIFACT_MESSAGE_PLACEHOLDERS,
    )


def _run_artifact_check(decl: Mapping[str, Any], inp: L4Input) -> L4CheckResult:
    cid, glob_pat = str(decl["id"]), str(decl["glob"])
    try:
        rules = _compile_artifact_rules(decl, inp.limits)
    except _UnsafePatternError as exc:
        return _l4_res(cid, CheckStatus.FAILED, str(exc))
    matched = _discover_artifacts(inp, glob_pat)
    msg = _render_artifact_message(decl, [p for p, _ in matched])
    min_files = int(decl.get("min_files", 1 if decl.get("required") else 0))
    if len(matched) < min_files:
        return _l4_res(cid, CheckStatus.FAILED, msg or f"expected >= {min_files} artifact(s) matching {glob_pat!r}")
    if not matched:
        return _l4_res(cid, CheckStatus.PASSED, f"no optional artifacts matched {glob_pat!r}")
    try:
        outcomes = [(p, *_check_single_artifact(inp.output_root, p, rules, inp.limits)) for p, _ in matched]
    except (_RegexTimeoutError, ValueError) as exc:
        return _l4_res(cid, CheckStatus.FAILED, str(exc))
    passed = [x for x in outcomes if x[1] is CheckStatus.PASSED]
    non_pass = sorted((o for o in outcomes if o[1] != CheckStatus.PASSED), key=lambda o: o[1] == CheckStatus.SKIPPED)
    if (not passed) if str(decl.get("scope") or "all") == "any" else bool(non_pass):
        fail_msg = _render_artifact_message(decl, [o[0] for o in non_pass])
        return _l4_res(cid, non_pass[0][1], fail_msg or non_pass[0][2], target=str(non_pass[0][0]))
    merged = {k: v for _, _, _, ext in reversed(passed) for k, v in ext.items()}
    summary = f"{len(passed)}/{len(outcomes)} matching artifact(s) passed"
    try:
        payload = _build_fact_payload(decl, merged, inp)
    except ValueError as exc:
        return _l4_res(cid, CheckStatus.FAILED, str(exc), target=str(passed[0][0]))
    return _l4_res(cid, CheckStatus.PASSED, summary, target=str(passed[0][0]), facts=payload)


def _collect_stage_markers(line: str, markers: Sequence[Mapping[str, Any]], stages: list[str]) -> None:
    for item in markers:
        stage, needle, suffixes = str(item["stage"]), str(item["match"]), item.get("suffixes") or ()
        if stage not in stages and (any(f"{needle}{s}" in line for s in suffixes) if suffixes else needle in line):
            stages.append(stage)


def _match_mod_row(row_re: regex.Pattern[str], line: str,
                   timeout_s: float, deadline: float) -> tuple[str, float, str] | None:
    if (match := _search_bounded(row_re, line, timeout_s=timeout_s, deadline=deadline)) is None:
        return None
    gd = match.groupdict()
    if {"name", "mass", "residues"} <= set(gd):
        return str(gd["name"]).strip(), float(gd["mass"]), str(gd["residues"]).strip()
    if len(match.groups()) >= 3:
        return str(match.group(1)).strip(), float(match.group(2)), str(match.group(3)).strip()
    return None


def _parse_mod_sections_stream(fh: BinaryIO, decl: Mapping[str, Any],
                               limits: L4Limits) -> tuple[list[str], dict[str, list[tuple[str, float, str]]]]:
    row_re = _compile_safe_regex(str(decl["row_regex"]))
    markers, sec_defs = list(decl.get("stage_markers") or ()), dict(decl.get("sections") or {})
    max_b = min(int(decl.get("max_bytes", limits.max_log_bytes)), limits.max_log_bytes)
    stages, sections, active = [], {label: [] for label in _MOD_SECTIONS}, None
    deadline = time.monotonic() + limits.regex_total_budget_seconds
    for line, truncated in _stream_lines(fh, max_bytes=max_b, max_line_bytes=limits.max_line_bytes):
        if truncated:
            break
        _collect_stage_markers(line, markers, stages)
        stripped = line.strip()
        for label, bounds in sec_defs.items():
            if stripped == str(bounds["begin"]):
                active = label
                break
            if stripped == str(bounds["end"]):
                active = None
                break
        if active in sections and (row := _match_mod_row(row_re, line, limits.regex_timeout_seconds, deadline)):
            sections[active].append(row)
    return stages, sections


def _find_modifications_log_decl(spec: Any) -> dict[str, Any] | None:
    if (pack := getattr(spec, "pack", None)) is None:
        return None
    mods = pack.meta.get("modifications")
    ev = mods.get("evidence") if isinstance(mods, Mapping) else None
    if isinstance(ev, str) and ev.replace("\\", "/").startswith("checks/"):
        decl, err = _load_yaml_check(pack.suite_dir, ev, None)
        return decl if (err is None and decl and decl.get("kind") == "modifications_log") else None
    for idx, entry in enumerate(pack.meta.get("checks") or ()):
        decl, _ = _resolve_decl_entry(pack.suite_dir, entry, idx)
        if decl and decl.get("kind") == "modifications_log":
            return decl
    return None


def extract_modifications_from_log(spec: Any, log_file: Path, *, limits: L4Limits = DEFAULT_L4_LIMITS,
                                   ) -> tuple[list[str], dict[str, list[tuple[str, float, str]]]] | None:
    """Parse modification evidence from ``log_file`` using a pack's ``modifications_log`` declaration."""
    if (decl := _find_modifications_log_decl(spec)) is None:
        return None
    log_path = Path(log_file)
    rel, st, err = stat_regular_beneath(log_path.parent, log_path)
    if err is not None or st is None:
        raise OSError(err or "log file is unavailable")
    with os.fdopen(beneath_io.open_read(log_path.parent, rel), "rb") as fh:
        return _parse_mod_sections_stream(fh, decl, limits)


def _run_modifications_log_check(decl: Mapping[str, Any], inp: L4Input) -> L4CheckResult:
    cid = str(decl["id"])
    if inp.log_file is None:
        return _l4_res(cid, CheckStatus.SKIPPED, "no log file provided")
    log_path = Path(inp.log_file)
    with _open_confined_regular(_log_root_for(inp.output_root, log_path), log_path) as (fh, err):
        if err is not None or fh is None:
            return _l4_res(cid, CheckStatus.SKIPPED, f"log unavailable: {err}", target=str(log_path))
        try:
            stages, sections = _parse_mod_sections_stream(fh, decl, inp.limits)
        except (_UnsafePatternError, _RegexTimeoutError, ValueError) as exc:
            return _l4_res(cid, CheckStatus.FAILED, str(exc), target=str(log_path))
    total = sum(len(rows) for rows in sections.values())
    return _l4_res(cid, CheckStatus.PASSED, f"parsed {len(stages)} stage(s), {total} mod(s)", target=str(log_path))


def _dispatch_check(decl: Mapping[str, Any], inp: L4Input) -> L4CheckResult:
    cid, kind = str(decl.get("id") or "l4.unknown"), str(decl.get("kind") or "")
    fn = {
        "log_regex": _run_log_regex, "artifact": _run_artifact_check,
        "modifications_log": _run_modifications_log_check, "script": run_script_check,
    }.get(kind)
    try:
        return fn(decl, inp) if fn else _l4_res(cid, CheckStatus.FAILED, f"unknown L4 check kind {kind!r}")
    except Exception as exc:  # isolation point: L4 check execution is fail-open and logged
        logger.exception("L4 check %s raised", cid)
        return _l4_res(cid, CheckStatus.ERROR, f"checker error ({type(exc).__name__}): {exc}")


def merge_l4_facts(facts: dict[str, Any], l4_facts: Mapping[str, Any], *,
                   reserved: frozenset[str] = PLATFORM_FACT_KEYS) -> list[str]:
    """Merge L4 facts into ``facts``, refusing to overwrite reserved platform or existing keys."""
    conflicts: list[str] = []
    for key, value in l4_facts.items():
        if not isinstance(key, str) or not key:
            conflicts.append(f"invalid L4 fact key {key!r}")
        elif key in reserved or key in facts:
            conflicts.append(f"refused to overwrite platform/existing fact key {key!r}")
        else:
            facts[key] = value
    return conflicts


def _finalize_check_result(
    decl: Mapping[str, Any], res: L4CheckResult, merged: dict[str, Any], reserved: frozenset[str],
) -> tuple[L4CheckResult, dict[str, Any]]:
    advisory = bool(decl.get("advisory"))
    conflicts: list[str] = []
    if res.status is CheckStatus.PASSED and res.facts:
        if advisory:
            staged = dict(merged)
            conflicts = merge_l4_facts(staged, res.facts, reserved=reserved)
            if not conflicts:
                merged = staged
        else:
            conflicts = merge_l4_facts(merged, res.facts, reserved=reserved)
    if conflicts:
        res = _l4_res(res.name, CheckStatus.FAILED, "; ".join(conflicts), target=res.target)
    if advisory:
        if res.status is not CheckStatus.PASSED:
            # Advisory checks are fail-open (D11): discard facts and record the failure in logs.
            logger.warning("Advisory L4 check %s %s (facts discarded): %s", res.name, res.status.value, res.reason)
            return replace(res, advisory=True, facts={}), merged
        return replace(res, advisory=True), merged
    return (replace(res, fail_run=True) if decl.get("fail_run") else res), merged


def _scalar_same(a: Any, b: Any) -> bool:
    return a == b and type(a) is type(b)


def _detect_effective_param_conflicts(
    res: L4CheckResult,
    decl: Mapping[str, Any],
    ep_fact_to_param: dict[str, str],
    ep_seen: dict[str, tuple[str, str, Any]],
    merged: dict[str, Any],
) -> list[str]:
    pairs = list(schema_checks.normalize_effective_param_entries(decl.get("effective_params")))
    for fk, param in pairs:
        ep_fact_to_param.setdefault(fk, param)
    if res.status is not CheckStatus.PASSED or not res.facts:
        return []
    candidates = list(dict.fromkeys([
        *pairs,
        *((fk, ep_fact_to_param[fk]) for fk in res.facts if fk in ep_fact_to_param),
    ]))
    conflicts: list[str] = []
    for fk, param in candidates:
        if fk not in res.facts or not isinstance(raw := res.facts[fk], (bool, int, float, str)):
            continue
        val = _bound_key_param_value(raw) if isinstance(raw, str) else raw
        if param in ep_seen:
            prev_check, prev_fk, prev_val = ep_seen[param]
            if not _scalar_same(prev_val, val):
                merged.pop(prev_fk, None)
                merged.pop(fk, None)
                conflicts.append(
                    f"conflicting effective_params value for {param!r}: "
                    f"{prev_check} reported {prev_val!r}, {res.name} reported {val!r}",
                )
        else:
            ep_seen[param] = (res.name, fk, val)
    return conflicts


def run_l4_checks(inp: L4Input) -> L4RunResult:
    """Execute all L4 checks declared on ``inp.spec.pack`` and return results and safe facts."""
    if not has_l4_checks(inp.spec):
        return L4RunResult(results=(), facts={})
    pack, reserved, results, merged = inp.spec.pack, _reserved_fact_keys(inp.spec), [], {}
    declared_params = _declared_param_names(inp.spec)
    ep_fact_to_param = {b.fact_key: b.param for b in effective_param_bindings(inp.spec)}
    ep_seen: dict[str, tuple[str, str, Any]] = {}
    effective: Mapping[str, Any] | None = None
    for idx, entry in enumerate(pack.meta.get("checks") or ()):
        decl, load_err = _resolve_decl_entry(pack.suite_dir, entry, idx, declared_params=declared_params)
        if load_err is not None or decl is None:
            results.append(load_err or _l4_res(f"l4.{idx}", CheckStatus.FAILED, "invalid check declaration"))
            continue
        if isinstance(when := decl.get("when"), Mapping):
            if effective is None:
                effective = param_rules.apply_default_when(inp.spec, inp.params).effective
            if not param_rules.matches_condition(when, effective):
                continue
        raw_res = _dispatch_check(decl, inp)
        if ep_conflicts := _detect_effective_param_conflicts(raw_res, decl, ep_fact_to_param, ep_seen, merged):
            results.append(replace(
                _l4_res(raw_res.name, CheckStatus.FAILED, "; ".join(ep_conflicts), target=raw_res.target),
                fail_run=True,
            ))
            continue
        res, merged = _finalize_check_result(decl, raw_res, merged, reserved)
        results.append(res)
    return L4RunResult(results=tuple(results), facts=merged)


def key_parameter_bindings(spec: Any) -> tuple[L4KeyParamBinding, ...]:
    """Return pre-resolved L4 ``key_parameters`` bindings for ``spec`` without disk I/O."""
    pack = getattr(spec, "pack", None)
    if pack is None:
        return ()
    if (cached := getattr(pack, "l4_key_parameters", None)) is not None:
        return tuple(cached)
    return schema_checks.resolve_key_parameter_bindings(pack.meta, suite_dir=None)


def has_l4_key_parameters(spec: Any) -> bool:
    """Return True when ``spec`` declares at least one L4 ``key_parameters`` override."""
    return bool(key_parameter_bindings(spec))


def _sanitize_key_param_str(text: str) -> str:
    cleaned = failure_words.redact(text)
    cleaned = _POSIX_ABS_PATH.sub(lambda m: PurePosixPath(m.group(0)).name or "/", cleaned)
    return _WIN_ABS_PATH.sub(lambda m: PureWindowsPath(m.group(0)).name or m.group(0), cleaned)


def _sanitize_key_param_value(val: Any, depth: int = 0) -> Any:
    if val is None or isinstance(val, (bool, int, float)):
        return val
    if isinstance(val, str):
        return _sanitize_key_param_str(val)
    if depth >= _MAX_KEY_PARAM_DEPTH:
        return "[truncated: max depth exceeded]"
    if isinstance(val, Mapping):
        out: dict[str, Any] = {}
        for idx, (k, v) in enumerate(val.items()):
            if idx >= _MAX_KEY_PARAM_ITEMS:
                out["_truncated"] = True
                break
            out[_sanitize_key_param_str(str(k))] = _sanitize_key_param_value(v, depth + 1)
        return out
    if isinstance(val, (list, tuple)):
        items = [_sanitize_key_param_value(v, depth + 1) for v in val[:_MAX_KEY_PARAM_ITEMS]]
        if len(val) > _MAX_KEY_PARAM_ITEMS:
            items.append("[truncated: max items exceeded]")
        return items
    return _sanitize_key_param_str(str(val))


def _truncate_utf8(text: str, max_bytes: int, suffix: str) -> str:
    cap = max(0, max_bytes - len(suffix.encode("utf-8")))
    return text.encode("utf-8")[:cap].decode("utf-8", errors="ignore") + suffix


def _bound_key_param_value(val: Any, max_bytes: int = _MAX_KEY_PARAM_VALUE_BYTES) -> Any:
    sanitized = _sanitize_key_param_value(val)
    encoded = json.dumps(sanitized, ensure_ascii=False, separators=(",", ":"))
    if len(encoded.encode("utf-8")) <= max_bytes:
        return sanitized
    if isinstance(sanitized, str):
        suffix = "… [truncated]"
        lo, hi = 0, len(sanitized)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            cand = sanitized[:mid] + suffix
            if len(json.dumps(cand, ensure_ascii=False).encode("utf-8")) <= max_bytes:
                lo = mid
            else:
                hi = mid - 1
        return sanitized[:lo] + suffix
    preview = _truncate_utf8(encoded, max(64, max_bytes - 48), "…")
    out: dict[str, Any] = {"_truncated": True, "preview": preview}
    while (
        len(preview) > 1
        and len(json.dumps(out, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > max_bytes
    ):
        preview = preview[: max(0, (len(preview) - 1) * 3 // 4)] + "…"
        out["preview"] = preview
    return out


def effective_param_bindings(spec: Any) -> tuple[L4EffectiveParamBinding, ...]:
    """Return pre-resolved L4 ``effective_params`` bindings for ``spec`` without disk I/O."""
    pack = getattr(spec, "pack", None)
    if pack is None:
        return ()
    if (cached := getattr(pack, "l4_effective_params", None)) is not None:
        return tuple(cached)
    return schema_checks.resolve_effective_parameter_bindings(pack.meta, suite_dir=None)


def apply_l4_effective_params(
    spec: Any, runtime_params: Mapping[str, Any], facts: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Return declared parameter updates reported by L4 ``effective_params`` facts."""
    if not isinstance(facts, Mapping) or not (bindings := effective_param_bindings(spec)):
        return {}
    declared = _declared_param_names(spec)
    seen: dict[str, tuple[str, Any]] = {}
    updates: dict[str, Any] = {}
    for binding in bindings:
        if binding.param not in declared or binding.fact_key not in facts:
            continue
        raw = facts[binding.fact_key]
        if not isinstance(raw, (bool, int, float, str)):
            continue
        val = _bound_key_param_value(raw) if isinstance(raw, str) else raw
        if binding.param in seen:
            prev_fk, prev_val = seen[binding.param]
            if not _scalar_same(prev_val, val):
                raise L4EffectiveParamConflictError(
                    f"conflicting effective_params value for {binding.param!r}: "
                    f"{prev_fk!r}={prev_val!r} vs {binding.fact_key!r}={val!r}",
                )
            continue
        seen[binding.param] = (binding.fact_key, val)
        if binding.param not in runtime_params or not _scalar_same(runtime_params[binding.param], val):
            updates[binding.param] = val
    return updates


def apply_l4_key_parameters(
    spec: Any, parameters: dict[str, Any], facts: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Overlay declared L4 fact keys onto receipt ``key_parameters``, sanitized and bounded."""
    if not isinstance(facts, Mapping) or not (bindings := key_parameter_bindings(spec)):
        return parameters
    out = dict(parameters)
    for binding in bindings:
        if binding.fact_key not in facts or facts[binding.fact_key] is None:
            continue
        for old_key in binding.replaces:
            out.pop(old_key, None)
        out[binding.target_key] = _bound_key_param_value(facts[binding.fact_key])
    return out


def apply_l4_facts_for_run(facts: dict[str, Any], spec: Any, output_files: tuple[str, ...], params: Mapping[str, Any],
                           log_file: Path | None) -> tuple[L4RunResult | None, list[str]]:
    """Run (or reuse precomputed) L4 checks for ``spec``, merging safe facts and returning results."""
    outcome = _PRECOMPUTED_L4.get()
    if outcome is None:
        if not has_l4_checks(spec):
            return None, []
        log_p = Path(log_file) if log_file is not None else None
        out_root = toolsandbox_host.infer_output_root(output_files, log_file) or (log_p.parent if log_p else None)
        if out_root is None:
            return None, []
        ws_root = Path(w) if (w := params.get("_workspace_root")) else None
        outcome = run_l4_checks(L4Input(
            spec=spec, output_root=Path(out_root), output_files=output_files,
            log_file=log_p, params=params, workspace_root=ws_root,
        ))
    merged_errs = merge_l4_facts(facts, outcome.facts, reserved=_reserved_fact_keys(spec))
    fact_errs = [r.reason for r in outcome.results if r.status is CheckStatus.FAILED and "fact key" in r.reason]
    return outcome, [f"error:ValueError: {m}" for m in (*merged_errs, *fact_errs)]
