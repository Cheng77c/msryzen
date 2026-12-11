"""Declarative rules on files an input set refers to indirectly.

Path-valued parameters, modification-table parameters and files expected beside a
bound input are not positional inputs, so slot matching never sees them; these rules
check them before submission with the pack's own wording.
"""
from __future__ import annotations

import errno
import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from topdown_agent import path_bounds

from . import beneath_io, beneath_read, toolsandbox_host
from . import input_rules_lists as lists_mod
from .input_rules_checks import (
    PRECHECK_REGISTRY,
    PrecheckFn,
    RuleCtx,
    check_id,
    few_names,
    raise_rule,
    render,
    slot_param_name,
)
from .packs import param_rules

_SIBLING_HEAD_BYTES = 4096


def condition_holds(entry: Mapping[str, Any], params: Mapping[str, Any]) -> bool:
    """True when ``entry`` declares no ``when`` or its condition matches the effective params."""
    when = entry.get("when")
    return not isinstance(when, Mapping) or param_rules.matches_condition(when, params)


def _is_empty_path(path: Path) -> bool:
    if path.is_file():
        return path.stat().st_size <= 0
    if path.is_dir():
        return not any(path.iterdir())
    return False


def _path_existence_problem(path: Path, mode: str, allow_empty: bool) -> tuple[str, str] | None:
    if mode == "none":
        return None
    if not path.exists():
        return "missing", f"{path} does not exist"
    if mode == "file" and not path.is_file():
        return "wrong_kind", f"{path} is not a file"
    if mode == "dir" and not path.is_dir():
        return "wrong_kind", f"{path} is not a directory"
    if not allow_empty and _is_empty_path(path):
        return "empty", f"{path} is empty"
    return None


def _exists_template(cfg_map: Mapping[str, Any], reason: str) -> str | None:
    if reason == "missing" and cfg_map.get("missing_message"):
        return str(cfg_map["missing_message"])
    if reason == "wrong_kind" and cfg_map.get("wrong_kind_message"):
        return str(cfg_map["wrong_kind_message"])
    raw = cfg_map.get("message")
    return str(raw) if isinstance(raw, str) else None


def _exists_config(raw_exists: Any, allow_empty_override: Any) -> tuple[str, bool, Mapping[str, Any]]:
    if isinstance(raw_exists, Mapping):
        mode = str(raw_exists["mode"])
        cfg_map: Mapping[str, Any] = raw_exists
    elif isinstance(raw_exists, str):
        mode = raw_exists
        cfg_map = {}
    else:
        mode = "file"
        cfg_map = {}
    default_allow_empty = mode == "path"
    allow_empty = bool(default_allow_empty if allow_empty_override is None else allow_empty_override)
    return mode, allow_empty, cfg_map


def existence_failure_with_reason(
    ctx: RuleCtx,
    path: Path,
    slot: Mapping[str, Any] | None,
    top_rules: Mapping[str, Any],
) -> tuple[Mapping[str, Any], str, str, str] | None:
    """Return ``(cfg, rule, body, reason)`` when ``path`` violates existence rules, else None."""
    raw_exists = slot.get("exists") if (slot is not None and "exists" in slot) else top_rules.get("exists")
    allow_override = slot.get("allow_empty") if slot is not None else None
    mode, allow_empty, cfg_map = _exists_config(raw_exists, allow_override)
    if mode == "none":
        return None
    problem = _path_existence_problem(path, mode, allow_empty)
    if problem is None:
        return None
    reason, detail = problem
    role = str(slot["role"]) if slot is not None else "inputs"
    vals = {"role": role, "path": str(path), "name": path.name, "detail": detail, "tool": ctx.tool, "step": ctx.step}
    rule = f"inputs.{role}.exists" if slot is not None else "inputs.exists"
    return cfg_map, rule, render(_exists_template(cfg_map, reason), detail, vals), reason


def existence_failure(
    ctx: RuleCtx,
    path: Path,
    slot: Mapping[str, Any] | None,
    top_rules: Mapping[str, Any],
) -> tuple[Mapping[str, Any], str, str] | None:
    """Return ``(cfg, rule, body)`` when ``path`` violates slot/top-level existence rules, else None."""
    failure = existence_failure_with_reason(ctx, path, slot, top_rules)
    return None if failure is None else failure[:3]


def _first_slot_check_failure(
    ctx: RuleCtx, paths: tuple[Path, ...], fn: PrecheckFn, cfg: Mapping[str, Any],
) -> tuple[str, dict[str, Any]] | None:
    first: tuple[str, dict[str, Any]] | None = None
    failing: list[str] = []
    for path in dict.fromkeys(paths):
        result = fn(path, cfg, ctx)
        if result is None:
            continue
        first = first or result
        failing.append(path.name)
    if first is None:
        return None
    return first[0], {**first[1], "files": few_names(failing)}


def _eval_slot_check(
    ctx: RuleCtx, paths: tuple[Path, ...], role: str, raw: Any,
) -> tuple[Mapping[str, Any], str, str] | None:
    cid = check_id(raw)
    fn = PRECHECK_REGISTRY.get(cid)
    cfg = raw if isinstance(raw, Mapping) else {"id": cid}
    if fn is None or not condition_holds(cfg, ctx.params):
        return None
    failure = _first_slot_check_failure(ctx, paths, fn, cfg)
    if failure is None:
        return None
    default_body, vals = failure
    force_body = bool(vals.pop("_force_body", False))
    body = default_body if force_body else render(cfg.get("message"), default_body, {"role": role, **vals})
    return cfg, f"inputs.{role}.{cid}", body


def collect_slot_check_failures(
    ctx: RuleCtx,
    paths: tuple[Path, ...],
    slot: Mapping[str, Any],
) -> list[tuple[Mapping[str, Any], str, str]]:
    """Return ``(cfg, rule, body)`` for every failing active content precheck declared on ``slot``."""
    role = str(slot["role"])
    failures: list[tuple[Mapping[str, Any], str, str]] = []
    for raw in slot.get("checks") or ():
        found = _eval_slot_check(ctx, paths, role, raw)
        if found is not None:
            failures.append(found)
    return failures


def run_slot_checks(
    ctx: RuleCtx,
    paths: tuple[Path, ...],
    slot: Mapping[str, Any],
    *,
    default_error: str = "input",
) -> None:
    """Evaluate active content prechecks declared on ``slot`` against ``paths``."""
    role = str(slot["role"])
    for raw in slot.get("checks") or ():
        found = _eval_slot_check(ctx, paths, role, raw)
        if found is not None:
            cfg, rule, body = found
            raise_rule(ctx, cfg, rule, body, default_error=default_error)


def _has_active_slot_checks(ctx: RuleCtx, slot: Mapping[str, Any]) -> bool:
    for raw in slot.get("checks") or ():
        cid = check_id(raw)
        cfg = raw if isinstance(raw, Mapping) else {"id": cid}
        if cid in PRECHECK_REGISTRY and condition_holds(cfg, ctx.params):
            return True
    return False


def _guard_param_content_paths(
    ctx: RuleCtx,
    paths: tuple[Path, ...],
    slot: Mapping[str, Any],
    default_error: str,
) -> None:
    """Enforce regular-file, workspace-confined, no-follow access before param-slot content readers run."""
    if not _has_active_slot_checks(ctx, slot):
        return
    role = str(slot["role"])
    ws_root = ctx.params.get("_workspace_root") if isinstance(ctx.params, Mapping) else None
    for path in dict.fromkeys(paths):
        head, err = beneath_read.read_regular_head_bytes(path, 1, workspace_root=ws_root)
        if err is not None or head is None:
            raise_rule(
                ctx,
                None,
                f"inputs.{role}.exists",
                f"cannot inspect '{path.name}': {err or 'unreadable file'}",
                default_error=default_error,
            )


def _param_text(ctx: RuleCtx, pname: str) -> str | None:
    raw = ctx.params.get(pname)
    if raw is None or str(raw).strip() == "":
        return None
    return str(raw).strip()


def _type_detail(path: Path, mode: str) -> tuple[str | None, bool]:
    try:
        st = os.lstat(path)
    except OSError:
        return f"{path} does not exist", False
    if stat.S_ISLNK(st.st_mode):
        return f"cannot inspect '{path.name}': {beneath_read.UNSAFE_PATH_MSG}", True
    if mode == "file" and not stat.S_ISREG(st.st_mode):
        return f"{path} is not a file", False
    if mode == "dir" and not stat.S_ISDIR(st.st_mode):
        return f"{path} is not a directory", False
    return None, False


def _has_symlink_parent(anchor: Path, cand: Path) -> bool:
    anchor_norm = os.path.normpath(str(anchor))
    cand_norm = os.path.normpath(str(cand))
    if not path_bounds.str_within(anchor_norm, cand_norm):
        return True
    cur = Path(anchor_norm)
    for seg in Path(cand_norm).relative_to(anchor_norm).parts[:-1]:
        cur = cur / seg
        if not os.path.lexists(cur):
            return False
        if path_bounds.is_link_or_junction(str(cur)):
            return True
    return False


def _matching_anchor(cand: Path, anchors: tuple[Path, ...]) -> Path | None:
    cand_norm = os.path.normpath(str(cand))
    if not any(path_bounds.is_within(a, cand) for a in anchors):
        return None
    for anchor in anchors:
        if path_bounds.str_within(os.path.normpath(str(anchor)), cand_norm):
            return anchor
    return None


def _absolute_workspace_path(ctx: RuleCtx, entry: Mapping[str, Any], pname: str, text: str) -> Path:
    root = ctx.params.get("_workspace_root")
    ws = Path(str(root)) if root else None
    cand = Path(text)
    if "\x00" in text or ".." in cand.parts:
        msg = f"{pname}: {text!r} is outside the workspace" if ws is not None else (
            f"cannot inspect '{cand.name}': {beneath_read.UNSAFE_PATH_MSG}"
        )
        raise_rule(ctx, entry, f"path_params.{pname}", msg, default_error="param")
    try:
        policy = toolsandbox_host.build_host_policy(ws)
        toolsandbox_host.validate_host_read_path(cand, policy, output_root=ws)
    except toolsandbox_host.ProgramLocationRefused:
        msg = f"{pname}: {text!r} is outside the workspace" if ws is not None else (
            f"cannot inspect '{cand.name}': {beneath_read.UNSAFE_PATH_MSG}"
        )
        raise_rule(ctx, entry, f"path_params.{pname}", msg, default_error="param")
    if ws is not None:
        anchors = beneath_read._policy_anchor_roots(ws, policy, None)
        anchor = _matching_anchor(cand, anchors)
        if anchor is None:
            raise_rule(ctx, entry, f"path_params.{pname}", f"{pname}: {text!r} is outside the workspace",
                       default_error="param")
        if _has_symlink_parent(anchor, cand):
            raise_rule(ctx, entry, f"path_params.{pname}",
                       f"cannot inspect '{cand.name}': {beneath_read.UNSAFE_PATH_MSG}", default_error="param")
        return cand
    if _has_symlink_parent(Path(cand.anchor or os.sep), cand):
        raise_rule(ctx, entry, f"path_params.{pname}",
                   f"cannot inspect '{cand.name}': {beneath_read.UNSAFE_PATH_MSG}", default_error="param")
    return cand


def _workspace_path(ctx: RuleCtx, entry: Mapping[str, Any], pname: str, text: str) -> Path:
    if Path(text).is_absolute():
        return _absolute_workspace_path(ctx, entry, pname, text)
    root = ctx.params.get("_workspace_root")
    if not root:
        raise_rule(ctx, entry, f"path_params.{pname}", f"{pname}: no workspace root to resolve {text!r} against",
                   default_error="param")
    root_s = str(root)
    try:
        rel = "/".join(beneath_io.split_rel(text))
    except beneath_io.BeneathPathError:
        rel = None
    candidate = Path(root_s) / rel if rel is not None else None
    if candidate is None or not path_bounds.is_within(root_s, candidate):
        raise_rule(ctx, entry, f"path_params.{pname}", f"{pname}: {text!r} is outside the workspace",
                   default_error="param")
    if _has_symlink_parent(Path(root_s), candidate):
        raise_rule(ctx, entry, f"path_params.{pname}",
                   f"cannot inspect '{candidate.name}': {beneath_read.UNSAFE_PATH_MSG}", default_error="param")
    return candidate


def _render_path_param_body(
    entry: Mapping[str, Any],
    pname: str,
    detail: str,
    text: str,
    vals: Mapping[str, Any],
) -> str:
    rel_tmpl = entry.get("relative_note")
    is_rel = not Path(text).is_absolute()
    note = render(rel_tmpl, "", vals) if (isinstance(rel_tmpl, str) and rel_tmpl and is_rel) else ""
    prefix = f"{pname} ({vals['key']})" if "key" in vals else pname
    default = f"{prefix}: {detail}{note}"
    render_vals = {**vals, "relative_note": note} if "relative_note" in entry else vals
    return render(entry.get("message"), default, render_vals)


def _check_single_path(
    ctx: RuleCtx,
    entry: Mapping[str, Any],
    pname: str,
    text: str,
    extra_vals: Mapping[str, Any] | None = None,
) -> Path:
    path = _workspace_path(ctx, entry, pname, text) if entry.get("base") == "workspace" else Path(text)
    detail, force_body = _type_detail(path, str(entry.get("mode") or "path"))
    if detail is not None:
        if force_body:
            raise_rule(ctx, entry, f"path_params.{pname}", detail, default_error="param")
        vals: dict[str, Any] = {
            "param": pname, "value": text, "path": str(path), "name": path.name,
            "detail": detail, "tool": ctx.tool, "step": ctx.step,
        }
        if extra_vals:
            vals.update(extra_vals)
        body = _render_path_param_body(entry, pname, detail, text, vals)
        raise_rule(ctx, entry, f"path_params.{pname}", body, default_error="param")
    return path


def _parse_keyed_entries(
    ctx: RuleCtx,
    entry: Mapping[str, Any],
    pname: str,
    raw: Any,
) -> list[tuple[str, str, str]]:
    if not isinstance(raw, (list, tuple)):
        raise_rule(
            ctx,
            entry,
            f"path_params.{pname}.format",
            f"{pname}: expected a list of '<key>=<path>' entries",
            default_error="param",
        )
    parsed: list[tuple[str, str, str]] = []
    for item in raw:
        key_raw, sep, path_raw = item.partition("=") if isinstance(item, str) else ("", "", "")
        key, path_text = key_raw.strip(), path_raw.strip()
        if not sep or not key or not path_text:
            vals = {"param": pname, "entry": str(item), "value": str(item), "tool": ctx.tool, "step": ctx.step}
            default = f"{pname} entry {item!r}: expected '<key>=<path>'"
            body = render(entry.get("format_message"), default, vals)
            raise_rule(ctx, entry, f"path_params.{pname}.format", body, default_error="param")
        parsed.append((key, path_text, item))
    return parsed


def _check_keyed_path_param(ctx: RuleCtx, entry: Mapping[str, Any], pname: str) -> tuple[Path, ...] | None:
    raw = ctx.params.get(pname)
    if raw is None or raw == [] or raw == () or not condition_holds(entry, ctx.params):
        return None
    parsed = _parse_keyed_entries(ctx, entry, pname, raw)
    return tuple(
        _check_single_path(ctx, entry, pname, path_text, {"key": key, "entry": raw_item})
        for key, path_text, raw_item in parsed
    )


def check_path_param_entry(
    ctx: RuleCtx,
    entry: Mapping[str, Any],
    *,
    named_values: frozenset[str] = frozenset(),
) -> tuple[Path, ...] | None:
    """Validate one ``path_params`` entry and return its resolved path(s), or None when skipped."""
    pname = str(entry["param"])
    if entry.get("keyed"):
        return _check_keyed_path_param(ctx, entry, pname)
    text = _param_text(ctx, pname)
    if text is None or text in named_values or not condition_holds(entry, ctx.params):
        return None
    return (_check_single_path(ctx, entry, pname, text),)


def _param_named_values(ctx: RuleCtx, pname: str, slots: tuple[Mapping[str, Any], ...]) -> frozenset[str]:
    pdecl = ctx.param_decls.get(pname) or {}
    named = set(pdecl.get("named_values") or ())
    for slot in slots:
        for entry in slot.get("checks") or ():
            if isinstance(entry, Mapping):
                named.update(entry.get("named_values") or ())
    return frozenset(named)


def _validate_param_slot(ctx: RuleCtx, slot: Mapping[str, Any], pname: str) -> None:
    text = _param_text(ctx, pname)
    if text is None or text in _param_named_values(ctx, pname, (slot,)):
        return
    role, path = str(slot["role"]), Path(text)
    if "exists" in slot:
        failure = existence_failure(ctx, path, slot, {})
        if failure is not None:
            raise_rule(ctx, failure[0], failure[1], failure[2])
        exists_cfg = slot.get("exists")
        default_error = str(exists_cfg.get("error_type") or "input") if isinstance(exists_cfg, Mapping) else "input"
    else:
        if not path.is_file():
            raise_rule(ctx, None, f"inputs.{role}.exists", f"{pname} file not found: {text}")
        default_error = "input"
    _guard_param_content_paths(ctx, (path,), slot, default_error)
    run_slot_checks(ctx, (path,), slot, default_error=default_error)


def check_param_paths_and_slots(ctx: RuleCtx, top_rules: Mapping[str, Any] | None) -> None:
    """Validate ``path_params`` and ``as: param:*`` slots in unified order without double-checking."""
    param_slots: dict[str, list[Mapping[str, Any]]] = {}
    for slot in ctx.meta.get("inputs") or ():
        if isinstance(slot, Mapping) and (pname := slot_param_name(slot)) is not None:
            param_slots.setdefault(pname, []).append(slot)
    raw_pp = top_rules.get("path_params") if isinstance(top_rules, Mapping) else None
    pp_entries = [e for e in raw_pp if isinstance(e, Mapping)] if isinstance(raw_pp, list) else []
    handled = {str(e["param"]) for e in pp_entries if isinstance(e.get("param"), str)}
    for entry in pp_entries:
        pname = str(entry["param"])
        slots = tuple(param_slots.get(pname, ()))
        resolved = check_path_param_entry(ctx, entry, named_values=_param_named_values(ctx, pname, slots))
        if resolved:
            err_type = str(entry.get("error_type") or "param")
            if isinstance(entry.get("unique_column"), Mapping):
                lists_mod.check_unique_column(ctx, entry, resolved, default_error=err_type)
            for slot in slots:
                _guard_param_content_paths(ctx, resolved, slot, err_type)
                run_slot_checks(ctx, resolved, slot, default_error=err_type)
    for pname, slots in param_slots.items():
        if pname not in handled:
            for slot in slots:
                _validate_param_slot(ctx, slot, pname)


def _sibling_waived(ctx: RuleCtx, entry: Mapping[str, Any], source: Path, role: str) -> bool:
    marker = entry.get("unless_head_contains")
    if not isinstance(marker, str):
        return False
    ws_root = ctx.params.get("_workspace_root") if isinstance(ctx.params, Mapping) else None
    fd, err, kind, eno = beneath_read.open_regular_fd_ex(source, workspace_root=ws_root)
    if fd is None:
        if kind == "io_error" and eno == errno.ENOENT:
            return False
        raise_rule(ctx, entry, f"sibling_files.{role}", f"cannot inspect '{source.name}': {err or 'unreadable file'}")
    try:
        with os.fdopen(fd, "rb") as fh:
            head = fh.read(_SIBLING_HEAD_BYTES).decode("utf-8", errors="replace")
    except OSError:
        raise_rule(
            ctx, entry, f"sibling_files.{role}",
            f"cannot inspect '{source.name}': {beneath_read.READ_ERROR_MSG}",
        )
    return marker in head


def _sibling_exists_nofollow(target: Path) -> bool:
    try:
        st = os.lstat(target)
    except OSError:
        return False
    return not stat.S_ISLNK(st.st_mode)


def _check_sibling_entry(ctx: RuleCtx, entry: Mapping[str, Any]) -> None:
    or_role = entry.get("or_role")
    if not condition_holds(entry, ctx.params) or (isinstance(or_role, str) and ctx.bound.get(or_role)):
        return
    role, suffix = str(entry["from_role"]), str(entry["suffix"])
    for source in ctx.bound.get(role, ()):
        target = source.with_suffix(suffix)
        if _sibling_exists_nofollow(target) or _sibling_waived(ctx, entry, source, role):
            continue
        vals = {
            "role": role, "path": str(target), "name": target.name, "from_path": str(source),
            "from_name": source.name, "tool": ctx.tool, "step": ctx.step,
        }
        default = f"{role} input {source.name} needs {target.name} beside it: {target}"
        raise_rule(ctx, entry, f"sibling_files.{role}", render(entry.get("message"), default, vals))


def check_sibling_files(ctx: RuleCtx, raw: Any) -> None:
    """Refuse bound inputs whose companion file (same stem, declared suffix) is absent."""
    for entry in raw if isinstance(raw, list) else ():
        if isinstance(entry, Mapping):
            _check_sibling_entry(ctx, entry)


def _ptm_targets(ctx: RuleCtx, cfg: Mapping[str, Any]) -> list[str]:
    explicit = cfg.get("params")
    if isinstance(explicit, list):
        return [str(p) for p in explicit]
    return [name for name, pdecl in ctx.param_decls.items() if pdecl.get("file_format") == "ptm_table"]


def _check_ptm_param_one(ctx: RuleCtx, cfg: Mapping[str, Any], pname: str, text: str) -> None:
    from . import resource_check

    path = Path(text)
    vals = {"param": pname, "value": text, "path": str(path), "name": path.name, "tool": ctx.tool, "step": ctx.step}
    ws_root = ctx.params.get("_workspace_root") if isinstance(ctx.params, Mapping) else None
    fd, err, kind, eno = beneath_read.open_regular_fd_ex(path, workspace_root=ws_root)
    if fd is None:
        if kind == "io_error" and eno == errno.ENOENT:
            body = render(cfg.get("missing_message"), f"{pname} file not found: {text}", vals)
            raise_rule(ctx, cfg, f"ptm_params.{pname}.exists", body, default_error="param")
        raise_rule(
            ctx, cfg, f"ptm_params.{pname}.format",
            f"cannot inspect '{path.name}': {err or 'unreadable file'}", default_error="param",
        )
    try:
        with os.fdopen(fd, "rb") as fh:
            blocking = [f for f in resource_check.check_ptm_stream(path, fh) if f.blocking]
    except OSError:
        raise_rule(
            ctx, cfg, f"ptm_params.{pname}.format",
            f"cannot inspect '{path.name}': {beneath_read.READ_ERROR_MSG}", default_error="param",
        )
    if blocking:
        vals["detail"] = blocking[0].message
        body = render(cfg.get("message"), f"{pname}: {blocking[0].message}", vals)
        raise_rule(ctx, cfg, f"ptm_params.{pname}.format", body, default_error="param")


def _check_ptm_group(ctx: RuleCtx, cfg: Mapping[str, Any]) -> None:
    for pname in _ptm_targets(ctx, cfg):
        text = _param_text(ctx, pname)
        pdecl = ctx.param_decls.get(pname) or {}
        if text is None or text in set(pdecl.get("named_values") or ()):
            continue
        _check_ptm_param_one(ctx, cfg, pname, text)


def check_ptm_params(ctx: RuleCtx, raw: Any) -> None:
    """Refuse modification-table parameters naming a missing or malformed file."""
    if not raw:
        return
    groups = raw if isinstance(raw, list) else [raw if isinstance(raw, Mapping) else {}]
    for cfg in groups:
        if isinstance(cfg, Mapping):
            _check_ptm_group(ctx, cfg)
