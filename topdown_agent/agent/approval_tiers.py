"""Approval tier helpers (L2 s7), bash semantic-evasion guards, and L5S skill-script exemption."""
from __future__ import annotations

import contextlib
import inspect
import os
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

from topdown_agent import path_bounds
from topdown_agent.agent import bash_wrappers, subagent_allowances
from topdown_agent.agent.bash_wrappers import (
    _UNPARSED_DEL_RE,
    INLINE_CODE_FLAGS,
    SEMANTIC_ENV_PREFIXES,
    SHELL_INTERPRETERS,
    apply_env_prefixes,
    asks_inline_code,
    effective_default,
    unparsed_verdict,
    unwrap_command,
)
from topdown_agent.agent.tool_registry import TOOLPACK_SANDBOX_RUN_ACTIONS
from topdown_agent.runtime import memory_paths
from topdown_agent.runtime.memory.path_scope import Category, classify_path
from topdown_agent.service import sandbox
from topdown_agent.workspace import layout
from topdown_agent.workspace.paths import PathResolutionError, resolve_host

__all__ = [
    "INLINE_CODE_FLAGS",
    "SEMANTIC_ENV_PREFIXES",
    "SHELL_INTERPRETERS",
    "_UNPARSED_DEL_RE",
    "apply_env_prefixes",
    "asks_inline_code",
    "bash_wrappers",
    "effective_default",
    "unparsed_verdict",
    "unwrap_command",
]

_TIER4_SINKS = frozenset({"/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty"})


def _is_tier4_inbounds(raw: str, workspace_root: str) -> bool:
    if not raw or not workspace_root:
        return False
    norm = os.path.normpath(raw)
    if raw in _TIER4_SINKS or norm in _TIER4_SINKS:
        return True
    ws_real = resolve_host_path(".", workspace_root)
    if ws_real is None:
        return False
    if (
        not path_bounds.str_within(os.path.normpath(workspace_root), norm)
        and not path_bounds.str_within(os.path.normpath(str(ws_real)), norm)
        and subagent_allowances.is_sandbox_tmp_target(norm, workspace_root, ws_real)
    ):
        return True
    if sandbox.package_dir() and (pkg := sandbox.package_dir_for_workspace(workspace_root)):
        pkg_res = resolve_host_path(pkg, workspace_root)
        tgt_res = resolve_host_path(raw, workspace_root) if pkg_res is not None else None
        return tgt_res is not None and pkg_res is not None and _contains_one(pkg_res, tgt_res)
    return False


def workspace_operands(
    rule_id: str,
    argv: list[str],
    ws_ctx: tuple[str, Any | None, Callable[[str, str, Any | None], str]],
    *,
    unsandboxed: bool,
) -> list[tuple[str, str]]:
    """Classify operands relative to workspace, applying sandbox exemptions."""
    from topdown_agent.agent import bash_targets

    return bash_targets.classify_workspace_operands(
        rule_id, argv, ws_ctx,
        tier4_inbounds_fn=_is_tier4_inbounds, inline_flags=INLINE_CODE_FLAGS, unsandboxed=unsandboxed,
    )


def _targets_workspace_memory(raw: str, workspace_root: str, resolved: Path) -> bool:
    ws_path = Path(workspace_root)
    mem_lex = os.path.normpath(os.path.join(workspace_root, layout.MEMORY_DIR))
    raw_lex = raw if os.path.isabs(raw) else os.path.join(workspace_root, raw)
    raw_lex_norm = os.path.normpath(raw_lex)
    candidates = [mem_lex]
    with contextlib.suppress(OSError):
        candidates.append(str((ws_path / layout.MEMORY_DIR).resolve()))
    with contextlib.suppress(OSError):
        candidates.append(str(ws_path.resolve() / layout.MEMORY_DIR))
    if path_bounds.str_within(mem_lex, raw_lex_norm):
        return True
    res_str = str(resolved)
    return any(path_bounds.str_within(root, res_str) for root in candidates)


def _targets_user_memory(raw: str, workspace_root: str | None, resolved: Path) -> bool:
    mem = memory_paths.memory_root()
    candidates = [os.path.normpath(str(mem))]
    with contextlib.suppress(OSError):
        candidates.append(str(mem.expanduser().resolve()))
    if os.path.isabs(raw) and path_bounds.str_within(candidates[0], os.path.normpath(raw)):
        return True
    res_str = str(resolved)
    if any(path_bounds.str_within(root, res_str) for root in candidates):
        return True
    return classify_path(res_str, workspace_root=workspace_root, memory_root=mem) == Category.MEMORY_GLOBAL


def memory_write_decision(
    tool_name: str,
    args: dict[str, Any],
    workspace_root: str | None,
    cfg: tuple[dict[str, tuple[str, ...]], set[str], dict[str, list[str]]],
    decision_cls: type[Any],
) -> Any | None:
    """Deny direct file mutations targeting user or workspace memory roots (USE_MEMORY_TOOL)."""
    write_path_args = cfg[0]
    for key in write_path_args.get(tool_name, ()):
        raw = args.get(key)
        if not isinstance(raw, str) or not raw:
            continue
        if workspace_root is None:
            if not os.path.isabs(raw):
                continue
            resolved = resolve_with_fallback(raw, os.path.dirname(raw) or "/")
        else:
            resolved = resolve_with_fallback(raw, workspace_root)
        if _targets_user_memory(raw, workspace_root, resolved) or (
            workspace_root is not None and _targets_workspace_memory(raw, workspace_root, resolved)
        ):
            return decision_cls(
                "deny",
                f"Cannot modify memory directly with {tool_name}; "
                "USE_MEMORY_TOOL instead.",
            )
    return None


def _targets_workspace_presets(raw: str, workspace_root: str, resolved: Path) -> bool:
    ws_path = Path(workspace_root)
    presets_lex = os.path.normpath(os.path.join(workspace_root, layout.PRESETS_DIR))
    raw_lex = raw if os.path.isabs(raw) else os.path.join(workspace_root, raw)
    if path_bounds.str_within(presets_lex, os.path.normpath(raw_lex)):
        return True
    candidates = [presets_lex]
    with contextlib.suppress(OSError):
        candidates.append(str((ws_path / layout.PRESETS_DIR).resolve()))
    with contextlib.suppress(OSError):
        candidates.append(str(ws_path.resolve() / layout.PRESETS_DIR))
    res_str = str(resolved)
    return any(path_bounds.str_within(root, res_str) for root in candidates)


def _targets_global_presets(raw: str, resolved: Path) -> bool:
    from topdown_agent.config import settings

    presets_root = settings.studio_presets_dir()
    candidates = [os.path.normpath(str(presets_root))]
    with contextlib.suppress(OSError):
        candidates.append(str(presets_root.expanduser().resolve()))
    if os.path.isabs(raw) and path_bounds.str_within(candidates[0], os.path.normpath(raw)):
        return True
    res_str = str(resolved)
    return any(path_bounds.str_within(root, res_str) for root in candidates)


def preset_write_decision(
    tool_name: str,
    args: dict[str, Any],
    workspace_root: str | None,
    cfg: tuple[dict[str, tuple[str, ...]], set[str], dict[str, list[str]]],
    decision_cls: type[Any],
) -> Any | None:
    """Deny direct file mutations targeting workspace or global preset roots (USE_PRESET_WORKFLOW)."""
    write_path_args = cfg[0]
    for key in write_path_args.get(tool_name, ()):
        raw = args.get(key)
        if not isinstance(raw, str) or not raw:
            continue
        if workspace_root is None:
            if not os.path.isabs(raw):
                continue
            resolved = resolve_with_fallback(raw, os.path.dirname(raw) or "/")
        else:
            resolved = resolve_with_fallback(raw, workspace_root)
        hit_ws = workspace_root is not None and _targets_workspace_presets(raw, workspace_root, resolved)
        if _targets_global_presets(raw, resolved) or hit_ws:
            return decision_cls(
                "deny",
                f"Cannot modify presets directly with {tool_name}; "
                "USE_PRESET_WORKFLOW instead.",
            )
    return None


def bash_ask(pending: list[Any], ask: Callable[..., Any]) -> Any:
    """The approval card for the commands of one bash call that still need approval.

    A command with a card of its own (a read that may reach the state directory) is the one shown.
    """
    first = next((c for c in pending if c.card), pending[0])
    detail = first.reason or first.justification
    # Which rules matched: goal mode leaves deletions to the user on this (agent/goal.py auto_approves).
    rules = [c.rule_id for c in pending]
    argvs = [list(c.argv) for c in pending]
    if first.card:
        code, scope, path = first.card
        return ask(code, None, command=first.text, scope=scope, path=path, rules=rules, commands=argvs)
    # An empty grant (always so on the desktop) gives category None: the approval is not remembered.
    if len(pending) > 1:
        return ask("bash_commands", first.grant or None, command=first.text, detail=detail,
                   more=len(pending) - 1, rules=rules, commands=argvs)
    return ask("bash_command", first.grant or None, command=first.text, detail=detail,
               rules=rules, commands=argvs)


def attach_demo_plan(
    decision: Any,
    tool_name: str,
    args: dict[str, Any],
    ctx: tuple[str | None, bool, str | None, Callable[..., Any]],
) -> Any:
    """Attach demo_sandbox_plan when bash or terminal.open allows inside a demo session (P7)."""
    thread_id, unsandboxed, workspace_root, ask_fn = ctx
    if decision.behavior != "allow" or not thread_id:
        return decision
    is_bash = tool_name == "bash"
    is_term_open = tool_name == "terminal" and args.get("action") == "open"
    if not (is_bash or is_term_open):
        return decision
    if is_bash and (not workspace_root or not isinstance(args.get("commands"), str)):
        return decision
    from topdown_agent.agent import goal

    demo = goal.is_demo(thread_id)
    if demo is None:
        if is_bash:
            return ask_fn("bash_command", None, command=args.get("commands"),
                          detail="演示会话身份暂时无法读取，需确认")
        return ask_fn("high_risk_auto", None, tool=tool_name)
    if not demo:
        return decision
    try:
        approval = goal._review_demo_ask(
            thread_id, None, unsandboxed=unsandboxed,
            tool=tool_name, args=args, workspace_root=workspace_root,
        )
    except sqlite3.Error:
        approval = None
    if not isinstance(approval, goal.DemoSandboxApproval):
        if is_bash:
            return ask_fn("bash_command", None, command=args.get("commands"),
                          detail="演示会话的执行范围暂时无法确认，需确认")
        return ask_fn("high_risk_auto", None, tool=tool_name)
    return replace(decision, demo_sandbox_plan=approval.plan)


_SANDBOX_ONLY_DOWNGRADES = frozenset({
    "run_workflow.start", "start_autosearch", "control_autosearch.resume",
    "terminal", "terminal.open", "python_kernel", "python_kernel.exec",
    *(f"register_toolpack.{a}" for a in TOOLPACK_SANDBOX_RUN_ACTIONS),
})


def policy_for_profile(
    key: str, pol: Any, *, unsandboxed: bool, mode: str = "interactive",
) -> tuple[str, Any]:
    """Restore risk='high' on sandbox-downgraded Tier 2 tools/ops when unsandboxed outside auto."""
    if unsandboxed and mode != "auto" and pol is not None and key in _SANDBOX_ONLY_DOWNGRADES and pol.risk != "high":
        return key, replace(pol, risk="high")
    return key, pol


_EXTRA_PATH_ARGS: dict[str, list[str]] = {
    "run_workflow": ["datasets", "annotation_path"],
    "start_autosearch": ["dataset_path", "mzml_path", "fasta_path"],
    "visualize": ["path"],
}


def path_args_for(tool_name: str, base_path_args: dict[str, list[str]]) -> list[str]:
    """Return all boundary-gated path argument names for *tool_name*."""
    return base_path_args.get(tool_name) or _EXTRA_PATH_ARGS.get(tool_name) or []


def iter_path_values(
    tool_name: str,
    args: dict[str, Any],
    arg_names: Iterable[str],
    path_arg_ops: dict[str, set[str]],
) -> list[tuple[str, str]]:
    """Expand scalar or list path arguments when the current action gates them."""
    op = args.get("action")
    pairs: list[tuple[str, str]] = []
    for arg in arg_names:
        allowed_ops = path_arg_ops.get(f"{tool_name}.{arg}")
        if allowed_ops is not None and op not in allowed_ops:
            continue
        raw = args.get(arg)
        if isinstance(raw, str) and raw:
            pairs.append((arg, raw))
        elif isinstance(raw, (list, tuple)):
            pairs.extend((arg, item) for item in raw if isinstance(item, str) and item)
    return pairs


def _candidate_path(raw: str, workspace_root: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() or not workspace_root else Path(workspace_root) / p


def resolve_host_path(raw: str, workspace_root: str) -> Path | None:
    """Resolve *raw* via the host path resolver; return None on resolution error."""
    try:
        return resolve_host(_candidate_path(raw, workspace_root))
    except PathResolutionError:
        return None


def resolve_with_fallback(raw: str, workspace_root: str) -> Path:
    """Resolve *raw* via the host path resolver, falling back to lexical join on error."""
    candidate = _candidate_path(raw, workspace_root)
    try:
        return resolve_host(candidate)
    except PathResolutionError:
        return candidate


def _contains_one(root: str | os.PathLike[str], resolved: Path) -> bool:
    try:
        return path_bounds.contains_resolved(root, resolved)
    except (OSError, RuntimeError, ValueError):
        return False


def targets_within(resolved: Path, roots: Iterable[str | os.PathLike[str]]) -> bool:
    """Return True when *resolved* falls within any non-empty root in *roots*."""
    return any(_contains_one(root, resolved) for root in roots if root)


def should_inject_elevated_paths(tool_obj: Any) -> bool:
    """Return True only when the tool declares an ``elevated_paths`` parameter."""
    schema = getattr(tool_obj, "args_schema", None)
    fields = getattr(schema, "model_fields", None)
    if fields is not None:
        return "elevated_paths" in fields
    fn = getattr(tool_obj, "coroutine", None) or getattr(tool_obj, "func", None)
    return "elevated_paths" in inspect.signature(fn).parameters if fn is not None else False


def bash_precheck_denial(
    verdict: Any,
    not_run_note: str,
) -> str | None:
    """Format a bash rule denial with the single-call not-run receipt suffix."""
    if verdict.decision != "deny":
        return None
    reason = verdict.reason.rstrip()
    suffix = "" if reason.endswith(".") else "."
    return f"{reason}{suffix} {not_run_note}"


_SYMLINK_WALK_LIMIT = 500


def _symlink_escapes_ws(entry: Path, ws: Path) -> bool:
    if not entry.is_symlink():
        return False
    resolved = resolve_host_path(str(entry), str(ws))
    return resolved is None or not _contains_one(ws, resolved)


def _dir_has_escaping_symlink(root_dir: Path, ws: Path) -> str | None:
    if root_dir.is_symlink():
        return str(root_dir) if _symlink_escapes_ws(root_dir, ws) else None
    if not root_dir.exists():
        return None
    if not root_dir.is_dir():
        return None
    seen = 0
    for cur_root, dirs, files in os.walk(root_dir, followlinks=False):
        for name in (*dirs, *files):
            seen += 1
            if seen > _SYMLINK_WALK_LIMIT:
                return str(root_dir)
            entry = Path(cur_root) / name
            if _symlink_escapes_ws(entry, ws):
                return str(entry)
    return None


def _is_target_in_ws(raw: str, ws: Path, workspace_root: str) -> bool:
    from topdown_agent.agent import bash_rules

    if bash_rules._windows():
        return bash_rules._inside(raw, workspace_root)
    resolved = resolve_host_path(raw, workspace_root)
    return resolved is not None and _contains_one(ws, resolved)


def _cp_short_target(tok: str, args: list[str], i: int) -> tuple[int, str | None, str | None]:
    for j, ch in enumerate(tok[1:], 1):
        if ch == "t":
            val = tok[j + 1 :].lstrip("=") if j + 1 < len(tok) else (args[i + 1] if i + 1 < len(args) else "")
            if not val:
                return i + 1, None, "recursive cp missing target directory"
            return i + (1 if j + 1 < len(tok) else 2), val, None
    return i + 1, None, None


def _cp_long_target(tok: str, args: list[str], i: int) -> tuple[int, str | None, str | None]:
    head = tok.split("=", 1)[0]
    if head != "--target-directory":
        abbr = len(head) >= 3 and "--target-directory".startswith(head)
        return i + 1, None, f"recursive cp abbreviated target option {head}" if abbr else None
    if "=" in tok:
        val = tok.split("=", 1)[1]
        return (i + 1, val, None) if val else (i + 1, None, "recursive cp missing target directory")
    if i + 1 >= len(args):
        return i + 1, None, "recursive cp missing target directory"
    return i + 2, args[i + 1], None


def _cp_recursive_paths(args: list[str]) -> tuple[list[str], str | None]:
    paths: list[str] = []
    i, n = 0, len(args)
    while i < n:
        tok = args[i]
        if tok == "--":
            paths.extend(args[i + 1 :])
            break
        if tok.startswith("--"):
            i, val, err = _cp_long_target(tok, args, i)
        elif tok.startswith("-") and len(tok) > 1:
            i, val, err = _cp_short_target(tok, args, i)
        else:
            paths.append(tok)
            i += 1
            continue
        if err:
            return [], err
        if val is not None:
            paths.append(val)
    return paths, None


_CP_SAFE_NONREC_LONG = frozenset({
    "--attributes-only", "--backup", "--copy-contents", "--dereference", "--force", "--help",
    "--interactive", "--link", "--no-clobber", "--no-dereference", "--no-preserve",
    "--no-target-directory", "--one-file-system", "--parents", "--preserve", "--reflink",
    "--remove-destination", "--sparse", "--strip-trailing-slashes", "--suffix",
    "--symbolic-link", "--target-directory", "--update", "--verbose", "--version",
})


def _cp_may_be_recursive(before_dd: list[str]) -> bool:
    for a in before_dd:
        if a.startswith("--"):
            if a.split("=", 1)[0] not in _CP_SAFE_NONREC_LONG:
                return True
        elif a.startswith("-") and len(a) > 1 and set(a[1:]) & {"r", "R", "a"}:
            return True
    return False


def _check_cp_escaping_symlink(
    prog: str, args: list[str], ws: Path, cmd_cwd: Any | None = None,
) -> str | None:
    before_dd = args[: args.index("--")] if "--" in args else args
    if prog != "cp" or not _cp_may_be_recursive(before_dd):
        return None
    if cmd_cwd is not None and (not cmd_cwd.known or not cmd_cwd.paths or None in cmd_cwd.paths):
        return "recursive cp cwd cannot be statically verified"
    paths, err = _cp_recursive_paths(args)
    if err:
        return err
    if any(ch in tok for tok in paths for ch in "*?[{"):
        return "recursive cp glob/brace operand cannot be statically verified"
    bases = [Path(p) for p in cmd_cwd.paths] if cmd_cwd is not None else [ws]
    for tok in paths:
        cands = [Path(tok)] if Path(tok).is_absolute() else [base / tok for base in bases]
        for cand in cands:
            if esc := _dir_has_escaping_symlink(cand, ws):
                return esc
    return None


def _check_opaque_cmd(
    eval_argv: list[str], ws: Path, *, windows: bool, cmd_cwd: Any | None = None,
) -> str | None:
    from topdown_agent.agent import bash_command_guards, bash_sed_awk_guards

    prog = bash_command_guards.normalize_program(eval_argv[0], windows=windows) if eval_argv else ""
    args = eval_argv[1:]
    if prog in ("awk", "gawk") and bash_sed_awk_guards.awk_has_opaque_write(args):
        return f"{prog} output/command"
    if prog in ("sed", "gsed") and bash_sed_awk_guards.sed_has_opaque_write(args):
        return f"{prog} write/exec"
    return _check_cp_escaping_symlink(prog, args, ws, cmd_cwd=cmd_cwd)


def _parse_opaque_write(command: str) -> tuple[Any | None, str]:
    from topdown_agent.agent import bash_rules

    parsed = bash_rules.parse_write_targets(command)
    if parsed is None and "<<" in command:
        closed = bash_rules._close_heredocs(command)
        if closed is not None:
            return bash_rules.parse_write_targets(closed), closed
    return parsed, command


def _unsandboxed_opaque_write(
    command: str, ws: Path, workspace_root: str, depth: int = 0, initial_cwd: Any | None = None,
) -> str | None:
    from topdown_agent.agent import bash_rules

    parsed, eff_cmd = _parse_opaque_write(command)
    if parsed is None:
        return None
    is_win = bash_rules._windows()
    command_cwds = (
        bash_rules._track_cwd(parsed, eff_cmd, workspace_root, initial_cwd)[0]
        if parsed.tree is not None else {}
    )
    for argv, expanded, pos in parsed.argvs:
        eval_argv, _w, unresolvable = bash_wrappers.unwrap_command(argv, windows=is_win)
        if unresolvable or not eval_argv:
            continue
        cmd_cwd = command_cwds.get(pos)
        if hit := _check_opaque_cmd(eval_argv, ws, windows=is_win, cmd_cwd=cmd_cwd):
            return hit
        if depth >= bash_wrappers.MAX_INLINE_SHELL_DEPTH:
            continue
        extracted = bash_wrappers.inline_shell_script_candidates(
            bash_rules._program(eval_argv[0]), eval_argv, exps=parsed.exps.get(pos), unexpanded=expanded,
        )
        if extracted is None:
            continue
        for script in extracted[0]:
            if inner_hit := _unsandboxed_opaque_write(script, ws, workspace_root, depth + 1, initial_cwd=cmd_cwd):
                return inner_hit
    return None


def unsandboxed_outside_bash_write(
    command: str,
    workspace_root: str | None,
    *,
    unsandboxed: bool,
) -> str | None:
    """In unsandboxed mode, return the first parsed or opaque bash write target outside workspace_root."""
    if not unsandboxed or not workspace_root:
        return None
    from topdown_agent.agent import bash_rules, bash_targets

    is_win = bash_rules._windows()
    ws = Path(workspace_root) if is_win else resolve_host_path(".", workspace_root)
    if ws is None:
        return None
    report = bash_targets.analyze_write_targets(command, ws)
    if report.uncertain:
        return report.hint or "."
    for target in report.targets:
        tgt_str = str(target)
        if not _is_target_in_ws(tgt_str, ws, workspace_root):
            return tgt_str
    return _unsandboxed_opaque_write(command, ws, workspace_root)


def sandboxed_outside_bash_write(
    command: str,
    workspace_root: str | None,
    *,
    unsandboxed: bool,
    not_run_note: str,
) -> str | None:
    """In sandboxed mode, deny parsed bash write targets outside workspace_root."""
    if unsandboxed or not workspace_root:
        return None
    from topdown_agent.agent import bash_targets

    ws = resolve_host_path(".", workspace_root)
    if ws is None:
        return None
    report = bash_targets.analyze_write_targets(command, ws)
    for target in report.targets:
        tgt_str = str(target)
        if _is_tier4_inbounds(tgt_str, workspace_root):
            continue
        resolved = resolve_host_path(tgt_str, workspace_root)
        if resolved is None or not _contains_one(ws, resolved):
            return (
                f"Write target {target} is outside the workspace (only the workspace, "
                "sandbox /tmp, and any configured package directory are writable; host paths "
                "outside them are mounted read-only). Use write_file, edit_file, copy_file, "
                f"or move_file instead (external paths require approval there). {not_run_note}"
            )
    return None


def _allow_granted_boundary(granted: str | None, pol: Any, mode: str, tool_name: str) -> bool:
    if not granted or pol.quota_check:
        return False
    return not (
        granted.startswith("read:")
        and mode == "interactive"
        and pol.risk != "low"
        and tool_name != "view_image"
    )


def _read_boundary_step(
    tool_name: str,
    raw: str,
    resolved: Path,
    state: dict[str, Any],
    cfg: tuple[Any, ...],
) -> tuple[str, Any]:
    ws, _tid, _mode, _pol, _elevated, _writes, read_ask_outside, _destr, outside_read_mode, fns = cfg
    restricted_read, is_memory, read_granted, _pg, _wgr, _fo, ask_fn, _dec = fns
    outside = not _contains_one(ws, resolved)
    per_dir = outside and not is_memory(resolved, ws) and outside_read_mode == "ask_per_dir"
    if not ((outside and tool_name in read_ask_outside) or per_dir or restricted_read(resolved, ws)):
        return ("skip", None)
    scope_path = (resolved if resolved.is_dir() else resolved.parent) if per_dir else resolved
    cat = f"read:{scope_path}"
    if read_granted(state, scope_path, raw):
        return ("granted", cat)
    return ("decision", ask_fn("outside_workspace_read", cat, tool=tool_name, path=raw, scope=str(scope_path)))


def _write_boundary_step(
    tool_name: str,
    target: tuple[str, str, Path],
    state: dict[str, Any],
    cfg: tuple[Any, ...],
) -> tuple[str, Any]:
    arg, raw, resolved = target
    ws, _tid, _mode, _pol, elevated, _writes, _rao, destructive, _orm, fns = cfg
    _rr, is_memory, _rg, path_granted, write_grant_root, _fo, ask_fn, decision_cls = fns
    removes = tool_name in destructive or (tool_name == "move_file" and arg == "source_path")
    if removes and not _contains_one(ws, resolved) and not is_memory(resolved, ws):
        extra = "; use copy_file instead" if tool_name == "move_file" else ""
        return ("decision", decision_cls(
            "deny",
            f"{tool_name} cannot act on {raw}: it is outside the project folder, "
            f"and deleting or moving files away from outside the project folder cannot be approved{extra}",
        ))
    if not targets_within(resolved, (ws, *elevated)):
        if path_granted(state, resolved, raw):
            return ("granted", f"path:{resolved}")
        scope = write_grant_root(resolved, ws)
        if scope is None:
            return ("decision", decision_cls(
                "deny",
                f"{tool_name} cannot write to {raw}: it is a top-level directory (a drive or filesystem "
                "root, the home folder, or a folder containing the project), and write access to it "
                "cannot be requested. Name a file or a narrower folder.",
            ))
        return ("decision", ask_fn("outside_workspace", f"path:{scope}", tool=tool_name, path=raw, scope=str(scope)))
    return ("skip", None)


def _pick_grant(current: str | None, candidate: str) -> str:
    if not current or candidate.startswith("path:"):
        return candidate
    return current


def boundary_decision(
    tool_name: str,
    args: dict[str, Any],
    state: dict[str, Any],
    pairs: list[tuple[str, str]],
    cfg: tuple[Any, ...],
) -> Any | None:
    """Enforce workspace read/write boundaries and external path grants."""
    ws, tid, mode, pol, _elevated, writes, _rao, _destr, _orm, fns = cfg
    _rr, _im, _rg, _pg, _wgr, file_overwrite, _ask, decision_cls = fns
    granted: str | None = None
    for arg, raw in pairs:
        resolved = resolve_host_path(raw, ws)
        if resolved is None:
            return decision_cls(
                "deny",
                f"{tool_name} cannot access {raw}: the path could not be resolved cleanly.",
            )
        status, payload = (
            _read_boundary_step(tool_name, raw, resolved, state, cfg)
            if arg not in writes
            else _write_boundary_step(tool_name, (arg, raw, resolved), state, cfg)
        )
        if status == "decision":
            return payload
        if status == "granted":
            granted = _pick_grant(granted, str(payload))
    if overwrite := file_overwrite(tool_name, args, ws, tid, state):
        return overwrite
    if _allow_granted_boundary(granted, pol, mode, tool_name):
        return decision_cls("allow", "路径已提权", granted)
    return None
