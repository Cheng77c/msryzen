"""Approval tier helpers (L2 s7), bash semantic-evasion guards, and L5S skill-script exemption."""
from __future__ import annotations

import contextlib
import inspect
import os
import re
import shlex
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

from topdown_agent import path_bounds
from topdown_agent.agent import subagent_allowances
from topdown_agent.runtime import memory_paths
from topdown_agent.runtime.memory.path_scope import Category, classify_path
from topdown_agent.service import sandbox
from topdown_agent.workspace import layout
from topdown_agent.workspace.paths import PathResolutionError, resolve_host

#: Shell interpreters whose inline -c / -e execution remains ask even inside the sandbox.
SHELL_INTERPRETERS = frozenset({"sh", "bash", "zsh", "ksh", "dash", "csh", "tcsh", "fish"})

#: Interpreter flags that pass an inline program string rather than a script path.
INLINE_CODE_FLAGS = frozenset({"-c", "-e", "-E", "--eval", "--command"})

#: Environment variables that alter loader, module lookup, command search, or shell semantics.
SEMANTIC_ENV_PREFIXES = frozenset({"LD_PRELOAD", "LD_LIBRARY_PATH", "PATH", "PYTHONPATH", "BASH_ENV", "ENV", "IFS"})

_ENV_ARG_OPTS = frozenset({"-u", "-C", "-S", "--unset", "--chdir", "--split-string", "--argv0"})
_ENV_NOARG = frozenset({"-i", "--ignore-environment", "-0", "--null", "-v", "--debug", "--list-signal-handling", "-"})
_ENV_LONG_PREFIXES = ("--unset=", "--argv0=", "--block-signal", "--default-signal", "--ignore-signal")

# prog: (noarg_flags, arg_flags, attached_prefixes, skip_positional, allow_empty)
_WRAPPER_SPECS: dict[str, tuple[frozenset[str], frozenset[str], tuple[str, ...], int, bool]] = {
    "xargs": (
        frozenset({"-0", "--null", "-p", "--interactive", "-r", "--no-run-if-empty", "-t", "--verbose",
                   "-x", "--exit", "--no-exit", "-o", "--open-tty", "--show-limits"}),
        frozenset({"-a", "--arg-file", "-d", "--delimiter", "-E", "-I", "--replace", "-L", "-n", "-P", "-s",
                   "--max-args", "--max-procs", "--max-chars", "--max-lines", "--process-slot-var"}),
        ("-a", "-d", "-E", "-I", "-L", "-n", "-P", "-s", "-e", "-i", "-l", "--arg-file=", "--delimiter=", "--eof=",
         "--replace=", "--max-lines=", "--max-args=", "--max-procs=", "--max-chars=", "--process-slot-var="), 0, False),
    "timeout": (frozenset({"-v", "--verbose", "--preserve-status", "--foreground"}),
                frozenset({"-k", "--kill-after", "-s", "--signal"}),
                ("-k", "-s", "--kill-after=", "--signal="), 1, False),
    "stdbuf": (frozenset(), frozenset({"-i", "--input", "-o", "--output", "-e", "--error"}),
               ("-i", "-o", "-e", "--input=", "--output=", "--error="), 0, False),
    "nice": (frozenset(), frozenset({"-n", "--adjustment"}), ("--adjustment=",), 0, True),
    "setsid": (frozenset({"-c", "--ctty", "-f", "--fork", "-w", "--wait"}), frozenset(), (), 0, False),
    "time": (frozenset({"-p"}), frozenset(), (), 0, False),
    "nohup": (frozenset(), frozenset(), (), 0, False),
    "builtin": (frozenset(), frozenset(), (), 0, False),
}


def _strip_leading_backslash(tok: str, *, windows: bool) -> tuple[str, bool]:
    if windows or not tok:
        return tok, False
    cleaned = re.sub(r"\\(.)", r"\1", tok)
    return cleaned, cleaned != tok


def _expand_env_split_string(rest: list[str], i: int) -> list[str] | None:
    tok = rest[i]
    inline = "=" in tok or (tok.startswith("-S") and len(tok) > 2)
    raw = (tok.split("=", 1)[1] if "=" in tok else tok[2:]) if inline else (rest[i + 1] if i + 1 < len(rest) else "")
    step = 1 if inline else 2
    if not raw or i + step > len(rest):
        return None
    try:
        return [*shlex.split(raw), *rest[i + step :]]
    except ValueError:
        return None


def _env_opt_step(rest: list[str], i: int) -> tuple[list[str], int, str]:
    tok = rest[i]
    if tok == "--":
        return rest, i + 1, "stop"
    if tok in ("-C", "--chdir") or tok.startswith(("-C", "--chdir=")):
        return rest, i, "err"
    if tok in ("-S", "--split-string") or tok.startswith(("-S", "--split-string=")):
        exp = _expand_env_split_string(rest, i)
        return (exp, 0, "step") if exp is not None else (rest, i, "err")
    if tok in ("-u", "--unset", "--argv0"):
        return (rest, i + 2, "step") if i + 1 < len(rest) else (rest, i, "err")
    if tok in _ENV_NOARG or tok.startswith(_ENV_LONG_PREFIXES) or (tok.startswith("-u") and len(tok) > 2):
        return rest, i + 1, "step"
    return (rest, i, "err") if tok.startswith("-") else (rest, i, "stop")


def _strip_env_wrapper(rest: list[str]) -> tuple[list[str], bool, bool]:
    i = 0
    while i < len(rest):
        rest, i, status = _env_opt_step(rest, i)
        if status == "err":
            return [], True, False
        if status == "stop":
            break
    while i < len(rest) and "=" in rest[i] and not rest[i].startswith("="):
        i += 1
    tail = rest[i:]
    return (tail, False, False) if tail else ([], False, True)


def _strip_flag_wrapper(prog: str, rest: list[str]) -> tuple[list[str], bool, bool]:
    noarg, arg_flags, attached, skip_pos, allow_empty = _WRAPPER_SPECS[prog]
    i = 0
    while i < len(rest):
        tok = rest[i]
        if tok == "--":
            i += 1
            break
        if tok in arg_flags:
            if i + 1 >= len(rest):
                return [], True, False
            i += 2
        elif tok in noarg or tok.startswith(attached) or (prog == "nice" and re.match(r"^-(?:n\d+|\d+)$", tok)):
            i += 1
        elif tok.startswith("-"):
            return [], True, False
        else:
            break
    tail = rest[i + skip_pos :] if i + skip_pos <= len(rest) else []
    if not tail:
        return ([], False, True) if allow_empty and i == len(rest) else ([], True, False)
    return tail, False, False


def _strip_command_wrapper(rest: list[str]) -> tuple[list[str], bool, bool]:
    for i, tok in enumerate(rest):
        if tok == "--":
            tail = rest[i + 1 :]
            return tail, not tail, False
        if tok.startswith("-") and len(tok) > 1 and set(tok[1:]) <= {"p", "v", "V"}:
            if "v" in tok[1:] or "V" in tok[1:]:
                return [], False, True
            continue
        return ([], True, False) if tok.startswith("-") else (rest[i:], False, False)
    return [], True, False


def _strip_one_wrapper(prog: str, rest: list[str]) -> tuple[list[str], bool, bool]:
    if prog == "env":
        return _strip_env_wrapper(rest)
    if prog == "command":
        return _strip_command_wrapper(rest)
    if prog == "busybox":
        tail = rest[1:] if rest[:1] == ["--"] else rest
        return (tail, False, False) if tail and not tail[0].startswith("-") else ([], True, False)
    return _strip_flag_wrapper(prog, rest) if prog in _WRAPPER_SPECS else ([], False, True)


def unwrap_command(
    argv: list[str], *, windows: bool = False, stop_at: frozenset[str] = frozenset(),
) -> tuple[list[str], bool, bool]:
    """Strip wrappers (env, timeout, xargs, nohup, nice, busybox, command) and leading backslashes."""
    cur, wrapped = list(argv), False
    for _ in range(len(argv) + 16):
        if not cur:
            return list(argv), wrapped, True
        head, escaped = _strip_leading_backslash(cur[0], windows=windows)
        if escaped:
            wrapped, cur = True, [head, *cur[1:]]
        prog = os.path.basename(cur[0]) if not windows else cur[0]
        if prog in stop_at:
            return cur, wrapped, False
        nxt, unresolvable, keep_orig = _strip_one_wrapper(prog, cur[1:])
        if unresolvable:
            return cur, True, True
        if keep_orig:
            return cur, wrapped, False
        wrapped, cur = True, nxt
    return cur, True, True


def apply_command_guards(
    state: tuple[str, bool, str, str],
    cmd_info: tuple[str, list[str], bool, bool],
    *,
    unsandboxed: bool,
    interpreters: frozenset[str],
    stricter_fn: Callable[[str, str], str],
) -> tuple[Any, bool, str, str]:
    """Apply inline-code and wrapper fail-closed guards; clear grant on wrapped/inline asks."""
    decision, read_only, reason, grant = state
    base, eval_argv, wrapped, unresolvable = cmd_info
    if asks_inline_code(base, eval_argv, unsandboxed=unsandboxed, interpreters=interpreters):
        decision, read_only, grant = stricter_fn(decision, "ask"), False, ""
        reason = reason or "解释器直接执行内联代码，内容对规则不透明"
    if unresolvable:
        decision, read_only, grant = stricter_fn(decision, "ask"), False, ""
        reason = reason or "包装命令参数无法完整解析，需确认"
    if wrapped and decision == "ask":
        grant = ""
    return decision, read_only, reason, grant

#: Conservative deletion and write scan when tree-sitter fails to parse a command in sandbox mode.
_UNPARSED_DEL_RE = re.compile(
    r"(?:^|[\s;|&(`{<>])(?:[^\s;|&(`{<>]*/)?(?:rm|rmdir|unlink|truncate|shred|tee|cp|mv)\b"
    r"|(?:^|\s)-delete(?=\s|$)"
    r"|(?:^|[\s;|&(`{<>])(?:[^\s;|&(`{<>]*/)?git(?:\s+[^;|&()\n]+)?\s+(?:clean|reset)\b"
    r"|>"
)


def effective_default(default: str, *, unsandboxed: bool) -> str:
    """Sandboxed bash defaults to allow (Tier 2); unsandboxed keeps YAML defaults."""
    return default if unsandboxed else "allow"


_SHELL_ARG_OPTS = frozenset({"-o", "+o", "-O", "+O", "--rcfile", "--init-file"})
_PY_ARG_OPTS = frozenset({"-W", "-X"})


def _skips_inline_opt_arg(tok: str, *, is_shell: bool) -> bool:
    if is_shell:
        if tok in _SHELL_ARG_OPTS:
            return True
        return not tok.startswith("--") and tok[:1] in ("-", "+") and tok[-1:] in ("o", "O")
    return tok in _PY_ARG_OPTS


def asks_inline_code(
    base: str, argv: list[str], *, unsandboxed: bool, interpreters: frozenset[str],
) -> bool:
    """Whether inline -c / -e execution requires user confirmation for this interpreter."""
    if base not in (interpreters if unsandboxed else SHELL_INTERPRETERS):
        return False
    is_shell, i, n = base in SHELL_INTERPRETERS, 1, len(argv)
    while i < n:
        tok = argv[i]
        if tok == "--":
            break
        if tok in INLINE_CODE_FLAGS:
            return True
        if is_shell and tok.startswith("-") and not tok.startswith("--") and "c" in tok[1:]:
            return True
        if _skips_inline_opt_arg(tok, is_shell=is_shell):
            i += 2
        elif tok.startswith("-") or (is_shell and tok.startswith("+")):
            i += 1
        else:
            break
    return False


def unparsed_verdict(
    command: str, parsed: Any, types: tuple[type[Any], type[Any]], *, unsandboxed: bool, unparseable: str,
) -> Any | None:
    """Fail-closed verdict when parser is missing or has syntax errors (P1, P2)."""
    simple_cmd_cls, verdict_cls = types
    if parsed is None:
        return verdict_cls(
            "ask", "bash 命令解析器不可用（未安装 tree_sitter / tree_sitter_bash），无法逐条判定，本次需确认",
            (), False, False, False,
        )
    if not parsed.has_error:
        return None
    normalized = command.replace("'", "").replace('"', "").replace("\\", "")
    if unsandboxed or _UNPARSED_DEL_RE.search(normalized) or _UNPARSED_DEL_RE.search(command):
        return verdict_cls("ask", f"命令无法完整解析（{unparseable}），需确认", (), False, False, False)
    cmd = simple_cmd_cls(
        argv=(command,), decision="allow", rule_id="bash-unparsed-sandbox",
        read_only=False, network=False,
        justification="沙箱内未见删除或写入词的未完整解析命令按允许处理",
        reason="", redirects=(), grant="", always_ask=False,
    )
    return verdict_cls(
        decision="allow", reason=cmd.justification, commands=(cmd,),
        parsed=False, read_only=False, network=False,
    )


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


def _var_name(assign_node: Any) -> str:
    for child in assign_node.children:
        if child.type == "variable_name":
            return child.text.decode("utf-8", "replace")
    return ""


def _scope_end(node: Any) -> int:
    cur = node.parent
    while cur is not None:
        if cur.type in ("subshell", "program"):
            return int(cur.end_byte)
        cur = cur.parent
    return int(node.end_byte)


def _env_cmd_hits(argv: tuple[str, ...]) -> set[str]:
    """Collect semantic env vars set via `env [OPTS] VAR=val cmd` even under outer wrappers."""
    cur, _wrapped, err = unwrap_command(list(argv), stop_at=frozenset({"env"}))
    if err or not cur or os.path.basename(cur[0]) != "env":
        return set()
    hits: set[str] = set()
    i = 1
    while i < len(cur):
        tok = cur[i]
        if tok in _ENV_ARG_OPTS:
            i += 2
        elif tok == "--" or tok.startswith("-"):
            i += 1
        elif "=" not in tok:
            break
        else:
            name = tok.split("=", 1)[0]
            if name in SEMANTIC_ENV_PREFIXES:
                hits.add(name)
            i += 1
    return hits


def _collect_ast_env_hits(tree: Any) -> tuple[dict[int, set[str]], list[tuple[int, int, str]]]:
    cmd_hits: dict[int, set[str]] = {}
    scoped: list[tuple[int, int, str]] = []
    if tree is None:
        return cmd_hits, scoped
    stack = [tree]
    while stack:
        node = stack.pop()
        stack.extend(node.children)
        if node.type != "variable_assignment":
            continue
        name = _var_name(node)
        if name not in SEMANTIC_ENV_PREFIXES:
            continue
        parent = node.parent
        if parent is not None and parent.type == "command":
            cmd_hits.setdefault(int(parent.start_byte), set()).add(name)
        else:
            scoped.append((int(node.start_byte), _scope_end(node), name))
    return cmd_hits, scoped


def apply_env_prefixes(
    tree: Any,
    argvs: list[tuple[list[str], bool, int]],
    cmds: list[Any],
    stricter_fn: Callable[[str, str], str],
) -> list[Any]:
    """Force semantic-env assignments (e.g. LD_PRELOAD) to ask with empty grant (P3)."""
    cmd_hits, scoped = _collect_ast_env_hits(tree)
    out: list[Any] = []
    for cmd, (_argv, _unexp, start) in zip(cmds, argvs, strict=True):
        hits = set(cmd_hits.get(start, ()))
        hits.update(name for a_start, s_end, name in scoped if a_start <= start < s_end)
        hits.update(_env_cmd_hits(cmd.argv))
        if not hits or cmd.decision == "deny":
            out.append(cmd)
            continue
        names = ", ".join(sorted(hits))
        reason = cmd.reason or f"命令设置了影响执行语义的环境变量（{names}），需确认"
        out.append(replace(
            cmd,
            decision=stricter_fn(cmd.decision, "ask"),
            read_only=False,
            grant="",
            reason=reason,
        ))
    return out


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
    "register_toolpack.check",
})


def policy_for_profile(key: str, pol: Any, *, unsandboxed: bool) -> tuple[str, Any]:
    """Restore risk='high' on sandbox-downgraded Tier 2 tools/ops when unsandboxed (P8)."""
    if unsandboxed and pol is not None and key in _SANDBOX_ONLY_DOWNGRADES and pol.risk != "high":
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
