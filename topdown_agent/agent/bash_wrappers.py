"""Shell wrapper unwrapping, inline-code guards, and semantic-env helpers."""
from __future__ import annotations

import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from topdown_agent.agent.bash_command_guards import (
    archive_has_dangerous_flags,
    git_allows_auto_relax,
    git_boundary_targets,
    git_read_has_output_or_unsafe,
    git_subcommand,
    is_git_destructive,
    is_git_network,
    is_git_push,
    is_windows_program_path,
    normalize_program,
    win_ast_program_argv,
)

__all__ = [
    "AUTO_RELAXED_BASH_RULES",
    "INLINE_CODE_FLAGS",
    "MAX_INLINE_SHELL_DEPTH",
    "RECURSIVE_SHELLS",
    "SEMANTIC_ENV_PREFIXES",
    "SHELL_INTERPRETERS",
    "InlineShellContext",
    "InlineShellState",
    "apply_env_prefixes",
    "archive_has_dangerous_flags",
    "asks_inline_code",
    "effective_default",
    "evaluate_inline_shell",
    "extract_shell_inline_script",
    "finalize_command_guards",
    "git_allows_auto_relax",
    "git_subcommand",
    "inline_shell_script_candidates",
    "is_git_destructive",
    "is_git_network",
    "is_git_push",
    "normalize_program", "win_ast_program_argv",
    "unparsed_verdict",
    "unwrap_command",
    "uses_xargs_wrapper",
]

#: Shell interpreters whose inline -c / -e execution stays guarded.
SHELL_INTERPRETERS = frozenset({"sh", "bash", "zsh", "ksh", "dash", "csh", "tcsh", "fish", "ash"})

#: POSIX/bash-compatible shells whose inline -c script is evaluated recursively.
RECURSIVE_SHELLS = frozenset({"bash", "sh", "zsh", "dash"})

#: Maximum recursion depth for nested inline shell evaluation (`bash -c "bash -c ..."`).
MAX_INLINE_SHELL_DEPTH = 3

#: Non-destructive YAML ask rules relaxed to allow inside workspace in auto mode.
AUTO_RELAXED_BASH_RULES = frozenset({
    "git-write", "git-network", "permission-change", "archive", "sed-in-place", "cli-in-place",
})

#: Rules that goal mode never auto-approves; preferred when choosing representative inner rule_id.
_USER_DECIDED_RULES = frozenset({
    "rm", "rmdir-truncate", "find-destructive", "git-destructive",
    "permission-change", "git-write", "sed-in-place", "cli-in-place",
})

_SHELL_SAFE_BOOL_FLAGS = frozenset("euxlifnvpshBCHPabmrt")
_SHELL_SAFE_LONG_OPTS = frozenset({"--norc", "--noprofile", "--login"})
_DYNAMIC_PROG_RE = re.compile(r"[$`*?\[{]")

#: Interpreter flags that pass an inline program string rather than a script path.
INLINE_CODE_FLAGS = frozenset({"-c", "-e", "-E", "--eval", "--command"})

#: Environment variables that alter loader, module lookup, command search, or shell semantics.
SEMANTIC_ENV_PREFIXES = frozenset({"LD_PRELOAD", "LD_LIBRARY_PATH", "PATH", "PYTHONPATH", "BASH_ENV", "ENV", "IFS"})

_ENV_NOARG = frozenset({"-i", "--ignore-environment", "-0", "--null", "-v", "--debug", "--list-signal-handling", "-"})
_ENV_LONG_PREFIXES = ("--unset=", "--argv0=", "--block-signal", "--default-signal", "--ignore-signal")

# prog: (noarg_flags, arg_flags, attached_prefixes, skip_positional, allow_empty)
_WRAPPER_SPECS: dict[str, tuple[frozenset[str], frozenset[str], tuple[str, ...], int, bool]] = {
    "xargs": (
        frozenset({"-0", "--null", "-p", "--interactive", "-r", "--no-run-if-empty", "-t", "--verbose",
                   "-x", "--exit", "--no-exit", "-o", "--open-tty", "--show-limits", "--replace"}),
        frozenset({"-a", "--arg-file", "-d", "--delimiter", "-E", "-I", "-L", "-n", "-P", "-s",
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
    if not tok or (windows and is_windows_program_path(tok)):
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
        prog = normalize_program(cur[0], windows=windows)
        if prog in stop_at:
            return cur, wrapped, False
        nxt, unresolvable, keep_orig = _strip_one_wrapper(prog, cur[1:])
        if unresolvable:
            return cur, True, True
        if keep_orig:
            return cur, wrapped, False
        wrapped, cur = True, nxt
    return cur, True, True


def uses_xargs_wrapper(argv: list[str], *, windows: bool = False) -> bool:
    """Return True when *argv* runs its target command through `xargs`."""
    cur, _wrapped, err = unwrap_command(argv, windows=windows, stop_at=frozenset({"xargs"}))
    return not err and bool(cur) and normalize_program(cur[0], windows=windows) == "xargs"


@dataclass(frozen=True)
class InlineShellState:
    decision: str
    read_only: bool
    reason: str
    grant: str
    rule_id: str
    network: bool
    always_ask: bool


@dataclass(frozen=True)
class InlineShellContext:
    eval_fn: Callable[..., Any]
    stricter_fn: Callable[[str, str], str]
    workspace_root: str | None
    subagent_draft_dir: Any | None
    cwd: Any | None
    mode: str
    depth: int
    exps: tuple[bool, ...] | None
    unexpanded: bool
    where_fn: Callable[[str, str, Any | None], str] | None = None


def _step_shell_flag(argv: list[str], i: int, saw_c: bool) -> tuple[int, bool, bool, bool]:
    tok = argv[i]
    if tok in ("-o", "+o", "-O", "+O"):
        return (i, saw_c, True, True) if i + 1 >= len(argv) else (i + 2, saw_c, False, False)
    if tok == "--command":
        return i + 1, True, False, False
    if tok in _SHELL_SAFE_LONG_OPTS:
        return i + 1, saw_c, False, False
    if tok.startswith("+") and not tok.startswith("++") and len(tok) > 1:
        return i + 1, saw_c, not (set(tok[1:]) <= _SHELL_SAFE_BOOL_FLAGS), False
    if tok.startswith("--") or not tok.startswith("-") or len(tok) == 1:
        return i + 1, saw_c, tok.startswith("--"), not tok.startswith("--")
    letters = tok[1:]
    if "c" in letters:
        bad = not (set(letters) - {"c"} <= _SHELL_SAFE_BOOL_FLAGS)
        return i + 1, True, bad, bad
    return i + 1, saw_c, not (set(letters) <= _SHELL_SAFE_BOOL_FLAGS), False


def _scan_shell_opts(argv: list[str]) -> tuple[int, bool, bool]:
    i, saw_c = 1, False
    while i < len(argv):
        if argv[i] == "--":
            return i + 1, saw_c, False
        nxt, saw_c, opaque, stop = _step_shell_flag(argv, i, saw_c)
        if opaque or stop:
            return (nxt if opaque else i), saw_c, opaque
        i = nxt
    return i, saw_c, False


def _has_remaining_shell_c(tokens: list[str]) -> bool:
    return any(t == "--command" or (t.startswith("-") and not t.startswith("--") and "c" in t[1:]) for t in tokens)


def extract_shell_inline_script(
    base: str,
    argv: list[str],
    *,
    exps: tuple[bool, ...] | None = None,
    unexpanded: bool = False,
) -> tuple[str, bool] | None:
    """Extract (script, opaque_or_expanded) for recursive shell -c calls, or None if not -c."""
    if base not in RECURSIVE_SHELLS:
        return None
    i, saw_c, opaque = _scan_shell_opts(argv)
    if opaque:
        return ("", True) if (saw_c or _has_remaining_shell_c(argv[i:])) else None
    if not saw_c:
        return None
    n = len(argv)
    if i >= n:
        return "", True
    script = argv[i]
    expanded = bool(exps[len(exps) - n + i]) if exps is not None and len(exps) >= n else unexpanded
    if "$'" in script or '$"' in script:
        return script, True
    return script, expanded


def inline_shell_script_candidates(
    base: str,
    argv: list[str],
    *,
    exps: tuple[bool, ...] | None = None,
    unexpanded: bool = False,
) -> tuple[tuple[str, ...], bool] | None:
    """Return (candidate_scripts, opaque_or_expanded) for `bash/sh/zsh/dash -c`, or None."""
    extracted = extract_shell_inline_script(base, argv, exps=exps, unexpanded=unexpanded)
    if extracted is None:
        return None
    script, opaque = extracted
    if not script.strip():
        return (), True
    cands = [script]
    if "\\" in script:
        dq = re.sub(r'\\([$"\\`\n])', lambda m: "" if m.group(1) == "\n" else m.group(1), script)
        un = re.sub(r"\\(.)", r"\1", script)
        for alt in (dq, un):
            if alt.strip() and alt not in cands:
                cands.append(alt)
    return tuple(cands), opaque


def _strictest_inner_cmd(commands: tuple[Any, ...]) -> Any | None:
    rank = {"allow": 0, "ask": 1, "deny": 2}
    return max(
        commands, key=lambda c: (rank.get(c.decision, 0), 1 if c.rule_id in _USER_DECIDED_RULES else 0),
    ) if commands else None


def _state_priority(state: InlineShellState) -> tuple[int, int]:
    rank = {"allow": 0, "ask": 1, "deny": 2}
    return rank.get(state.decision, 0), 1 if state.rule_id in _USER_DECIDED_RULES else 0


def _eval_inline_script_once(
    script: str, opaque: bool, state: InlineShellState, ctx: InlineShellContext,
) -> InlineShellState:
    inner = ctx.eval_fn(
        script, workspace_root=ctx.workspace_root, subagent_draft_dir=ctx.subagent_draft_dir,
        mode=ctx.mode, _depth=ctx.depth + 1, _initial_cwd=ctx.cwd,
    )
    network = state.network or bool(inner.network)
    always_ask = state.always_ask or any(c.always_ask for c in inner.commands)
    strictest = _strictest_inner_cmd(inner.commands)
    inner_rule = strictest.rule_id if strictest is not None else state.rule_id
    if inner.decision == "deny":
        return replace(
            state, decision="deny", read_only=False, grant="",
            reason=inner.reason or state.reason, rule_id=inner_rule, network=network, always_ask=always_ask,
        )
    if opaque or not inner.parsed or not inner.commands or inner.decision != "allow":
        reason = inner.reason if (inner.decision != "allow" or not inner.parsed) else (
            "内联 shell 命令含运行时展开或启动脚本，无法静态确认，需确认"
        )
        rule_id = inner_rule if (strictest is not None and strictest.decision != "allow") else state.rule_id
        return replace(
            state, decision=ctx.stricter_fn(state.decision, "ask"), read_only=False, grant="",
            reason=state.reason or reason, rule_id=rule_id, network=network, always_ask=always_ask,
        )
    if ctx.mode == "auto":
        return replace(state, read_only=False, network=network, always_ask=always_ask)
    return replace(
        state, decision=ctx.stricter_fn(state.decision, "ask"), read_only=False, grant="",
        reason=state.reason or "解释器直接执行内联代码，内容对规则不透明", network=network, always_ask=always_ask,
    )


def evaluate_inline_shell(
    base: str,
    eval_argv: list[str],
    state: InlineShellState,
    ctx: InlineShellContext,
) -> InlineShellState | None:
    """Recursively evaluate inline `bash/sh/zsh/dash -c` scripts with bounded depth."""
    extracted = inline_shell_script_candidates(base, eval_argv, exps=ctx.exps, unexpanded=ctx.unexpanded)
    if extracted is None:
        return None
    cands, opaque = extracted
    if ctx.depth >= MAX_INLINE_SHELL_DEPTH:
        return replace(
            state, decision=ctx.stricter_fn(state.decision, "ask"), read_only=False, grant="",
            reason=state.reason or "嵌套内联 shell 超过最大检查深度，需确认",
        )
    if not cands:
        return replace(
            state, decision=ctx.stricter_fn(state.decision, "ask"), read_only=False, grant="",
            reason=state.reason or "内联 shell 命令无法静态确定，需确认",
        )
    best = _eval_inline_script_once(cands[0], opaque, state, ctx)
    for alt in cands[1:]:
        alt_res = _eval_inline_script_once(alt, opaque, state, ctx)
        chosen = alt_res if _state_priority(alt_res) > _state_priority(best) else best
        best = replace(
            chosen, network=best.network or alt_res.network, always_ask=best.always_ask or alt_res.always_ask,
        )
    return best


def _git_boundary_guard(
    state: InlineShellState, eval_argv: list[str], ctx: InlineShellContext, *, unsandboxed: bool,
) -> tuple[InlineShellState, bool]:
    if state.rule_id not in ("git-write", "git-network"):
        return state, False
    targets, unsafe = git_boundary_targets(eval_argv)
    if unsafe:
        return state, True
    if ctx.workspace_root and ctx.where_fn is not None:
        for path in targets:
            loc = ctx.where_fn(path, ctx.workspace_root, ctx.cwd)
            if loc == "out":
                dec = "ask" if unsandboxed else "deny"
                msg = (f"{path} is outside the workspace; git may only write inside the workspace"
                       if dec == "deny" else f"git 目标路径 {path} 不在 workspace 内，需确认")
                return replace(state, decision=ctx.stricter_fn(state.decision, dec), read_only=False, reason=msg), True
            if loc == "unsure":
                msg = f"git 目标路径 {path} 取决于无法静态确定的 cd，需确认"
                upd = replace(state, decision=ctx.stricter_fn(state.decision, "ask"), read_only=False, reason=msg)
                return upd, True
    return state, False


def _asks_dynamic_or_alias(base: str, eval_argv: list[str], ctx: InlineShellContext) -> bool:
    if not eval_argv:
        return False
    if eval_argv[0] not in ("[", "[[") and _DYNAMIC_PROG_RE.search(eval_argv[0]):
        return True
    if base == "alias" and (ctx.depth > 0 or any("=" in a for a in eval_argv[1:])):
        return True
    return (
        ctx.depth > 0 and ctx.exps is not None
        and len(ctx.exps) >= len(eval_argv) and bool(ctx.exps[-len(eval_argv)])
    )


def finalize_command_guards(
    state: InlineShellState,
    cmd_info: tuple[str, list[str], bool, bool],
    ctx: InlineShellContext,
    *,
    unsandboxed: bool,
    interpreters: frozenset[str],
    operand_flags: tuple[bool, bool, bool, bool],
) -> InlineShellState:
    """Apply auto-mode rule relaxation, nested dynamic-name guard, inline shell evaluation, and wrapper guards."""
    base, eval_argv, wrapped, unresolvable = cmd_info
    has_boundary_issue, has_ws_operands, has_ws_root, via_xargs = operand_flags
    state, git_blocked = _git_boundary_guard(state, eval_argv, ctx, unsandboxed=unsandboxed)
    if state.rule_id in ("git-write", "git-network") and not git_blocked:
        git_blocked = not git_allows_auto_relax(
            eval_argv, ctx.workspace_root, cwd=ctx.cwd, where_fn=ctx.where_fn,
        )
    archive_blocked = state.rule_id == "archive" and archive_has_dangerous_flags([base, *eval_argv[1:]])
    draft_chmod = state.rule_id == "permission-change" and ctx.subagent_draft_dir is not None
    if (ctx.mode == "auto" and state.rule_id in AUTO_RELAXED_BASH_RULES
            and not (draft_chmod or via_xargs or git_blocked or archive_blocked)
            and state.decision == "ask" and not has_boundary_issue
            and not (ctx.unexpanded and has_ws_operands and not has_ws_root)):
        state = replace(state, decision="allow")
    if state.rule_id == "git-read" and git_read_has_output_or_unsafe(eval_argv, unsandboxed=unsandboxed):
        state = replace(
            state, decision=ctx.stricter_fn(state.decision, "ask"), read_only=False, grant="",
            reason=state.reason or "只读 git 命令包含写输出参数，需确认",
        )
    if via_xargs and (unsandboxed or base == "find"):
        xargs_reason = (
            "xargs 可向 find 注入 -delete / -exec 等动作参数，需确认"
            if base == "find"
            else "非沙箱模式下 xargs 可向后续命令注入任意参数或路径，需确认"
        )
        state = replace(
            state, decision=ctx.stricter_fn(state.decision, "ask"), read_only=False, grant="",
            reason=state.reason or xargs_reason,
        )
    if _asks_dynamic_or_alias(base, eval_argv, ctx):
        state = replace(
            state, decision=ctx.stricter_fn(state.decision, "ask"), read_only=False, grant="",
            reason=state.reason or "命令名或别名在运行时解析，需确认",
        )
    inline_res = evaluate_inline_shell(base, eval_argv, state, ctx)
    if inline_res is not None:
        state = inline_res
    elif asks_inline_code(base, eval_argv, unsandboxed=unsandboxed, interpreters=interpreters):
        state = replace(
            state, decision=ctx.stricter_fn(state.decision, "ask"), read_only=False, grant="",
            reason=state.reason or "解释器直接执行内联代码，内容对规则不透明",
        )
    if unresolvable:
        state = replace(
            state, decision=ctx.stricter_fn(state.decision, "ask"), read_only=False, grant="",
            reason=state.reason or "包装命令参数无法完整解析，需确认",
        )
    if wrapped and state.decision == "ask":
        state = replace(state, grant="")
    return state


#: Conservative deletion and write scan when tree-sitter fails to parse a command in sandbox mode.
_UNPARSED_DEL_RE = re.compile(
    r"(?:^|[\s;|&(`{<>])(?:[^\s;|&(`{<>]*/)?(?:rm|rmdir|unlink|truncate|shred|tee|cp|mv)\b"
    r"|(?:^|\s)-delete(?=\s|$)"
    r"|(?:^|[\s;|&(`{<>])(?:[^\s;|&(`{<>]*/)?git(?:\s+[^;|&()\n]+)?\s+(?:clean|reset)\b"
    r"|>"
)


def effective_default(default: str, *, unsandboxed: bool, mode: str = "interactive") -> str:
    """Sandboxed or auto-mode bash defaults to allow; unsandboxed interactive keeps YAML defaults."""
    return default if (unsandboxed and mode != "auto") else "allow"


_SCRIPT_EXTS = (".py", ".pl", ".rb", ".js", ".mjs", ".cjs", ".ts", ".r", ".jl")
_INTERP_NOARG_LONG = frozenset({
    "--help", "--version", "--verbose", "--quiet", "--silent", "--isolated",
    "--vanilla", "--no-save", "--no-restore", "--slave", "--no-warnings",
    "--no-deprecation", "--frozen-modules", "--jit", "--mjit",
    "--no-echo", "--no-environ", "--no-site-file", "--no-init-file", "--restore", "--save",
})
# prog -> (inline_short, inline_long, arg_short, attached_short, arg_long, stop_short)
_INLINE_INTERP_SPECS: dict[
    str, tuple[frozenset[str], frozenset[str], frozenset[str], frozenset[str], frozenset[str], frozenset[str]]
] = {
    "python": (frozenset("ci"), frozenset({"--command"}), frozenset("WX"), frozenset(), frozenset(), frozenset("m")),
    "perl": (frozenset("deEmM"), frozenset({"--eval"}), frozenset("I"), frozenset(), frozenset(), frozenset()),
    "ruby": (frozenset("e"), frozenset({"--eval"}), frozenset("rICE"), frozenset(),
             frozenset({"--require", "--encoding", "--external-encoding", "--internal-encoding"}), frozenset()),
    "node": (frozenset("eip"), frozenset({"--eval", "--print"}), frozenset("rC"), frozenset(),
             frozenset({"--require", "--import", "--loader", "--experimental-loader", "--conditions",
                        "--env-file", "--env-file-if-exists", "--input-type"}), frozenset()),
    "r": (frozenset("e"), frozenset({"--eval"}), frozenset("fg"), frozenset(),
          frozenset({"--file", "--gui", "--encoding", "--default-packages"}), frozenset()),
    "rscript": (frozenset("e"), frozenset({"--eval"}), frozenset(), frozenset(),
                frozenset({"--default-packages"}), frozenset()),
    "julia": (frozenset("ieE"), frozenset({"--eval", "--print"}), frozenset("LJtpC"), frozenset(),
              frozenset({"--load", "--sysimage", "--threads", "--procs", "--cpu-target", "--optimize"}), frozenset()),
}


def _scan_short_inline_cluster(
    tok: str,
    inline_short: frozenset[str],
    arg_short: frozenset[str],
    attached_short: frozenset[str],
    stop_short: frozenset[str],
) -> str:
    for j, ch in enumerate(tok[1:], 1):
        if ch in inline_short:
            return "inline"
        if ch in stop_short:
            return "stop"
        if ch in attached_short or ch == ":":
            return "ok"
        if ch in arg_short:
            return "skip_next" if j == len(tok) - 1 else "ok"
    return "ok"


def _asks_shell_inline_code(argv: list[str]) -> bool:
    i, saw_c, opaque = _scan_shell_opts(argv)
    return saw_c or (opaque and _has_remaining_shell_c(argv[i:]))


def _is_script_token(tok: str) -> bool:
    return tok.lower().endswith(_SCRIPT_EXTS) or "/" in tok or "\\" in tok


def _step_non_shell_long(
    argv: list[str], i: int, inline_long: frozenset[str], arg_long: frozenset[str], seen_unknown: bool,
) -> tuple[int, bool, bool]:
    tok = argv[i]
    head = tok.split("=", 1)[0]
    if head in inline_long or head == "--interactive":
        return i, seen_unknown, True
    if "=" in tok or head in _INTERP_NOARG_LONG:
        return i + 1, seen_unknown, False
    if head in arg_long:
        skip = i + 1 < len(argv) and not argv[i + 1].startswith("-")
        return i + (2 if skip else 1), seen_unknown, False
    return i + 1, True, False


def _asks_non_shell_inline_code(
    spec: tuple[frozenset[str], frozenset[str], frozenset[str], frozenset[str], frozenset[str], frozenset[str]],
    argv: list[str],
    *,
    require_script: bool = False,
) -> bool:
    inline_short, inline_long, arg_short, attached_short, arg_long, stop_short = spec
    seen_unknown_long, i, n = False, 1, len(argv)
    while i < n:
        tok = argv[i]
        if tok == "--" or (tok == "-" and not seen_unknown_long):
            if require_script and tok == "--" and i + 1 < n and _is_script_token(argv[i + 1]):
                return False
            return require_script
        if tok.startswith("--"):
            i, seen_unknown_long, hit = _step_non_shell_long(argv, i, inline_long, arg_long, seen_unknown_long)
            if hit:
                return True
            continue
        if not tok.startswith("-") or tok == "-":
            if not seen_unknown_long and _is_script_token(tok):
                return False
            i += 1
            continue
        status = _scan_short_inline_cluster(tok, inline_short, arg_short, attached_short, stop_short)
        if status == "inline":
            return True
        if status == "stop":
            return False
        skip = status == "skip_next" and i + 1 < n and not argv[i + 1].startswith("-")
        i += 2 if skip else 1
    return require_script


def asks_inline_code(
    base: str, argv: list[str], *, unsandboxed: bool, interpreters: frozenset[str],
) -> bool:
    """Whether inline -c / -e execution requires user confirmation for this interpreter."""
    prog = base.lower()
    allowed = {x.lower() for x in interpreters} if unsandboxed else SHELL_INTERPRETERS
    if prog not in allowed and not (unsandboxed and prog.startswith("python") and "python" in allowed):
        return False
    if prog in SHELL_INTERPRETERS:
        return True if unsandboxed else _asks_shell_inline_code(argv)
    if prog == "r":
        return True
    spec = _INLINE_INTERP_SPECS.get("python" if prog.startswith("python") else prog)
    return _asks_non_shell_inline_code(spec, argv, require_script=unsandboxed) if spec is not None else False


def unparsed_verdict(
    command: str, parsed: Any, types: tuple[type[Any], type[Any]], *, unsandboxed: bool, unparseable: str,
) -> Any | None:
    """Fail-closed verdict when parser is missing or has syntax errors."""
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


def _env_short_hits(tok: str) -> tuple[bool, int]:
    for j, ch in enumerate(tok[1:], 1):
        if ch == "S":
            return True, 1
        if ch in ("u", "C"):
            return False, (1 if j + 1 < len(tok) else 2)
    return False, 1


def _scan_one_env(cur: list[str], hits: set[str]) -> tuple[int, bool]:
    i, n, opts_done = 1, len(cur), False
    while i < n:
        tok = cur[i]
        if not opts_done and tok == "--":
            opts_done, i = True, i + 1
            continue
        if not opts_done and (tok in ("-S", "--split-string") or tok.startswith("--split-string=")):
            return i, True
        if not opts_done and tok.startswith("--"):
            i += 2 if tok in ("--unset", "--chdir", "--argv0") else 1
            continue
        if not opts_done and tok.startswith("-") and len(tok) > 1:
            split_hit, step = _env_short_hits(tok)
            if split_hit:
                return i, True
            i += step
            continue
        if not opts_done and tok == "-":
            i += 1
            continue
        opts_done = True
        if "=" not in tok or tok.startswith("="):
            return i, False
        name = tok.split("=", 1)[0]
        if name in SEMANTIC_ENV_PREFIXES:
            hits.add(name)
        i += 1
    return n, False


def _env_cmd_hits(argv: tuple[str, ...]) -> set[str]:
    """Collect semantic env vars (or `-S`) across nested `env` invocations even under wrappers."""
    from topdown_agent.agent import bash_rules

    is_win = bash_rules._windows()
    cur: list[str] = list(argv)
    hits: set[str] = set()
    while cur:
        cur, _wrapped, err = unwrap_command(cur, windows=is_win, stop_at=frozenset({"env"}))
        if err or not cur or normalize_program(cur[0], windows=is_win) != "env":
            break
        nxt_idx, split_hit = _scan_one_env(cur, hits)
        if split_hit:
            hits.add("-S")
            break
        cur = cur[nxt_idx:]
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
    """Force semantic-env assignments (e.g. LD_PRELOAD) to ask with empty grant."""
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
