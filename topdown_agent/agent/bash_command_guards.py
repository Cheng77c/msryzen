"""Git, archive, and program-name bash guards."""
from __future__ import annotations

import os
import re
from collections.abc import Callable
from typing import Any

_WIN_EXTS = (".exe", ".cmd", ".bat", ".com")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")
_WIN_PATH_RE = re.compile(r"^(?:[A-Za-z]:[/\\]|\\\\)")

_GIT_DIR_OPTS = frozenset({"-C", "--git-dir", "--work-tree"})
_GIT_CFG_OPTS = frozenset({"-c", "--config-env"})
_GIT_OTHER_ARG_OPTS = frozenset({"--namespace", "--super-prefix"})
_GIT_NETWORK_SUBCMDS = frozenset({"clone", "fetch", "pull", "remote", "submodule"})
_GIT_CLONE_SAFE_BOOL = frozenset({
    "-q", "--quiet", "-v", "--verbose", "--recursive", "--recurse-submodules",
    "--bare", "--mirror", "--no-checkout", "--single-branch", "--no-tags",
})
_GIT_INIT_ARG_OPTS = frozenset({"--template", "-b", "--initial-branch", "--object-format", "--ref-format"})
_GIT_WT_ADD_ARG_OPTS = frozenset({"-b", "-B", "--reason"})
_GIT_SUBMOD_ARG_OPTS = frozenset({"-b", "--branch", "--name", "--reference", "--depth", "-j", "--jobs"})
_GIT_FP_SAFE_BOOL = frozenset({
    "--all", "--append", "--dry-run", "--force", "--prune", "--prune-tags",
    "--tags", "--no-tags", "--quiet", "--verbose", "--rebase", "--no-rebase",
    "--ff-only", "--no-ff", "--ff", "--autostash", "--no-autostash",
    "--no-recurse-submodules", "--set-upstream", "--unshallow", "--update-head-ok",
})
_GIT_FP_SAFE_SHORT = frozenset("qvfptnar")
_GIT_SAFE_WRITE_SUBCMDS = frozenset({
    "add", "commit", "switch", "checkout", "branch", "tag", "stash",
    "merge", "cherry-pick", "revert", "restore",
})
_GIT_SAFE_NETWORK_SUBCMDS = frozenset({"fetch", "pull", "clone"})

_TAR_SAFE_SHORT = frozenset("cxtruvzjJaZkpmOhS")
_TAR_SAFE_BOOL_LONG = frozenset({
    "--extract", "--get", "--list", "--create", "--append", "--update",
    "--verbose", "--gzip", "--gunzip", "--ungzip", "--bzip2", "--xz",
    "--zstd", "--lzma", "--lzip", "--lzop", "--auto-compress",
    "--keep-old-files", "--skip-old-files", "--overwrite", "--unlink-first",
    "--recursive-unlink", "--preserve-permissions", "--same-permissions",
    "--same-owner", "--no-same-owner", "--no-same-permissions",
    "--numeric-owner", "--wildcards", "--no-wildcards",
    "--anchored", "--no-anchored", "--ignore-case", "--no-ignore-case",
    "--force-local", "--dereference", "--hard-dereference",
    "--one-file-system", "--sparse", "--verify", "--totals", "--utc",
    "--recursion", "--no-recursion",
})
_TAR_SAFE_ARG_LONG = frozenset({"--file", "--directory", "--strip-components", "--exclude"})


def is_windows_program_path(token: str) -> bool:
    """Return True when *token* starts with a Windows drive or UNC prefix after unquoting."""
    unquoted = re.sub(r"['\"]", "", re.sub(r"^\$(?=['\"])", "", token))
    return bool(_WIN_PATH_RE.match(unquoted))


def _is_quoted_token(token: str) -> bool:
    if len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"'):
        return True
    return len(token) >= 3 and token[:2] in ("$'", '$"') and token[-1] == token[1]


def _merge_short_tail(segs: list[str]) -> str:
    if not segs:
        return ""
    idx, merged = len(segs) - 2, segs[-1]
    while idx >= 0 and len(segs[idx]) == 1:
        merged = segs[idx] + merged
        idx -= 1
    if len(segs) >= 2 and idx == len(segs) - 2 and len(merged) == 1:
        merged = segs[idx] + merged
    return merged


def _has_win_ext(seg: str) -> bool:
    low = seg.lower().rstrip(". ")
    for ext in _WIN_EXTS:
        if low.endswith(ext):
            stem = seg[: len(low) - len(ext)]
            return len(stem) > 1 or not stem.islower()
    return False


def _win_program_tail(token: str, unquoted: str) -> str:
    if _is_quoted_token(token):
        return re.split(r"[/\\]", unquoted)[-1]
    body = unquoted[2:]
    part = body.rsplit("/", 1)[-1]
    if "\\\\" in part:
        segs = [s for s in part.split("\\\\") if s]
        merge = segs and len(segs[-1]) == 1 and segs[-1].islower()
        return (_merge_short_tail(segs) if merge else (segs[-1] if segs else "")).replace("\\", "")
    if "/" in body:
        return part.replace("\\", "")
    segs = [s for s in part.split("\\") if s]
    return segs[-1] if segs and _has_win_ext(segs[-1]) else _merge_short_tail(segs)


def _ast_win_program_token(src: Any, token_fn: Callable[[Any], tuple[str, bool]]) -> str | None:
    parts: list[tuple[bool, str]] = []
    stack = [src]
    while stack:
        node = stack.pop()
        if node.type == "concatenation":
            stack.extend(reversed(node.children))
        elif node.type in ("raw_string", "string", "word", "number"):
            s, v = token_fn(node)
            if v:
                return None
            parts.append((node.type in ("raw_string", "string"), s))
        else:
            return None
    if not any(q for q, _ in parts) or not _WIN_PATH_RE.match("".join(s for _, s in parts)):
        return None
    return "".join(s.replace("\\", "/") if q else s for q, s in parts)


def win_ast_program_argv(
    srcs: list[Any],
    pairs: list[tuple[str, bool]],
    token_fn: Callable[[Any], tuple[str, bool]],
    windows: bool,
) -> list[str]:
    """Normalize quoted mixed-slash Windows paths only in command/wrapped-program positions."""
    argv = [s for s, _v in pairs]
    if not windows or not srcs:
        return argv
    from topdown_agent.agent.bash_wrappers import unwrap_command

    fixed: set[int] = set()
    idx = 0
    while 0 <= idx < len(argv) and idx < len(srcs) and idx not in fixed:
        fixed.add(idx)
        if (repl := _ast_win_program_token(srcs[idx], token_fn)) is not None:
            argv[idx] = repl
        eval_argv, wrapped, unres = unwrap_command(argv, windows=True)
        if not wrapped or unres or not eval_argv:
            break
        nxt = len(argv) - len(eval_argv)
        if nxt <= 0 or nxt >= len(argv) or argv[nxt:] != list(eval_argv):
            break
        idx = nxt
    return argv


def normalize_program(token: str, *, windows: bool = False) -> str:
    """Normalize an argv[0] token to its base program name (Windows-aware)."""
    if not token:
        return ""
    if not windows:
        return os.path.basename(re.sub(r"\\(.)", r"\1", token))
    unquoted = re.sub(r"['\"]", "", re.sub(r"^\$(?=['\"])", "", token))
    if _WIN_PATH_RE.match(unquoted):
        tail = _win_program_tail(token, unquoted)
    else:
        tail = unquoted.replace("\\", "").rsplit("/", 1)[-1]
    name = tail.lower().rstrip(". ")
    for ext in _WIN_EXTS:
        if name.endswith(ext):
            return name[: -len(ext)].rstrip(". ")
    return name


def _append_git_c(c_dirs: list[str], dir_paths: list[str], val: str) -> None:
    joined = os.path.join(c_dirs[-1], val) if c_dirs and not os.path.isabs(val) else val
    c_dirs.append(joined)
    dir_paths.append(joined)


def _step_git_global_opt(
    argv: list[str], i: int, dirs: tuple[list[str], list[str]], has_cfg: bool,
) -> tuple[int, bool, bool]:
    dir_paths, c_dirs = dirs
    tok = argv[i]
    if tok == "--":
        return len(argv), has_cfg, True
    if tok in _GIT_DIR_OPTS:
        if i + 1 < len(argv):
            val = argv[i + 1]
            if tok == "-C":
                _append_git_c(c_dirs, dir_paths, val)
            else:
                dir_paths.append(val)
        return i + 2, has_cfg, False
    if tok.startswith(("--git-dir=", "--work-tree=")):
        dir_paths.append(tok.split("=", 1)[1])
        return i + 1, has_cfg, False
    if tok.startswith("-C") and len(tok) > 2:
        _append_git_c(c_dirs, dir_paths, tok[2:])
        return i + 1, has_cfg, False
    if tok in _GIT_CFG_OPTS:
        return i + 2, True, False
    if tok == "--exec-path" or tok.startswith(("--config-env=", "--exec-path=", "-c")):
        return i + 1, True, False
    if tok in _GIT_OTHER_ARG_OPTS:
        return i + 2, has_cfg, False
    return (i + 1, has_cfg, False) if tok.startswith("-") else (i, has_cfg, True)


def git_subcommand(argv: list[str]) -> tuple[str | None, list[str], list[str], bool]:
    """Parse git global flags, returning (subcmd, rest, dir_paths, has_config_flag)."""
    dir_paths: list[str] = []
    c_dirs: list[str] = []
    has_cfg, i, n = False, 1, len(argv)
    while i < n:
        i, has_cfg, stop = _step_git_global_opt(argv, i, (dir_paths, c_dirs), has_cfg)
        if stop:
            break
    if i >= n:
        return None, [], dir_paths, has_cfg
    return argv[i], argv[i + 1 :], dir_paths, has_cfg


def is_git_push(argv: list[str]) -> bool:
    """Return True when git invokes `push`, even after global options (`-C`, `-c`, `--git-dir`)."""
    return git_subcommand(argv)[0] == "push"


def is_git_network(argv: list[str]) -> bool:
    """Return True when git invokes a network subcommand, even after global options."""
    return git_subcommand(argv)[0] in _GIT_NETWORK_SUBCMDS


def is_git_destructive(argv: list[str]) -> bool:
    """Return True when git invokes irreversible working-tree destruction (`clean` or `reset --hard`)."""
    subcmd, rest, _dirs, _cfg = git_subcommand(argv)
    if subcmd == "clean":
        return True
    if subcmd != "reset":
        return False
    before_dd = rest[: rest.index("--")] if "--" in rest else rest
    return "--hard" in before_dd


def _scan_git_positional(
    rest: list[str], arg_opts: frozenset[str], *, capture_sep_git: bool = False,
) -> tuple[list[str], list[str]]:
    dirs: list[str] = []
    pos: list[str] = []
    i, n = 0, len(rest)
    while i < n:
        tok = rest[i]
        if tok == "--":
            pos.extend(rest[i + 1 :])
            break
        if capture_sep_git and tok == "--separate-git-dir" and i + 1 < n:
            dirs.append(rest[i + 1])
            i += 2
        elif capture_sep_git and tok.startswith("--separate-git-dir="):
            dirs.append(tok.split("=", 1)[1])
            i += 1
        elif tok in arg_opts:
            i += 2
        elif tok.startswith("-"):
            i += 1
        else:
            pos.append(tok)
            i += 1
    return dirs, pos


def _step_git_clone_opt(rest: list[str], i: int, dirs: list[str]) -> tuple[int, bool]:
    tok = rest[i]
    if tok in _GIT_CLONE_SAFE_BOOL or (len(tok) > 1 and not tok.startswith("--") and set(tok[1:]) <= {"q", "v"}):
        return i + 1, False
    if tok in ("--depth", "--branch", "-b"):
        if i + 1 >= len(rest) or rest[i + 1].startswith("-"):
            return i + 1, True
        if tok == "--depth" and not rest[i + 1].isdigit():
            return i + 2, True
        return i + 2, False
    if tok == "--separate-git-dir" and i + 1 < len(rest):
        dirs.append(rest[i + 1])
        return i + 2, True
    if tok.startswith("--separate-git-dir="):
        dirs.append(tok.split("=", 1)[1])
        return i + 1, True
    return i + 1, True


def _git_clone_targets(rest: list[str]) -> tuple[list[str], bool]:
    dirs: list[str] = []
    pos: list[str] = []
    unsafe, i, n = False, 0, len(rest)
    while i < n:
        tok = rest[i]
        if tok == "--":
            pos.extend(rest[i + 1 :])
            break
        if tok.startswith("-"):
            i, flag_unsafe = _step_git_clone_opt(rest, i, dirs)
            unsafe = unsafe or flag_unsafe
        else:
            pos.append(tok)
            i += 1
    if len(pos) >= 2:
        dirs.append(pos[1])
    return dirs, unsafe


def _git_archive_targets(rest: list[str]) -> tuple[list[str], bool]:
    targets: list[str] = []
    unsafe, i, n = False, 0, len(rest)
    while i < n:
        tok = rest[i]
        if tok == "--":
            break
        if tok == "--exec":
            unsafe, i = True, i + 2
        elif tok.startswith("--exec="):
            unsafe, i = True, i + 1
        elif tok in ("-o", "--output") and i + 1 < n:
            targets.append(rest[i + 1])
            i += 2
        elif tok.startswith("--output="):
            targets.append(tok.split("=", 1)[1])
            i += 1
        elif tok.startswith("-o") and len(tok) > 2:
            targets.append(tok[2:])
            i += 1
        else:
            i += 1
    return targets, unsafe


def _git_worktree_targets(rest: list[str]) -> list[str]:
    if not rest:
        return []
    action, tail = rest[0], rest[1:]
    if action == "add":
        _dirs, pos = _scan_git_positional(tail, _GIT_WT_ADD_ARG_OPTS)
        return [pos[0]] if pos else []
    if action == "move":
        _dirs, pos = _scan_git_positional(tail, frozenset())
        return pos[:2]
    if action in ("remove", "lock", "unlock", "repair"):
        _dirs, pos = _scan_git_positional(tail, frozenset({"--reason"}))
        return pos[:1]
    return []


def _git_submodule_targets(rest: list[str]) -> tuple[list[str], bool]:
    _dirs, pos = _scan_git_positional(rest, _GIT_SUBMOD_ARG_OPTS)
    if not pos:
        return [], False
    if pos[0] == "foreach":
        return [], True
    if pos[0] == "add":
        return ([pos[2]] if len(pos) >= 3 else []), False
    return pos[1:], False


def _step_git_fp_opt(before_dd: list[str], i: int) -> tuple[int, bool]:
    tok = before_dd[i]
    if tok in _GIT_FP_SAFE_BOOL or tok in (
        "--recurse-submodules", "--recurse-submodules=yes",
        "--recurse-submodules=no", "--recurse-submodules=on-demand",
    ):
        return i + 1, False
    if tok in ("--depth", "-j", "--jobs"):
        ok = i + 1 < len(before_dd) and before_dd[i + 1].isdigit()
        return i + 2, not ok
    if tok.startswith(("--depth=", "--jobs=")):
        return i + 1, not tok.split("=", 1)[1].isdigit()
    if not tok.startswith("--") and len(tok) > 1:
        if tok.startswith("-j") and len(tok) > 2 and tok[2:].isdigit():
            return i + 1, False
        return i + 1, not (set(tok[1:]) <= _GIT_FP_SAFE_SHORT)
    return i + 1, True


def _git_fetch_pull_unsafe(rest: list[str]) -> bool:
    before_dd = rest[: rest.index("--")] if "--" in rest else rest
    i = 0
    while i < len(before_dd):
        if not before_dd[i].startswith("-"):
            i += 1
            continue
        i, bad = _step_git_fp_opt(before_dd, i)
        if bad:
            return True
    return False


def _git_subcommand_targets(subcmd: str | None, rest: list[str]) -> tuple[list[str], bool]:
    if subcmd == "clone":
        return _git_clone_targets(rest)
    if subcmd in ("fetch", "pull"):
        return [], _git_fetch_pull_unsafe(rest)
    if subcmd == "init":
        dirs, pos = _scan_git_positional(rest, _GIT_INIT_ARG_OPTS, capture_sep_git=True)
        return ([*dirs, pos[0]] if pos else dirs), False
    if subcmd == "worktree":
        return _git_worktree_targets(rest), False
    if subcmd == "archive":
        return _git_archive_targets(rest)
    if subcmd == "submodule":
        return _git_submodule_targets(rest)
    return [], False


def git_boundary_targets(argv: list[str]) -> tuple[list[str], bool]:
    """Return (workspace_checked_targets, has_unsafe_config_or_exec) for a git command."""
    subcmd, rest, dir_paths, has_cfg = git_subcommand(argv)
    sub_targets, sub_unsafe = _git_subcommand_targets(subcmd, rest)
    return [*dir_paths, *sub_targets], (has_cfg or sub_unsafe)


def git_allows_auto_relax(
    argv: list[str],
    workspace_root: str | None = None,
    *,
    cwd: Any | None = None,
    where_fn: Callable[[str, str, Any | None], str] | None = None,
) -> bool:
    """Return True only for allowlisted local write/network git subcommands inside *workspace_root*."""
    subcmd, rest, dir_paths, has_unsafe = git_subcommand(argv)
    if has_unsafe or subcmd is None:
        return False
    if subcmd in _GIT_SAFE_WRITE_SUBCMDS:
        sub_targets, sub_unsafe = [], False
    elif subcmd in _GIT_SAFE_NETWORK_SUBCMDS:
        sub_targets, sub_unsafe = _git_subcommand_targets(subcmd, rest)
    else:
        return False
    if sub_unsafe:
        return False
    targets = [*dir_paths, *sub_targets]
    if workspace_root and (cwd is not None or targets):
        if where_fn is None:
            from topdown_agent.agent import bash_rules

            where_fn = bash_rules._where
        if cwd and where_fn(".", workspace_root, cwd) != "in":
            return False
        if any(where_fn(path, workspace_root, cwd) != "in" for path in targets):
            return False
    return True


def git_read_has_output_or_unsafe(argv: list[str], *, unsandboxed: bool = False) -> bool:
    """Return True when a git-read command carries output/ext-diff flags or global unsafe flags."""
    subcmd, rest, _dirs, has_unsafe = git_subcommand(argv)
    if has_unsafe or subcmd is None:
        return has_unsafe
    before_dd = rest[: rest.index("--")] if "--" in rest else rest
    for tok in before_dd:
        head = tok.split("=", 1)[0]
        if head == "--ou" or head.startswith("--out"):
            return True
        if tok == "-o" or (tok.startswith("-o") and not tok.startswith("--")):
            return True
        if unsandboxed and head in ("--ext-diff", "--textconv"):
            return True
    return False


def _is_remote_colon_spec(tok: str) -> bool:
    return ":" in tok and not _WIN_DRIVE_RE.match(tok)


def _short_file_flag_is_remote(tok: str, letters: str, next_tok: str | None) -> bool:
    if not tok.startswith("-") or tok.startswith("--"):
        return False
    for j, ch in enumerate(tok[1:], 1):
        if ch in letters:
            rest = tok[j + 1 :].lstrip("=")
            if rest:
                return _is_remote_colon_spec(rest)
            return next_tok is not None and _is_remote_colon_spec(next_tok)
    return False


def _step_tar_old_style(chars: str, rest: list[str], force_local: bool) -> tuple[int, bool]:
    arg_off = 0
    for ch in chars:
        if ch == "f":
            val = rest[arg_off] if arg_off < len(rest) else None
            arg_off += 1
            if not force_local and val is not None and _is_remote_colon_spec(val):
                return 1 + arg_off, True
        elif ch == "C":
            arg_off += 1
        elif ch not in _TAR_SAFE_SHORT:
            return 1, True
    return 1 + arg_off, False


def _step_tar_short(chars: str, next_tok: str | None, force_local: bool) -> tuple[int, bool]:
    for j, ch in enumerate(chars):
        if ch == "f":
            val = chars[j + 1 :].lstrip("=") if j + 1 < len(chars) else next_tok
            bad = not force_local and val is not None and _is_remote_colon_spec(val)
            return (1 if j + 1 < len(chars) else 2), bad
        if ch == "C":
            return (1 if j + 1 < len(chars) else 2), False
        if ch not in _TAR_SAFE_SHORT:
            return 1, True
    return 1, False


def _step_tar_long(before_dd: list[str], i: int, force_local: bool) -> tuple[int, bool]:
    tok = before_dd[i]
    if "=" not in tok and tok in _TAR_SAFE_BOOL_LONG:
        return i + 1, False
    head = tok.split("=", 1)[0]
    if head not in _TAR_SAFE_ARG_LONG:
        return i + 1, True
    if "=" in tok:
        val, step = tok.split("=", 1)[1], 1
    elif i + 1 < len(before_dd):
        val, step = before_dd[i + 1], 2
    else:
        return i + 1, True
    if head == "--file" and not force_local and _is_remote_colon_spec(val):
        return i + step, True
    if head == "--strip-components" and not val.isdigit():
        return i + step, True
    return i + step, False


def _tar_has_dangerous_flags(before_dd: list[str], args: list[str]) -> bool:
    force_local = "--force-local" in before_dd
    i = 0
    if before_dd and not before_dd[0].startswith("-") and before_dd[0] != "-":
        step, bad = _step_tar_old_style(before_dd[0], before_dd[1:], force_local)
        if bad:
            return True
        i = step
    while i < len(before_dd):
        tok = before_dd[i]
        if tok.startswith("--"):
            i, bad = _step_tar_long(before_dd, i, force_local)
        elif tok.startswith("-") and len(tok) > 1:
            nxt = before_dd[i + 1] if i + 1 < len(before_dd) else None
            step, bad = _step_tar_short(tok[1:], nxt, force_local)
            i += step
        else:
            bad = not force_local and _is_remote_colon_spec(tok)
            i += 1
        if bad:
            return True
    if not force_local and "--" in args:
        tail = args[args.index("--") + 1 :]
        return any(not tok.startswith("-") and _is_remote_colon_spec(tok) for tok in tail)
    return False


def _cpio_has_dangerous_flags(before_dd: list[str], args: list[str]) -> bool:
    force_local = "--force-local" in before_dd
    for idx, tok in enumerate(before_dd):
        head = tok.split("=", 1)[0]
        if head == "--rsh-command":
            return True
        if force_local:
            continue
        nxt = before_dd[idx + 1] if idx + 1 < len(before_dd) else None
        if head == "--file" and "=" in tok and _is_remote_colon_spec(tok.split("=", 1)[1]):
            return True
        if tok == "--file" and nxt is not None and _is_remote_colon_spec(nxt):
            return True
        if _short_file_flag_is_remote(tok, "FIO", nxt):
            return True
    if not force_local:
        return any(not tok.startswith("-") and _is_remote_colon_spec(tok) for tok in args)
    return False


def archive_has_dangerous_flags(argv: list[str], *, windows: bool = False) -> bool:
    """Return True when an archive command uses external-command hooks or remote host targets."""
    if not argv:
        return False
    base = normalize_program(argv[0], windows=windows)
    args = argv[1:]
    before_dd = args[: args.index("--")] if "--" in args else args
    if base == "tar":
        return _tar_has_dangerous_flags(before_dd, args)
    if base in ("zip", "unzip"):
        return any(tok == "-TT" or tok == "--unzip-command" or tok.startswith("--unzip-command=") for tok in before_dd)
    if base == "cpio":
        return _cpio_has_dangerous_flags(before_dd, args)
    return False
