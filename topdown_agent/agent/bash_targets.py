"""Resolve literal write targets without changing the shell rule verdict."""
from __future__ import annotations

import asyncio
import getopt
import glob
import itertools
import os
import re
import stat
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from topdown_agent.agent import bash_rules, bash_targets_operands, inplace_guard
from topdown_agent.agent.bash_targets_operands import _SORT_FLAGS, _TRANSFER_FLAGS
from topdown_agent.agent.bash_targets_operands import normalize_options as _normalize_options
from topdown_agent.path_bounds import str_within
from topdown_agent.workspace.ledger import customer_overwrite, record_file_write
from topdown_agent.workspace.paths import PathResolutionError, resolve_host

_WRITE_COMMANDS = frozenset({"cp", "mv", "install", "ln", "tee", "sort", *inplace_guard.ALL_INPLACE_PROGS})
_FOOTER_OK = "[Command succeeded with exit code 0]"


@dataclass(frozen=True)
class TargetReport:
    targets: tuple[Path, ...]
    uncertain: bool = False
    hint: str | None = None


def _unescape(raw: str) -> tuple[str, str, bool, bool]:
    lit: list[str] = []
    pat: list[str] = []
    has_glob = False
    has_dynamic = raw.startswith("~")
    i = 0
    while i < len(raw):
        ch = raw[i]
        if ch == "\\" and i + 1 < len(raw):
            nxt = raw[i + 1]
            lit.append(nxt)
            pat.append(glob.escape(nxt))
            i += 2
            continue
        if ch in "*?[":
            has_glob = True
        elif ch in "$`":
            has_dynamic = True
        lit.append(ch)
        pat.append(ch)
        i += 1
    return "".join(lit), "".join(pat), has_glob, has_dynamic


def _base_dir(cwd: bash_rules._Cwd | None, root: Path) -> Path | None:
    if cwd is None:
        return root
    if not cwd.known or len(cwd.paths) != 1:
        return None
    base = next(iter(cwd.paths))
    return Path(base) if base is not None else None


def _rel_hint(path: Path, root: Path) -> str:
    norm_root = os.path.normpath(os.path.abspath(os.fspath(root)))
    norm_path = os.path.normpath(os.path.abspath(os.fspath(path)))
    if str_within(norm_root, norm_path):
        return Path(os.path.relpath(norm_path, norm_root)).as_posix()
    return "."


def _literal_path(raw: str, cwd: bash_rules._Cwd | None, root: Path) -> Path | None:
    lit, _pat, has_glob, has_dynamic = _unescape(raw)
    if not lit or lit in bash_rules._NULL_SINKS or has_glob or has_dynamic or "{" in lit:
        return None
    path = Path(lit)
    if path.is_absolute():
        return path
    base = _base_dir(cwd, root)
    return base / path if base is not None else None


def _expand_item(item: str, base: Path) -> tuple[list[Path], bool]:
    lit, pat, has_glob, has_dynamic = _unescape(item)
    if has_dynamic or not lit or "{" in lit:
        return [], True
    if has_glob:
        full_pat = pat if Path(lit).is_absolute() else os.path.join(base, pat)
        matches = sorted(itertools.islice(glob.iglob(full_pat), bash_rules._GLOB_RESULTS + 1))
        if not matches or len(matches) > bash_rules._GLOB_RESULTS:
            return [], True
        resolved = [Path(match) for match in matches]
        if any(
            path.name in ("", ".", "..") or match.endswith(("/.", "/.."))
            for path, match in zip(resolved, matches, strict=True)
        ):
            return [], True
        return resolved, False
    if lit in (".", "..") or lit.endswith(("/.", "/..")):
        return [], True
    return [Path(lit) if Path(lit).is_absolute() else base / lit], False


def _expand_operands(operands: list[str], cwd: bash_rules._Cwd | None, root: Path) -> tuple[list[Path], bool]:
    base = _base_dir(cwd, root)
    if base is None:
        return [], True
    out: list[Path] = []
    for raw in operands:
        items = bash_rules._braces(raw) if "{" in raw and "," in raw else [raw]
        if len(items) >= 64:
            return [], True
        for item in items:
            expanded, uncertain = _expand_item(item, base)
            if uncertain:
                return [], True
            out.extend(expanded)
    return out, False


def _strip_getopt_wrapper(rest: list[str], short: str, long: list[str]) -> tuple[list[str], dict[str, str], bool]:
    try:
        flags, tail = getopt.getopt(rest, short, long)
    except getopt.GetoptError:
        return [], {}, True
    return tail, dict(flags), False


def _env_needs_next(tok: str) -> bool:
    if tok.startswith("--"):
        flag, sep, _ = tok.partition("=")
        return not sep and flag in ("--unset", "--chdir", "--split-string", "--argv0")
    return len(tok) >= 2 and tok[-1] in "uCS" and not any(ch in "uCS=" for ch in tok[1:-1])


def _slice_env_prefix(rest: list[str]) -> tuple[list[str], list[str], bool]:
    env_tokens: list[str] = []
    i = 0
    while i < len(rest):
        tok = rest[i]
        if tok == "--":
            return env_tokens, rest[i + 1:], False
        if not tok.startswith("-"):
            return env_tokens, rest[i:], False
        env_tokens.append("-i" if tok == "-" else tok)
        if _env_needs_next(tok):
            if i + 1 >= len(rest):
                return [], [], True
            env_tokens.append(rest[i + 1])
            i += 2
            continue
        i += 1
    return env_tokens, [], False


def _strip_env(
    rest: list[str], cwd: bash_rules._Cwd | None, root: Path, *, split_short_eq: bool = True,
) -> tuple[list[str], bash_rules._Cwd | None, bool]:
    short, long = "i0vu:C:S:", ["ignore-environment", "null", "debug", "list-signal-handling",
                                 "unset=", "chdir=", "split-string=", "argv0=",
                                 "block-signal", "default-signal", "ignore-signal"]
    env_tokens, tail, split_err = _slice_env_prefix(rest)
    if split_err:
        return [], cwd, True
    try:
        flags, extra = getopt.getopt(
            _normalize_options(env_tokens, short, split_short_eq=split_short_eq), short, long,
        )
    except getopt.GetoptError:
        return [], cwd, True
    if extra:
        return [], cwd, True
    opts = dict(flags)
    if {"-S", "--split-string"} & opts.keys():
        return [], cwd, True
    chdirs = [val for opt, val in flags if opt in ("-C", "--chdir")]
    if len(chdirs) > 1:
        # Fail closed on repeated -C/--chdir instead of accumulating directories.
        cwd = bash_rules._CWD_UNKNOWN
    elif chdirs:
        base = _base_dir(cwd, root)
        cur = cwd or bash_rules._Cwd(frozenset({str(root)}))
        cwd = bash_rules._cd(cur, chdirs[0], str(root)) if base else bash_rules._CWD_UNKNOWN
    idx = 0
    while idx < len(tail) and "=" in tail[idx] and not tail[idx].startswith("="):
        idx += 1
    return tail[idx:], cwd, False


def _strip_nice(rest: list[str]) -> tuple[list[str], bool]:
    i = 0
    while i < len(rest):
        tok = rest[i]
        if tok == "--":
            return rest[i + 1:], False
        if tok in ("-n", "--adjustment"):
            if i + 1 >= len(rest):
                return [], True
            i += 2
        elif tok.startswith("--adjustment=") or re.match(r"^-\d+$", tok):
            i += 1
        elif tok.startswith("-"):
            return [], True
        else:
            return rest[i:], False
    return [], False


def _strip_xargs(rest: list[str]) -> tuple[list[str], bool]:
    i = 0
    arg_flags = {
        "-a", "--arg-file", "-d", "--delimiter", "-E", "-I", "--replace", "-L", "-n", "-P", "-s",
        "--max-args", "--max-procs", "--max-chars", "--max-lines", "--process-slot-var",
    }
    noarg_flags = {
        "-0", "--null", "-p", "--interactive", "-r", "--no-run-if-empty", "-t", "--verbose",
        "-x", "--exit", "--no-exit", "-o", "--open-tty", "--show-limits",
    }
    opt_eq = (
        "--arg-file=", "--delimiter=", "--eof=", "--replace=", "--max-lines=",
        "--max-args=", "--max-procs=", "--max-chars=", "--process-slot-var=",
    )
    while i < len(rest):
        tok = rest[i]
        if tok == "--":
            return rest[i + 1:], False
        if tok in noarg_flags or tok.startswith(opt_eq) or tok.startswith(("-e", "-i", "-l")):
            i += 1
        elif tok in arg_flags:
            if i + 1 >= len(rest):
                return [], True
            i += 2
        elif tok.startswith("-"):
            return [], True
        else:
            return rest[i:], False
    return [], False


_GETOPT_WRAPPERS: dict[str, tuple[str, list[str], frozenset[str]]] = {
    "exec": ("cla:", [], frozenset()),
    "time": ("p", [], frozenset()),
    "stdbuf": ("i:o:e:", ["input=", "output=", "error="], frozenset()),
    "setsid": ("cfw", ["ctty", "fork", "wait"], frozenset()),
    "command": ("pvV", [], frozenset({"-v", "-V"})),
}


def _strip_timeout(rest: list[str]) -> tuple[list[str], bool]:
    tail, _opts, err = _strip_getopt_wrapper(
        rest, "k:s:v", ["preserve-status", "foreground", "kill-after=", "signal=", "verbose"],
    )
    if err or len(tail) < 2:
        return [], err
    return tail[1:], False


def _strip_plain_wrapper(prog: str, rest: list[str]) -> tuple[bool, list[str], bool]:
    if prog in ("nohup", "builtin"):
        return True, (rest[1:] if rest[:1] == ["--"] else rest), False
    if prog == "nice":
        inner, err = _strip_nice(rest)
        return True, inner, err
    if prog == "timeout":
        inner, err = _strip_timeout(rest)
        return True, inner, err
    spec = _GETOPT_WRAPPERS.get(prog)
    if spec is None:
        return False, [], False
    inner, opts, err = _strip_getopt_wrapper(rest, spec[0], spec[1])
    if err or (spec[2] & opts.keys()):
        return True, [], err
    return True, inner, False


def _strip_one_wrapper(
    prog: str, rest: list[str], cwd: bash_rules._Cwd | None, root: Path, via_xargs: bool,
    *, split_short_eq: bool = True,
) -> tuple[bool, list[str], bash_rules._Cwd | None, bool, bool]:
    if prog == "env":
        inner, next_cwd, err = _strip_env(rest, cwd, root, split_short_eq=split_short_eq)
        return True, ([] if err else inner), next_cwd, via_xargs, err
    if prog == "xargs":
        inner, err = _strip_xargs(rest)
        return True, ([] if err else inner), cwd, True, err
    matched, inner, err = _strip_plain_wrapper(prog, rest)
    return matched, inner, cwd, via_xargs, err


def _strip_wrappers(
    argv: list[str], cwd: bash_rules._Cwd | None, root: Path, *, split_short_eq: bool = True,
) -> tuple[list[str], bash_rules._Cwd | None, bool, bool]:
    inner, via_xargs = list(argv), False
    while inner:
        matched, nxt, cwd, via_xargs, err = _strip_one_wrapper(
            Path(inner[0]).name, inner[1:], cwd, root, via_xargs, split_short_eq=split_short_eq,
        )
        if not matched:
            return inner, cwd, via_xargs, False
        if err:
            return [], cwd, via_xargs, True
        inner = nxt
    return [], cwd, via_xargs, False


def _transfer_sources(
    destination: Path, operands: list[str], cwd: bash_rules._Cwd | None, root: Path, parents: bool,
) -> tuple[list[Path], bool, str | None]:
    sources, uncertain = _expand_operands(operands, cwd, root)
    if uncertain:
        return [], True, _rel_hint(destination, root)
    base = _base_dir(cwd, root)
    if parents and base is not None:
        norm_base = os.path.normpath(os.path.abspath(os.fspath(base)))
        rels = []
        for src in sources:
            norm_src = os.path.normpath(os.path.abspath(os.fspath(src)))
            if norm_src != norm_base and str_within(norm_base, norm_src):
                rels.append(os.path.relpath(norm_src, norm_base))
            else:
                rels.append(Path(norm_src).as_posix().lstrip("/"))
        return [destination / rel for rel in rels], False, None
    return [destination / src.name for src in sources], False, None


def _merge_target_outcomes(
    first: tuple[list[Path], bool, str | None],
    second: tuple[list[Path], bool, str | None],
) -> tuple[list[Path], bool, str | None]:
    paths, uncertain, hint = first
    raw_paths, raw_uncertain, raw_hint = second
    return list(dict.fromkeys([*paths, *raw_paths])), uncertain or raw_uncertain, hint or raw_hint


def _eval_with_short_eq_variants(
    args: list[str],
    short: str,
    eval_fn: Callable[[list[str]], tuple[list[Path], bool, str | None]],
) -> tuple[list[Path], bool, str | None]:
    split_args = _normalize_options(args, short, split_short_eq=True)
    raw_args = _normalize_options(args, short, split_short_eq=False)
    first = eval_fn(split_args)
    if raw_args == split_args:
        return first
    return _merge_target_outcomes(first, eval_fn(raw_args))


def _transfer_dest_raw(options: dict[str, str], operands: list[str]) -> tuple[str | None, bool]:
    for key in ("-t", "--target-directory"):
        if key in options:
            return options[key], True
    if len(operands) < 2:
        return None, False
    return operands.pop(), False


def _transfer_targets_once(
    name: str, norm_args: list[str], cwd: bash_rules._Cwd | None, root: Path,
) -> tuple[list[Path], bool, str | None]:
    short, long = _TRANSFER_FLAGS[name]
    try:
        flags, operands = getopt.gnu_getopt(norm_args, short, [*long, "target-directory=", "no-target-directory"])
    except getopt.GetoptError:
        return [], True, "."
    options = dict(flags)
    if ({"--help", "--version"} & options.keys()) or (name == "install" and {"-d", "--directory"} & options.keys()):
        return [], False, None
    dest_raw, from_flag = _transfer_dest_raw(options, operands)
    if dest_raw is None:
        return [], False, None
    destination = _literal_path(dest_raw, cwd, root)
    if destination is None:
        return [], True, "."
    if {"-T", "--no-target-directory"} & options.keys():
        return [destination], False, None
    if not from_flag:
        try:
            if not destination.is_dir():
                return [destination], False, None
        except OSError:
            return [], True, _rel_hint(destination, root)
    return _transfer_sources(destination, operands, cwd, root, "--parents" in options)


def _transfer_targets(
    name: str, args: list[str], cwd: bash_rules._Cwd | None, root: Path,
) -> tuple[list[Path], bool, str | None]:
    return _eval_with_short_eq_variants(
        args, _TRANSFER_FLAGS[name][0], lambda norm: _transfer_targets_once(name, norm, cwd, root),
    )


def _tee_targets(args: list[str], cwd: bash_rules._Cwd | None, root: Path) -> tuple[list[Path], bool, str | None]:
    try:
        flags, operands = getopt.gnu_getopt(
            _normalize_options(args, "aip"), "aip", ["append", "help", "ignore-interrupts", "output-error", "version"],
        )
    except getopt.GetoptError:
        return [], True, "."
    if {"--help", "--version"} & dict(flags).keys():
        return [], False, None
    expanded, uncertain = _expand_operands(operands, cwd, root)
    return ([], True, ".") if uncertain else (expanded, False, None)


def _sort_targets_once(
    norm_args: list[str], cwd: bash_rules._Cwd | None, root: Path,
) -> tuple[list[Path], bool, str | None]:
    try:
        flags, _ = getopt.gnu_getopt(norm_args, *_SORT_FLAGS)
    except getopt.GetoptError:
        return [], True, "."
    if {"--help", "--version"} & dict(flags).keys():
        return [], False, None
    outputs = [val for opt, val in flags if opt in ("-o", "--output")]
    if not outputs:
        return [], False, None
    paths: list[Path] = []
    for raw in outputs:
        path = _literal_path(raw, cwd, root)
        if path is None:
            if _unescape(raw)[0] not in bash_rules._NULL_SINKS:
                return [], True, "."
            continue
        paths.append(path)
    return paths, False, None


def _sort_targets(args: list[str], cwd: bash_rules._Cwd | None, root: Path) -> tuple[list[Path], bool, str | None]:
    return _eval_with_short_eq_variants(args, _SORT_FLAGS[0], lambda norm: _sort_targets_once(norm, cwd, root))


def _operand_targets_once(
    argv: list[str],
    stripped: tuple[list[str], bash_rules._Cwd | None, bool, bool],
    root: Path,
    exps: Any = None,
) -> tuple[list[Path], bool, str | None]:
    inner, eff_cwd, via_xargs, wrap_err = stripped
    if wrap_err:
        if any(Path(tok).name in _WRITE_COMMANDS for tok in argv):
            return [], True, "."
        return [], False, None
    if not inner:
        return [], False, None
    name = Path(inner[0]).name
    if name in _TRANSFER_FLAGS:
        paths, uncertain, hint = _transfer_targets(name, inner[1:], eff_cwd, root)
    elif name == "tee":
        paths, uncertain, hint = _tee_targets(inner[1:], eff_cwd, root)
    elif name == "sort":
        paths, uncertain, hint = _sort_targets(inner[1:], eff_cwd, root)
    elif name in inplace_guard.ALL_INPLACE_PROGS:
        paths, uncertain, hint = inplace_guard.cli_targets(name, inner[1:], (eff_cwd, root), _expand_operands, exps)
    else:
        return [], False, None
    if via_xargs and (name in {"cp", "mv", "install", "ln", "tee"} or uncertain):
        return paths, True, hint or "."
    return paths, uncertain, hint


def _operand_targets(
    argv: list[str], cwd: bash_rules._Cwd | None, root: Path, exps: Any = None,
) -> tuple[list[Path], bool, str | None]:
    split_res = _strip_wrappers(argv, cwd, root, split_short_eq=True)
    raw_res = _strip_wrappers(argv, cwd, root, split_short_eq=False)
    first = _operand_targets_once(argv, split_res, root, exps)
    if raw_res == split_res:
        return first
    return _merge_target_outcomes(first, _operand_targets_once(argv, raw_res, root, exps))


def analyze_write_targets(command: str, root: Path) -> TargetReport:
    """Extract literal/expanded write targets and report when a target cannot be resolved."""
    parsed = bash_rules.parse_write_targets(command)
    if parsed is None and "<<" in command:
        closed = bash_rules._close_heredocs(command)
        parsed = bash_rules.parse_write_targets(closed) if closed is not None else None
    if parsed is None:
        return TargetReport((), False, None)
    command_cwds, redirect_cwds = bash_rules._track_cwd(parsed, command, str(root))
    paths: list[Path] = []
    uncertain = False
    hint: str | None = None
    for (raw, pos), (expanded, _prefix) in zip(parsed.redirects, parsed.redirect_meta, strict=True):
        if expanded:
            continue
        path = _literal_path(raw, redirect_cwds.get(pos), root)
        if path is not None:
            paths.append(path)
        elif _unescape(raw)[0] not in bash_rules._NULL_SINKS and _unescape(raw)[2]:
            uncertain, hint = True, hint or "."
    for argv, _expanded, pos in parsed.argvs:
        cmd_paths, cmd_uncertain, cmd_hint = _operand_targets(argv, command_cwds.get(pos), root, parsed.exps.get(pos))
        paths.extend(cmd_paths)
        if cmd_uncertain:
            uncertain = True
            hint = hint or cmd_hint
    return TargetReport(tuple(dict.fromkeys(paths)), uncertain, hint)


def write_targets(command: str, root: Path) -> tuple[Path, ...]:
    """Extract paths whose shell operands and current directory are statically known."""
    return analyze_write_targets(command, root).targets


def overwrite_target(command: str, workspace_root: str, thread_id: str | None) -> str | None:
    """Return the first customer path (or fallback hint) a shell command may overwrite."""
    try:
        root = resolve_host(Path(workspace_root))
    except PathResolutionError:
        return "."
    report = analyze_write_targets(command, root)
    for target in report.targets:
        try:
            relative = customer_overwrite(root, target, thread_id)
        except PathResolutionError:
            relative = os.path.relpath(target, root)
        if relative is not None:
            return relative
    return (report.hint or ".") if report.uncertain else None


@dataclass(frozen=True)
class ShellTarget:
    path: Path
    prior: tuple[int, int, int, int, int] | None


def _identity(path: Path) -> tuple[int, int, int, int, int] | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if stat.S_ISREG(info.st_mode):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
    return None


def snapshot_shell_targets(command: str, root: Path) -> list[ShellTarget]:
    """Capture destination metadata for the write ledger before executing the shell."""
    targets = []
    for path in write_targets(command, root):
        try:
            prior = _identity(resolve_host(path))
        except (OSError, PathResolutionError):
            continue
        targets.append(ShellTarget(path, prior))
    return targets


def record_shell_writes(root: Path, thread_id: str, targets: list[ShellTarget]) -> None:
    """Record materialized shell outputs after successful execution."""
    for observed in targets:
        try:
            target = resolve_host(observed.path)
            current = _identity(target)
        except (OSError, PathResolutionError):
            continue
        # A branch can be skipped even when the enclosing shell returns success.
        if current is not None and current != observed.prior:
            record_file_write(root, thread_id, target, "bash")


async def run_with_ledger(
    run_fn: Callable[..., Awaitable[str]],
    probe_fn: Callable[[str], str],
    commands: str,
    root: Path,
    thread_id: Any,
    timeout_s: int,
) -> str:
    """Snapshot expected write targets, run the shell command, and record completed writes."""
    targets = await asyncio.to_thread(snapshot_shell_targets, commands, root) if thread_id else []
    out = await run_fn(
        probe_fn(commands), workspace=str(root), timeout_s=timeout_s,
        **({"thread_id": str(thread_id)} if thread_id else {}),
    )
    if targets and not (out.startswith('{"') and out.endswith("}")) and out.rstrip().endswith(_FOOTER_OK):
        await asyncio.to_thread(record_shell_writes, root, str(thread_id), targets)
    return out


def tar_archive_outputs(args: list[str]) -> tuple[str, ...]:
    """Extract archive file operand candidates from tar/jar flags (`--file=`, `-f=`, `-cf/abs`)."""
    return bash_targets_operands.tar_archive_outputs(args)


def archive_short_flags(base: str, args: list[str]) -> str:
    """Extract short flag letters from archive command args without reading attached filenames."""
    return bash_targets_operands.archive_short_flags(base, args)


def classify_workspace_operands(
    rule_id: str,
    argv: list[str],
    ws_ctx: tuple[str, Any | None, Callable[[str, str, Any | None], str]],
    *,
    tier4_inbounds_fn: Callable[[str, str], bool],
    inline_flags: frozenset[str],
    unsandboxed: bool,
) -> list[tuple[str, str]]:
    """Classify operands relative to workspace, splitting option values and file refs."""
    return bash_targets_operands.classify_workspace_operands(
        rule_id, argv, ws_ctx,
        tier4_inbounds_fn=tier4_inbounds_fn,
        inline_flags=inline_flags,
        unsandboxed=unsandboxed,
    )
