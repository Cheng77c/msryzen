"""CLI in-place rule guards, terminal write checks, and bounded customer-file diff tracking."""
from __future__ import annotations

import json
import os
import re
import shlex
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from topdown_agent.agent import approval_tiers
from topdown_agent.service import bounded_walk
from topdown_agent.workspace import layout, ledger
from topdown_agent.workspace.paths import PathResolutionError, resolve_host

CLI_INPLACE_RULE_ID = "cli-in-place"
ALL_INPLACE_PROGS = frozenset({"perl", "ruby", "awk", "gawk", "sed", "gsed"})
SNAPSHOT_MAX_ENTRIES = 5_000
SNAPSHOT_MAX_SECONDS = 2.0
DETECT_MAX_SECONDS = 2.0

_PYTHON_FAMILY_RE = re.compile(r"^(?:i?python|pypy)\d*(?:\.\d+)*$")
_SCRIPT_INTERPRETERS = frozenset({
    "python", "python2", "python3", "ipython", "ipython2", "ipython3", "pypy", "pypy2", "pypy3",
    "perl", "ruby", "irb", "node", "nodejs", "rscript", "julia", "php", "lua", "luajit",
    "tclsh", "bash", "sh", "zsh", "dash", "ksh", "csh", "tcsh", "fish",
})
_INTERACTIVE_INTERPRETERS = frozenset({
    "ipython", "ipython2", "ipython3", "pypy", "pypy2", "pypy3", "rscript", "sqlite3",
    "duckdb", "psql", "mysql", "mariadb", "node", "nodejs", "julia", "irb", "lua", "luajit", "tclsh",
})
_MAX_REPORT_PATHS = 5
_INTERP_WORDS_RE = re.compile(
    r"(?<![\w.-])(?:(?:i?python|pypy)\d*(?:\.\d+)*|perl|ruby|irb|nodejs?|Rscript|R|julia"
    r"|php|luajit|lua|tclsh|bash|zsh|dash|ksh|csh|tcsh|sh)\b"
)
_PERL_C_CHARS = frozenset("0123456789IOioDSALEa")
_PERL_D_CHARS = frozenset("0123456789psltocPXDSfrTCuUHmRvqMByh")
_VALID_ATTACHED_CHARS = {"C": _PERL_C_CHARS, "D": _PERL_D_CHARS}
_AWK_INCLUDE_RE = re.compile(r"(?<![A-Za-z0-9_])@include(?![A-Za-z0-9_])")
_AWK_QUOTED_ARG_RE = re.compile(r'\s*"((?:[^"\\]|\\.)*)"')

_AWK_NOARG_SHORT = frozenset("bcCghIMNnOPrsStV")
_AWK_OPTARG_SHORT = frozenset("dDLop")
_AWK_PROG_SHORT = frozenset("feE")
_AWK_VAL_SHORT = frozenset("Fvl")
_AWK_NOARG_LONG = frozenset({
    "--characters-as-bytes", "--traditional", "--copyright", "--gen-pot", "--help", "--trace", "--bignum",
    "--use-lc-numeric", "--non-decimal-data", "--optimize", "--posix", "--re-interval", "--no-optimize",
    "--sandbox", "--lint-old", "--version",
})
_AWK_OPTARG_LONG = frozenset({"--dump-variables", "--debug", "--lint", "--pretty-print", "--profile"})
_AWK_PROG_LONG = frozenset({"--file", "--source", "--exec"})
_AWK_VAL_LONG = frozenset({"--field-separator", "--assign", "--load", "--include"})
_AWK_W_NOARG = frozenset({"interactive", "compat", "copyleft", "usage", "dump", "posix_space"})
_SED_SCRIPT_FLAGS = frozenset({"-e", "-f", "--expression", "--file"})
_CREATED_FILES_LOCK = threading.Lock()
_SESSION_CREATED_FILES: dict[tuple[str, str], set[str]] = {}


@dataclass(frozen=True)
class _InterpSpec:
    noarg_short: frozenset[str]
    attached_short: frozenset[str]
    reqarg_short: frozenset[str]
    inline_short: frozenset[str]
    noarg_long: frozenset[str]
    optarg_long: frozenset[str]
    reqarg_long: frozenset[str]
    tracks_chdir: bool = False


_PERL_SPEC = _InterpSpec(
    noarg_short=frozenset("acfghnpsStTuUvwWX"), attached_short=frozenset("0CdDFlimMVx"),
    reqarg_short=frozenset("eEI"), inline_short=frozenset("eE"),
    noarg_long=frozenset({"--help", "--version"}), optarg_long=frozenset(), reqarg_long=frozenset(),
)
_RUBY_SPEC = _InterpSpec(
    noarg_short=frozenset("acdhlnpsSvw"), attached_short=frozenset("0FiWx"),
    reqarg_short=frozenset("CeEIr"), inline_short=frozenset("e"),
    noarg_long=frozenset({
        "--jit", "--mjit", "--copyright", "--verbose", "--version", "--help", "--debug",
        "--mjit-warnings", "--mjit-wait",
    }),
    optarg_long=frozenset({"--mjit-debug"}),
    reqarg_long=frozenset({
        "--encoding", "--external-encoding", "--internal-encoding", "--dump", "--enable", "--disable",
        "--backtrace-limit", "--mjit-save-temps", "--mjit-verbose", "--mjit-max-cache", "--mjit-call-threshold",
    }),
    tracks_chdir=True,
)


@dataclass(frozen=True)
class CustomerSnapshot:
    """Bounded lstat inventory of pre-existing workspace files taken before execution."""
    ws_root: Path
    files: dict[str, tuple[int, int, int, int, int, int]]
    incomplete: bool = False


@dataclass(frozen=True)
class CustomerChangeReport:
    """Customer files modified or deleted during a single interpreter invocation."""
    changed: tuple[str, ...] = ()
    deleted: tuple[str, ...] = ()
    incomplete: bool = False


def _is_dynamic_arg(val: str | None) -> bool:
    return bool(val) and ("$" in val or "`" in val)


def _consume_long_flag(
    tok: str, args: list[str], idx: int, *,
    noarg: frozenset[str], optarg: frozenset[str], reqarg: frozenset[str],
) -> tuple[str, str | None, bool, int]:
    name, has_eq, eq_val = tok.partition("=")
    if name in noarg and not has_eq:
        return name, None, False, idx + 1
    if name in optarg:
        return name, (eq_val if has_eq else None), False, idx + 1
    if name in reqarg:
        if has_eq:
            return name, eq_val, False, idx + 1
        if idx + 1 < len(args):
            return name, args[idx + 1], False, idx + 2
        return name, None, True, idx + 1
    return name, None, True, idx + 1


def _consume_sed_short(flags: str, args: list[str], idx: int) -> tuple[bool, bool, int]:
    in_place, has_script = False, False
    for pos, ch in enumerate(flags):
        if ch == "i":
            return True, has_script, idx + 1
        if ch in ("e", "f"):
            has_script = True
            next_i = idx + 2 if pos == len(flags) - 1 and idx + 1 < len(args) else idx + 1
            return in_place, has_script, next_i
    return in_place, has_script, idx + 1


def _sed_inplace_operands(args: list[str]) -> list[str]:
    in_place, has_script, operands, i, stop = False, False, [], 0, False
    while i < len(args):
        tok = args[i]
        if not stop and tok == "--":
            stop, i = True, i + 1
        elif not stop and tok.startswith("-") and tok != "-":
            if tok in _SED_SCRIPT_FLAGS:
                has_script, i = True, i + 2
            elif tok.startswith(("--expression=", "--file=")):
                has_script, i = True, i + 1
            elif tok == "--in-place" or tok.startswith("--in-place="):
                in_place, i = True, i + 1
            elif not tok.startswith("--"):
                hit_i, hit_s, i = _consume_sed_short(tok[1:], args, i)
                in_place, has_script = in_place or hit_i, has_script or hit_s
            else:
                i += 1
        else:
            operands.append(tok)
            i += 1
    return (operands if has_script else operands[1:]) if in_place else []


def _eval_awk_include(val: str | None) -> tuple[bool, bool]:
    if not val or _is_dynamic_arg(val) or "\\" in val:
        return False, True
    return os.path.basename(val) in {"inplace", "inplace.awk"}, False


def _eval_awk_program(text: str, unexpanded: bool = False) -> tuple[bool, bool]:
    if unexpanded or "@include" not in text:
        return False, unexpanded
    in_place, uncertain = False, False
    for match in _AWK_INCLUDE_RE.finditer(text):
        q_match = _AWK_QUOTED_ARG_RE.match(text[match.end() :])
        if q_match is None:
            uncertain = True
            continue
        hit_i, bad = _eval_awk_include(q_match.group(1))
        in_place = in_place or hit_i
        uncertain = uncertain or bad
    return in_place, uncertain


def _eval_awk_flag(
    ch: str, val: str, args: list[str], span: tuple[int, int, bool], exps: tuple[bool, ...] | None,
) -> tuple[bool, bool, bool, int]:
    idx, next_i, inline = span
    if ch == "i":
        hit_i, bad = _eval_awk_include(val)
        return hit_i, False, bad, next_i
    if ch in _AWK_PROG_SHORT:
        val_exp = bool(exps and (exps[idx] if inline else (next_i - 1 < len(exps) and exps[next_i - 1])))
        hit_i, bad = _eval_awk_program(val, val_exp) if ch == "e" else _eval_awk_include(val)
        return hit_i, True, bad, next_i
    if ch != "W":
        return False, False, False, next_i
    name, has_eq, _ = val.partition("=")
    if name in _AWK_W_NOARG and not has_eq:
        return False, False, bool(exps and next_i - 1 < len(exps) and exps[next_i - 1]), next_i
    if name in {"random", "sprintf"}:
        return (False, False, False, next_i) if has_eq else (False, False, next_i >= len(args), next_i + 1)
    return _consume_awk_long(f"--{val}", args, next_i - 1, exps)


def _consume_awk_short(
    flags: str, args: list[str], idx: int, exps: tuple[bool, ...] | None = None,
) -> tuple[bool, bool, bool, int]:
    for pos, ch in enumerate(flags):
        if ch in _AWK_NOARG_SHORT:
            continue
        if ch in _AWK_OPTARG_SHORT:
            return False, False, False, idx + 1
        if ch not in _AWK_PROG_SHORT and ch not in _AWK_VAL_SHORT and ch not in {"i", "W"}:
            return False, False, True, idx + 1
        val, next_i = _take_flag_val(flags[pos + 1 :], args, idx)
        if val is None:
            return False, False, True, idx + 1
        return _eval_awk_flag(ch, val, args, (idx, next_i, bool(flags[pos + 1 :])), exps)
    return False, False, False, idx + 1


def _take_flag_val(rest: str, args: list[str], idx: int) -> tuple[str | None, int]:
    if rest:
        return rest, idx + 1
    return (args[idx + 1], idx + 2) if idx + 1 < len(args) else (None, idx + 1)


def _consume_awk_long(
    tok: str, args: list[str], idx: int, exps: tuple[bool, ...] | None = None,
) -> tuple[bool, bool, bool, int]:
    name, val, bad, next_i = _consume_long_flag(
        tok, args, idx, noarg=_AWK_NOARG_LONG, optarg=_AWK_OPTARG_LONG, reqarg=_AWK_VAL_LONG | _AWK_PROG_LONG,
    )
    has_prog = name in _AWK_PROG_LONG
    if bad or val is None:
        return False, has_prog, bad, next_i
    if name in {"--include", "--file", "--exec"}:
        hit_i, inc_bad = _eval_awk_include(val)
        return hit_i, has_prog, inc_bad, next_i
    if name == "--source":
        val_exp = bool(exps and (exps[idx] if "=" in tok else (next_i - 1 < len(exps) and exps[next_i - 1])))
        hit_i, src_bad = _eval_awk_program(val, val_exp)
        return hit_i, has_prog, src_bad, next_i
    return False, has_prog, False, next_i


def _scan_awk(args: list[str], exps: tuple[bool, ...] | None = None) -> tuple[bool, bool, list[str]]:
    in_place, has_prog, uncertain, operands, i, stop, prog_exp = False, False, False, [], 0, False, False
    while i < len(args):
        tok = args[i]
        if not stop and tok == "--":
            stop, i = True, i + 1
        elif not stop and tok.startswith("--"):
            hit_i, hit_p, bad, i = _consume_awk_long(tok, args, i, exps)
            in_place, has_prog, uncertain = in_place or hit_i, has_prog or hit_p, uncertain or bad
        elif not stop and tok.startswith("-") and tok != "-":
            hit_i, hit_p, bad, i = _consume_awk_short(tok[1:], args, i, exps)
            in_place, has_prog, uncertain = in_place or hit_i, has_prog or hit_p, uncertain or bad
        elif not stop and not has_prog and bool(exps and i < len(exps) and exps[i]):
            uncertain, i = True, i + 1
        else:
            if not operands:
                prog_exp = bool(exps and i < len(exps) and exps[i])
            operands.append(tok)
            stop, i = True, i + 1
    if not has_prog and operands:
        hit_i, prog_bad = _eval_awk_program(operands[0], prog_exp)
        in_place, uncertain = in_place or hit_i, uncertain or prog_bad
    return in_place, uncertain, (operands if has_prog else operands[1:])


def _consume_attached_flag(ch: str, rest: str) -> tuple[int, bool, bool, bool, str | None]:
    if ch == "i":
        return 0, True, True, False, None
    if ch in ("0", "l"):
        return len(rest) - len(rest.lstrip("01234567")), False, False, False, None
    if ch == "W":
        if rest.startswith(":"):
            return 0, True, False, False, None
        return (1 if rest[:1] in {"0", "1", "2"} else 0), False, False, False, None
    if ch in ("d", "V"):
        return 0, rest.startswith(":") or (ch == "d" and rest.startswith("t:")), False, False, None
    if ch in ("m", "M"):
        return 0, True, False, not rest, None
    if ch == "x":
        dyn = _is_dynamic_arg(rest)
        return (0, True, False, dyn, None if dyn else rest) if rest else (0, True, False, False, None)
    if ch in _VALID_ATTACHED_CHARS:
        return 0, True, False, not (set(rest) <= _VALID_ATTACHED_CHARS[ch]), None
    return 0, True, False, False, None


def _consume_interp_short(flags: str, args: list[str], idx: int,
                          spec: _InterpSpec) -> tuple[bool, bool, bool, str | None, int]:
    pos = 0
    while pos < len(flags):
        ch = flags[pos]
        if ch in spec.noarg_short:
            pos += 1
            continue
        if ch in spec.attached_short:
            adv, swallow, hit_i, bad, chdir = _consume_attached_flag(ch, flags[pos + 1 :])
            if swallow or bad:
                return hit_i, False, bad, chdir, idx + 1
            pos += 1 + adv
            continue
        if ch in spec.reqarg_short:
            val, next_i = _take_flag_val(flags[pos + 1 :], args, idx)
            if val is None:
                return False, False, True, None, idx + 1
            if spec.tracks_chdir and ch == "C":
                return False, False, _is_dynamic_arg(val), (None if _is_dynamic_arg(val) else val), next_i
            return False, (ch in spec.inline_short), False, None, next_i
        return False, False, True, None, idx + 1
    return False, False, False, None, idx + 1


def _join_chdir(base: str | None, rel_or_abs: str) -> str:
    if not base or os.path.isabs(rel_or_abs):
        return rel_or_abs
    return os.path.normpath(os.path.join(base, rel_or_abs))


def _scan_interp(args: list[str], spec: _InterpSpec) -> tuple[bool, bool, list[str]]:
    in_place, has_inline, uncertain, chdir, operands, i, stop = False, False, False, None, [], 0, False
    while i < len(args):
        tok = args[i]
        if not stop and tok == "--":
            stop, i = True, i + 1
        elif not stop and tok.startswith(("$", "`")):
            uncertain, i = True, i + 1
        elif not stop and tok.startswith("--"):
            _n, _v, bad, i = _consume_long_flag(tok, args, i, noarg=spec.noarg_long,
                                                optarg=spec.optarg_long, reqarg=spec.reqarg_long)
            uncertain = uncertain or bad
        elif not stop and tok.startswith("-") and tok != "-":
            hit_i, hit_e, bad, new_cd, i = _consume_interp_short(tok[1:], args, i, spec)
            in_place, has_inline, uncertain = in_place or hit_i, has_inline or hit_e, uncertain or bad
            if new_cd is not None:
                chdir = _join_chdir(chdir, new_cd)
        else:
            operands.append(tok)
            stop, i = True, i + 1
    raw_targets = operands if has_inline else operands[1:]
    targets = [_join_chdir(chdir, op) for op in raw_targets] if chdir else raw_targets
    return in_place, uncertain, targets


def _sort_inplace_operands(args: list[str]) -> list[str]:
    out_path: str | None = None
    inputs: list[str] = []
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "-o" and i + 1 < len(args):
            out_path, i = args[i + 1], i + 2
        elif tok.startswith("--output="):
            out_path, i = tok.split("=", 1)[1], i + 1
        elif tok.startswith("-o") and len(tok) > 2:
            out_path, i = tok[2:], i + 1
        elif tok.startswith("-") and tok != "-":
            i += 2 if tok in {"-t", "-k", "-T", "-S"} else 1
        else:
            inputs.append(tok)
            i += 1
    return [out_path] if out_path and out_path in inputs else []


def _scan_inplace_details(
    prog: str, args: list[str], exps: tuple[bool, ...] | None = None,
) -> tuple[bool, bool, list[str]]:
    if prog == "perl":
        return _scan_interp(args, _PERL_SPEC)
    if prog == "ruby":
        return _scan_interp(args, _RUBY_SPEC)
    if prog in {"awk", "gawk"}:
        tail = exps[-len(args) :] if exps is not None and args and len(exps) >= len(args) else None
        return _scan_awk(args, tail)
    if prog in {"sed", "gsed"}:
        ops = _sed_inplace_operands(args)
        return bool(ops), False, ops
    if prog == "sort":
        ops = _sort_inplace_operands(args)
        return bool(ops), False, ops
    return False, False, []


def is_cli_inplace(prog: str, args: list[str], exps: tuple[bool, ...] | None = None) -> bool:
    """Return True when perl, ruby, awk, or gawk carries an active or uncertain in-place flag."""
    if prog not in {"perl", "ruby", "awk", "gawk"}:
        return False
    in_place, uncertain, _ = _scan_inplace_details(prog, args, exps)
    return in_place or uncertain


def cli_inplace_operand_list(prog: str, args: list[str], exps: tuple[bool, ...] | None = None) -> list[str]:
    """Return ordered file operands edited in-place by *prog*."""
    in_place, uncertain, targets = _scan_inplace_details(prog, args, exps)
    return targets if (in_place or uncertain) else []


def cli_inplace_operands(prog: str, args: list[str]) -> set[str]:
    """Return the set of file operands explicitly targeted for in-place modification."""
    return set(cli_inplace_operand_list(prog, args))


def cli_targets(
    prog: str, args: list[str], ctx: tuple[Any, Path],
    expand_fn: Callable[[list[str], Any, Path], tuple[list[Path], bool]], exps: tuple[bool, ...] | None = None,
) -> tuple[list[Path], bool, str | None]:
    """Resolve CLI in-place target paths and uncertainty for ``bash_targets``."""
    in_place, uncertain, raw_ops = _scan_inplace_details(prog, args, exps)
    if not in_place and not uncertain:
        return [], False, None
    eff_cwd, root = ctx
    paths, op_uncertain = expand_fn(raw_ops, eff_cwd, root) if raw_ops else ([], False)
    any_uncertain = uncertain or op_uncertain
    return paths, any_uncertain, ("." if any_uncertain else None)


def cli_inplace_workspace_operands(
    eval_argv: list[str], ws_root: str, cwd: Any | None,
    where_fn: Callable[[str, str, Any | None], str], exps: tuple[bool, ...] | None = None,
) -> list[tuple[str, str]]:
    """Classify only actual target files (not inline code) for ``cli-in-place`` rules."""
    if not eval_argv:
        return []
    prog = os.path.basename(eval_argv[0])
    return [(op, where_fn(op, ws_root, cwd)) for op in cli_inplace_operand_list(prog, eval_argv[1:], exps)]


def workspace_operands_for_rule(
    rule_id: str, eval_argv: list[str], ws_ctx: tuple[str, Any | None, Callable[[str, str, Any | None], str]],
    *, unsandboxed: bool, exps: tuple[bool, ...] | None = None,
) -> list[tuple[str, str]]:
    """Route ``cli-in-place`` operands through flag-aware extraction, else generic tiers."""
    if rule_id == CLI_INPLACE_RULE_ID:
        return cli_inplace_workspace_operands(eval_argv, ws_ctx[0], ws_ctx[1], ws_ctx[2], exps)
    return approval_tiers.workspace_operands(rule_id, eval_argv, ws_ctx, unsandboxed=unsandboxed)


@dataclass(frozen=True)
class _InteractiveFlagSpec:
    exact: frozenset[str] = frozenset()
    prefixes: tuple[str, ...] = ()
    clusters: frozenset[str] = frozenset()
    skip_next: frozenset[str] = frozenset()
    attached_skip: tuple[str, ...] = ()
    keywords: frozenset[str] = frozenset()


_IFS = _InteractiveFlagSpec
_PY_INTERACTIVE_SPEC = _IFS(
    frozenset({"-c", "--command"}), ("--command=",), frozenset("c"), frozenset({"-W", "-X", "-m"}), ("-W", "-X", "-m"))
_SQLITE_SKIP = frozenset({
    "-separator", "-newline", "-nullvalue", "-init", "-lookaside", "-mmap", "-maxsize",
    "-pagecache", "-scratch", "-vfs"})
_MYSQL_SPEC = _IFS(
    frozenset({"-e", "--execute", "-B", "--batch"}), ("--execute=",), frozenset("eB"),
    frozenset({"-u", "-p", "-h", "-P", "-D", "-S", "--user", "--password", "--host", "--port", "--database",
               "--socket", "--default-character-set"}))
_NODE_SPEC = _IFS(
    frozenset({"-e", "-p", "-c", "--eval", "--print", "--check"}), ("--eval=", "--print="),
    skip_next=frozenset({"-r", "--require", "--import"}))
_LUA_SPEC = _IFS(frozenset({"-e"}), clusters=frozenset("e"), skip_next=frozenset({"-l"}), attached_skip=("-l",))
_INTERACTIVE_FLAG_SPECS: dict[str, _InteractiveFlagSpec] = {
    "r": _IFS(frozenset({"-e", "-f", "--file"}), ("--file=",), skip_next=frozenset({"--encoding"}),
              keywords=frozenset({"CMD"})),
    "rscript": _IFS(frozenset({"-e", "--eval"}), ("--eval=",)),
    "sqlite3": _IFS(frozenset({"-batch", "-cmd", "-c", "--batch", "--cmd", "--command"}),
                    ("--cmd=", "--command="), skip_next=_SQLITE_SKIP),
    "duckdb": _IFS(frozenset({"-c", "-s", "-cmd", "-batch", "--command", "--cmd", "--batch"}),
                   ("--command=", "--cmd="), skip_next=_SQLITE_SKIP),
    "psql": _IFS(
        frozenset({"-c", "-f", "--command", "--file"}), ("--command=", "--file="), frozenset("cf"),
        frozenset({"-h", "-p", "-U", "-d", "-v", "-F", "-P", "-R", "-T", "-o", "-L", "--host", "--port", "--username",
                   "--dbname", "--set", "--variable", "--field-separator", "--pset", "--output", "--log-file"})),
    "mysql": _MYSQL_SPEC, "mariadb": _MYSQL_SPEC, "node": _NODE_SPEC, "nodejs": _NODE_SPEC,
    "julia": _IFS(
        frozenset({"-e", "-E", "--eval", "--print"}), ("--eval=", "--print="),
        skip_next=frozenset({"-L", "--load", "-O", "-t", "--threads", "-p", "--procs", "--project"}),
    ),
    "irb": _IFS(frozenset({"-e", "--eval"}), skip_next=frozenset({"-E", "-I", "-r", "--encoding"})),
    "lua": _LUA_SPEC, "luajit": _LUA_SPEC,
    "tclsh": _IFS(skip_next=frozenset({"-encoding"})),
}


def _is_python_prog(low: str) -> bool:
    return bool(_PYTHON_FAMILY_RE.match(low))


def _is_script_prog(name: str) -> bool:
    base = os.path.basename(name)
    if base == "R":
        return True
    low = base.lower()
    return low in _SCRIPT_INTERPRETERS or _is_python_prog(low)


def is_interactive_interpreter_command(command: str | None) -> bool:
    """Return True when ``terminal.open`` runs a single interactive REPL rather than a shell."""
    if not isinstance(command, str) or not command.strip():
        return False
    from topdown_agent.agent import bash_rules

    parsed = bash_rules._parse(command)
    if parsed is None or parsed.has_error or len(parsed.argvs) != 1:
        return False
    if parsed.redirects or parsed.has_function_def or parsed.piped_into_shell:
        return False
    unwrapped, _, unresolvable = approval_tiers.unwrap_command(parsed.argvs[0][0])
    if unresolvable or not unwrapped:
        return False
    base = os.path.basename(unwrapped[0])
    low = base.lower()
    if base != "R" and low not in _INTERACTIVE_INTERPRETERS and not _is_python_prog(low):
        return False
    return not _has_inline_or_batch_flag(base, unwrapped[1:])


def _interactive_flag_spec(base: str) -> _InteractiveFlagSpec:
    low = base.lower()
    return _PY_INTERACTIVE_SPEC if _is_python_prog(low) else _INTERACTIVE_FLAG_SPECS.get(low, _InteractiveFlagSpec())


def _has_inline_or_batch_flag(base: str, args: list[str]) -> bool:
    spec = _interactive_flag_spec(base)
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--":
            break
        if tok in spec.exact or tok in spec.keywords or (spec.prefixes and tok.startswith(spec.prefixes)):
            return True
        if tok in spec.skip_next:
            i += 2
            continue
        if not (spec.attached_skip and tok.startswith(spec.attached_skip)) and (
            spec.clusters and tok.startswith("-") and not tok.startswith("--")
            and any(ch in spec.clusters for ch in tok[1:])
        ):
            return True
        i += 1
    return False


def has_terminal_control_chars(text: str, *, allow_tab: bool = False) -> bool:
    """Return True if *text* contains C0/DEL/C1 control characters other than safe newlines."""
    allowed = ("\n", "\r", "\t") if allow_tab else ("\n", "\r")
    for ch in text:
        if ch in allowed:
            continue
        code = ord(ch)
        if code < 0x20 or 0x7F <= code <= 0x9F:
            return True
    return False


def normalize_terminal_write(text: str) -> str:
    """Treat CR like LF so multi-command payloads split identically to a PTY."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _command_uses_interpreter(argv: list[str]) -> bool:
    unwrapped, _, unresolvable = approval_tiers.unwrap_command(argv)
    if unwrapped and _is_script_prog(unwrapped[0]):
        return True
    if unresolvable and any(_is_script_prog(tok) for tok in argv):
        return True
    return bool(unwrapped and os.path.basename(unwrapped[0]) == "xargs"
                and any(_is_script_prog(tok) for tok in unwrapped[1:] if not tok.startswith("-")))


def uses_script_interpreter(commands: str) -> bool:
    """Return True when *commands* invokes a script interpreter directly or under wrappers."""
    if not isinstance(commands, str) or not commands.strip():
        return False
    from topdown_agent.agent import bash_rules

    parsed = bash_rules._parse(commands)
    if parsed is not None and parsed.has_error and "<<" in commands:
        closed = bash_rules._close_heredocs(commands)
        if closed is not None:
            parsed = bash_rules._parse(closed)
    if parsed is None or parsed.has_error:
        try:
            tokens = shlex.split(commands)
        except ValueError:
            tokens = []
        return any(_is_script_prog(tok) for tok in tokens) or bool(_INTERP_WORDS_RE.search(commands))
    return any(_command_uses_interpreter(argv) for argv, _u, _s in parsed.argvs)


def _resolve_ws_path(workspace: str | Path) -> Path:
    raw = Path(workspace)
    try:
        return resolve_host(raw)
    except PathResolutionError:
        return Path(os.path.abspath(raw))


def _stat_sig(st: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (st.st_mode, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino, st.st_dev)


def _tightened_limits(max_seconds: float | None = None) -> bounded_walk.WalkLimits:
    base = bounded_walk.WalkLimits()
    sec = min(base.max_seconds, SNAPSHOT_MAX_SECONDS)
    if max_seconds is not None:
        sec = min(sec, max_seconds)
    entries = min(base.max_entries, SNAPSHOT_MAX_ENTRIES)
    return bounded_walk.WalkLimits(
        max_entries=entries, max_depth=base.max_depth,
        max_seconds=sec, max_results=min(base.max_results, SNAPSHOT_MAX_ENTRIES),
    )


def _iter_workspace_files(ws_root: Path, max_seconds: float | None = None) -> tuple[list[tuple[str, str]], bool]:
    entries: list[tuple[str, str]] = []
    incomplete = False
    limits = _tightened_limits(max_seconds=max_seconds)
    try:
        for dirpath, dirnames, filenames in bounded_walk.walk(
            ws_root, topdown=True, followlinks=False, limits=limits, isolated=False, prune_private=False,
        ):
            dirnames[:] = [d for d in dirnames if d != layout.PRODUCT_DIR]
            rel_dir = os.path.relpath(dirpath, ws_root)
            for fname in filenames:
                rel = fname if rel_dir == "." else os.path.join(rel_dir, fname)
                entries.append((rel.replace(os.sep, "/"), os.path.join(dirpath, fname)))
    except (bounded_walk.TraversalIncomplete, OSError):
        incomplete = True
    return entries, incomplete


def snapshot_customer_files(workspace: str | Path, thread_id: str | None = None) -> CustomerSnapshot:
    """Take a bounded lstat snapshot of workspace files outside ``.msryzen/``."""
    ws_root = _resolve_ws_path(workspace)
    if not ws_root.exists():
        return CustomerSnapshot(ws_root=ws_root, files={}, incomplete=False)
    entries, incomplete = _iter_workspace_files(ws_root)
    files: dict[str, tuple[int, int, int, int, int, int]] = {}
    for rel_posix, full in entries:
        try:
            files[rel_posix] = _stat_sig(os.lstat(full))
        except OSError:
            incomplete = True
    if not incomplete and thread_id:
        with _CREATED_FILES_LOCK:
            key = (str(ws_root), str(thread_id))
            if key in _SESSION_CREATED_FILES:
                _SESSION_CREATED_FILES[key] &= files.keys()
    return CustomerSnapshot(ws_root=ws_root, files=files, incomplete=incomplete)


def _ledger_rel_set(ws_root: Path, thread_id: str | None) -> set[str]:
    if not thread_id:
        return set()
    try:
        entries = ledger.read_written(ws_root, str(thread_id))
    except (OSError, ValueError):
        return set()
    return {entry.rel for entry in entries if entry.rel}


def _session_created_set(ws_root: Path, thread_id: str | None) -> set[str]:
    if not thread_id:
        return set()
    with _CREATED_FILES_LOCK:
        return set(_SESSION_CREATED_FILES.get((str(ws_root), str(thread_id)), ()))


def _record_session_created(snapshot: CustomerSnapshot, thread_id: str, excluded: set[str], remaining_s: float) -> None:
    if remaining_s <= 0.01 or not snapshot.ws_root.exists():
        return
    entries, _ = _iter_workspace_files(snapshot.ws_root, max_seconds=remaining_s)
    created = {rel for rel, _ in entries if rel not in snapshot.files and rel not in excluded}
    if created:
        with _CREATED_FILES_LOCK:
            _SESSION_CREATED_FILES.setdefault((str(snapshot.ws_root), str(thread_id)), set()).update(created)


def detect_customer_changes(snapshot: CustomerSnapshot, thread_id: str | None) -> CustomerChangeReport:
    """Diff current lstat against *snapshot*, excluding ledger and session-created files."""
    deadline = time.monotonic() + DETECT_MAX_SECONDS
    ws_str = str(snapshot.ws_root)
    excluded = _ledger_rel_set(snapshot.ws_root, thread_id) | _session_created_set(snapshot.ws_root, thread_id)
    changed: list[str] = []
    deleted: list[str] = []
    incomplete = snapshot.incomplete
    for rel_path in sorted(snapshot.files):
        if rel_path in excluded:
            continue
        if time.monotonic() >= deadline:
            incomplete = True
            break
        before = snapshot.files[rel_path]
        try:
            st = os.lstat(os.path.join(ws_str, rel_path))
        except (FileNotFoundError, NotADirectoryError):
            deleted.append(rel_path)
        except OSError:
            incomplete = True
        else:
            if _stat_sig(st) != before:
                changed.append(rel_path)
    if thread_id and not snapshot.incomplete and not incomplete:
        _record_session_created(snapshot, str(thread_id), excluded, deadline - time.monotonic())
    return CustomerChangeReport(changed=tuple(changed), deleted=tuple(deleted), incomplete=incomplete)


def _summarize_paths(paths: tuple[str, ...]) -> str:
    shown = ", ".join(paths[:_MAX_REPORT_PATHS])
    return f"{shown} (+{len(paths) - _MAX_REPORT_PATHS} more)" if len(paths) > _MAX_REPORT_PATHS else shown


def format_customer_change_note(report: CustomerChangeReport) -> str:
    """Format a non-empty notice listing changed/deleted customer files or incomplete check."""
    parts: list[str] = []
    if report.changed:
        listed = _summarize_paths(report.changed)
        parts.append(f"Customer files modified (outside write/edit ledger): {listed}. "
                     f"/ 以下既有客户文件被直接改写：{listed}。")
    if report.deleted:
        listed = _summarize_paths(report.deleted)
        parts.append(f"Customer files deleted: {listed}. / 以下既有客户文件被删除：{listed}。")
    if report.incomplete:
        parts.append(
            "Customer-file pre/post-exec check incomplete (traversal or time limit reached); "
            "detection may be partial. / 既有客户文件执行前后检测不完整（达到遍历或时间上限），可能存在漏报。"
        )
    return f"[Note: {' '.join(parts)}]" if parts else ""


def append_receipt_note(text: str, report: CustomerChangeReport) -> str:
    """Append the customer-file notice to a plain tool receipt when non-empty."""
    note = format_customer_change_note(report)
    if not note:
        return text
    return f"{text.rstrip()}\n{note}" if text.strip() else note


def _set_customer_meta(data: dict[str, Any], report: CustomerChangeReport) -> None:
    touched = [*report.changed, *report.deleted]
    if touched:
        data["customer_files_changed"] = touched
    if report.incomplete:
        data["customer_check_incomplete"] = True


def _attach_json_note(raw_json: str, report: CustomerChangeReport, note: str) -> str:
    try:
        payload = json.loads(raw_json)
    except ValueError:
        return raw_json
    if not isinstance(payload, dict) or payload.get("error_code") != "TIMEOUT":
        return raw_json
    data = dict(payload.get("data") or {})
    _set_customer_meta(data, report)
    prev = str(data.get("notes") or "").strip()
    data["notes"] = f"{prev}\n{note}" if prev else note
    payload["data"] = data
    return json.dumps(payload, ensure_ascii=True, sort_keys=True)


def attach_bash_receipt_note(out: str, report: CustomerChangeReport | None) -> str:
    """Attach customer-file notice before bash ``[Command ...]`` footer or into ``TIMEOUT`` data."""
    if report is None:
        return out
    note = format_customer_change_note(report)
    if not note:
        return out
    trimmed = out.strip()
    if trimmed.startswith('{"') and trimmed.endswith("}"):
        return _attach_json_note(trimmed, report, note)
    lines = out.rstrip().splitlines()
    for idx in range(len(lines) - 1, -1, -1):
        if lines[idx].startswith("[Command ") and lines[idx].endswith("]"):
            return "\n".join([*lines[:idx], note, *lines[idx:]])
    return "\n".join([*lines, note]) if lines else note


def local_package_error_data(text: str, report: CustomerChangeReport | None) -> dict[str, Any]:
    """Build ``LOCAL_PACKAGE_FAILED`` data preserving customer-file change metadata."""
    data: dict[str, Any] = {"output": text}
    if report is not None:
        _set_customer_meta(data, report)
    return data
