"""Short-option parsing and workspace operand classification for bash approval rules."""
from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from topdown_agent.agent import subagent_allowances
from topdown_agent.path_bounds import str_within
from topdown_agent.workspace.paths import PathResolutionError, resolve_host

_OPTIONAL_VALUE = {"backup", "check", "output-error", "preserve", "reflink", "update"}

_TRANSFER_FLAGS = {
    "cp": ("abdfHilLnPpRrsS:Tt:uvx", [
        "archive", "attributes-only", "backup", "copy-contents", "dereference", "force", "help", "interactive",
        "link", "no-clobber", "no-dereference", "no-preserve=", "one-file-system", "parents", "preserve", "recursive",
        "reflink", "remove-destination", "sparse=", "strip-trailing-slashes", "suffix=", "symbolic-link", "update",
        "verbose", "version",
    ]),
    "mv": ("bfint:S:Tuv", [
        "backup", "force", "help", "interactive", "no-clobber", "no-copy", "strip-trailing-slashes", "suffix=",
        "update", "verbose", "version",
    ]),
    "install": ("bCcDdg:m:o:psS:t:Tv", [
        "backup", "compare", "directory", "group=", "help", "mode=", "owner=", "preserve-timestamps", "strip",
        "strip-program=", "suffix=", "verbose", "version",
    ]),
    "ln": ("bdFfiLnPrsS:t:Tv", [
        "backup", "directory", "force", "help", "interactive", "logical", "no-dereference", "physical", "relative",
        "symbolic", "suffix=", "version",
    ]),
}
_SORT_FLAGS = ("bcCdfghik:mMno:rRsS:t:T:uz", [
    "batch-size=", "buffer-size=", "check", "compress-program=", "debug", "dictionary-order", "field-separator=",
    "files0-from=", "general-numeric-sort", "help", "human-numeric-sort", "ignore-case", "ignore-leading-blanks",
    "ignore-nonprinting", "key=", "merge", "month-sort", "numeric-sort", "output=", "parallel=", "random-sort",
    "random-source=", "reverse", "sort=", "stable", "temporary-directory=", "unique", "version", "version-sort",
    "zero-terminated",
])

_OPT_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_CHMOD_SYM_RE = re.compile(
    r"^[ugoa]*(?:[+-][rwxXstugo]+|=[rwxXstugo]*)+(?:,[ugoa]*(?:[+-][rwxXstugo]+|=[rwxXstugo]*)+)*$"
)
# Match `./` before `/` so `-o./rel` preserves `./rel` instead of splitting at `/`.
_SHORT_PATH_RE = re.compile(r"file://|@|~|\.\.?/|(?<![.])\.\.$|/", re.IGNORECASE)
_TAR_FLAGS = frozenset("cruvzjJtfx0M")
_7Z_FILTER_RE = re.compile(r"^-(?:a?[ix])(?:r[-0]?)?([!@])(.*)$", re.IGNORECASE)
_EXTRA_ARG_SHORT = {
    "tar": "gCTXfFLbHVIKN", "jar": "fC", "unzip": "dOI", "zip": "xbntiP", "7z": "owpm", "sed": "efl",
    "mkdir": "m", "touch": "drt", "truncate": "rs", "cpio": "FHOIDER", "gzip": "S", "xz": "T",
}
_LOC_ORDER = {"in": 0, "unsure": 1, "out": 2}
_WsCtx = tuple[str, Any | None, Callable[[str, str, Any | None], str]]


def split_equals_option(tok: str) -> tuple[str, str] | None:
    """Split `--opt=value` or `-o=value` at the first `=`, skipping empty `-=`/`--=` heads."""
    if not tok.startswith("-") or "=" not in tok:
        return None
    flag, _, val = tok.partition("=")
    if len(flag) < 2 or flag == "--":
        return None
    return flag, val


def arg_short_flags(short: str) -> set[str]:
    """Return short flag letters that require an argument according to getopt *short*."""
    return {short[i - 1] for i in range(1, len(short)) if short[i] == ":"}


def normalize_options(
    args: list[str], short: str = "", *, strip_optional: bool = True, split_short_eq: bool = True,
) -> list[str]:
    """Expand `--opt=val` (except optional-value flags) and optionally `-o=val` for getopt."""
    arg_short = arg_short_flags(short) if short else set()
    options: list[str] = []
    for index, arg in enumerate(args):
        if arg == "--":
            return options + args[index:]
        if (split := split_equals_option(arg)) is not None:
            flag, val = split
            if strip_optional and flag.startswith("--") and flag[2:] in _OPTIONAL_VALUE:
                options.append(flag)
                continue
            if split_short_eq and not flag.startswith("--") and _OPT_NAME_RE.fullmatch(flag[1:]) and (
                flag[-1] in arg_short) and not (set(flag[1:-1]) & arg_short):
                options.extend((flag, val))
                continue
        options.append(arg)
    return options


def _prog_arg_short(prog: str) -> set[str] | str:
    raw = _TRANSFER_FLAGS[prog][0] if prog in _TRANSFER_FLAGS else (_SORT_FLAGS[0] if prog == "sort" else "")
    return arg_short_flags(raw) if raw else _EXTRA_ARG_SHORT.get(prog, "")


def _tar_f_split(head: str, idx: int) -> tuple[str, str | None] | None:
    if head.startswith("--") or (idx > 0 and not head.startswith("-")):
        return None
    flags = head.lstrip("-")
    f_idx = flags.find("f")
    ok = f_idx != -1 and set(flags[:f_idx + 1]) <= _TAR_FLAGS
    return (flags[:f_idx + 1], (flags[f_idx + 1:] or None)) if ok else None


def tar_archive_outputs(args: list[str]) -> tuple[str, ...]:
    """Extract archive file operand candidates from tar/jar flags (`--file=`, `-f=`, `-cf/abs`)."""
    for i, arg in enumerate(args):
        if arg == "--":
            break
        head, sep, val = arg.partition("=")
        if head == "--file":
            return (val,) if sep else ((args[i + 1],) if i + 1 < len(args) else ())
        if (hit := _tar_f_split(head, i)) is not None:
            if hit[1] is not None:
                return (f"{hit[1]}={val}" if sep else hit[1],)
            if sep:
                return (f"={val}", val) if val else ("=",)
            return (args[i + 1],) if i + 1 < len(args) else ()
    return ()


def _split_7z_filter(tok: str) -> tuple[str, tuple[str, ...], bool] | None:
    if (m := _7Z_FILTER_RE.fullmatch(tok)) is None:
        return None
    sigil, body = m.group(1), m.group(2)
    if not body:
        return "", ((tok,) if sigil == "@" else ()), False
    return "", ((f"@{body}", body) if sigil == "@" else (body,)), False


def _arg_short_cands(rest: str) -> list[str]:
    if not rest:
        return []
    out = [rest]
    if "=" in rest:
        after = rest.split("=", 1)[1]
        if after:
            out.append(after)
        if not rest.startswith("="):
            out.append(f"={after}")
    return out


def _scan_short_suffixes(tok: str, arg_short: set[str] | str) -> tuple[int | None, tuple[str, ...]]:
    cands: list[str] = []
    flags_end: int | None = None
    cluster_open = True
    for i in range(2, len(tok)):
        ch = tok[i]
        if cluster_open:
            cands.append(tok[i:])
        if _SHORT_PATH_RE.match(tok, i):
            flags_end = flags_end or i
            cands.append(tok[i:])
            break
        if ch == "=":
            flags_end = flags_end or i
            cands.append(tok[i:])
            if i + 1 < len(tok):
                cands.append(tok[i + 1 :])
            break
        if cluster_open and ch in arg_short:
            flags_end = i + 1
            cands.extend(_arg_short_cands(tok[i + 1 :]))
            break
        if not _OPT_NAME_RE.fullmatch(ch):
            flags_end = flags_end or i
            cluster_open = False
    return flags_end, tuple(dict.fromkeys(cands))


def _split_short_token(prog: str, tok: str) -> tuple[str, tuple[str, ...], bool]:
    if prog == "7z" and (hit := _split_7z_filter(tok)) is not None:
        return hit
    if _SHORT_PATH_RE.match(tok, 1):
        return "", (tok[1:],), False
    if tok[1] == "=" or not _OPT_NAME_RE.fullmatch(tok[1]):
        return "", (tok,), True
    if len(tok) == 2:
        return tok[1:], (), False
    arg_short = _prog_arg_short(prog)
    if tok[1] in arg_short:
        return tok[1], tuple(dict.fromkeys(_arg_short_cands(tok[2:]))), False
    flags_end, cands = _scan_short_suffixes(tok, arg_short)
    return tok[1:flags_end], cands, False


def archive_short_flags(base: str, args: list[str]) -> str:
    """Extract short flag letters from archive command args without reading attached filenames."""
    before_dd = args[:args.index("--")] if "--" in args else args
    # A lone `-` is the stdin/stdout operand (`tar cf - x`), not an option.
    return "".join(_split_short_token(base, a)[0] for a in before_dd
                   if a.startswith("-") and not a.startswith("--") and a != "-")


def _parse_option_token(prog: str, tok: str) -> tuple[str, tuple[str, ...], bool] | None:
    if not tok.startswith("-") or tok in ("-", "--") or (prog == "chmod" and _CHMOD_SYM_RE.fullmatch(tok)):
        return None
    if tok.startswith("--"):
        head, sep, val = tok.partition("=")
        if not _OPT_NAME_RE.fullmatch(head[2:]):
            return tok, (tok,), True
        return (head, (val,), False) if sep and val else None
    flags, vals, invalid = _split_short_token(prog, tok)
    return (tok, (tok,), True) if invalid else ((f"-{flags}", vals, False) if vals else None)


def _iter_option_operands(prog: str, tokens: list[str]) -> list[tuple[str, str, tuple[str, ...], bool]]:
    before_dd = tokens[:tokens.index("--")] if "--" in tokens else tokens
    return [(tok, *item) for tok in before_dd if (item := _parse_option_token(prog, tok)) is not None]


def _prog_name(argv: list[str]) -> str:
    if not argv:
        return ""
    from topdown_agent.agent import bash_rules, bash_wrappers

    return bash_wrappers.normalize_program(argv[0], windows=bash_rules._windows())


def _extract_workspace_operand_items(argv: list[str]) -> list[tuple[str, bool, bool]]:
    prog, items, after_dd = _prog_name(argv), [], False
    for tok in argv[1:]:
        if not after_dd and tok == "--":
            after_dd = True
        elif after_dd or not tok.startswith("-"):
            items.append((tok, False, False))
        elif (item := _parse_option_token(prog, tok)) is not None:
            items.extend((val, True, item[2]) for val in item[1])
    return items


def _unwrap_file_ref(val: str) -> str:
    cur = val[1:] if val.startswith("@") and len(val) > 1 else val
    low = cur.lower()
    pref = "file://localhost" if low.startswith("file://localhost/") else "file://"
    return cur[len(pref):] if low.startswith(pref) and len(cur) > len(pref) else cur


def _is_ws_prefixed(norm: str, ws_root: str) -> bool:
    try:
        return str_within(os.path.normpath(ws_root), norm) or str_within(str(resolve_host(Path(ws_root))), norm)
    except (OSError, PathResolutionError):
        return False


def _classify_single_target(
    val: str, ws_ctx: _WsCtx, inbounds_fn: Callable[[str], bool],
    *, option_val: bool = False, enforce_clean: bool = True,
) -> str:
    ws_root, cwd, where_fn = ws_ctx
    target = _unwrap_file_ref(val)
    checks = (val, target) if option_val else ((target,) if target != val else ())
    if enforce_clean and any(not subagent_allowances._is_clean_literal(s) or "~" in s for s in checks):
        return "out"
    loc = "in" if inbounds_fn(val) else where_fn(val, ws_root, cwd)
    if target == val:
        return loc
    tgt_loc = "in" if inbounds_fn(target) else where_fn(target, ws_root, cwd)
    return loc if _LOC_ORDER[loc] >= _LOC_ORDER[tgt_loc] else tgt_loc


def _classify_target(
    val: str, ws_ctx: _WsCtx, inbounds_fn: Callable[[str], bool],
    *, option_val: bool = False, enforce_clean: bool = True,
) -> str:
    if not (enforce_clean and option_val) and "{" in val and "," in val and "}" in val:
        from topdown_agent.agent import bash_words

        expanded = bash_words.braces(val)
        if len(expanded) >= 64 or any("{" in item and "," in item and "}" in item for item in expanded):
            return "out"
        return max(
            (_classify_single_target(
                item, ws_ctx, inbounds_fn, option_val=option_val, enforce_clean=enforce_clean,
            ) for item in expanded),
            key=lambda loc: _LOC_ORDER[loc],
        )
    return _classify_single_target(val, ws_ctx, inbounds_fn, option_val=option_val, enforce_clean=enforce_clean)


def _cp_workspace_operands(
    argv: list[str],
    ws_ctx: _WsCtx,
    tier4_inbounds_fn: Callable[[str, str], bool],
    inline_flags: frozenset[str],
) -> list[tuple[str, str]]:
    ws_root = ws_ctx[0]
    norm_argv = [argv[0], *normalize_options(argv[1:], _TRANSFER_FLAGS["cp"][0], strip_optional=False)]
    base = subagent_allowances.classify_workspace_operands(
        "workspace-write", norm_argv, ws_ctx,
        tier4_inbounds_fn=tier4_inbounds_fn, inline_flags=inline_flags, unsandboxed=False,
    )
    if norm_argv != argv:
        base.extend(subagent_allowances.classify_workspace_operands(
            "workspace-write", argv, ws_ctx,
            tier4_inbounds_fn=tier4_inbounds_fn, inline_flags=inline_flags, unsandboxed=False,
        ))
    for tok, _flag, vals, invalid in _iter_option_operands("cp", argv[1:]):
        if invalid:
            base.append((tok, "out"))
        else:
            base.extend(
                (v, _classify_target(v, ws_ctx, lambda t: tier4_inbounds_fn(t, ws_root), option_val=True))
                for v in vals
            )
    return base


def _interp_loc(val: str, ws_ctx: _WsCtx, *, check_tmp: bool, option_val: bool = False) -> str:
    ws_root, cwd, _ = ws_ctx
    return _classify_target(
        val, ws_ctx, lambda t: check_tmp and not _is_ws_prefixed(os.path.normpath(t), ws_root)
        and subagent_allowances._is_sandbox_tmp_str(t, ws_root, cwd), option_val=option_val,
    )


def _ro_flag_file_ref_denials(
    argv: list[str], script: str, tail: list[str], ws_ctx: _WsCtx, *, unsandboxed: bool,
) -> list[tuple[str, str]]:
    sa, (ws_root, cwd, _) = subagent_allowances, ws_ctx
    ro_ok = (not unsandboxed and bool(ws_root) and len(argv) >= 2 and argv[0] in sa._PYTHON_INTERPS
             and not argv[1].startswith("-") and sa._is_literal_tool_integration_script(script, ws_root, cwd))
    ro, before_dd = sa._TOOL_INTEGRATION_RO_FLAGS, (tail[:tail.index("--")] if "--" in tail else tail)
    prog, denials = _prog_name(argv), []
    for i, tok in enumerate(before_dd):
        p = _parse_option_token(prog, tok)
        val = (p[1][0] if p and not p[2] and "=" in tok and p[0] in ro and p[1]
               else (before_dd[i + 1] if tok in ro and i + 1 < len(before_dd) else ""))
        u = _unwrap_file_ref(val) if val else ""
        if u and u != val and not (ro_ok and sa._is_safe_external_read(u, ws_root, cwd)):
            denials.append((u, "out"))
    return denials


_PATH_HINT_CHARS = frozenset("/\\~$@")


def _is_pathless_inline_code(tok: str, inline_flags: frozenset[str]) -> bool:
    """Whether ``tok`` is an attached inline-code option (``-c'print(1)'``) with no path-like characters."""
    return (len(tok) > 2 and not tok.startswith("--") and tok[:2] in inline_flags
            and not _PATH_HINT_CHARS.intersection(tok[2:]))


def _interp_workspace_operands(
    argv: list[str], ws_ctx: _WsCtx, inline_flags: frozenset[str], *, unsandboxed: bool,
) -> list[tuple[str, str]]:
    sa, check_tmp = subagent_allowances, not unsandboxed and bool(ws_ctx[0])
    base = sa.classify_workspace_operands(
        "interpreter-script", argv, ws_ctx,
        tier4_inbounds_fn=lambda _r, _w: False, inline_flags=inline_flags, unsandboxed=unsandboxed,
    )
    script, tail, saw_inline = sa._extract_interp_head(argv, inline_flags)
    no_script = saw_inline or script is None
    opt_items = _iter_option_operands(_prog_name(argv), tail)
    if (no_script and saw_inline and len(argv) > 1 and opt_items and opt_items[0][0] == argv[1]
            and _is_pathless_inline_code(argv[1], inline_flags)):
        opt_items = opt_items[1:]
    valid_eq = {vs[0] for t, f, vs, inv in opt_items if not no_script and not inv and "=" in t
                and f.startswith("--") and f not in sa._TOOL_INTEGRATION_RO_FLAGS}
    # Never relax an "out" verdict from subagent_allowances; only tighten "in".
    out = [(op, "out" if loc == "out" else _interp_loc(
        op, ws_ctx, check_tmp=check_tmp, option_val=(op in valid_eq))) for op, loc in base]
    out.extend((tok, "out") if inv else (v, _interp_loc(v, ws_ctx, check_tmp=check_tmp, option_val=True))
               for tok, _f, vals, inv in opt_items if inv or no_script or not (tok.startswith("--") and "=" in tok)
               for v in ((tok,) if inv else vals))
    if not no_script and script is not None:
        out.extend(_ro_flag_file_ref_denials(argv, script, tail, ws_ctx, unsandboxed=unsandboxed))
    return out


def classify_workspace_operands(
    rule_id: str,
    argv: list[str],
    ws_ctx: _WsCtx,
    *,
    tier4_inbounds_fn: Callable[[str, str], bool],
    inline_flags: frozenset[str],
    unsandboxed: bool,
) -> list[tuple[str, str]]:
    """Classify operands relative to workspace, splitting option values and file refs."""
    ws_root = ws_ctx[0]
    is_cp = bool(argv) and argv[0] in subagent_allowances._CP_ALLOWED_PROGRAMS
    if not unsandboxed and rule_id == "workspace-write" and ws_root and is_cp:
        return _cp_workspace_operands(argv, ws_ctx, tier4_inbounds_fn, inline_flags)
    if rule_id == "interpreter-script":
        return _interp_workspace_operands(argv, ws_ctx, inline_flags, unsandboxed=unsandboxed)
    check_t4 = not unsandboxed and rule_id == "workspace-write" and bool(ws_root)
    return [(op, "out" if inv else _classify_target(
        op, ws_ctx, lambda t: check_t4 and tier4_inbounds_fn(t, ws_root),
        option_val=from_opt, enforce_clean=(rule_id == "workspace-write")))
        for op, from_opt, inv in _extract_workspace_operand_items(argv)]
