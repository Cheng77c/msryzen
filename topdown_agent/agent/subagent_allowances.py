"""Targeted sandboxed permission allowances for built-in scripts, cp, and draft chmod."""

from __future__ import annotations

import getopt
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from topdown_agent import path_bounds
from topdown_agent.service import sandbox
from topdown_agent.workspace import layout
from topdown_agent.workspace.paths import PathResolutionError, resolve_host

_TOOL_INTEGRATION_RO_SCRIPTS = frozenset({"probe_tool.py", "scaffold_manifest.py"})
_TOOL_INTEGRATION_RO_FLAGS = frozenset({"--program", "--binary", "--openms-ini"})
_PYTHON_INTERPS = frozenset({"python", "python3"})
_PYTHON_SAFE_NOARG_FLAGS = frozenset({"-I"})
_BAD_LITERAL_CHARS = frozenset("\\'\"$`*?[]{}")

_CP_ALLOWED_PROGRAMS = frozenset({"cp", "/bin/cp", "/usr/bin/cp"})
_CP_SHORT_FLAGS = "abdfHilLnPpRrsS:Tt:uvx"
_CP_LONG_FLAGS = [
    "archive", "attributes-only", "backup", "copy-contents", "dereference", "force",
    "help", "interactive", "link", "no-clobber", "no-dereference", "no-preserve=",
    "one-file-system", "parents", "preserve", "recursive", "reflink",
    "remove-destination", "sparse=", "strip-trailing-slashes", "suffix=",
    "symbolic-link", "target-directory=", "no-target-directory", "update", "verbose",
    "version",
]
_CP_OPTIONAL_VALUE = frozenset({"backup", "preserve", "reflink", "update"})
_CP_RECURSIVE_FLAGS = frozenset({"-r", "-R", "-a", "--recursive", "--archive"})

_CHMOD_ALLOWED_PROGRAMS = frozenset({"chmod", "/bin/chmod", "/usr/bin/chmod"})
_CHMOD_NOARG_FLAGS = frozenset({
    "-R", "-f", "-v", "-c", "-h",
    "--recursive", "--changes", "--silent", "--quiet", "--verbose",
    "--no-dereference", "--preserve-root", "--no-preserve-root",
})
_CHMOD_SHORT_FLAGS = frozenset("RfvcHh")
_OCTAL_MODE_RE = re.compile(r"^0?[0-7]{3}$")
_SYM_MODE_RE = re.compile(
    r"^[ugoa]*(?:[+-][rwxXugo]+|=[rwxXugo]*)+(?:,[ugoa]*(?:[+-][rwxXugo]+|=[rwxXugo]*)+)*$"
)


def _is_clean_literal(raw: str) -> bool:
    if not isinstance(raw, str) or not raw or raw != raw.strip():
        return False
    if raw.startswith("~") or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        return False
    return not any(ch in _BAD_LITERAL_CHARS for ch in raw)


def _has_dotdot(raw: str) -> bool:
    return ".." in raw.replace("\\", "/").split("/") or ".." in Path(raw).parts


def _deterministic_bases(workspace_root: str, cwd: Any | None) -> list[str] | None:
    if cwd is None:
        return [workspace_root]
    if not cwd.known or None in cwd.paths or not cwd.paths:
        return None
    return list(cwd.paths)


def _is_safe_external_read(raw: str, workspace_root: str, cwd: Any | None) -> bool:
    if not _is_clean_literal(raw):
        return False
    bases = _deterministic_bases(workspace_root, cwd)
    if bases is None:
        return False
    from topdown_agent.agent import sensitive_paths

    if sensitive_paths.sensitive_reference(raw, workspace_root=workspace_root) is not None:
        return False
    candidates = [raw] if Path(raw).is_absolute() else [os.path.join(b, raw) for b in bases]
    for cand in candidates:
        real = os.path.realpath(cand)
        if sensitive_paths.sensitive_reference(real, workspace_root=workspace_root) is not None:
            return False
        if sensitive_paths.restricted_read(Path(real), workspace_root):
            return False
    return True


def _contains_resolved(root: str | os.PathLike[str], resolved: Path) -> bool:
    try:
        return path_bounds.contains_resolved(root, resolved)
    except (OSError, RuntimeError, ValueError):
        return False


def _resolve_host_safe(path: Path) -> Path | None:
    try:
        return resolve_host(path)
    except PathResolutionError:
        return None


def is_sandbox_tmp_target(norm: str, workspace_root: str, ws_real: Path) -> bool:
    """True when *norm* maps safely into sandbox scratch /tmp for *workspace_root*."""
    if norm != "/tmp" and not path_bounds.str_within("/tmp", norm):
        return False
    ws_norm = os.path.normpath(workspace_root)
    ws_parts, tgt_parts = Path(ws_norm).parts, Path(norm).parts
    if (len(ws_parts) >= 4 and len(tgt_parts) >= 4 and ws_parts[:3] == tgt_parts[:3]
            and not path_bounds.str_within(ws_norm, norm)):
        return False
    rel = "" if norm == "/tmp" else norm[len("/tmp/"):]
    mapped = _resolve_host_safe(ws_real / layout.SCRATCH_DIR / rel)
    return mapped is not None and _contains_resolved(ws_real, mapped)


def _is_sandbox_tmp_str(raw: str, workspace_root: str, cwd: Any | None) -> bool:
    if not workspace_root or not _is_clean_literal(raw):
        return False
    if not _is_safe_external_read(raw, workspace_root, cwd):
        return False
    ws_real = _resolve_host_safe(Path(workspace_root))
    if ws_real is None:
        return False
    return is_sandbox_tmp_target(os.path.normpath(raw), workspace_root, ws_real)


def _skill_root_pairs() -> list[tuple[str, str]]:
    hook_real = os.path.realpath(sandbox.PYTHON_HOOK_DIR)
    hook_abs = os.path.abspath(sandbox.PYTHON_HOOK_DIR)
    roots: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw in sandbox.read_back_under_masks():
        raw_abs, raw_real = os.path.abspath(raw), os.path.realpath(raw)
        if (raw_real == hook_real or path_bounds.str_within(hook_real, raw_real)
                or raw_abs == hook_abs or path_bounds.str_within(hook_abs, raw_abs)):
            continue
        if raw_real not in seen:
            seen.add(raw_real)
            roots.append((raw_abs, raw_real))
    return roots


def skill_roots() -> list[str]:
    """Return resolved skill directories from READ_BACK_UNDER_MASKS, excluding PYTHON_HOOK_DIR."""
    return [real for _abs, real in _skill_root_pairs()]


def _no_symlink_components_under(root: Path, abs_target: str) -> bool:
    root_abs = os.path.abspath(root)
    if not path_bounds.str_within(root_abs, abs_target) or path_bounds.is_link_or_junction(root_abs):
        return False
    rel = "" if abs_target == root_abs else abs_target[len(root_abs.rstrip(os.sep)) + 1:]
    if not rel:
        return True
    cur = root
    for part in Path(rel).parts:
        cur = cur / part
        if path_bounds.is_link_or_junction(cur):
            return False
    return True


def is_builtin_skill_script(raw: str, workspace_root: str, cwd: Any | None) -> bool:
    """True when literal *raw* resolves under a built-in skills dir in READ_BACK_UNDER_MASKS."""
    roots = skill_roots()
    bases = _deterministic_bases(workspace_root, cwd) if roots and _is_clean_literal(raw) else None
    if not roots or bases is None:
        return False
    hook_real = os.path.realpath(sandbox.PYTHON_HOOK_DIR)
    candidates = [raw] if Path(raw).is_absolute() else [os.path.join(b, raw) for b in bases]
    for cand in candidates:
        real = os.path.realpath(cand)
        if path_bounds.str_within(hook_real, real):
            return False
        if not any(real != root and path_bounds.str_within(root, real) for root in roots):
            return False
    return True


def _is_literal_tool_integration_script(raw: str, workspace_root: str, cwd: Any | None) -> bool:
    if not _is_clean_literal(raw) or _has_dotdot(raw) or not Path(raw).is_absolute():
        return False
    if _deterministic_bases(workspace_root, cwd) is None:
        return False
    script_abs = os.path.abspath(raw)
    for root_abs, _root_real in _skill_root_pairs():
        for name in _TOOL_INTEGRATION_RO_SCRIPTS:
            expected = os.path.abspath(os.path.join(root_abs, "tool-integration", "scripts", name))
            if script_abs == expected and _no_symlink_components_under(Path(root_abs), expected):
                return True
    return False


def _extract_interp_head(argv: list[str], inline_flags: frozenset[str]) -> tuple[str | None, list[str], bool]:
    is_python = bool(argv) and argv[0] in _PYTHON_INTERPS
    i = 1
    while i < len(argv):
        tok = argv[i]
        if tok == "--":
            tail = argv[i + 1:]
            return (tail[0], tail[1:], False) if tail else (None, [], False)
        if tok in inline_flags:
            return None, argv[i + 2:], True
        if not tok.startswith("-"):
            return tok, argv[i + 1:], False
        if is_python and tok in _PYTHON_SAFE_NOARG_FLAGS:
            i += 1
            continue
        return None, argv[1:], True
    return None, [], False


def _handle_equals_operand(
    tok: str, ws_root: str, cwd: Any | None, *, ro_allowed: bool,
) -> tuple[str, str | None] | None:
    flag, val = tok.split("=", 1)
    if not _is_clean_literal(flag) or (val and not _is_clean_literal(val)):
        return (tok, "out")
    if flag in _TOOL_INTEGRATION_RO_FLAGS:
        if not val or not ro_allowed or not _is_safe_external_read(val, ws_root, cwd):
            return (val or tok, "out")
        return None
    return (val, None) if val else None


def _script_tail_operands(
    tail: list[str], ws_root: str, cwd: Any | None, *, ro_allowed: bool,
) -> list[tuple[str, str | None]]:
    operands: list[tuple[str, str | None]] = []
    after_dd = False
    i = 0
    while i < len(tail):
        tok = tail[i]
        if not after_dd and tok == "--":
            after_dd = True
            i += 1
            continue
        if not after_dd and tok in _TOOL_INTEGRATION_RO_FLAGS and i + 1 < len(tail):
            val = tail[i + 1]
            if not (ro_allowed and _is_safe_external_read(val, ws_root, cwd)):
                operands.append((val, "out"))
            i += 2
            continue
        if not after_dd and tok.startswith("--") and "=" in tok:
            item = _handle_equals_operand(tok, ws_root, cwd, ro_allowed=ro_allowed)
            if item is not None:
                operands.append(item)
        elif after_dd or not tok.startswith("-"):
            operands.append((tok, None))
        i += 1
    return operands


def interpreter_operands(
    argv: list[str],
    ws_root: str,
    cwd: Any | None,
    *,
    inline_flags: frozenset[str],
    unsandboxed: bool,
) -> list[tuple[str, str | None]]:
    """Return *(operand, forced_loc)* pairs for interpreter commands."""
    script, tail, saw_inline = _extract_interp_head(argv, inline_flags)
    if saw_inline or script is None:
        return [(tok, None) for tok in tail if not tok.startswith("-")]
    builtin = not unsandboxed and bool(ws_root) and is_builtin_skill_script(script, ws_root, cwd)
    direct_python = bool(argv) and argv[0] in _PYTHON_INTERPS and len(argv) >= 2 and not argv[1].startswith("-")
    ro_allowed = not unsandboxed and bool(ws_root) and direct_python and _is_literal_tool_integration_script(
        script, ws_root, cwd,
    )
    tail_ops = _script_tail_operands(tail, ws_root, cwd, ro_allowed=ro_allowed)
    return tail_ops if (builtin or ro_allowed) else [(script, None), *tail_ops]


def _normalize_cp_options(args: list[str]) -> list[str]:
    out: list[str] = []
    for idx, arg in enumerate(args):
        if arg == "--":
            return out + args[idx:]
        name, _, _ = arg.partition("=")
        out.append(name if name.startswith("--") and name[2:] in _CP_OPTIONAL_VALUE else arg)
    return out


def _is_restricted_ancestor(path_str: str) -> bool:
    from topdown_agent.agent import sensitive_paths

    real = os.path.normpath(os.path.realpath(path_str))
    roots = [
        *sandbox._expand_deny_read(sandbox.default_deny_read()),
        *(str(p) for p in sensitive_paths.product_secret_paths()),
    ]
    return any(path_bounds.str_within(real, os.path.normpath(os.path.realpath(r))) for r in roots)


def _is_dir_source(src: str, ws_root: str, cwd: Any | None) -> bool:
    if src.endswith(("/", "\\")):
        return True
    bases = _deterministic_bases(ws_root, cwd)
    if bases is None:
        return True
    candidates = [src] if Path(src).is_absolute() else [os.path.join(b, src) for b in bases]
    return any(
        os.path.isdir(cand) or os.path.isdir(os.path.realpath(cand)) or _is_restricted_ancestor(cand)
        for cand in candidates
    )


def _parse_cp_invocation(argv: list[str]) -> tuple[list[str], str, bool] | list[tuple[str, str]]:
    for tok in argv[1:]:
        if not _is_clean_literal(tok):
            return [(tok, "out")]
    try:
        flags, positionals = getopt.gnu_getopt(_normalize_cp_options(argv[1:]), _CP_SHORT_FLAGS, _CP_LONG_FLAGS)
    except getopt.GetoptError:
        return [(argv[1] if len(argv) > 1 else argv[0], "out")]
    t_dirs = [val for opt, val in flags if opt in ("-t", "--target-directory")]
    has_no_dir = any(opt in ("-T", "--no-target-directory") for opt, _ in flags)
    if len(t_dirs) > 1 or (t_dirs and has_no_dir):
        return [(t_dirs[-1] if t_dirs else argv[1], "out")]
    is_recursive = any(opt in _CP_RECURSIVE_FLAGS for opt, _ in flags)
    if t_dirs:
        return (positionals, t_dirs[0], is_recursive) if positionals else [(t_dirs[0], "out")]
    if len(positionals) >= 2:
        return positionals[:-1], positionals[-1], is_recursive
    return [(tok, "out") for tok in positionals]


def _classify_cp_operands(
    argv: list[str],
    ws_ctx: tuple[str, Any | None, Callable[[str, str, Any | None], str]],
    tier4_inbounds_fn: Callable[[str, str], bool],
) -> list[tuple[str, str]]:
    ws_root, cwd, where_fn = ws_ctx
    parsed = _parse_cp_invocation(argv)
    if isinstance(parsed, list):
        return parsed
    sources, dest, is_recursive = parsed
    if _deterministic_bases(ws_root, cwd) is None:
        return [(tok, where_fn(tok, ws_root, cwd)) for tok in [*sources, dest]]
    dest_in = tier4_inbounds_fn(dest, ws_root) or where_fn(dest, ws_root, cwd) == "in"
    if not dest_in:
        return [(src, where_fn(src, ws_root, cwd)) for src in sources] + [(dest, "out")]
    out: list[tuple[str, str]] = []
    for src in sources:
        src_loc = where_fn(src, ws_root, cwd)
        ext_ok = (
            not is_recursive and not _is_dir_source(src, ws_root, cwd)
            and _is_safe_external_read(src, ws_root, cwd)
        )
        out.append((src, "in" if src_loc == "in" or ext_ok else "out"))
    out.append((dest, "in"))
    return out


def classify_workspace_operands(
    rule_id: str,
    argv: list[str],
    ws_ctx: tuple[str, Any | None, Callable[[str, str, Any | None], str]],
    *,
    tier4_inbounds_fn: Callable[[str, str], bool],
    inline_flags: frozenset[str],
    unsandboxed: bool,
) -> list[tuple[str, str]]:
    """Classify command operands relative to workspace, applying sandbox exemptions."""
    ws_root, cwd, where_fn = ws_ctx
    if not unsandboxed and rule_id == "workspace-write" and ws_root and argv and argv[0] in _CP_ALLOWED_PROGRAMS:
        return _classify_cp_operands(argv, ws_ctx, tier4_inbounds_fn)
    if rule_id == "interpreter-script":
        items = interpreter_operands(argv, ws_root, cwd, inline_flags=inline_flags, unsandboxed=unsandboxed)
        check_tmp = not unsandboxed and bool(ws_root)
        return [
            (
                op,
                forced if forced is not None else (
                    "in" if check_tmp and _is_sandbox_tmp_str(op, ws_root, cwd) else where_fn(op, ws_root, cwd)
                ),
            )
            for op, forced in items
        ]
    operands = [tok for tok in argv[1:] if not tok.startswith("-")]
    check_t4 = not unsandboxed and rule_id == "workspace-write" and bool(ws_root)
    return [
        (op, "in" if check_t4 and tier4_inbounds_fn(op, ws_root) else where_fn(op, ws_root, cwd))
        for op in operands
    ]


def partition_workspace_operands(
    where: list[tuple[str, str]],
    *,
    windows: bool,
    switch_re: re.Pattern[str],
) -> tuple[list[str], list[str], list[str]]:
    """Split classified workspace operands into (switches, outside, unsure)."""
    outside = [op for op, loc in where if loc == "out"]
    unsure = [op for op, loc in where if loc == "unsure"]
    switches = [op for op in outside if windows and switch_re.match(op)]
    if switches:
        switch_set = set(switches)
        outside = [op for op in outside if op not in switch_set]
    return switches, outside, unsure


def _resolve_strict_draft_target(
    raw: str, base_dir: Path, draft_lex: Path, draft_real: Path,
) -> Path | None:
    if not _is_clean_literal(raw) or _has_dotdot(raw):
        return None
    cand = Path(raw)
    joined = cand if cand.is_absolute() else (base_dir / cand)
    abs_str = os.path.abspath(joined)
    if not path_bounds.str_within(str(draft_lex), abs_str) or abs_str == str(draft_lex):
        return None
    if not _no_symlink_components_under(draft_lex, abs_str):
        return None
    if not path_bounds.is_within_nofollow(draft_real, abs_str, allow_root=False):
        return None
    try:
        resolved = Path(abs_str).resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    if resolved == draft_real or not _contains_resolved(draft_real, resolved):
        return None
    return resolved


def _parse_chmod_args(args: list[str]) -> tuple[str | None, list[str]] | None:
    ref_path: str | None = None
    positionals: list[str] = []
    after_dd = False
    i = 0
    while i < len(args):
        tok = args[i]
        if not after_dd and tok == "--":
            after_dd = True
            i += 1
            continue
        if not after_dd and tok == "--reference":
            if i + 1 >= len(args) or ref_path is not None:
                return None
            ref_path = args[i + 1]
            i += 2
            continue
        if not after_dd and tok.startswith("--reference="):
            if ref_path is not None:
                return None
            ref_path = tok.split("=", 1)[1]
            i += 1
            continue
        if not after_dd and tok.startswith("-"):
            is_short = len(tok) >= 2 and not tok.startswith("--") and set(tok[1:]) <= _CHMOD_SHORT_FLAGS
            if tok not in _CHMOD_NOARG_FLAGS and not is_short:
                return None
            i += 1
            continue
        positionals.append(tok)
        i += 1
    return ref_path, positionals


def _check_chmod_targets(
    ref_path: str | None,
    positionals: list[str],
    ctx: tuple[Path, Path, Path],
) -> bool:
    base_dir, draft_lex, draft_real = ctx
    if ref_path is not None:
        if not positionals or _resolve_strict_draft_target(ref_path, base_dir, draft_lex, draft_real) is None:
            return False
        targets = positionals
    else:
        if len(positionals) < 2:
            return False
        mode, targets = positionals[0], positionals[1:]
        if not _is_clean_literal(mode) or not (_OCTAL_MODE_RE.fullmatch(mode) or _SYM_MODE_RE.fullmatch(mode)):
            return False
    return all(_resolve_strict_draft_target(tgt, base_dir, draft_lex, draft_real) is not None for tgt in targets)


def is_draft_chmod_allowed(
    eval_argv: list[str],
    workspace_root: str | None,
    cwd: Any | None,
    draft_dir: Path | None,
) -> bool:
    """True when literal chmod sets safe permissions strictly inside *draft_dir*."""
    if not eval_argv or not workspace_root or draft_dir is None or eval_argv[0] not in _CHMOD_ALLOWED_PROGRAMS:
        return False
    if not all(_is_clean_literal(tok) for tok in eval_argv):
        return False
    if cwd is not None and (not cwd.known or None in cwd.paths or len(cwd.paths) != 1):
        return False
    parsed = _parse_chmod_args(eval_argv[1:])
    if parsed is None:
        return False
    ws_lex, draft_lex = Path(os.path.abspath(workspace_root)), Path(os.path.abspath(draft_dir))
    if str(draft_lex) == str(ws_lex) or not _no_symlink_components_under(ws_lex, str(draft_lex)):
        return False
    try:
        ws_real, draft_real = Path(os.path.realpath(workspace_root)), Path(os.path.realpath(draft_dir))
    except (OSError, ValueError):
        return False
    if draft_real == ws_real or not _contains_resolved(ws_real, draft_real):
        return False
    base_abs = os.path.abspath(workspace_root if cwd is None else next(iter(cwd.paths)))
    if not _no_symlink_components_under(ws_lex, base_abs):
        return False
    return _check_chmod_targets(parsed[0], parsed[1], (Path(base_abs), draft_lex, draft_real))
