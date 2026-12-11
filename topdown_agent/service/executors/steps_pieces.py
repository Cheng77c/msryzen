"""Piece compilation, rendering, condition evaluation, and static analysis for steps."""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any

from topdown_agent.path_bounds import is_within

from .. import hookkit, safe_regex
from ..declarative import DeclarationError, check_output_name, contained_path
from ..models import InputError, ParamError
from . import steps_items
from .steps_conditions import condition_matches, validate_condition

_DRIVE_PATH = re.compile(r"^[A-Za-z]:[\\/]")
_OUTPUT_PLACEHOLDER_RE = re.compile(r"\{([^{}]*)\}")
_PARAM_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPES = {"int": int, "float": float, "str": str, "num": float, "bool_lower": bool, "bool_int": bool}
_BARE = ("binary", "output_dir", "launcher")
_INPUT_REF_HEADS = frozenset({
    "input", "inputs", "input_rel", "staged_input", "staged_inputs",
    "staged_dir", "input_dirs", "input_stem_path",
})
_MULTI_INPUT_HEADS = frozenset({"inputs", "staged_inputs", "input_dirs"})
_TYPED_FLAG_HEADS = frozenset({"flag", "opt", "present", "nonempty"})
_HEADS = (
    "const", "launcher", "input", "inputs", "input_rel", "staged_input", "staged_inputs",
    "staged_dir", "input_dirs", "input_stem_path", "sibling_binary", "param", "flag", "opt",
    "present", "nonempty", "switch", "bool_pair", "value_flag", "repeat_flag",
    "split_flag", "opt_list", "flag_or_input", "attach", "extra", "script",
    "pack", "output_file", "output_file_rel",
)
_ATTACH_INNER_HEADS = (
    "const", "input", "inputs", "input_rel", "staged_input", "staged_inputs",
    "staged_dir", "input_dirs", "input_stem_path", "output_file", "output_file_rel",
    "param", "flag", "opt", "present", "nonempty",
)
_COND_GROUP_KEYS = frozenset({"when", "args"})
_ADJACENT_FLAG_KINDS = frozenset({
    "flag", "opt", "present", "nonempty", "flag_or_input",
    "opt_list", "repeat_flag", "split_flag", "outdir", "ensure_prefix",
    "param_root_ref", "root_ref", "join_pathsep",
})
_REPEAT_INPUT_KINDS = frozenset({"inputs", "staged_inputs", "input_dirs"})


@dataclass(frozen=True, slots=True)
class RenderContext:
    """Immutable runtime context for rendering compiled step pieces."""

    binary: str
    bound: Mapping[str, list[Path]]
    staged: Mapping[str, list[Path]]
    groups: Mapping[str, Mapping[str, Any]]
    output_dir: Path
    value: Callable[[str], Any]
    params: Mapping[str, Any]
    effective: Mapping[str, Any]
    tool_name: str = ""
    compiled_strip: Mapping[str, Any] = field(default_factory=dict)
    pending_mkdirs: list[tuple[str, str]] = field(default_factory=list)
    outdir_placeholders: frozenset[str] = field(default_factory=frozenset)
    staged_dirs: Mapping[str, Path] = field(default_factory=dict)
    all_inputs: tuple[Path, ...] = ()
    declared_roots: frozenset[str] | None = None
    default_launcher: str | None = None


def _coerce_bool(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no", ""):
            return False
    return bool(raw)


def _cast_value(typ: str, raw: Any) -> str:
    if typ == "bool_lower":
        return "true" if _coerce_bool(raw) else "false"
    if typ == "bool_int":
        return "1" if _coerce_bool(raw) else "0"
    if typ == "num":
        if isinstance(raw, bool):
            raise TypeError(f"bool is not a num: {raw!r}")
        if isinstance(raw, int):
            return str(raw)
        val = float(raw)
        return str(int(val)) if val.is_integer() else str(val)
    return str(_TYPES[typ](raw))


def _script(manifest_dir: Path | None, rel: str, where: str) -> str:
    if manifest_dir is None:
        raise DeclarationError(
            f"{where}: script:{rel} — only a toolpack has a scripts/ directory; "
            f"an in-tree adapter cannot name one")
    rp = Path(rel)
    if not rel or rp.is_absolute() or ".." in rp.parts:
        raise DeclarationError(f"{where}: script:{rel} must be a relative path under scripts/")
    scripts = (Path(manifest_dir) / "scripts").resolve()
    full = (Path(manifest_dir) / rp).resolve()
    if full == scripts or not is_within(scripts, full) or not full.is_file():
        raise DeclarationError(f"{where}: script:{rel} must be an existing file under {scripts}")
    return str(full)


def _pack_file(manifest_dir: Path | None, rel: str, where: str) -> str:
    if manifest_dir is None:
        raise DeclarationError(
            f"{where}: pack:{rel} — only a toolpack has files of its own; "
            f"an in-tree adapter cannot name one")
    if not rel:
        raise DeclarationError(f"{where}: pack: names no file")
    pack = Path(manifest_dir).resolve()
    full = (pack / rel).resolve()
    if Path(rel).is_absolute() or not is_within(pack, full) or not full.is_file():
        raise DeclarationError(
            f"{where}: pack:{rel} must be an existing file inside the toolpack ({pack})")
    return str(full)


def _split_output_file_target(rest: str, groups: Mapping[str, Any] | None) -> tuple[str | None, str]:
    """Extract optional ``<group>:`` prefix while preserving Windows drive paths and ``{param:...}``."""
    colon_idx = rest.find(":")
    if colon_idx == -1 or _DRIVE_PATH.match(rest):
        return None, rest
    brace_idx = rest.find("{")
    if brace_idx != -1 and colon_idx > brace_idx:
        return None, rest
    group, _, pattern = rest.partition(":")
    # Single-letter prefix without a path separator (e.g. 'D:bad.out') is treated
    # as a drive-relative path unless it names a declared input group (e.g. 's:').
    if len(group) == 1 and (groups is None or group not in groups):
        return None, rest
    return group or None, pattern


def _output_file_placeholders(piece: str, pattern: str, where: str) -> tuple[str, ...]:
    param_names: list[str] = []
    pos = 0
    for m in _OUTPUT_PLACEHOLDER_RE.finditer(pattern):
        if "{" in pattern[pos : m.start()] or "}" in pattern[pos : m.start()]:
            raise DeclarationError(f"{where}: {piece!r} has unmatched brace in pattern")
        expr = m.group(1)
        if expr == "stem":
            pass
        elif expr.startswith("param:") and _PARAM_IDENT_RE.match(expr[6:]):
            if expr[6:] not in param_names:
                param_names.append(expr[6:])
        else:
            raise DeclarationError(f"{where}: {piece!r} has unsupported placeholder {{{expr}}}")
        pos = m.end()
    if "{" in pattern[pos:] or "}" in pattern[pos:]:
        raise DeclarationError(f"{where}: {piece!r} has unmatched brace in pattern")
    return tuple(param_names)


def parse_output_file(piece: str, rest: str, groups: Mapping[str, Any] | None,
                      where: str) -> tuple[str | None, str, tuple[str, ...]]:
    """Split ``output_file[_rel]:[<group>:]<pattern>`` and validate relative containment."""
    group, pattern = _split_output_file_target(rest, groups)
    if group is not None and groups is not None and group not in groups:
        raise DeclarationError(f"{where}: {piece!r} names undeclared input group {group!r}")
    if "*" in pattern or "?" in pattern:
        raise DeclarationError(
            f"{where}: {piece!r} contains glob wildcard characters ('*' or '?'); "
            f"`output_file:` must name a concrete CLI path under output_dir "
            f"(using optional {{stem}} substitution), whereas glob matching belongs "
            f"in expected_output_patterns / outputs[].pattern")
    param_names = _output_file_placeholders(piece, pattern, where)
    sample = _OUTPUT_PLACEHOLDER_RE.sub(lambda m: "stem" if m.group(1) == "stem" else "param", pattern)
    check_output_name(sample, f"{where}: {piece!r}")
    return group, pattern, param_names


def _input_stem(p: Path) -> str:
    """Extract filename stem consistently for both POSIX and Windows paths."""
    s = str(p)
    return (PureWindowsPath(s) if "\\" in s else Path(s)).stem


def transformed_stem(
    p: Path,
    compiled_re: Any,
    *,
    tool_name: str = "",
    group_name: str | None = None,
) -> str:
    """Return the input stem with optional trailing ``strip_suffix_regex`` removed."""
    stem = _input_stem(p)
    if compiled_re is None:
        return stem
    try:
        stripped = safe_regex.sub_bounded(compiled_re, "", stem, count=1)
    except safe_regex.RegexTimeoutError as exc:
        rule_label = f"inputs.{group_name}.strip_suffix_regex" if group_name else "strip_suffix_regex"
        raise InputError(
            f"step '{tool_name}' [{rule_label}]: strip_suffix_regex timed out for input {p.name!r}",
        ) from exc
    return stripped if stripped else stem


def _input_stem_path(p: Path, compiled_re: Any, *, tool_name: str = "", group_name: str | None = None) -> str:
    stem = transformed_stem(p, compiled_re, tool_name=tool_name, group_name=group_name)
    raw = str(p)
    if "\\" in raw:
        return str(PureWindowsPath(raw).with_name(stem))
    return str(p.with_name(stem))


def _split_name_fallback(name_part: str, typ: str | None, piece: str, where: str) -> tuple[str, bool, str | None]:
    if "|" not in name_part:
        return name_part, False, None
    name, _, fallback = name_part.partition("|")
    if not name:
        raise DeclarationError(f"{where}: {piece!r} names no param before '|'")
    if typ in ("int", "float", "num"):
        try:
            _cast_value(typ, fallback)
        except (TypeError, ValueError) as exc:
            raise DeclarationError(f"{where}: {piece!r} has invalid {typ} fallback {fallback!r}") from exc
    return name, True, fallback


def _compile_typed(head: str, piece: str, rest: str, where: str) -> tuple:
    flag, eq, typed = rest.partition("=")
    typ, colon, name_part = typed.partition(":")
    if not (flag and eq and colon and name_part) or typ not in _TYPES:
        raise DeclarationError(
            f"{where}: {piece!r} must read {head}:<flag>=<{'|'.join(_TYPES)}>:<param>")
    if head == "flag":
        name, has_fb, fb = _split_name_fallback(name_part, typ, piece, where)
        return ("flag", flag, typ, name, has_fb, fb)
    if "|" in name_part:
        raise DeclarationError(f"{where}: fallback '|...' is supported only on flag:, not {head}:")
    return (head, flag, typ, name_part)


def _compile_param(piece: str, rest: str, where: str) -> tuple:
    if not rest:
        raise DeclarationError(f"{where}: {piece!r} names no param")
    if ":" in rest:
        typ, _, name_part = rest.partition(":")
        if typ not in _TYPES or not name_part:
            raise DeclarationError(f"{where}: {piece!r} must read param:[<{'|'.join(_TYPES)}>:]<param>[|<fallback>]")
    else:
        typ, name_part = None, rest
    name, has_fb, fb = _split_name_fallback(name_part, typ, piece, where)
    return ("param", typ, name, has_fb, fb)


def _compile_switch(piece: str, rest: str, where: str) -> tuple:
    flag, eq, name = rest.partition("=")
    if not (flag and eq and name):
        raise DeclarationError(f"{where}: {piece!r} must read switch:<flag>=<param>")
    return ("switch", flag, name)


def _compile_bool_pair(piece: str, rest: str, where: str) -> tuple:
    # rpartition("=") preserves '=' inside a flag such as --zlib=off.
    flags_part, eq, raw_name = rest.rpartition("=")
    true_flag, bar, false_flag = flags_part.partition("|")
    present_only = raw_name.startswith("?")
    name = raw_name[1:] if present_only else raw_name
    if not (eq and bar and true_flag and false_flag and name):
        raise DeclarationError(f"{where}: {piece!r} must read bool_pair:<true_flag>|<false_flag>=[?]<param>")
    return ("bool_pair", true_flag, false_flag, name, present_only)


def _compile_value_flag(piece: str, rest: str, where: str) -> tuple:
    raw_name, eq, pairs_str = rest.partition("=")
    present_only = raw_name.startswith("?")
    name = raw_name[1:] if present_only else raw_name
    if not (eq and name and pairs_str):
        raise DeclarationError(f"{where}: {piece!r} must read value_flag:[?]<param>=<val>:<flag>,...")
    mapping: dict[str, str] = {}
    for entry in pairs_str.split(","):
        key, colon, flag = entry.partition(":")
        if not (key and colon and flag) or key in mapping:
            raise DeclarationError(f"{where}: {piece!r} has invalid or duplicate mapping {entry!r}")
        mapping[key] = flag
    return ("value_flag", name, tuple(mapping.items()), present_only)


def _compile_repeat_flag(piece: str, rest: str, groups: Mapping[str, Any], where: str) -> tuple:
    flag, eq, rhs = rest.partition("=")
    if not (flag and eq and rhs):
        raise DeclarationError(f"{where}: {piece!r} must read repeat_flag:<flag>=<param|inputs:group>")
    if ":" not in rhs:
        return ("repeat_flag", flag, "param", rhs)
    src_kind, _, target = rhs.partition(":")
    if src_kind == "param" and target:
        return ("repeat_flag", flag, "param", target)
    if src_kind in _REPEAT_INPUT_KINDS:
        if target not in groups:
            raise DeclarationError(f"{where}: {piece!r} names undeclared input group {target!r}")
        return ("repeat_flag", flag, src_kind, target)
    raise DeclarationError(f"{where}: {piece!r} has unknown repeat source {src_kind!r}")


def _compile_split_flag(piece: str, rest: str, where: str) -> tuple:
    flag, eq, rhs = rest.partition("=")
    sep, colon, name = rhs.rpartition(":")
    if not (flag and eq and sep and colon and name):
        raise DeclarationError(f"{where}: {piece!r} must read split_flag:<flag>=<sep>:<param>")
    return ("split_flag", flag, sep, name)


def _compile_opt_list(piece: str, rest: str, where: str) -> tuple:
    flag, eq, name = rest.partition("=")
    if not (flag and eq and name):
        raise DeclarationError(f"{where}: {piece!r} must read opt_list:<flag>=<param>")
    return ("opt_list", flag, name)


def _compile_flag_or_input(piece: str, rest: str, groups: Mapping[str, Any], where: str) -> tuple:
    flag, eq, rhs = rest.partition("=")
    name, colon, group = rhs.partition(":")
    if not (flag and eq and name and colon and group):
        raise DeclarationError(f"{where}: {piece!r} must read flag_or_input:<flag>=<param>:<group>")
    if group not in groups:
        raise DeclarationError(f"{where}: {piece!r} names undeclared input group {group!r}")
    return ("flag_or_input", flag, name, group)


def _compile_sibling_binary(piece: str, rest: str, where: str) -> tuple:
    if not rest or "/" in rest or "\\" in rest or rest in (".", ".."):
        raise DeclarationError(f"{where}: {piece!r} must name a bare sibling filename")
    return ("sibling_binary", rest)


def _split_attach(rest: str) -> tuple[str, str] | None:
    idx = rest.find(":")
    while idx != -1:
        prefix = rest[:idx]
        inner = rest[idx + 1:]
        if prefix and inner:
            if inner == "output_dir":
                return prefix, inner
            in_head, in_sep, _ = inner.partition(":")
            if in_sep and in_head in _ATTACH_INNER_HEADS:
                return prefix, inner
        idx = rest.find(":", idx + 1)
    return None


def _compile_attach_inner(inner: str, groups: Mapping[str, Any], where: str) -> tuple:
    if inner == "output_dir":
        return ("output_dir",)
    head, _, rest = inner.partition(":")
    if head in _TYPED_FLAG_HEADS:
        typ, colon, name_part = rest.partition(":")
        if not (colon and name_part) or typ not in _TYPES:
            raise DeclarationError(f"{where}: attach inner {inner!r} must read {head}:<type>:<param>")
        if head == "flag":
            name, has_fb, fb = _split_name_fallback(name_part, typ, inner, where)
            return ("attach_val", "flag", typ, name, has_fb, fb)
        if "|" in name_part:
            raise DeclarationError(f"{where}: fallback '|...' is supported only on flag:, not {head}:")
        return ("attach_val", head, typ, name_part)
    return compile_piece(inner, groups, None, where)


def _compile_attach(piece: str, rest: str, groups: Mapping[str, Any], where: str) -> tuple:
    split = _split_attach(rest)
    if split is None:
        raise DeclarationError(f"{where}: {piece!r} must read attach:<prefix>:<value_piece>")
    prefix, inner = split
    return ("attach", prefix, _compile_attach_inner(inner, groups, where))


def _compile_input_ref(head: str, piece: str, rest: str, groups: Mapping[str, Any], where: str) -> tuple:
    if rest not in groups:
        raise DeclarationError(f"{where}: {piece!r} names undeclared input group {rest!r}")
    return (head, rest)


def _compile_conditional(piece: dict[str, Any], groups: Mapping[str, Any],
                         manifest_dir: Path | None, where: str) -> tuple:
    unknown = set(piece) - _COND_GROUP_KEYS
    if unknown or set(piece) != _COND_GROUP_KEYS:
        raise DeclarationError(f"{where}: conditional arg group must have exact keys ['when', 'args']")
    raw_args = piece["args"]
    if not isinstance(raw_args, list) or not raw_args:
        raise DeclarationError(f"{where}: conditional arg group `args` must be a non-empty list")
    cond = validate_condition(piece["when"], groups, where)
    compiled = tuple(compile_piece(item, groups, manifest_dir, where) for item in raw_args)
    return ("when", cond, compiled)


def compile_piece(piece: Any, groups: Mapping[str, Any], manifest_dir: Path | None, where: str) -> tuple:
    """Compile one declarative arg piece or conditional group into an internal tuple."""
    if isinstance(piece, dict):
        if "outdir" in piece:
            return steps_items.compile_outdir(piece, where)
        if "ensure_prefix" in piece:
            return steps_items.compile_ensure_prefix(piece, where)
        if "fallback_root_ref" in piece:
            return steps_items.compile_param_root_ref(piece, where)
        if "root_ref" in piece:
            return steps_items.compile_root_ref(piece, where)
        if "join_pathsep" in piece:
            return steps_items.compile_join_pathsep(piece, groups, manifest_dir, where, compile_piece)
        return _compile_conditional(piece, groups, manifest_dir, where)
    if piece in _BARE:
        return (piece,)
    head, sep, rest = piece.partition(":") if isinstance(piece, str) else ("", "", "")
    if not sep or head not in _HEADS:
        raise DeclarationError(
            f"{where}: unknown piece {piece!r}; pieces are {list(_BARE)} and "
            f"{[h + ':' for h in _HEADS]}")
    return _compile_headed(head, piece, rest, groups, manifest_dir, where)


def _compile_headed(
    head: str, piece: str, rest: str, groups: Mapping[str, Any], manifest_dir: Path | None, where: str,
) -> tuple:
    if head == "const":
        return ("const", rest)
    if head == "launcher":
        if rest != "default":
            raise DeclarationError(f"{where}: {piece!r} only supports 'launcher:default'")
        return ("launcher_default",)
    if head in _INPUT_REF_HEADS:
        return _compile_input_ref(head, piece, rest, groups, where)
    if head in _TYPED_FLAG_HEADS:
        return _compile_typed(head, piece, rest, where)
    if head in ("output_file", "output_file_rel"):
        group, pattern, param_names = parse_output_file(piece, rest, groups, where)
        return (head, group, pattern, param_names)
    return _compile_special(head, piece, rest, groups, manifest_dir, where)


def _compile_special(
    head: str, piece: str, rest: str, groups: Mapping[str, Any], manifest_dir: Path | None, where: str,
) -> tuple:
    simple = {
        "switch": lambda: _compile_switch(piece, rest, where),
        "bool_pair": lambda: _compile_bool_pair(piece, rest, where),
        "value_flag": lambda: _compile_value_flag(piece, rest, where),
        "repeat_flag": lambda: _compile_repeat_flag(piece, rest, groups, where),
        "split_flag": lambda: _compile_split_flag(piece, rest, where),
        "opt_list": lambda: _compile_opt_list(piece, rest, where),
        "flag_or_input": lambda: _compile_flag_or_input(piece, rest, groups, where),
        "attach": lambda: _compile_attach(piece, rest, groups, where),
        "sibling_binary": lambda: _compile_sibling_binary(piece, rest, where),
        "param": lambda: _compile_param(piece, rest, where),
        "script": lambda: ("script", _script(manifest_dir, rest, where)),
        "pack": lambda: ("pack", _pack_file(manifest_dir, rest, where)),
    }
    if head in simple:
        return simple[head]()
    if not rest:
        raise DeclarationError(f"{where}: {piece!r} names no param")
    return (head, rest)


def _render_output_file(piece: tuple, ctx: RenderContext) -> list[str]:
    kind, group, pattern, param_names = piece
    src_group = group
    if group is not None:
        got = ctx.bound.get(group) or []
        src = got[0] if got else None
    else:
        src = None
    if src is None:
        src_group, src = next(((g, ps[0]) for g, ps in ctx.bound.items() if ps), (None, None))
    strip_re = ctx.compiled_strip.get(src_group) if src_group else None
    stem = (
        transformed_stem(src, strip_re, tool_name=ctx.tool_name, group_name=src_group)
        if src is not None
        else "output"
    )
    rel = pattern.replace("{stem}", stem)
    for pname in param_names:
        raw = ctx.value(pname)
        val = str(raw).strip() if raw is not None else ""
        if not val or "/" in val or "\\" in val or ".." in val or "\x00" in val:
            raise ParamError(f"step '{ctx.tool_name}': invalid output name segment for param {pname!r}: {raw!r}")
        rel = rel.replace(f"{{param:{pname}}}", val)
    resolved = contained_path(ctx.output_dir, rel, f"{kind}:{pattern}")
    return [rel] if kind == "output_file_rel" else [str(resolved)]


def _render_input(kind: str, group: str, ctx: RenderContext) -> list[str]:
    got = ctx.bound[group]
    if kind == "inputs":
        return [str(p) for p in got]
    if kind == "staged_inputs":
        return [str(p) for p in ctx.staged[group]]
    if kind == "staged_input":
        staged = ctx.staged[group]
        return [str(staged[0])] if staged else []
    if kind == "staged_dir":
        if group in ctx.staged_dirs:
            return [str(ctx.staged_dirs[group])]
        staged = ctx.staged[group]
        return [str(staged[0].parent)] if staged else []
    if kind == "input_dirs":
        return [str(d) for d in dict.fromkeys(p.parent for p in got)]
    if not got:
        return []
    if kind == "input_stem_path":
        return [_input_stem_path(got[0], ctx.compiled_strip.get(group), tool_name=ctx.tool_name, group_name=group)]
    if kind == "input_rel" and got[0].parent == ctx.output_dir:
        return [got[0].name]
    return [str(got[0])]


def _render_typed_val(mode: str, typ: str, name: str, ctx: RenderContext,
                      *, has_fb: bool = False, fb: str | None = None) -> str | None:
    if mode == "flag":
        raw = ctx.value(name)
        if raw is None and has_fb:
            raw = fb
        return _cast_value(typ, raw)
    if mode == "present":
        raw = ctx.params.get(name)
        return None if raw is None else _cast_value(typ, raw)
    if mode == "nonempty":
        raw = ctx.params.get(name)
        return None if raw is None or raw == "" else _cast_value(typ, raw)
    raw = ctx.value(name)
    if isinstance(raw, str):
        raw = raw.strip()
    if not raw:
        return None
    if typ in ("int", "float", "num") and not _TYPES[typ](raw):
        return None
    return _cast_value(typ, raw)


def _render_typed(piece: tuple, ctx: RenderContext) -> list[str]:
    kind, flag, typ, name = piece[:4]
    has_fb, fb = (piece[4], piece[5]) if kind == "flag" else (False, None)
    rendered = _render_typed_val(kind, typ, name, ctx, has_fb=has_fb, fb=fb)
    return [] if rendered is None else [flag, rendered]


def _render_param(piece: tuple, ctx: RenderContext) -> list[str]:
    _, typ, name, has_fb, fb = piece
    raw = ctx.value(name)
    if raw is None and has_fb:
        raw = fb
    return [str(raw)] if typ is None else [_cast_value(typ, raw)]


def _render_bool_pair(piece: tuple, ctx: RenderContext) -> list[str]:
    _, true_flag, false_flag, name, present_only = piece
    raw = ctx.params.get(name) if present_only else ctx.value(name)
    if raw is None:
        return []
    return [true_flag] if raw else [false_flag]


def _render_value_flag(piece: tuple, ctx: RenderContext) -> list[str]:
    _, name, pairs, present_only = piece
    raw = ctx.params.get(name) if present_only else ctx.value(name)
    if raw is None:
        return []
    if isinstance(raw, bool):
        key = "true" if raw else "false"
    elif isinstance(raw, float) and raw.is_integer():
        key = str(int(raw))
    else:
        key = str(raw)
    mapping = dict(pairs)
    return [mapping[key]] if key in mapping else []


def _render_repeat_flag(piece: tuple, ctx: RenderContext) -> list[str]:
    _, flag, src_kind, target = piece
    if src_kind in _REPEAT_INPUT_KINDS:
        items = _render_input(src_kind, target, ctx)
    else:
        raw = ctx.value(target)
        if raw is None or raw == "":
            return []
        items = [str(x) for x in raw] if isinstance(raw, (list, tuple)) else [str(raw)]
    return [tok for item in items for tok in (flag, item)]


def _render_split_flag(piece: tuple, ctx: RenderContext) -> list[str]:
    _, flag, sep, name = piece
    raw = ctx.value(name)
    if raw is None:
        return []
    return [tok for part in str(raw).split(sep) if (item := part.strip()) for tok in (flag, item)]


def _render_opt_list(piece: tuple, ctx: RenderContext) -> list[str]:
    _, flag, name = piece
    raw = ctx.value(name)
    if not raw:
        return []
    if isinstance(raw, (list, tuple)):
        items = [str(x) for x in raw]
        return [flag, *items] if items else []
    text = str(raw).strip() if isinstance(raw, str) else str(raw)
    return [flag, text] if text else []


def _render_flag_or_input(piece: tuple, ctx: RenderContext) -> list[str]:
    _, flag, name, group = piece
    raw = ctx.value(name)
    text = str(raw).strip() if raw is not None else ""
    if text:
        return [flag, text]
    got = ctx.bound[group]
    return [flag, str(got[0])] if got else []


def _render_sibling_binary(name: str, binary: str) -> list[str]:
    if not binary:
        return [name]
    if binary.endswith(("/", "\\")):
        return [binary + name]
    return [re.sub(r"[^/\\]+$", name, binary)]


def _render_attach(piece: tuple, ctx: RenderContext) -> list[str]:
    _, prefix, inner = piece
    if inner[0] == "attach_val":
        mode, typ, name = inner[1:4]
        has_fb, fb = (inner[4], inner[5]) if mode == "flag" else (False, None)
        val = _render_typed_val(mode, typ, name, ctx, has_fb=has_fb, fb=fb)
        return [] if val is None else [prefix + val]
    return [prefix + tok for tok in render_piece(inner, ctx)]


def _render_launcher_default(_piece: tuple, ctx: RenderContext) -> list[str]:
    raw_launcher = ctx.params.get("launcher_path")
    selected = str(raw_launcher).strip() if raw_launcher else ""
    if selected:
        return [selected]
    if ctx.default_launcher:
        return [ctx.default_launcher]
    raise ParamError(f"step '{ctx.tool_name}': launcher:default has no configured or declared launcher")


def render_piece(piece: tuple, ctx: RenderContext) -> list[str]:
    """Render one compiled piece or conditional group into zero or more argv tokens."""
    kind = piece[0]
    if kind == "when":
        if not condition_matches(piece[1], ctx.effective, ctx.bound, all_inputs=ctx.all_inputs):
            return []
        return [tok for child in piece[2] for tok in render_piece(child, ctx)]
    if kind == "binary":
        return [ctx.binary]
    if kind == "launcher":
        launcher = ctx.params.get("launcher_path")
        return [str(launcher)] if launcher else []
    if kind == "output_dir":
        return [str(ctx.output_dir)]
    if kind in ("const", "script", "pack"):
        return [piece[1]]
    if kind in _INPUT_REF_HEADS:
        return _render_input(kind, piece[1], ctx)
    if kind in _TYPED_FLAG_HEADS:
        return _render_typed(piece, ctx)
    return _render_extended(kind, piece, ctx)


_EXTENDED_RENDERERS: dict[str, Callable[[tuple, RenderContext], list[str]]] = {
    "launcher_default": _render_launcher_default,
    "switch": lambda p, c: [p[1]] if c.value(p[2]) else [],
    "param": _render_param,
    "output_file": _render_output_file,
    "output_file_rel": _render_output_file,
    "sibling_binary": lambda p, c: _render_sibling_binary(p[1], c.binary),
    "attach": _render_attach,
    "bool_pair": _render_bool_pair,
    "value_flag": _render_value_flag,
    "repeat_flag": _render_repeat_flag,
    "split_flag": _render_split_flag,
    "opt_list": _render_opt_list,
    "flag_or_input": _render_flag_or_input,
    "outdir": steps_items.render_outdir,
    "ensure_prefix": steps_items.render_ensure_prefix,
    "param_root_ref": steps_items.render_param_root_ref,
    "root_ref": steps_items.render_root_ref,
    "join_pathsep": lambda p, c: steps_items.render_join_pathsep(p, c, render_piece),
    "extra": lambda p, c: hookkit.extra_argv(c.value(p[1])),
}


def _render_extended(kind: str, piece: tuple, ctx: RenderContext) -> list[str]:
    return _EXTENDED_RENDERERS[kind](piece, ctx)
