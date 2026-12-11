"""Dict-form arg item compilation, launcher fallback, and rendering helpers for ``steps``."""
from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from topdown_agent.path_bounds import is_within, is_within_nofollow

from .. import beneath_io, jvm_heap, message_templates, roots
from ..declarative import DeclarationError, check_output_name, contained_path
from ..models import InputError, ParamError
from .steps_conditions import STEPS_ROOT_NAME_RE

_DRIVE_PATH = re.compile(r"^[A-Za-z]:[\\/]")
_OUTDIR_ITEM_KEYS = frozenset({"outdir", "default", "id", "code", "message"})
_ENSURE_PREFIX_KEYS = frozenset({"ensure_prefix", "param", "flag", "attached"})
_FALLBACK_ROOT_REF_ITEM_KEYS = frozenset({"param", "flag", "attached", "fallback_root_ref"})
_ROOT_REF_ITEM_KEYS = frozenset({"root_ref", "flag", "attached"})
_JOIN_PATHSEP_ITEM_KEYS = frozenset({"join_pathsep", "flag", "attached"})
_ROOT_REF_KEYS = frozenset({"root", "path"})
_RUNTIME_NAME_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_.-]*)")
_EXEC_OR_JAR_SUFFIXES = (".jar", ".exe", ".dll")
_LAUNCHER_PIECES = frozenset({"launcher", "launcher:default"})

#: Generic runtime names from ``suite.yml`` ``runtime`` mapped to executable fallbacks (D6: no tool names).
GENERIC_RUNTIME_INTERPRETERS: Mapping[str, str] = {
    "java": "java",
    "python": "python",
    "python3": "python3",
    "dotnet": "dotnet",
    "mono": "mono",
    "wine": "wine",
    "perl": "perl",
    "r": "Rscript",
    "rscript": "Rscript",
}

#: Piece kinds forbidden inside single-value contexts (``join_pathsep`` items, ``render_config`` values).
VALUE_ONLY_FORBIDDEN_KINDS = frozenset({
    "flag", "opt", "present", "nonempty", "switch", "bool_pair", "value_flag",
    "repeat_flag", "split_flag", "opt_list", "flag_or_input", "extra", "when",
    "outdir", "ensure_prefix", "inputs", "staged_inputs", "input_dirs",
})


def _runtime_interpreter(runtime_entries: Any) -> str | None:
    if not isinstance(runtime_entries, (list, tuple)):
        return None
    for entry in runtime_entries:
        if not isinstance(entry, str):
            continue
        match = _RUNTIME_NAME_RE.match(entry.strip())
        if match and (interp := GENERIC_RUNTIME_INTERPRETERS.get(match.group(1).lower())):
            return interp
    return None


def resolve_declared_launcher(source: Any, suite_data: Mapping[str, Any] | None = None) -> str | None:
    """Resolve the declared fallback interpreter from ``binary`` or ``suite.runtime`` (D6)."""
    if source is None:
        return None
    if isinstance(source, Mapping):
        binary = source.get("binary")
        if isinstance(binary, Mapping):
            launcher = binary.get("launcher")
            if isinstance(launcher, str) and launcher.strip():
                return launcher.strip()
            if binary.get("java_launched") is True:
                return "java"
        return _runtime_interpreter(suite_data.get("runtime") if isinstance(suite_data, Mapping) else None)
    launcher = getattr(source, "launcher", None)
    if isinstance(launcher, str) and launcher.strip():
        return launcher.strip()
    if getattr(source, "java_launched", False):
        return "java"
    pack = getattr(source, "pack", None)
    suite = getattr(pack, "suite", None) if pack is not None else suite_data
    return _runtime_interpreter(suite.get("runtime") if isinstance(suite, Mapping) else None)


def _is_exec_or_jar_ref(text: str) -> bool:
    return text.lower().endswith(_EXEC_OR_JAR_SUFFIXES)


def _extract_head_ref(head: Any) -> str | None:
    if isinstance(head, str):
        if head.startswith("const:"):
            tok = head[len("const:") :]
            return tok if tok and not tok.startswith("-") else None
        if head.startswith("sibling_binary:"):
            return head[len("sibling_binary:") :] or None
        return None
    if isinstance(head, Mapping) and not head.get("flag"):
        for key in ("root_ref", "fallback_root_ref"):
            ref = head.get(key)
            if isinstance(ref, Mapping) and isinstance(ref.get("path"), str) and ref["path"]:
                return ref["path"]
    return None


def _collect_nested_exec_refs(items: Any, out: list[str]) -> None:
    for item in items if isinstance(items, list) else ():
        if isinstance(item, str):
            if item.startswith("sibling_binary:") and (ref := item[len("sibling_binary:") :]):
                out.append(ref)
            elif item.startswith("const:") and (tok := item[len("const:") :]) and _is_exec_or_jar_ref(tok):
                out.append(tok)
        elif isinstance(item, Mapping):
            _collect_mapping_exec_refs(item, out)


def _collect_mapping_exec_refs(item: Mapping[str, Any], out: list[str]) -> None:
    if isinstance(item.get("args"), list):
        _collect_nested_exec_refs(item["args"], out)
    if isinstance(item.get("join_pathsep"), list):
        _collect_nested_exec_refs(item["join_pathsep"], out)
    for key in ("root_ref", "fallback_root_ref"):
        ref = item.get(key)
        if isinstance(ref, Mapping) and isinstance(ref.get("path"), str) and _is_exec_or_jar_ref(ref["path"]):
            out.append(ref["path"])


def iter_step_executable_refs(args: Any) -> list[str]:
    """Return executable and JAR path/token references declared in one step's ``args``."""
    if not isinstance(args, list) or not args:
        return []
    out: list[str] = []
    head = args[1] if isinstance(args[0], str) and args[0] in _LAUNCHER_PIECES and len(args) > 1 else args[0]
    if head_ref := _extract_head_ref(head):
        out.append(head_ref)
    _collect_nested_exec_refs(args, out)
    return list(dict.fromkeys(out))


def _validate_flag_attached(piece: Mapping[str, Any], label: str, where: str) -> tuple[str | None, bool]:
    flag = piece.get("flag")
    if flag is not None and (not isinstance(flag, str) or not flag):
        raise DeclarationError(f"{where}: {label} 'flag' must be a non-empty string")
    attached = piece.get("attached", False)
    if not isinstance(attached, bool):
        raise DeclarationError(f"{where}: {label} 'attached' must be a boolean")
    if attached and not flag:
        raise DeclarationError(f"{where}: {label} 'attached: true' requires 'flag'")
    return flag, attached


def _validate_root_ref(ref: Any, label: str, where: str) -> tuple[str, str]:
    if not isinstance(ref, Mapping) or set(ref) != _ROOT_REF_KEYS:
        raise DeclarationError(f"{where}: {label} must have exact keys ['path', 'root']")
    root_name = ref.get("root")
    if not isinstance(root_name, str) or not STEPS_ROOT_NAME_RE.fullmatch(root_name):
        raise DeclarationError(f"{where}: {label}.root {root_name!r} is not a valid root identifier")
    rel_path = check_output_name(ref.get("path"), f"{where}: {label}.path")
    return root_name, rel_path


def _emit_flag_value(flag: str | None, attached: bool, value: str) -> list[str]:
    if not flag:
        return [value]
    return [flag + value] if attached else [flag, value]


def compile_outdir(piece: Mapping[str, Any], where: str) -> tuple:
    """Compile an ``{outdir: '<flag>=<param>', ...}`` item."""
    unknown = set(piece) - _OUTDIR_ITEM_KEYS
    if unknown:
        raise DeclarationError(f"{where}: outdir item has unknown keys {sorted(unknown)}")
    raw = piece.get("outdir")
    flag, eq, param = raw.partition("=") if isinstance(raw, str) else ("", "", "")
    if not (flag and eq and param):
        raise DeclarationError(f"{where}: outdir item {raw!r} must read '<flag>=<param>'")
    default = (
        check_output_name(piece["default"], f"{where}: outdir default")
        if "default" in piece
        else None
    )
    msg = piece.get("message")
    if msg is not None and (not isinstance(msg, str) or not msg.strip()):
        raise DeclarationError(f"{where}: outdir message must be a non-empty string")
    raw_label = piece.get("id") or piece.get("code")
    rule_label = str(raw_label) if raw_label else None
    return ("outdir", flag, param, default, rule_label, msg)


def compile_ensure_prefix(piece: Mapping[str, Any], where: str) -> tuple:
    """Compile an ``{ensure_prefix: '<prefix>', param: '<param>', ...}`` item."""
    unknown = set(piece) - _ENSURE_PREFIX_KEYS
    if unknown:
        raise DeclarationError(f"{where}: ensure_prefix item has unknown keys {sorted(unknown)}")
    prefix = piece.get("ensure_prefix")
    param = piece.get("param")
    if not isinstance(prefix, str) or not prefix:
        raise DeclarationError(f"{where}: ensure_prefix must be a non-empty string")
    if not isinstance(param, str) or not param:
        raise DeclarationError(f"{where}: ensure_prefix.param must be a non-empty string")
    flag, attached = _validate_flag_attached(piece, "ensure_prefix", where)
    return ("ensure_prefix", flag, param, prefix, attached)


def compile_param_root_ref(piece: Mapping[str, Any], where: str) -> tuple:
    """Compile a ``{param, flag?, attached?, fallback_root_ref: {root, path}}`` item."""
    unknown = set(piece) - _FALLBACK_ROOT_REF_ITEM_KEYS
    if unknown:
        raise DeclarationError(f"{where}: fallback_root_ref item has unknown keys {sorted(unknown)}")
    param = piece.get("param")
    if not isinstance(param, str) or not param:
        raise DeclarationError(f"{where}: fallback_root_ref item requires a non-empty 'param'")
    flag, attached = _validate_flag_attached(piece, "fallback_root_ref", where)
    root_name, rel_path = _validate_root_ref(piece.get("fallback_root_ref"), "fallback_root_ref", where)
    return ("param_root_ref", flag, param, root_name, rel_path, attached)


def compile_root_ref(piece: Mapping[str, Any], where: str) -> tuple:
    """Compile a ``{root_ref: {root, path}, flag?, attached?}`` item."""
    unknown = set(piece) - _ROOT_REF_ITEM_KEYS
    if unknown:
        raise DeclarationError(f"{where}: root_ref item has unknown keys {sorted(unknown)}")
    flag, attached = _validate_flag_attached(piece, "root_ref", where)
    root_name, rel_path = _validate_root_ref(piece.get("root_ref"), "root_ref", where)
    return ("root_ref", flag, root_name, rel_path, attached)


def compile_value_piece(
    item: Any,
    groups: Mapping[str, Any],
    manifest_dir: Path | None,
    where: str,
    compile_fn: Callable[[Any, Mapping[str, Any], Path | None, str], tuple],
    *,
    allow_join: bool = False,
) -> tuple:
    """Compile a single-value piece for ``join_pathsep`` or ``render_config`` fields."""
    if isinstance(item, Mapping):
        if "flag" in item or "attached" in item:
            raise DeclarationError(f"{where}: value item must not declare 'flag' or 'attached'")
        if "fallback_root_ref" in item:
            return compile_param_root_ref(item, where)
        if "root_ref" in item:
            return compile_root_ref(item, where)
        if allow_join and "join_pathsep" in item:
            return compile_join_pathsep(item, groups, manifest_dir, where, compile_fn)
        raise DeclarationError(f"{where}: unsupported value mapping keys {sorted(item)}")
    compiled = compile_fn(item, groups, manifest_dir, where)
    inner_kind = compiled[2][0] if compiled[0] == "attach" and isinstance(compiled[2], tuple) else None
    if compiled[0] in VALUE_ONLY_FORBIDDEN_KINDS or inner_kind in VALUE_ONLY_FORBIDDEN_KINDS:
        raise DeclarationError(f"{where}: piece {item!r} is not allowed in a single-value context")
    return compiled


def compile_join_pathsep(
    piece: Mapping[str, Any],
    groups: Mapping[str, Any],
    manifest_dir: Path | None,
    where: str,
    compile_fn: Callable[[Any, Mapping[str, Any], Path | None, str], tuple],
) -> tuple:
    """Compile a ``{join_pathsep: [...], flag?, attached?}`` item."""
    unknown = set(piece) - _JOIN_PATHSEP_ITEM_KEYS
    if unknown:
        raise DeclarationError(f"{where}: join_pathsep item has unknown keys {sorted(unknown)}")
    flag, attached = _validate_flag_attached(piece, "join_pathsep", where)
    raw_items = piece.get("join_pathsep")
    if not isinstance(raw_items, list) or not raw_items:
        raise DeclarationError(f"{where}: join_pathsep must be a non-empty list")
    compiled = tuple(
        compile_value_piece(item, groups, manifest_dir, f"{where}.join_pathsep[{idx}]", compile_fn)
        for idx, item in enumerate(raw_items)
    )
    return ("join_pathsep", flag, compiled, attached)


def render_ensure_prefix(piece: tuple, ctx: Any) -> list[str]:
    """Render a compiled ``ensure_prefix`` item."""
    _, flag, param, prefix, attached = piece
    raw = ctx.value(param)
    if raw is None or raw == "" or raw is False:
        return []
    text = str(raw)
    while text.startswith(prefix):
        text = text[len(prefix) :]
    return _emit_flag_value(flag, attached, prefix + text)


def _outdir_error_message(
    param: str, selected: str, rule_label: str | None, msg_tpl: str | None, ctx: Any,
) -> str:
    label = rule_label or f"outdir:{param}"
    if msg_tpl is None:
        return f"step '{ctx.tool_name}' [{label}]: {param} must stay inside {ctx.output_dir}, got {selected!r}"
    values: dict[str, Any] = {
        **ctx.effective,
        "output_dir": str(ctx.output_dir),
        "value": selected,
        "param": param,
    }
    allowed = set(values) | set(ctx.outdir_placeholders)
    rendered = message_templates.render_template(msg_tpl, values, allowed=allowed).strip()
    return f"step '{ctx.tool_name}' [{label}]: {rendered}"


def render_outdir(piece: tuple, ctx: Any) -> list[str]:
    """Render a compiled ``outdir`` item and queue subdirectory creation."""
    _, flag, param, default_rel, rule_label, msg_tpl = piece
    raw = ctx.value(param)
    if raw is not None and not isinstance(raw, str):
        raise ParamError(f"step '{ctx.tool_name}': {param} must be a string path, got {type(raw).__name__}")
    selected = (raw or "").strip() or default_rel or ""
    err_msg = _outdir_error_message(param, selected, rule_label, msg_tpl, ctx)
    if not selected or "\x00" in selected or (os.name != "nt" and _DRIVE_PATH.match(selected)):
        raise InputError(err_msg)
    target = Path(os.path.normpath(ctx.output_dir / selected))
    try:
        rel = beneath_io.rel_from_path(ctx.output_dir, target)
    except beneath_io.BeneathPathError as exc:
        raise InputError(err_msg) from exc
    if not is_within(ctx.output_dir, target):
        raise InputError(err_msg)
    ctx.pending_mkdirs.append((rel, err_msg))
    return [flag, str(target)]


def _check_declared_root(root_name: str, label: str, ctx: Any) -> None:
    if ctx.declared_roots is not None and root_name not in ctx.declared_roots:
        raise ParamError(f"step '{ctx.tool_name}': {label} references undeclared root {root_name!r}")


def _resolve_contained_root_ref(root_name: str, rel_path: str, label: str, ctx: Any) -> str:
    mapping = roots.configured_roots()
    base = mapping.get(root_name, "").strip()
    if not base:
        return roots.UNCONFIGURED
    resolved = roots.resolve_ref(root_name, rel_path, mapping)
    if not resolved:
        return roots.UNCONFIGURED
    what = f"step '{ctx.tool_name}': {label}"
    try:
        contained_path(Path(base), rel_path, what)
    except DeclarationError as exc:
        raise InputError(str(exc)) from exc
    if not is_within(base, resolved) or not is_within_nofollow(base, resolved):
        raise InputError(f"{what} {rel_path!r} resolves outside root {root_name!r}")
    return resolved


def render_param_root_ref(piece: tuple, ctx: Any) -> list[str]:
    """Render a compiled ``fallback_root_ref`` item."""
    _, flag, name, root_name, rel_path, attached = piece
    _check_declared_root(root_name, "fallback_root_ref", ctx)
    raw = ctx.params.get(name)
    if raw is not None and not isinstance(raw, str):
        raise ParamError(f"step '{ctx.tool_name}': {name} must be a string path, got {type(raw).__name__}")
    selected = raw.strip() if isinstance(raw, str) else ""
    resolved = selected or _resolve_contained_root_ref(root_name, rel_path, "fallback_root_ref", ctx)
    return _emit_flag_value(flag, attached, resolved)


def render_root_ref(piece: tuple, ctx: Any) -> list[str]:
    """Render a compiled ``root_ref`` item."""
    _, flag, root_name, rel_path, attached = piece
    _check_declared_root(root_name, "root_ref", ctx)
    resolved = _resolve_contained_root_ref(root_name, rel_path, "root_ref", ctx)
    return _emit_flag_value(flag, attached, resolved)


def render_join_pathsep(
    piece: tuple, ctx: Any, render_fn: Callable[[tuple, Any], list[str]],
) -> list[str]:
    """Render a compiled ``join_pathsep`` item joined with ``os.pathsep``."""
    _, flag, items, attached = piece
    parts = [tok for child in items for tok in render_fn(child, ctx) if tok]
    if not parts:
        return []
    return _emit_flag_value(flag, attached, os.pathsep.join(parts))


def substitute_preview_heap(
    tool_spec: Any,
    call_params: Mapping[str, Any],
    inputs: tuple[Path, ...],
    argvs: list[list[str]],
    pending_configs: list[tuple[str, str]] | None = None,
) -> tuple[list[list[str]], list[tuple[str, str]]]:
    """Resolve ``{MSRYZEN_HEAP_*}`` in argv/configs and share ``jvm_heap`` recording."""
    configs = list(pending_configs) if pending_configs else []
    decl = jvm_heap.pack_jvm_heap_decl(tool_spec)
    if decl is None:
        return argvs, configs
    env_var = str(decl.get("env") or jvm_heap.DEFAULT_JVM_HEAP_ENV)
    argv_has = any(jvm_heap.has_heap_tokens(argv, env_var) for argv in argvs)
    cfg_templates = tuple((rel, text) for rel, text in configs if jvm_heap.has_heap_tokens((text,), env_var))
    if not argv_has and not cfg_templates:
        return argvs, configs
    if jvm_heap.is_heap_token_substitution_deferred():
        if cfg_templates:
            jvm_heap.note_deferred_heap_configs(cfg_templates)
        return argvs, configs
    plan = jvm_heap.evaluate_spec_jvm_heap(tool_spec, call_params, inputs)
    if plan is None:
        return argvs, configs
    jvm_heap.record_heap_plan(plan)
    new_argvs = [
        jvm_heap.substitute_heap_tokens(argv, plan.env_var, plan.planned_mb, max_heap_mb=plan.max_planned_mb)
        for argv in argvs
    ]
    new_configs = [
        (
            rel,
            jvm_heap.substitute_heap_tokens(
                [text], plan.env_var, plan.planned_mb, max_heap_mb=plan.max_planned_mb,
            )[0],
        )
        for rel, text in configs
    ]
    return new_argvs, new_configs
