"""Prepare-action parsing, conditional staging, and config rendering for ``steps``."""
from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from topdown_agent.workspace.names import name_key

from .. import beneath_io, declarative, hookkit, stepplan
from ..declarative import DeclarationError, check_output_name, contained_path
from ..models import InputError, ParamError
from . import steps_items
from .steps_conditions import condition_matches, validate_condition
from .steps_pieces import RenderContext, compile_piece, render_piece, transformed_stem

_STAGE_KEYS = frozenset({"group", "when"})
_STAGE_AS_KEYS = frozenset({"group", "name", "when"})
_STAGE_ASCII_KEYS = frozenset({"group", "fallback"})
_GATHER_DIR_KEYS = frozenset({"group", "dir"})
_RENDER_CONFIG_KEYS = frozenset({"filename", "format", "extra_param", "when", "fields"})
_RENDER_CONFIG_FIELD_KEYS = frozenset({"key", "value", "omit", "strip", "default_if_blank", "when"})
_OMIT_MODES = frozenset({"none", "blank"})
_DEFAULT_ASCII_FALLBACK = "input"
_INPUT_VALUE_KINDS = frozenset({
    "input", "input_rel", "staged_input", "staged_dir", "input_stem_path",
    "output_dir", "output_file", "output_file_rel", "root_ref",
    "binary", "sibling_binary", "script", "pack",
})


@dataclass(frozen=True, slots=True)
class CompiledConfigField:
    """Validated field entry for ``prepare: [{render_config: ...}]``."""

    key: str
    value_piece: tuple
    omit: str | None = None
    strip: bool = False
    default_if_blank: str | None = None
    when: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class CompiledRenderConfig:
    """Validated ``render_config`` prepare action."""

    filename: str
    fmt: str
    fields: tuple[CompiledConfigField, ...]
    extra_param: str | None = None
    when: dict[str, Any] | None = None


def _same_file(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return a.resolve() == b.resolve()


def _check_safe_output_root(output_dir: Path, label: str) -> None:
    if not os.path.lexists(output_dir):
        return
    try:
        with beneath_io.open_root(output_dir):
            pass
    except beneath_io.BeneathPathError as exc:
        raise InputError(f"{label}: {exc}") from exc


def _check_rel_beneath(output_dir: Path, rel: str, label: str) -> Path:
    try:
        beneath_io.split_rel(rel)
        target = output_dir / rel
        beneath_io.rel_from_path(output_dir, target, allow_root=False)
    except beneath_io.BeneathPathError as exc:
        raise InputError(f"{label}: {exc}") from exc
    return target


def parse_stage(spec: Any, groups: Mapping[str, Any], where: str) -> tuple[str, str, Any]:
    """Parse ``stage: <group>`` or ``stage: {group, when?}``."""
    if isinstance(spec, str):
        if spec not in groups:
            raise DeclarationError(f"{where}: prepare stage names undeclared input group {spec!r}")
        return ("stage", spec, None)
    if not isinstance(spec, dict) or "group" not in spec or set(spec) - _STAGE_KEYS:
        raise DeclarationError(f"{where}: prepare stage must be <group> or {{group: <group>, when?: {{...}}}}")
    grp = spec["group"]
    if not isinstance(grp, str) or grp not in groups:
        raise DeclarationError(f"{where}: prepare stage names undeclared input group {grp!r}")
    cond = validate_condition(spec["when"], groups, f"{where}: stage.when") if "when" in spec else None
    return ("stage_cond", grp, cond)


def parse_stage_as(
    spec: Any, groups: Mapping[str, Any], where: str,
) -> tuple[str, str, tuple[str, dict[str, Any] | None]]:
    """Parse ``stage_as: {group, name, when?}``."""
    if not isinstance(spec, dict) or not {"group", "name"} <= set(spec) or set(spec) - _STAGE_AS_KEYS:
        raise DeclarationError(
            f"{where}: prepare stage_as must be {{group: <group>, name: <filename>, when?: {{...}}}}",
        )
    grp, target = spec["group"], spec["name"]
    if not isinstance(grp, str) or grp not in groups:
        raise DeclarationError(f"{where}: prepare stage_as names undeclared input group {grp!r}")
    if not isinstance(target, str) or not target or "*" in target or "?" in target:
        raise DeclarationError(f"{where}: prepare stage_as name {target!r} must be a concrete relative path")
    check_output_name(target.replace("{stem}", "stem"), f"{where}: stage_as:{target!r}")
    cond = validate_condition(spec["when"], groups, f"{where}: stage_as.when") if "when" in spec else None
    return ("stage_as", grp, (target, cond))


def _validate_ascii_fallback(fallback: Any, where: str) -> str:
    if not isinstance(fallback, str) or not fallback or not fallback.isascii():
        raise DeclarationError(f"{where}: prepare stage_ascii fallback must be a non-empty ASCII filename stem")
    if "/" in fallback or "\\" in fallback or "*" in fallback or "?" in fallback:
        raise DeclarationError(f"{where}: prepare stage_ascii fallback {fallback!r} must be a bare ASCII stem")
    check_output_name(fallback, f"{where}: stage_ascii.fallback")
    try:
        segs = beneath_io.split_rel(fallback)
    except beneath_io.BeneathPathError as exc:
        raise DeclarationError(f"{where}: prepare stage_ascii fallback {fallback!r}: {exc}") from exc
    if len(segs) != 1:
        raise DeclarationError(f"{where}: prepare stage_ascii fallback {fallback!r} must be a single path segment")
    return fallback


def parse_stage_ascii(spec: Any, groups: Mapping[str, Any], where: str) -> tuple[str, str, str]:
    """Parse ``stage_ascii: <group> | {group, fallback?}``."""
    if isinstance(spec, str):
        grp, fallback = spec, _DEFAULT_ASCII_FALLBACK
    elif isinstance(spec, dict) and "group" in spec and not (set(spec) - _STAGE_ASCII_KEYS):
        grp = spec["group"]
        fallback = spec.get("fallback", _DEFAULT_ASCII_FALLBACK)
    else:
        raise DeclarationError(
            f"{where}: prepare stage_ascii must be <group> or {{group: <group>, fallback?: <ascii_stem>}}",
        )
    if not isinstance(grp, str) or grp not in groups:
        raise DeclarationError(f"{where}: prepare stage_ascii names undeclared input group {grp!r}")
    return ("stage_ascii", grp, _validate_ascii_fallback(fallback, where))


def parse_gather_dir(spec: Any, groups: Mapping[str, Any], where: str) -> tuple[str, str, str]:
    """Parse ``gather_dir: <group> | {group, dir?}``."""
    if isinstance(spec, str):
        grp, rel_dir = spec, spec
    elif isinstance(spec, dict) and "group" in spec and not (set(spec) - _GATHER_DIR_KEYS):
        grp = spec["group"]
        rel_dir = spec.get("dir", grp)
    else:
        raise DeclarationError(
            f"{where}: prepare gather_dir must be <group> or {{group: <group>, dir?: <subdir>}}",
        )
    if not isinstance(grp, str) or grp not in groups:
        raise DeclarationError(f"{where}: prepare gather_dir names undeclared input group {grp!r}")
    if not isinstance(rel_dir, str) or not rel_dir or "*" in rel_dir or "?" in rel_dir:
        raise DeclarationError(f"{where}: prepare gather_dir dir {rel_dir!r} must be a concrete relative subdir")
    check_output_name(rel_dir, f"{where}: gather_dir:{rel_dir!r}")
    try:
        beneath_io.split_rel(rel_dir)
    except beneath_io.BeneathPathError as exc:
        raise DeclarationError(f"{where}: prepare gather_dir dir {rel_dir!r}: {exc}") from exc
    return ("gather_dir", grp, rel_dir)


def _parse_config_field(
    raw: Any, groups: Mapping[str, Any], manifest_dir: Path | None, where: str,
) -> CompiledConfigField:
    if not isinstance(raw, Mapping) or set(raw) - _RENDER_CONFIG_FIELD_KEYS or not {"key", "value"} <= set(raw):
        raise DeclarationError(
            f"{where}: render_config field must have 'key' and 'value' (allowed: {sorted(_RENDER_CONFIG_FIELD_KEYS)})",
        )
    key = raw["key"]
    if not isinstance(key, str) or not key.strip() or any(ch in key for ch in ("=", "\n", "\r")):
        raise DeclarationError(
            f"{where}: render_config field key {key!r} must be a non-empty key without '=' or newlines",
        )
    omit = raw.get("omit")
    if omit is not None and omit not in _OMIT_MODES:
        raise DeclarationError(f"{where}: render_config omit must be one of {sorted(_OMIT_MODES)}")
    strip = raw.get("strip", False)
    if not isinstance(strip, bool):
        raise DeclarationError(f"{where}: render_config strip must be a boolean")
    default_if_blank = raw.get("default_if_blank")
    if default_if_blank is not None and not isinstance(default_if_blank, str):
        raise DeclarationError(f"{where}: render_config default_if_blank must be a string")
    cond = validate_condition(raw["when"], groups, f"{where}.when") if "when" in raw else None
    val_piece = steps_items.compile_value_piece(
        raw["value"], groups, manifest_dir, f"{where}.value", compile_piece, allow_join=True,
    )
    return CompiledConfigField(
        key=key.strip(), value_piece=val_piece, omit=omit,
        strip=strip, default_if_blank=default_if_blank, when=cond,
    )


def parse_render_config(
    spec: Any, groups: Mapping[str, Any], manifest_dir: Path | None, where: str,
) -> tuple[str, None, CompiledRenderConfig]:
    """Parse and validate a ``prepare: [{render_config: ...}]`` declaration."""
    if not isinstance(spec, Mapping) or set(spec) - _RENDER_CONFIG_KEYS or not {"filename", "fields"} <= set(spec):
        raise DeclarationError(
            f"{where}: render_config requires 'filename' and 'fields' (allowed: {sorted(_RENDER_CONFIG_KEYS)})",
        )
    filename = spec["filename"]
    if not isinstance(filename, str) or not filename or "*" in filename or "?" in filename:
        raise DeclarationError(f"{where}: render_config filename {filename!r} must be a concrete relative path")
    check_output_name(filename, f"{where}: render_config.filename")
    try:
        beneath_io.split_rel(filename)
    except beneath_io.BeneathPathError as exc:
        raise DeclarationError(f"{where}: render_config filename {filename!r}: {exc}") from exc
    fmt = spec.get("format", "keyvalue")
    if fmt != "keyvalue":
        raise DeclarationError(f"{where}: render_config format must be 'keyvalue', got {fmt!r}")
    extra_param = spec.get("extra_param")
    if extra_param is not None and (not isinstance(extra_param, str) or not extra_param):
        raise DeclarationError(f"{where}: render_config extra_param must be a non-empty parameter name")
    cond = validate_condition(spec["when"], groups, f"{where}.when") if "when" in spec else None
    raw_fields = spec["fields"]
    if not isinstance(raw_fields, list) or not raw_fields:
        raise DeclarationError(f"{where}: render_config fields must be a non-empty list")
    compiled_fields = tuple(
        _parse_config_field(entry, groups, manifest_dir, f"{where}.fields[{idx}]")
        for idx, entry in enumerate(raw_fields)
    )
    return ("render_config", None, CompiledRenderConfig(
        filename=filename, fmt=fmt, fields=compiled_fields, extra_param=extra_param, when=cond,
    ))


def _parse_prepare_item(
    item: Any, groups: dict[str, dict], where: str, manifest_dir: Path | None,
) -> tuple[str, str | None, Any]:
    if item == "init_workspace":
        return ("init_workspace", None, None)
    act, val = next(iter(item.items())) if isinstance(item, dict) and len(item) == 1 else ("", "")
    dispatch: dict[str, Any] = {
        "stage": lambda: parse_stage(val, groups, where),
        "stage_as": lambda: parse_stage_as(val, groups, where),
        "stage_ascii": lambda: parse_stage_ascii(val, groups, where),
        "gather_dir": lambda: parse_gather_dir(val, groups, where),
        "render_config": lambda: parse_render_config(val, groups, manifest_dir, where),
    }
    if act in dispatch:
        return dispatch[act]()
    if act in ("seed_from", "stage_scan_indexed"):
        if val not in groups:
            raise DeclarationError(f"{where}: prepare {act} names undeclared input group {val!r}")
        if act == "seed_from" and not groups[val].get("required", True):
            raise DeclarationError(f"{where}: seed_from needs a required group, {val!r} is optional")
        return (act, val, None)
    raise DeclarationError(
        f"{where}: unknown prepare action {item!r}; one of init_workspace, "
        f"seed_from: <group>, stage: <group>|{{group, when?}}, stage_scan_indexed: <group>, "
        f"stage_as: {{group, name, when?}}, stage_ascii: <group>|{{group, fallback?}}, "
        f"gather_dir: <group>|{{group, dir?}}, render_config: {{filename, fields, ...}}",
    )


def parse_prepare(
    adapter: dict[str, Any], groups: dict[str, dict], where: str, manifest_dir: Path | None = None,
) -> list[tuple[str, str | None, Any]]:
    """Validate and normalize ``run.steps.prepare`` items."""
    return [_parse_prepare_item(item, groups, where, manifest_dir) for item in adapter.get("prepare") or []]


def _collect_render_config_refs(
    val: Mapping[str, Any],
    used_inputs: set[str],
    used_params: set[str],
    *,
    collect_cond: Any,
    collect_piece: Any,
    groups: Mapping[str, Any] | None,
) -> None:
    extra_param = val.get("extra_param")
    if isinstance(extra_param, str) and extra_param:
        used_params.add(extra_param)
    if collect_cond is not None and "when" in val:
        collect_cond(val.get("when"), used_params, used_inputs)
    for field in val.get("fields") or ():
        if not isinstance(field, Mapping):
            continue
        if collect_cond is not None and "when" in field:
            collect_cond(field.get("when"), used_params, used_inputs)
        if collect_piece is not None and "value" in field:
            collect_piece(field["value"], groups, used_params, used_inputs)


def collect_prepare_refs(
    item: Any,
    used_inputs: set[str],
    used_params: set[str] | None = None,
    *,
    collect_cond: Any = None,
    collect_piece: Any = None,
    groups: Mapping[str, Any] | None = None,
) -> None:
    """Add input group and parameter names referenced by one ``prepare`` entry."""
    if not isinstance(item, Mapping) or len(item) != 1:
        return
    act, val = next(iter(item.items()))
    if act in ("seed_from", "stage", "stage_scan_indexed", "stage_ascii", "gather_dir") and isinstance(val, str):
        if val:
            used_inputs.add(val)
        return
    if act in ("stage", "stage_as", "stage_ascii", "gather_dir") and isinstance(val, Mapping):
        grp = val.get("group")
        if isinstance(grp, str) and grp:
            used_inputs.add(grp)
        if collect_cond is not None and used_params is not None and "when" in val:
            collect_cond(val.get("when"), used_params, used_inputs)
        return
    if act == "render_config" and isinstance(val, Mapping) and used_params is not None:
        _collect_render_config_refs(
            val, used_inputs, used_params,
            collect_cond=collect_cond, collect_piece=collect_piece, groups=groups,
        )


def prepare_multi_groups(prepare_items: list[Any]) -> set[str]:
    """Return input group names whose prepare action handles multiple files."""
    whole: set[str] = set()
    for item in prepare_items:
        if not isinstance(item, Mapping):
            continue
        if "stage" in item:
            st = item["stage"]
            grp = st if isinstance(st, str) else (st.get("group") if isinstance(st, Mapping) else None)
            if isinstance(grp, str) and grp:
                whole.add(grp)
        elif isinstance(item.get("stage_as"), Mapping):
            target = item["stage_as"]
            if "{stem}" in str(target.get("name") or "") and isinstance(target.get("group"), str):
                whole.add(target["group"])
        elif "gather_dir" in item:
            gd = item["gather_dir"]
            grp = gd if isinstance(gd, str) else (gd.get("group") if isinstance(gd, Mapping) else None)
            if isinstance(grp, str) and grp:
                whole.add(grp)
    return whole


@dataclass(frozen=True, slots=True)
class PrepareRuntime:
    """Runtime inputs passed to conditional prepare actions."""

    binary: str
    bound: dict[str, list[Path]]
    compiled_strip: Mapping[str, Any]
    output_dir: Path
    effective: Mapping[str, Any]
    all_inputs: Sequence[Path]
    tool_name: str


@dataclass(slots=True)
class PrepareState:
    """Mutable accumulation of staged paths, gathered dirs, and activated groups."""

    staged_map: dict[str, list[Path]]
    staged_dirs: dict[str, Path]
    staged_groups: set[str]


def conditional_stage_steps(
    cond: dict[str, Any] | None,
    paths: list[Path],
    runtime: PrepareRuntime,
    *,
    group_name: str,
) -> tuple[list[stepplan.Step], list[Path]]:
    """Stage ``paths`` into ``output_dir`` when ``cond`` holds, skipping files already in ``output_dir``."""
    if not paths:
        return [], []
    if cond is not None and not condition_matches(
        cond, runtime.effective, runtime.bound, all_inputs=runtime.all_inputs,
    ):
        return [], list(paths)
    output_dir = runtime.output_dir
    label = f"{runtime.tool_name}: stage({group_name})"
    pre: list[stepplan.Step] = []
    staged: list[Path] = []
    checked_root = False
    for p in paths:
        if p.parent == output_dir:
            staged.append(p)
            continue
        if not checked_root:
            _check_safe_output_root(output_dir, label)
            checked_root = True
        dst = _check_rel_beneath(output_dir, p.name, label)
        pre.append(hookkit.stage_step(p, output_dir))
        staged.append(dst)
    return pre, staged


def stage_as_steps(
    target: str,
    paths: list[Path],
    strip_re: Any,
    output_dir: Path,
    *,
    tool_name: str,
    group_name: str,
) -> tuple[list[stepplan.Step], list[Path]]:
    """Build ``stage_as`` Link steps and staged target paths."""
    if not paths:
        return [], []
    if "{stem}" not in target:
        resolved = contained_path(output_dir, target, f"stage_as:{target}")
        return [hookkit.stage_step(paths[0], output_dir, target)], [resolved]
    pre: list[stepplan.Step] = []
    staged: list[Path] = []
    for p in paths:
        stem = transformed_stem(p, strip_re, tool_name=tool_name, group_name=group_name)
        rel = target.replace("{stem}", stem)
        resolved = contained_path(output_dir, rel, f"stage_as:{target}")
        pre.append(hookkit.stage_step(p, output_dir, rel))
        staged.append(resolved)
    return pre, staged


def _ascii_target_name(path: Path, fallback: str, used: set[str]) -> str:
    if path.name.isascii():
        cand = path.name
    else:
        suffix = path.suffix if path.suffix.isascii() else ""
        cand = f"{fallback}{suffix}"
    if cand not in used:
        used.add(cand)
        return cand
    suffix = path.suffix if path.suffix.isascii() else ""
    base = cand[: -len(suffix)] if suffix and cand.endswith(suffix) else cand
    idx = 1
    while (alt := f"{base}_{idx}{suffix}") in used:
        idx += 1
    used.add(alt)
    return alt


def stage_ascii_steps(
    fallback: str, paths: list[Path], output_dir: Path, *, tool_name: str, group_name: str,
) -> tuple[list[stepplan.Step], list[Path]]:
    """Link only non-ASCII input paths under ``output_dir`` with ASCII filenames."""
    if not paths:
        return [], []
    label = f"{tool_name}: stage_ascii({group_name})"
    pre: list[stepplan.Step] = []
    staged: list[Path] = []
    used_names: set[str] = set()
    checked_root = False
    for p in paths:
        if str(p).isascii():
            staged.append(p)
            continue
        if not checked_root:
            _check_safe_output_root(output_dir, label)
            checked_root = True
        name = _ascii_target_name(p, fallback, used_names)
        dst = _check_rel_beneath(output_dir, name, label)
        pre.append(stepplan.Link(str(p), str(dst)))
        staged.append(dst)
    return pre, staged


def gather_dir_steps(
    rel_dir: str, paths: list[Path], output_dir: Path, *, tool_name: str, group_name: str,
) -> tuple[list[stepplan.Step], list[Path], Path | None]:
    """Gather multi-directory inputs into one output subdir while leaving single-dir inputs in place."""
    if not paths:
        return [], [], None
    if len({p.parent for p in paths}) <= 1:
        return [], list(paths), paths[0].parent
    names: dict[str, Path] = {}
    for p in paths:
        key = name_key(p.name)
        prior = names.get(key)
        if prior is not None and not _same_file(prior, p):
            raise InputError(
                f"{tool_name}: two {group_name} inputs share the name {p.name!r} "
                f"({prior} vs {p}); runs are told apart by file name, rename one",
            )
        names.setdefault(key, p)
    label = f"{tool_name}: gather_dir({group_name})"
    _check_safe_output_root(output_dir, label)
    dst_dir = _check_rel_beneath(output_dir, rel_dir, label)
    pre: list[stepplan.Step] = [stepplan.MakeDir(str(dst_dir))]
    staged: list[Path] = []
    for src in names.values():
        dst = _check_rel_beneath(output_dir, f"{rel_dir}/{src.name}", label)
        pre.append(stepplan.Link(str(src), str(dst)))
        staged.append(dst)
    return pre, staged, dst_dir


def _resolve_config_field_value(field: CompiledConfigField, ctx: RenderContext) -> str | None:
    if field.when is not None and not condition_matches(
        field.when, ctx.effective, ctx.bound, all_inputs=ctx.all_inputs,
    ):
        return None
    piece = field.value_piece
    if piece[0] == "param" and ctx.value(piece[2]) is None and not piece[3]:
        val: str | None = None
    else:
        tokens = render_piece(piece, ctx)
        val = tokens[0] if tokens else None
    if val is None:
        if field.omit in ("none", "blank"):
            return None
        return field.default_if_blank if field.default_if_blank is not None else ""
    if field.strip:
        val = val.strip()
    if not val.strip():
        if field.default_if_blank is not None:
            return field.default_if_blank
        if field.omit == "blank":
            return None
    return val


def _value_error_cls(piece: tuple, ctx: RenderContext) -> type[InputError] | type[ParamError]:
    kind = piece[0]
    if kind in _INPUT_VALUE_KINDS:
        return InputError
    if kind == "param_root_ref":
        raw = ctx.params.get(piece[2])
        return ParamError if isinstance(raw, str) and raw.strip() else InputError
    if kind == "attach":
        return _value_error_cls(piece[2], ctx)
    if kind == "join_pathsep":
        for child in piece[2]:
            if any("\n" in tok or "\r" in tok for tok in render_piece(child, ctx)):
                return _value_error_cls(child, ctx)
        return InputError if any(_value_error_cls(c, ctx) is InputError for c in piece[2]) else ParamError
    return ParamError


def _merge_validated_extra(lines: list[str], raw_extra: Any) -> list[str]:
    text = str(raw_extra or "").strip()
    if not text:
        return lines
    normalized = text.replace("\r", "\n")
    entries = hookkit.parse_extra_params(normalized)
    for key, val in entries.items():
        try:
            declarative._one_line(key, key)
            declarative._one_line(key, val)
        except DeclarationError as exc:
            raise ParamError(str(exc)) from exc
    return hookkit.merge_config_lines(lines, normalized)


def render_config_content(cfg: CompiledRenderConfig, ctx: RenderContext) -> tuple[str, str] | None:
    """Render ``render_config`` into ``(rel_path, text)`` reusing ``declarative`` and ``hookkit`` helpers."""
    if cfg.when is not None and not condition_matches(cfg.when, ctx.effective, ctx.bound, all_inputs=ctx.all_inputs):
        return None
    label = f"{ctx.tool_name}: render_config({cfg.filename})"
    try:
        dest = declarative._config_destination(ctx.output_dir, cfg.filename, dict(ctx.bound), label)
        rel = beneath_io.rel_from_path(ctx.output_dir, dest, allow_root=False)
    except (DeclarationError, beneath_io.BeneathPathError) as exc:
        raise InputError(f"{label}: {exc}") from exc
    lines: list[str] = []
    for field in cfg.fields:
        val = _resolve_config_field_value(field, ctx)
        if val is None:
            continue
        try:
            clean = declarative._one_line(field.key, val)
        except DeclarationError as exc:
            raise _value_error_cls(field.value_piece, ctx)(str(exc)) from exc
        lines.append(f"{field.key} = {clean}")
    if cfg.extra_param is not None:
        lines = _merge_validated_extra(lines, ctx.value(cfg.extra_param))
    return rel, ("\n".join(lines) + "\n") if lines else ""


def _apply_conditional_stage(
    act: str, g: str, target: Any, runtime: PrepareRuntime, state: PrepareState,
) -> list[stepplan.Step]:
    paths = runtime.bound[g]
    cond = target if act == "stage_cond" else target[1]
    if cond is not None and not condition_matches(
        cond, runtime.effective, runtime.bound, all_inputs=runtime.all_inputs,
    ):
        if g not in state.staged_groups:
            state.staged_map[g] = list(paths)
        return []
    if act == "stage_cond":
        added, state.staged_map[g] = conditional_stage_steps(None, paths, runtime, group_name=g)
    else:
        added, state.staged_map[g] = stage_as_steps(
            target[0], paths, runtime.compiled_strip.get(g), runtime.output_dir,
            tool_name=runtime.tool_name, group_name=g,
        )
    state.staged_groups.add(g)
    return added


def apply_stage_prepare(
    act: str,
    g: str,
    target: Any,
    runtime: PrepareRuntime,
    state: PrepareState,
) -> list[stepplan.Step]:
    """Build staging/gather steps for one non-philosopher prepare action."""
    paths = runtime.bound[g]
    if act == "stage_cond" or (act == "stage_as" and target is not None):
        return _apply_conditional_stage(act, g, target, runtime, state)
    if act == "stage_ascii" and target is not None:
        added, state.staged_map[g] = stage_ascii_steps(
            target, paths, runtime.output_dir, tool_name=runtime.tool_name, group_name=g,
        )
        state.staged_groups.add(g)
        return added
    if act == "gather_dir" and target is not None:
        added, state.staged_map[g], gathered = gather_dir_steps(
            target, paths, runtime.output_dir, tool_name=runtime.tool_name, group_name=g,
        )
        state.staged_groups.add(g)
        if gathered is not None:
            state.staged_dirs[g] = gathered
        return added
    state.staged_groups.add(g)
    return [hookkit.stage_step(p, runtime.output_dir, scan_index=act == "stage_scan_indexed") for p in paths]


def materialize_configs(output_dir: Path, pending: Sequence[tuple[str, str]], tool_name: str) -> None:
    """Write rendered config files atomically beneath ``output_dir`` (no-follow; skipped in preview)."""
    if not pending or hookkit.previewing():
        return
    for rel, text in pending:
        label = f"{tool_name}: render_config({rel})"
        try:
            beneath_io.ensure_root_dir(output_dir)
            beneath_io.write_text_atomic(output_dir, rel, text, mkdir_parents="/" in rel)
        except (beneath_io.BeneathPathError, OSError) as exc:
            raise InputError(f"{label}: {exc}") from exc
