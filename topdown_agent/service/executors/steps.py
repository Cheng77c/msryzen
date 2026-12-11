"""steps executor (design §6.3): ordered argv steps built from typed pieces.

`build_command` computes and touches nothing. With no `prepare` and one active
step it returns that step's argv; otherwise a `stepplan.StepPlan` — the prepare
actions as its preparation, then the active steps — which the runner executes
step by step, each program through the launcher, stopping at the first failure.
The name `chain: bash` is kept for declarations already written; no shell runs.

A piece says where a value comes from, never how to compute it: no template
language, no expressions, nothing a declaration can use to run code.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .. import beneath_io, checks, hookkit, message_templates, safe_regex, stepplan
from ..declarative import DeclarationError
from ..models import InputError, ParamError
from ..packs import param_rules
from ..packs.fields import hatch_alias_values
from . import steps_items
from .steps_conditions import (
    _STEP_WHEN_KEYS,
    CompiledAsciiName,
    CompiledExtraToken,
    CompiledInputCount,
    CompiledInputHead,
    condition_matches,
    steps_args_problems,
    validate_condition,
)
from .steps_pieces import (
    _ADJACENT_FLAG_KINDS,
    _INPUT_REF_HEADS,
    _MULTI_INPUT_HEADS,
    _REPEAT_INPUT_KINDS,
    _TYPED_FLAG_HEADS,
    RenderContext,
    _split_attach,
    _split_output_file_target,
)
from .steps_pieces import (
    _BARE as _BARE,
)
from .steps_pieces import (
    _HEADS as _HEADS,
)
from .steps_pieces import (
    _TYPES as _TYPES,
)
from .steps_pieces import (
    compile_piece as _compile,
)
from .steps_pieces import (
    render_piece as _render,
)
from .steps_prepare import (
    CompiledRenderConfig,
    PrepareRuntime,
    PrepareState,
)
from .steps_prepare import (
    apply_stage_prepare as _apply_stage_prepare,
)
from .steps_prepare import (
    collect_prepare_refs as _collect_prepare_refs,
)
from .steps_prepare import (
    materialize_configs as _materialize_configs,
)
from .steps_prepare import (
    parse_prepare as _parse_prepare,
)
from .steps_prepare import (
    prepare_multi_groups as _prepare_multi_groups,
)
from .steps_prepare import (
    render_config_content as _render_config_content,
)

_KEYS = frozenset({"kind", "keep_null", "inputs", "prepare", "build_guards", "steps", "chain"})
_GROUP_KEYS = frozenset({
    "suffixes", "name_contains", "names", "exclude_names",
    "required", "match_all", "case_sensitive", "strip_suffix_regex", "sort",
})
_SORT_BY = frozenset({"name", "name_ci", "path"})
_SORT_KEYS = frozenset({"by", "first_contains", "last_contains", "reverse"})
_GUARD_KEYS = frozenset({"id", "code", "when", "missing_path", "error", "message"})
_STEP_KEYS = frozenset({"args", "when"})


def _matches(group: Mapping[str, Any], p: Path) -> bool:
    cs = bool(group.get("case_sensitive", False))
    name = p.name if cs else p.name.lower()
    norm = (lambda s: s) if cs else (lambda s: s.lower())
    excludes = group.get("exclude_names") or ()
    if excludes and name in {norm(e) for e in excludes}:
        return False
    clauses: list[bool] = []
    suffixes = group.get("suffixes") or ()
    if suffixes:
        clauses.append(name.endswith(tuple(norm(s) for s in suffixes)))
    contains = group.get("name_contains") or ()
    if contains:
        clauses.append(any(norm(c) in name for c in contains))
    names = group.get("names") or ()
    if names:
        clauses.append(name in {norm(n) for n in names})
    if not clauses:
        return False
    return all(clauses) if group.get("match_all", False) else any(clauses)


def _sort_paths(sort_spec: Any, paths: list[Path]) -> list[Path]:
    if not sort_spec or len(paths) <= 1:
        return paths
    if isinstance(sort_spec, str):
        by, first_sub, last_sub, reverse = sort_spec, (), (), False
    else:
        by = str(sort_spec.get("by", "name"))
        first_sub = tuple(sort_spec.get("first_contains") or ())
        last_sub = tuple(sort_spec.get("last_contains") or ())
        reverse = bool(sort_spec.get("reverse", False))

    def key(p: Path) -> tuple[int, int, str]:
        target = p.name.lower() if by == "name_ci" else p.name
        first_rank = 0 if (first_sub and any(s in target for s in first_sub)) else 1
        last_rank = 1 if (last_sub and any(s in target for s in last_sub)) else 0
        primary = p.name.lower() if by == "name_ci" else (str(p) if by == "path" else p.name)
        return (first_rank, last_rank, primary)

    return sorted(paths, key=key, reverse=reverse)


def _binding_key(piece: tuple) -> tuple[str, str] | None:
    kind = piece[0]
    if kind in _TYPED_FLAG_HEADS or kind == "split_flag":
        return (piece[1], piece[3])
    if kind in ("switch", "opt_list", "flag_or_input", "outdir"):
        return (piece[1], piece[2])
    if kind == "ensure_prefix" and piece[1]:
        return (piece[1], piece[2])
    if kind == "param_root_ref" and piece[1] is not None:
        return (piece[1], piece[2])
    if kind == "repeat_flag" and piece[2] == "param":
        return (piece[1], piece[3])
    return None


def _validate_step_args(where: str, step_index: int, compiled: list[tuple],
                        raw_args: list[Any]) -> None:
    """Catch redundant adjacent switches and duplicate (switch, param) bindings."""
    for j in range(len(compiled) - 1):
        prev, curr = compiled[j], compiled[j + 1]
        if (prev[0] == "const" and prev[1].startswith("-")
                and curr[0] in _ADJACENT_FLAG_KINDS and curr[1] == prev[1]):
            raise DeclarationError(
                f"{where}: steps[{step_index}] repeats switch {prev[1]!r} in adjacent pieces "
                f"{raw_args[j]!r} followed by {raw_args[j + 1]!r} (which already emits "
                f"{prev[1]!r}); drop {raw_args[j]!r}")
    seen: dict[tuple[str, str], str] = {}
    for idx, piece in enumerate(compiled):
        if piece[0] == "when":
            _validate_step_args(where, step_index, list(piece[2]), list(raw_args[idx]["args"]))
            continue
        key = _binding_key(piece)
        if key is None:
            continue
        if key in seen:
            flag, param = key
            raise DeclarationError(
                f"{where}: steps[{step_index}] binds param {param!r} to switch {flag!r} "
                f"more than once ({seen[key]!r} and {raw_args[idx]!r}); keep one binding "
                f"in this step")
        seen[key] = str(raw_args[idx])


def _cond_entry_target(key: str, val: Any) -> tuple[bool, str | None]:
    if key in ("missing_input", "has_input"):
        return True, val if isinstance(val, str) and val else None
    if key == "extra_token":
        if isinstance(val, CompiledExtraToken):
            return False, val.param
        param = val.get("param") if isinstance(val, Mapping) else None
        return False, param if isinstance(param, str) and param else None
    if key == "input_head":
        if isinstance(val, CompiledInputHead):
            return True, val.group
        group = val.get("group") if isinstance(val, Mapping) else None
        return True, group if isinstance(group, str) and group else None
    if key == "input_count":
        if isinstance(val, CompiledInputCount):
            return True, val.group
        group = val.get("group") if isinstance(val, Mapping) else None
        return True, group if isinstance(group, str) and group else None
    if key == "ascii_name":
        if isinstance(val, CompiledAsciiName):
            return True, val.group
        if isinstance(val, str) and val:
            return True, val
        group = val.get("group") if isinstance(val, Mapping) else None
        return True, group if isinstance(group, str) and group else None
    return False, key if isinstance(key, str) and key else None


def _collect_cond_refs(cond: Any, used_params: set[str], used_inputs: set[str]) -> None:
    if not isinstance(cond, Mapping):
        return
    for key, val in cond.items():
        is_input, target = _cond_entry_target(key, val)
        if target:
            (used_inputs if is_input else used_params).add(target)


def _collect_compiled_refs(piece: tuple, used_params: set[str], used_inputs: set[str]) -> None:
    kind = piece[0]
    if kind == "when":
        _collect_cond_refs(piece[1], used_params, used_inputs)
        for child in piece[2]:
            _collect_compiled_refs(child, used_params, used_inputs)
    elif kind == "attach":
        _collect_compiled_refs(piece[2], used_params, used_inputs)
    elif kind == "attach_val":
        used_params.add(piece[3])
    elif kind in _INPUT_REF_HEADS:
        used_inputs.add(piece[1])
    elif kind in ("output_file", "output_file_rel"):
        if piece[1]:
            used_inputs.add(piece[1])
        used_params.update(piece[3])
    elif kind == "flag_or_input":
        used_params.add(piece[2])
        used_inputs.add(piece[3])
    elif kind == "join_pathsep":
        for child in piece[2]:
            _collect_compiled_refs(child, used_params, used_inputs)
    elif kind == "repeat_flag":
        (used_params if piece[2] == "param" else used_inputs).add(piece[3])
    else:
        idx_map = {
            "extra": 1, "value_flag": 1, "param": 2, "switch": 2, "opt_list": 2,
            "outdir": 2, "ensure_prefix": 2, "param_root_ref": 2,
            "flag": 3, "opt": 3, "present": 3, "nonempty": 3, "split_flag": 3, "bool_pair": 3,
        }
        if kind in idx_map:
            used_params.add(piece[idx_map[kind]])


def _collect_piece_refs(
    raw: Any, groups: Mapping[str, Any] | None, used_params: set[str], used_inputs: set[str],
) -> None:
    if isinstance(raw, Mapping):
        if "outdir" in raw:
            spec = raw.get("outdir")
            param = spec.partition("=")[2] if isinstance(spec, str) else ""
            if param:
                used_params.add(param)
            return
        if "ensure_prefix" in raw or "fallback_root_ref" in raw:
            param = raw.get("param")
            if isinstance(param, str) and param:
                used_params.add(param)
            return
        if "root_ref" in raw:
            return
        if "join_pathsep" in raw:
            for child in raw.get("join_pathsep") or ():
                _collect_piece_refs(child, groups, used_params, used_inputs)
            return
        _collect_cond_refs(raw.get("when"), used_params, used_inputs)
        for child in raw.get("args") or ():
            _collect_piece_refs(child, groups, used_params, used_inputs)
        return
    head = str(raw).partition(":")[0]
    if head in ("script", "pack"):
        return
    try:
        compiled = _compile(raw, groups if groups is not None else {}, None, "ref")
    except DeclarationError:
        _collect_fallback_ref(str(raw), groups, used_params, used_inputs)
        return
    _collect_compiled_refs(compiled, used_params, used_inputs)


def _collect_fallback_ref(
    raw: str, groups: Mapping[str, Any] | None, used_params: set[str], used_inputs: set[str],
) -> None:
    head, sep, rest = raw.partition(":")
    if not sep or not rest:
        return
    if head in _INPUT_REF_HEADS:
        used_inputs.add(rest)
    elif head in ("output_file", "output_file_rel"):
        group, _ = _split_output_file_target(rest, groups)
        if group:
            used_inputs.add(group)
    elif head == "flag_or_input":
        _, eq, rhs = rest.partition("=")
        name, colon, group = rhs.partition(":")
        if eq and colon and name and group:
            used_params.add(name)
            used_inputs.add(group)


def _multi_input_from_piece(head: str, rest: str) -> str | None:
    if head in _MULTI_INPUT_HEADS and rest:
        return rest
    if head == "repeat_flag":
        _, eq, rhs = rest.partition("=")
        src_kind, colon, target = rhs.partition(":")
        if eq and colon and src_kind in _REPEAT_INPUT_KINDS and target:
            return target
    if head == "attach":
        split = _split_attach(rest)
        if split is None:
            return None
        in_head, in_sep, in_rest = split[1].partition(":")
        if in_sep and in_head in _MULTI_INPUT_HEADS and in_rest:
            return in_rest
    return None


def _collect_multi_input_groups(args: list[Any], out: set[str]) -> None:
    for raw in args:
        if isinstance(raw, Mapping):
            _collect_multi_input_groups(list(raw.get("args") or ()), out)
            continue
        head, sep, rest = str(raw).partition(":")
        if not sep:
            continue
        found = _multi_input_from_piece(head, rest)
        if found:
            out.add(found)


def _build_prepare_steps(
    prepare: list[tuple[str, str | None, Any]],
    runtime: PrepareRuntime,
) -> tuple[list[stepplan.Step], dict[str, list[Path]], dict[str, Path], list[CompiledRenderConfig]]:
    pre: list[stepplan.Step] = []
    state = PrepareState(
        staged_map={g: [runtime.output_dir / p.name for p in ps] for g, ps in runtime.bound.items()},
        staged_dirs={},
        staged_groups=set(),
    )
    configs: list[CompiledRenderConfig] = []
    for act, g, target in prepare:
        if act == "init_workspace":
            pre.append(hookkit.philosopher_init_step(runtime.binary, runtime.output_dir))
        elif act == "seed_from" and g is not None:
            pre += hookkit.philosopher_seed_steps(runtime.binary, runtime.bound[g][0].parent, runtime.output_dir)
        elif act == "render_config" and isinstance(target, CompiledRenderConfig):
            configs.append(target)
        elif g is not None:
            pre += _apply_stage_prepare(act, g, target, runtime, state)
    return pre, state.staged_map, state.staged_dirs, configs


def referenced_declarations(adapter: dict) -> tuple[set[str], set[str]]:
    """Return ``(used_params, used_inputs)`` referenced across prepare/guards/steps."""
    if not isinstance(adapter, dict):
        return set(), set()
    raw_groups = adapter.get("inputs")
    groups = raw_groups if isinstance(raw_groups, dict) else None
    used_params: set[str] = set()
    used_inputs: set[str] = set()
    for item in adapter.get("prepare") or []:
        _collect_prepare_refs(
            item, used_inputs, used_params,
            collect_cond=_collect_cond_refs, collect_piece=_collect_piece_refs, groups=groups,
        )
    for guard in adapter.get("build_guards") or []:
        if isinstance(guard, Mapping):
            _collect_cond_refs(guard.get("when"), used_params, used_inputs)
            mp = guard.get("missing_path")
            if isinstance(mp, str) and mp:
                used_params.add(mp)
    for st in adapter.get("steps") or []:
        if not isinstance(st, Mapping):
            continue
        _collect_cond_refs(st.get("when"), used_params, used_inputs)
        for raw in st.get("args") or []:
            _collect_piece_refs(raw, groups, used_params, used_inputs)
    return used_params, used_inputs


def input_roles(adapter: dict) -> tuple:
    """The `inputs:` groups as typed slots (derived, not declared)."""
    from ..specs import InputRole
    groups = adapter.get("inputs") or {}
    if not isinstance(groups, dict):
        return ()
    whole: set[str] = _prepare_multi_groups(list(adapter.get("prepare") or ()))
    for st in adapter.get("steps") or []:
        if isinstance(st, dict):
            _collect_multi_input_groups(list(st.get("args") or ()), whole)
    return tuple(
        InputRole(
            role=str(g),
            extensions=tuple(str(s).lower() for s in (conf.get("suffixes") or ())),
            required=bool(conf.get("required", True)),
            multiple=g in whole,
        )
        for g, conf in groups.items()
        if isinstance(conf, dict)
    )


def _validate_sort(sort_spec: Any, group_name: str, where: str) -> None:
    if isinstance(sort_spec, str):
        if sort_spec not in _SORT_BY:
            raise DeclarationError(f"{where}: input group {group_name!r} sort must be one of {sorted(_SORT_BY)}")
        return
    if not isinstance(sort_spec, dict) or set(sort_spec) - _SORT_KEYS:
        raise DeclarationError(
            f"{where}: input group {group_name!r} sort keys must be within {sorted(_SORT_KEYS)}")
    if "by" in sort_spec and sort_spec["by"] not in _SORT_BY:
        raise DeclarationError(f"{where}: input group {group_name!r} sort.by must be one of {sorted(_SORT_BY)}")


def _parse_groups(adapter: dict, where: str) -> tuple[dict[str, dict], dict[str, Any]]:
    groups = adapter.get("inputs") or {}
    if not isinstance(groups, dict):
        raise DeclarationError(f"{where}: `inputs` must map a group name to its match")
    compiled_strip: dict[str, Any] = {}
    for g, conf in groups.items():
        if (not isinstance(conf, dict) or set(conf) - _GROUP_KEYS
                or not (conf.get("suffixes") or conf.get("name_contains") or conf.get("names"))):
            raise DeclarationError(
                f"{where}: input group {g!r} needs suffixes, name_contains, and/or names "
                f"(keys: {sorted(_GROUP_KEYS)})")
        if "strip_suffix_regex" in conf:
            pat = conf["strip_suffix_regex"]
            if not isinstance(pat, str) or not pat:
                raise DeclarationError(f"{where}: input group {g!r} strip_suffix_regex must be a non-empty string")
            try:
                compiled_strip[g] = safe_regex.compile_safe_suffix_regex(pat)
            except safe_regex.UnsafePatternError as exc:
                raise DeclarationError(f"{where}: input group {g!r} invalid strip_suffix_regex: {exc}") from exc
        if "sort" in conf:
            _validate_sort(conf["sort"], g, where)
    return groups, compiled_strip


def _parse_keep_null(adapter: dict, where: str) -> frozenset[str]:
    raw = adapter.get("keep_null")
    if raw is None:
        return frozenset()
    if not isinstance(raw, list) or any(not isinstance(item, str) or not item for item in raw):
        raise DeclarationError(f"{where}: `keep_null` must be a list of non-empty parameter names")
    return frozenset(raw)


def _parse_build_guards(
    adapter: dict, groups: dict[str, dict], where: str, allowed_placeholders: frozenset[str],
) -> list[dict[str, Any]]:
    raw = adapter.get("build_guards")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise DeclarationError(f"{where}: `build_guards` must be a list")
    guards: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw):
        g_where = f"{where}: build_guards[{idx}]"
        if not isinstance(entry, dict) or set(entry) - _GUARD_KEYS:
            raise DeclarationError(f"{g_where} has unknown keys (allowed: {sorted(_GUARD_KEYS)})")
        if entry.get("error") not in ("param", "input"):
            raise DeclarationError(f"{g_where}: error must be 'param' or 'input'")
        msg = entry.get("message")
        if not isinstance(msg, str) or not msg.strip():
            raise DeclarationError(f"{g_where}: message must be a non-empty string")
        problems = message_templates.validate_template(msg, allowed_placeholders, field_path=f"{g_where}.message")
        if problems:
            raise DeclarationError("; ".join(problems))
        cond = validate_condition(entry.get("when"), groups, g_where)
        mp = entry.get("missing_path")
        if mp is not None and (not isinstance(mp, str) or not mp):
            raise DeclarationError(f"{g_where}: missing_path must be a non-empty param name")
        guards.append({**entry, "when": cond})
    return guards


def _parse_step_when(raw_when: Any, groups: dict[str, dict], where: str) -> dict[str, Any]:
    if not isinstance(raw_when, dict) or not raw_when or set(raw_when) - _STEP_WHEN_KEYS:
        raise DeclarationError(f"{where}: step.when keys must be within {sorted(_STEP_WHEN_KEYS)}")
    return validate_condition(raw_when, groups, where)


def _parse_steps(
    adapter: dict, groups: dict[str, dict], manifest_dir: Path | None, where: str, *, validate: bool,
) -> tuple[list[tuple[dict[str, Any] | None, list[tuple]]], str]:
    raw = adapter.get("steps")
    if not isinstance(raw, list) or not raw:
        raise DeclarationError(f"{where}: `steps` must be a non-empty list")
    steps_out: list[tuple[dict[str, Any] | None, list[tuple]]] = []
    for i, st in enumerate(raw):
        if (not isinstance(st, dict) or set(st) - _STEP_KEYS or "args" not in st
                or not isinstance(st["args"], list) or not st["args"]):
            raise DeclarationError(f"{where}: steps[{i}] must be {{args: [<piece>, ...], when?: {{...}}}}")
        step_when = _parse_step_when(st["when"], groups, f"{where}: steps[{i}]") if "when" in st else None
        compiled = [_compile(p, groups, manifest_dir, where) for p in st["args"]]
        if validate:
            _validate_step_args(where, i, compiled, st["args"])
        steps_out.append((step_when, compiled))
    chain = adapter.get("chain", "none")
    if chain not in ("none", "bash"):
        raise DeclarationError(f"{where}: chain must be none or bash, got {chain!r}")
    if chain == "none" and len(steps_out) > 1:
        raise DeclarationError(f"{where}: {len(steps_out)} steps need chain: bash")
    return steps_out, chain


def _bind_groups(groups: dict[str, dict], inputs: tuple[Path, ...]) -> dict[str, list[Path]]:
    return {
        g: _sort_paths(conf.get("sort"), [p for p in inputs if _matches(conf, p)])
        for g, conf in groups.items()
    }


def _require_groups(
    name: str, groups: dict[str, dict], bound: dict[str, list[Path]], inputs: tuple[Path, ...],
) -> None:
    for g, conf in groups.items():
        if conf.get("required", True) and not bound[g]:
            want = [
                *(conf.get("suffixes") or ()),
                *(f"a name containing {c!r}" for c in conf.get("name_contains") or ()),
                *(f"named {n!r}" for n in conf.get("names") or ()),
            ]
            raise InputError(
                f"{name} requires at least one {g} input ({', '.join(want)}); "
                f"got {[p.name for p in inputs]}")


def validate_step_inputs(
    name: str, groups: dict[str, dict], inputs: tuple[Path, ...],
) -> None:
    """Validate ``inputs`` against ``run.steps.inputs`` groups."""
    bound = _bind_groups(groups, inputs)
    _require_groups(name, groups, bound, inputs)
    checks.validate_bound_paths(name, bound)


def _check_build_guards(
    name: str,
    guards: list[dict[str, Any]],
    effective: Mapping[str, Any],
    bound: Mapping[str, list[Path]],
    inputs: tuple[Path, ...],
    allowed_placeholders: frozenset[str],
) -> None:
    values: dict[str, Any] | None = None
    for idx, guard in enumerate(guards):
        rule_label = str(guard.get("id") or guard.get("code") or f"build_guards[{idx}]")
        try:
            if not condition_matches(guard["when"], effective, bound, strict=True, all_inputs=inputs):
                continue
        except InputError as exc:
            raise InputError(f"step '{name}' [{rule_label}]: {exc}") from exc
        mp = guard.get("missing_path")
        if mp is not None:
            raw = effective.get(mp)
            text = str(raw).strip() if raw is not None else ""
            if not text or Path(text).exists():
                continue
        if values is None:
            values = {
                **effective,
                "all_names": [p.name for p in inputs],
                **{f"{g}_names": [p.name for p in ps] for g, ps in bound.items()},
            }
        rendered = message_templates.render_template(
            guard["message"], values, allowed=set(values) | set(allowed_placeholders),
        ).strip()
        msg = f"step '{name}' [{rule_label}]: {rendered}"
        if guard["error"] == "param":
            raise ParamError(msg)
        raise InputError(msg)


def _materialize_outdirs(output_dir: Path, pending: list[tuple[str, str]]) -> None:
    if not pending or hookkit.previewing():
        return
    for rel, err_msg in pending:
        try:
            beneath_io.ensure_root_dir(output_dir)
            beneath_io.mkdir_p(output_dir, rel)
        except (beneath_io.BeneathPathError, OSError) as exc:
            raise InputError(err_msg) from exc


def _spec_declared_roots(tool_spec: Any) -> frozenset[str] | None:
    if tool_spec is None:
        return None
    found: set[str] = set()
    under = getattr(tool_spec, "binary_under", None)
    if isinstance(under, tuple) and under and isinstance(under[0], str) and under[0]:
        found.add(under[0])
    for entry in getattr(tool_spec, "requires_resources", ()) or ():
        if isinstance(entry, tuple) and entry and isinstance(entry[0], str) and entry[0]:
            found.add(entry[0])
    for entry in (getattr(tool_spec, "resource_params", None) or {}).values():
        if isinstance(entry, tuple) and entry and isinstance(entry[0], str) and entry[0]:
            found.add(entry[0])
    return frozenset(found)


def _default_param(tool_spec: Any, param: str) -> Any:
    defs = getattr(tool_spec, "param_defs", None) if tool_spec is not None else None
    pd = defs.get(param) if defs is not None else None
    return pd.default if pd is not None else None


def _resolve_params(
    tool_spec: Any,
    params: Mapping[str, Any],
    keep_null: frozenset[str] = frozenset(),
    inputs: tuple[Path, ...] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if tool_spec is None:
        return dict(params), {k: v for k, v in params.items() if v is not None or k in keep_null}
    # The hatch renders what it sets through an alias; the steps must not render it again.
    extra_only = {k for k in hatch_alias_values(tool_spec, params) if params.get(k) is None}
    resolved = param_rules.apply_default_when(tool_spec, params, inputs=inputs)
    applied = {k: v for k, v in resolved.applied.items() if not (k in keep_null and k in params and params[k] is None)}
    if applied and isinstance(params, dict):
        params.update(applied)
    call_params = {**params, **applied}
    effective = {k: v for k, v in resolved.effective.items() if k not in extra_only}
    for p in keep_null:
        if p in params and params[p] is None:
            effective[p] = None
    return call_params, effective


def build_callbacks(manifest_dir: Path | None, name: str, adapter: dict,
                    spec: Callable[[], Any] | None = None, *,
                    validate: bool = False, staged_roles: Any = ()) -> dict[str, Any]:
    """The callbacks for a `kind: steps` declaration."""
    del staged_roles
    where = f"{name} adapter"
    if not isinstance(adapter, dict):
        raise DeclarationError(f"{where} must be a mapping")
    unknown = set(adapter) - _KEYS
    if unknown:
        raise DeclarationError(f"{where}: unknown keys {sorted(unknown)}")

    groups, compiled_strip = _parse_groups(adapter, where)
    keep_null = _parse_keep_null(adapter, where)
    prepare = _parse_prepare(adapter, groups, where, manifest_dir=manifest_dir)
    steps_list, chain = _parse_steps(adapter, groups, manifest_dir, where, validate=validate)
    known_params = referenced_declarations(adapter)[0] | keep_null
    guard_placeholders = frozenset(known_params | {"all_names"} | {f"{g}_names" for g in groups})
    outdir_placeholders = frozenset(known_params | {"output_dir", "value", "param"})
    guards = _parse_build_guards(adapter, groups, where, guard_placeholders)
    for i, st in enumerate(adapter["steps"]):
        if problems := steps_args_problems(st["args"], groups, set(known_params), f"{where}: steps[{i}].args"):
            raise DeclarationError("; ".join(problems))
    has_conditional_step = any(sw is not None for sw, _ in steps_list)

    def build_command(params: dict[str, Any], inputs: tuple[Path, ...],
                      output_dir: Path) -> list[str] | stepplan.StepPlan:
        tool_spec = spec() if spec is not None else None
        call_params, effective = _resolve_params(tool_spec, params, keep_null, inputs)
        binary = str(call_params.get("binary_path")
                     or (tool_spec.default_binary if tool_spec is not None else ""))
        bound = _bind_groups(groups, inputs)
        _require_groups(name, groups, bound, inputs)
        _check_build_guards(name, guards, effective, bound, inputs, guard_placeholders)
        pre, staged_map, staged_dirs, configs = _build_prepare_steps(
            prepare,
            PrepareRuntime(
                binary=binary, bound=bound, compiled_strip=compiled_strip,
                output_dir=output_dir, effective=effective, all_inputs=inputs, tool_name=name,
            ),
        )
        pending_mkdirs: list[tuple[str, str]] = []
        ctx = RenderContext(
            binary=binary, bound=bound, staged=staged_map, groups=groups,
            output_dir=output_dir,
            value=lambda n: call_params.get(n, _default_param(tool_spec, n)),
            params=call_params, effective=effective, tool_name=name,
            compiled_strip=compiled_strip, pending_mkdirs=pending_mkdirs,
            outdir_placeholders=outdir_placeholders, staged_dirs=staged_dirs,
            all_inputs=inputs, declared_roots=_spec_declared_roots(tool_spec),
            default_launcher=steps_items.resolve_declared_launcher(tool_spec),
        )
        pending_configs = [
            rendered for cfg in configs if (rendered := _render_config_content(cfg, ctx)) is not None
        ]
        argvs = [
            [tok for piece in st_pieces for tok in _render(piece, ctx)]
            for st_when, st_pieces in steps_list
            if st_when is None or condition_matches(st_when, effective, bound, all_inputs=inputs)
        ]
        if not argvs:
            raise InputError(f"{name}: no executable step matched the current inputs")
        argvs, pending_configs = steps_items.substitute_preview_heap(
            tool_spec, call_params, inputs, argvs, pending_configs,
        )
        _materialize_outdirs(output_dir, pending_mkdirs)
        _materialize_configs(output_dir, pending_configs, name)
        if (chain == "none" or has_conditional_step) and not pre and len(argvs) == 1:
            return argvs[0]
        return stepplan.StepPlan((*pre, *(stepplan.run(argv) for argv in argvs)))

    # Attach validated step groups so checks.validate_inputs applies the same
    # group matchers (name_contains/names/exclude_names) even for specs where
    # spec.pack is None.
    build_command.__dict__["_step_input_groups"] = groups
    return {"build_command": build_command}
