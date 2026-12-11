"""Condition evaluation and pack-load semantic validation for ``steps``.

Separated from ``steps_pieces.py`` so condition matching, semantic validation,
and piece compilation stay independently readable within file-size limits.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import hookkit, jvm_heap, message_templates, safe_regex
from ..declarative import DeclarationError, check_output_name
from ..models import InputError, ParamError
from ..packs import param_rules

_PREDICATE_OPS = frozenset({
    "set", "truthy", "non_blank", "in", "not_in", "not_equals",
    "gt", "gte", "lt", "lte",
})
_NUMERIC_OPS = frozenset({"gt", "gte", "lt", "lte"})
_BOOL_OPS = frozenset({"set", "truthy", "non_blank"})
_STEP_WHEN_KEYS = frozenset({"missing_input", "has_input", "input_head", "input_count", "ascii_name"})
_EXTRA_TOKEN_KEYS = frozenset({"param", "matches"})
_INPUT_HEAD_KEYS = frozenset({"group", "contains", "max_bytes", "first_line"})
_INPUT_COUNT_KEYS = frozenset({"group", "exact", "min", "max"})
_ASCII_NAME_KEYS = frozenset({"group", "match"})
_DEFAULT_INPUT_HEAD_BYTES = 4096
_MAX_INPUT_HEAD_BYTES = 1 << 20
_HEAP_TOKENS = (
    f"{{{jvm_heap.DEFAULT_JVM_HEAP_GB_ENV}}}",
    f"{{{jvm_heap.DEFAULT_JVM_HEAP_ENV}}}",
    f"{{{jvm_heap.DEFAULT_JVM_HEAP_MAX_GB_ENV}}}",
    f"{{{jvm_heap.DEFAULT_JVM_HEAP_MAX_ENV}}}",
)
#: Single root-identifier regex shared by ``steps_conditions`` and ``steps_items`` (no trailing newline).
STEPS_ROOT_NAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


@dataclass(frozen=True, slots=True)
class CompiledExtraToken:
    """Validated ``extra_token`` condition clause with precompiled safe regex."""

    param: str
    pattern: Any


@dataclass(frozen=True, slots=True)
class CompiledInputHead:
    """Validated ``input_head`` condition clause with bounded byte ceiling."""

    group: str
    contains: str
    max_bytes: int
    first_line: bool = False


@dataclass(frozen=True, slots=True)
class CompiledInputCount:
    """Validated ``input_count`` condition clause over one group or all inputs."""

    group: str | None
    exact: int | None
    min_val: int | None
    max_val: int | None


@dataclass(frozen=True, slots=True)
class CompiledAsciiName:
    """Validated ``ascii_name`` condition clause checking input basenames."""

    group: str
    match: bool = True


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _compare_numeric(actual: Any, op: str, threshold: float) -> bool:
    if actual is None or isinstance(actual, bool):
        return False
    try:
        num = float(actual)
    except (TypeError, ValueError):
        return False
    if op == "gt":
        return num > threshold
    if op == "gte":
        return num >= threshold
    if op == "lt":
        return num < threshold
    return num <= threshold


def predicate_matches(actual: Any, expected: Any) -> bool:
    """Evaluate one parameter predicate, reusing ``param_rules`` primitives."""
    if not isinstance(expected, Mapping):
        return param_rules.predicate_matches(actual, expected)
    if "set" in expected or "truthy" in expected or "in" in expected:
        return param_rules.predicate_matches(actual, expected)
    if "not_equals" in expected:
        return not param_rules.scalar_equal(actual, expected["not_equals"])
    if "not_in" in expected:
        return not any(param_rules.scalar_equal(actual, item) for item in expected["not_in"])
    if "non_blank" in expected:
        present = actual is not None and (bool(actual.strip()) if isinstance(actual, str) else bool(actual))
        return present is bool(expected["non_blank"])
    for op in _NUMERIC_OPS:
        if op in expected:
            return _compare_numeric(actual, op, float(expected[op]))
    return False


def _extra_token_matches(clause: CompiledExtraToken, effective: Mapping[str, Any]) -> bool:
    tokens = hookkit.extra_argv(effective.get(clause.param))
    limit = safe_regex.DEFAULT_REGEX_TIMEOUT_SECONDS
    for tok in tokens:
        try:
            if clause.pattern.search(tok, timeout=limit) is not None:
                return True
        except TimeoutError as exc:
            raise ParamError(
                f"extra_token regex on {clause.param!r} timed out (possible catastrophic backtracking)",
            ) from exc
    return False


def _head_contains(
    clause: CompiledInputHead,
    path: Path,
    *,
    strict: bool,
    workspace_root: str | Path | None = None,
) -> bool:
    try:
        head = param_rules.read_regular_head(
            path,
            clause.max_bytes,
            first_line=clause.first_line,
            workspace_root=workspace_root,
        )
        return clause.contains in head
    except OSError as exc:
        if strict:
            raise InputError(f"input_head cannot read {path.name}: {exc.strerror or exc}") from exc
        return False


def _input_count_matches(
    clause: CompiledInputCount,
    bound: Mapping[str, list[Path]],
    all_inputs: Sequence[Path] | None,
) -> bool:
    if clause.group is not None:
        count = len(bound.get(clause.group) or ())
    elif all_inputs is not None:
        count = len(all_inputs)
    else:
        count = len(dict.fromkeys(p for ps in bound.values() for p in ps))
    if clause.exact is not None and count != clause.exact:
        return False
    if clause.min_val is not None and count < clause.min_val:
        return False
    return not (clause.max_val is not None and count > clause.max_val)


def _ascii_name_matches(clause: CompiledAsciiName, bound: Mapping[str, list[Path]]) -> bool:
    paths = bound.get(clause.group) or ()
    if not paths:
        return False
    if clause.match:
        return all(p.name.isascii() for p in paths)
    return any(not p.name.isascii() for p in paths)


def _clause_matches(
    key: str,
    expected: Any,
    effective: Mapping[str, Any],
    bound: Mapping[str, list[Path]],
    *,
    strict: bool,
    all_inputs: Sequence[Path] | None = None,
) -> bool:
    if key == "missing_input":
        return not bound.get(str(expected))
    if key == "has_input":
        return bool(bound.get(str(expected)))
    if key == "extra_token":
        assert isinstance(expected, CompiledExtraToken)
        return _extra_token_matches(expected, effective)
    if key == "input_head":
        assert isinstance(expected, CompiledInputHead)
        ws_raw = effective.get("_workspace_root")
        ws_root = ws_raw if isinstance(ws_raw, (str, Path)) and str(ws_raw) else None
        return any(
            _head_contains(expected, p, strict=strict, workspace_root=ws_root)
            for p in (bound.get(expected.group) or ())
        )
    if key == "input_count":
        assert isinstance(expected, CompiledInputCount)
        return _input_count_matches(expected, bound, all_inputs)
    if key == "ascii_name":
        assert isinstance(expected, CompiledAsciiName)
        return _ascii_name_matches(expected, bound)
    return predicate_matches(effective.get(key), expected)


def condition_matches(
    cond: Mapping[str, Any], effective: Mapping[str, Any], bound: Mapping[str, list[Path]],
    *, strict: bool = False, all_inputs: Sequence[Path] | None = None,
) -> bool:
    """Return True when every clause in ``cond`` holds for effective params and bound inputs.

    ``strict`` is set for build guards: an unreadable input there must refuse the run
    instead of reading as "clause does not hold", which would let the guard pass. A
    selecting ``when`` keeps the lenient reading so an absent file just skips the branch.
    """
    return all(
        _clause_matches(key, expected, effective, bound, strict=strict, all_inputs=all_inputs)
        for key, expected in cond.items()
    )


def _validate_predicate_op(key: str, expected: Mapping[str, Any], where: str) -> None:
    if len(expected) != 1:
        raise DeclarationError(f"{where}: condition on {key!r} must have exactly one operator")
    op, operand = next(iter(expected.items()))
    if op not in _PREDICATE_OPS:
        raise DeclarationError(
            f"{where}: unknown condition operator {op!r} on {key!r}; allowed: {sorted(_PREDICATE_OPS)}")
    if op in _BOOL_OPS and not isinstance(operand, bool):
        raise DeclarationError(f"{where}: operator {op!r} on {key!r} requires a boolean")
    if op in _NUMERIC_OPS and not _is_number(operand):
        raise DeclarationError(f"{where}: operator {op!r} on {key!r} requires a number")
    if op in ("in", "not_in") and (not isinstance(operand, list) or not operand):
        raise DeclarationError(f"{where}: operator {op!r} on {key!r} requires a non-empty list")


def _validate_extra_token(spec: Any, where: str) -> CompiledExtraToken:
    if not isinstance(spec, Mapping) or set(spec) - _EXTRA_TOKEN_KEYS:
        raise DeclarationError(f"{where}: extra_token keys must be within {sorted(_EXTRA_TOKEN_KEYS)}")
    param = spec.get("param")
    pattern = spec.get("matches")
    if not isinstance(param, str) or not param:
        raise DeclarationError(f"{where}: extra_token.param must be a non-empty string")
    if not isinstance(pattern, str) or not pattern:
        raise DeclarationError(f"{where}: extra_token.matches must be a non-empty string")
    try:
        compiled = safe_regex.compile_safe_regex(pattern)
    except safe_regex.UnsafePatternError as exc:
        raise DeclarationError(f"{where}: extra_token invalid regex: {exc}") from exc
    return CompiledExtraToken(param=param, pattern=compiled)


def _validate_input_head(spec: Any, groups: Mapping[str, Any], where: str) -> CompiledInputHead:
    if not isinstance(spec, Mapping) or set(spec) - _INPUT_HEAD_KEYS:
        raise DeclarationError(f"{where}: input_head keys must be within {sorted(_INPUT_HEAD_KEYS)}")
    group = spec.get("group")
    contains = spec.get("contains")
    max_bytes = spec.get("max_bytes", _DEFAULT_INPUT_HEAD_BYTES)
    first_line = spec.get("first_line", False)
    if not isinstance(group, str) or group not in groups:
        raise DeclarationError(f"{where}: input_head names undeclared input group {group!r}")
    if not isinstance(contains, str) or not contains:
        raise DeclarationError(f"{where}: input_head.contains must be a non-empty string")
    if not isinstance(first_line, bool):
        raise DeclarationError(f"{where}: input_head.first_line must be a boolean")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or not (1 <= max_bytes <= _MAX_INPUT_HEAD_BYTES):
        raise DeclarationError(f"{where}: input_head.max_bytes must be an integer in 1..{_MAX_INPUT_HEAD_BYTES}")
    return CompiledInputHead(group=group, contains=contains, max_bytes=max_bytes, first_line=first_line)


def _validate_nonneg_int(val: Any, name: str, where: str) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise DeclarationError(f"{where}: input_count.{name} must be an integer >= 0")
    return val


def _validate_input_count(spec: Any, groups: Mapping[str, Any], where: str) -> CompiledInputCount:
    if not isinstance(spec, Mapping) or set(spec) - _INPUT_COUNT_KEYS:
        raise DeclarationError(f"{where}: input_count keys must be within {sorted(_INPUT_COUNT_KEYS)}")
    group = spec.get("group")
    if group is not None and (not isinstance(group, str) or group not in groups):
        raise DeclarationError(f"{where}: input_count names undeclared input group {group!r}")
    exact = _validate_nonneg_int(spec.get("exact"), "exact", where)
    min_val = _validate_nonneg_int(spec.get("min"), "min", where)
    max_val = _validate_nonneg_int(spec.get("max"), "max", where)
    if exact is None and min_val is None and max_val is None:
        raise DeclarationError(f"{where}: input_count requires at least one of exact, min, or max")
    if min_val is not None and max_val is not None and min_val > max_val:
        raise DeclarationError(f"{where}: input_count.min ({min_val}) must not exceed max ({max_val})")
    return CompiledInputCount(group=group, exact=exact, min_val=min_val, max_val=max_val)


def _validate_ascii_name(spec: Any, groups: Mapping[str, Any], where: str) -> CompiledAsciiName:
    if isinstance(spec, str):
        group, match = spec, True
    elif isinstance(spec, Mapping) and not (set(spec) - _ASCII_NAME_KEYS) and "group" in spec:
        group = spec["group"]
        match = spec.get("match", True)
        if not isinstance(match, bool):
            raise DeclarationError(f"{where}: ascii_name.match must be a boolean")
    else:
        raise DeclarationError(
            f"{where}: ascii_name must be <group> or {{group: <group>, match?: <bool>}}",
        )
    if not isinstance(group, str) or group not in groups:
        raise DeclarationError(f"{where}: ascii_name names undeclared input group {group!r}")
    return CompiledAsciiName(group=group, match=match)


def _validate_condition_entry(key: str, expected: Any, groups: Mapping[str, Any], where: str) -> Any:
    if key in ("missing_input", "has_input"):
        if not isinstance(expected, str) or expected not in groups:
            raise DeclarationError(f"{where}: {key} names undeclared input group {expected!r}")
        return expected
    special = {
        "extra_token": lambda: _validate_extra_token(expected, where),
        "input_head": lambda: _validate_input_head(expected, groups, where),
        "input_count": lambda: _validate_input_count(expected, groups, where),
        "ascii_name": lambda: _validate_ascii_name(expected, groups, where),
    }
    if key in special:
        return special[key]()
    if isinstance(expected, Mapping):
        _validate_predicate_op(key, expected, where)
        return expected
    if expected is not None and not isinstance(expected, (str, int, float, bool)):
        raise DeclarationError(f"{where}: unsupported condition value {expected!r} on {key!r}")
    return expected


def validate_condition(cond: Any, groups: Mapping[str, Any], where: str) -> dict[str, Any]:
    """Validate and compile a ``when`` condition map at parse time."""
    if not isinstance(cond, dict) or not cond:
        raise DeclarationError(f"{where}: `when` must be a non-empty mapping")
    out: dict[str, Any] = {}
    for key, expected in cond.items():
        if not isinstance(key, str) or not key:
            raise DeclarationError(f"{where}: `when` keys must be non-empty strings")
        out[key] = _validate_condition_entry(key, expected, groups, where)
    return out


# ── Pack-load semantic validation for run.steps ──────────────────────────────


def _cond_semantic_problems(
    cond: Any, groups: Mapping[str, Any], declared_params: set[str], where: str,
) -> list[str]:
    if not isinstance(cond, Mapping):
        return []
    errors: list[str] = []
    if isinstance(et := cond.get("extra_token"), Mapping):
        try:
            compiled = _validate_extra_token(et, f"{where}.extra_token")
        except DeclarationError as exc:
            errors.append(str(exc))
        else:
            if declared_params and compiled.param not in declared_params:
                errors.append(f"{where}.extra_token.param: references undeclared param {compiled.param!r}")
    for key, validator in (
        ("input_head", _validate_input_head),
        ("input_count", _validate_input_count),
        ("ascii_name", _validate_ascii_name),
    ):
        if key in cond:
            try:
                validator(cond[key], groups, f"{where}.{key}")
            except DeclarationError as exc:
                errors.append(str(exc))
    return errors


def _outdir_mapping_problems(item: Mapping[str, Any], declared_params: set[str], where: str) -> list[str]:
    from . import steps_items

    try:
        _, _, param, _, _, msg = steps_items.compile_outdir(item, where)
    except DeclarationError as exc:
        return [str(exc)]
    errors: list[str] = []
    if declared_params and param not in declared_params:
        errors.append(f"{where}.outdir: references undeclared param {param!r}")
    if isinstance(msg, str):
        allowed = declared_params | {"output_dir", "value", "param"}
        errors.extend(message_templates.validate_template(msg, allowed, field_path=f"{where}.message"))
    return errors


def _ensure_prefix_problems(item: Mapping[str, Any], declared_params: set[str], where: str) -> list[str]:
    from . import steps_items

    try:
        _, _, param, _, _ = steps_items.compile_ensure_prefix(item, where)
    except DeclarationError as exc:
        return [str(exc)]
    if declared_params and param not in declared_params:
        return [f"{where}.param: references undeclared param {param!r}"]
    return []


@dataclass(frozen=True, slots=True)
class _StepsValidationCtx:
    """Shared pack-load context passed through steps semantic validation helpers."""

    groups: Mapping[str, Any]
    declared_params: set[str]
    declared_roots: set[str] | None = None
    has_jvm_heap: bool | None = None
    default_launcher: str | None = None
    check_launcher: bool = False


def _string_arg_problems(item: str, vctx: _StepsValidationCtx, where: str) -> list[str]:
    from . import steps_pieces

    errors: list[str] = []
    if item == "launcher:default":
        if vctx.check_launcher and not vctx.default_launcher:
            errors.append(
                f"{where}: uses 'launcher:default' without a declared interpreter "
                "(set binary.launcher, binary.java_launched, or suite.runtime)",
            )
        return errors
    if item.startswith("launcher:"):
        errors.append(f"{where}: {item!r} only supports 'launcher:default'")
        return errors
    if vctx.has_jvm_heap is False:
        errors.extend(
            f"{where}: uses JVM heap token {tok!r} without declaring resources.jvm_heap"
            for tok in _HEAP_TOKENS
            if tok in item
        )
    if not item.startswith(("output_file:", "output_file_rel:")):
        return errors
    _, _, rest = item.partition(":")
    try:
        _, _, param_names = steps_pieces.parse_output_file(item, rest, vctx.groups, where)
    except DeclarationError as exc:
        errors.append(str(exc))
        return errors
    if vctx.declared_params:
        errors.extend(
            f"{where}: output_file placeholder references undeclared param {pname!r}"
            for pname in param_names
            if pname not in vctx.declared_params
        )
    return errors


def _prepare_semantic_problems(prepare: Any, vctx: _StepsValidationCtx) -> list[str]:
    from . import steps_prepare

    if not isinstance(prepare, list):
        return []
    errors: list[str] = []
    for idx, item in enumerate(prepare):
        if not isinstance(item, Mapping) or len(item) != 1:
            continue
        act, val = next(iter(item.items()))
        where = f"run.steps.prepare[{idx}].{act}"
        if act == "stage":
            errors.extend(_stage_prepare_problems(val, vctx, where, steps_prepare.parse_stage))
        elif act == "stage_as":
            errors.extend(_stage_prepare_problems(val, vctx, where, steps_prepare.parse_stage_as))
        elif act in ("stage_ascii", "gather_dir"):
            parser = steps_prepare.parse_stage_ascii if act == "stage_ascii" else steps_prepare.parse_gather_dir
            try:
                parser(val, vctx.groups, where)
            except DeclarationError as exc:
                errors.append(str(exc))
        elif act == "render_config":
            errors.extend(_render_config_problems(val, vctx, where))
    return errors


def _stage_prepare_problems(val: Any, vctx: _StepsValidationCtx, where: str, parser: Any) -> list[str]:
    errors: list[str] = []
    try:
        parser(val, vctx.groups, where)
    except DeclarationError as exc:
        errors.append(str(exc))
    if isinstance(val, Mapping) and "when" in val:
        errors.extend(_cond_semantic_problems(val.get("when"), vctx.groups, vctx.declared_params, f"{where}.when"))
        errors.extend(_cond_param_ref_problems(val.get("when"), vctx.declared_params, f"{where}.when"))
    return errors


def _cond_param_ref_problems(cond: Any, declared_params: set[str], where: str) -> list[str]:
    if not isinstance(cond, Mapping) or not declared_params:
        return []
    special = {"missing_input", "has_input", "extra_token", "input_head", "input_count", "ascii_name"}
    return [
        f"{where}.{key}: references undeclared param {key!r}"
        for key in cond
        if isinstance(key, str) and key not in special and key not in declared_params
    ]


def _render_config_problems(val: Any, vctx: _StepsValidationCtx, where: str) -> list[str]:
    from . import steps_prepare

    errors: list[str] = []
    try:
        steps_prepare.parse_render_config(val, vctx.groups, None, where)
    except DeclarationError as exc:
        errors.append(str(exc))
    if not isinstance(val, Mapping):
        return errors
    extra_param = val.get("extra_param")
    if isinstance(extra_param, str) and vctx.declared_params and extra_param not in vctx.declared_params:
        errors.append(f"{where}.extra_param: references undeclared param {extra_param!r}")
    if "when" in val:
        errors.extend(_cond_semantic_problems(val.get("when"), vctx.groups, vctx.declared_params, f"{where}.when"))
        errors.extend(_cond_param_ref_problems(val.get("when"), vctx.declared_params, f"{where}.when"))
    for fidx, field in enumerate(val.get("fields") or ()):
        if not isinstance(field, Mapping):
            continue
        fwhere = f"{where}.fields[{fidx}]"
        if "when" in field:
            errors.extend(
                _cond_semantic_problems(field.get("when"), vctx.groups, vctx.declared_params, f"{fwhere}.when"),
            )
            errors.extend(_cond_param_ref_problems(field.get("when"), vctx.declared_params, f"{fwhere}.when"))
        if "value" in field:
            errors.extend(_value_item_problems(field["value"], vctx, f"{fwhere}.value", allow_join=True))
    return errors


def _root_from_mapping(obj: Any) -> str | None:
    if isinstance(obj, Mapping) and isinstance(obj.get("root"), str) and obj["root"]:
        return obj["root"]
    return None


def _declared_pack_roots(data: Mapping[str, Any]) -> set[str]:
    roots_set: set[str] = set()
    binary = data.get("binary")
    if isinstance(binary, Mapping) and (r := _root_from_mapping(binary.get("under"))):
        roots_set.add(r)
    requires = data.get("requires")
    if isinstance(requires, Mapping):
        roots_set.update(r for res in (requires.get("resources") or ()) if (r := _root_from_mapping(res)))
    roots_set.update(
        r for p in (data.get("params") or ())
        if isinstance(p, Mapping) and (r := _root_from_mapping(p.get("default")))
    )
    overrides = data.get("platform_overrides")
    if isinstance(overrides, Mapping):
        for entry in overrides.values():
            if not isinstance(entry, Mapping):
                continue
            ob = entry.get("binary")
            if isinstance(ob, Mapping) and (r := _root_from_mapping(ob.get("under"))):
                roots_set.add(r)
            op = entry.get("params")
            if isinstance(op, Mapping):
                roots_set.update(r for val in op.values() if (r := _root_from_mapping(val)))
    return roots_set


def _flag_attached_problems(item: Mapping[str, Any], where: str) -> list[str]:
    errors: list[str] = []
    if "flag" in item and (not isinstance(item["flag"], str) or not item["flag"]):
        errors.append(f"{where}.flag: must be a non-empty string")
    if "attached" in item and not isinstance(item["attached"], bool):
        errors.append(f"{where}.attached: must be a boolean")
    if item.get("attached") is True and not item.get("flag"):
        errors.append(f"{where}.attached: 'attached: true' requires 'flag'")
    return errors


def _root_ref_problems(
    ref: Any, where: str, *, declared_roots: set[str] | None = None,
) -> list[str]:
    if not isinstance(ref, Mapping):
        return [f"{where}: must be a {{root, path}} mapping"]
    errors: list[str] = []
    root_name, rel_path = ref.get("root"), ref.get("path")
    if not isinstance(root_name, str) or not STEPS_ROOT_NAME_RE.fullmatch(root_name):
        errors.append(f"{where}.root: invalid root identifier {root_name!r}")
    elif declared_roots is not None and root_name not in declared_roots:
        errors.append(f"{where}.root: references undeclared root {root_name!r} (declared: {sorted(declared_roots)})")
    try:
        check_output_name(rel_path, f"{where}.path")
    except DeclarationError as exc:
        errors.append(str(exc))
    return errors


def _root_ref_item_problems(
    item: Mapping[str, Any], ref_key: str, vctx: _StepsValidationCtx, where: str,
) -> list[str]:
    errors = _flag_attached_problems(item, where)
    if ref_key == "fallback_root_ref":
        param = item.get("param")
        if not isinstance(param, str) or not param:
            errors.append(f"{where}.param: must be a non-empty parameter name")
        elif vctx.declared_params and param not in vctx.declared_params:
            errors.append(f"{where}.param: references undeclared param {param!r}")
    errors.extend(_root_ref_problems(item.get(ref_key), f"{where}.{ref_key}", declared_roots=vctx.declared_roots))
    return errors


def _value_item_problems(
    item: Any, vctx: _StepsValidationCtx, where: str, *, allow_join: bool = False,
) -> list[str]:
    from . import steps_items, steps_pieces

    errors: list[str] = []
    compiled: tuple | None = None
    try:
        compiled = steps_items.compile_value_piece(
            item, vctx.groups, None, where, steps_pieces.compile_piece, allow_join=allow_join,
        )
    except DeclarationError as exc:
        errors.append(str(exc))
    if isinstance(item, str):
        errors.extend(_string_arg_problems(item, vctx, where))
        if (
            compiled is not None
            and compiled[0] == "param"
            and vctx.declared_params
            and compiled[2] not in vctx.declared_params
        ):
            errors.append(f"{where}: references undeclared param {compiled[2]!r}")
    elif isinstance(item, Mapping):
        if "fallback_root_ref" in item:
            errors.extend(_root_ref_item_problems(item, "fallback_root_ref", vctx, where))
        elif "root_ref" in item:
            errors.extend(_root_ref_item_problems(item, "root_ref", vctx, where))
        elif allow_join and "join_pathsep" in item:
            errors.extend(_join_pathsep_problems(item, vctx, where))
    return errors


def _join_pathsep_problems(item: Mapping[str, Any], vctx: _StepsValidationCtx, where: str) -> list[str]:
    errors = _flag_attached_problems(item, where)
    raw = item.get("join_pathsep")
    if not isinstance(raw, list) or not raw:
        return [*errors, f"{where}.join_pathsep: must be a non-empty list"]
    for idx, child in enumerate(raw):
        errors.extend(_value_item_problems(child, vctx, f"{where}.join_pathsep[{idx}]"))
    return errors


def _args_problems(args: Any, vctx: _StepsValidationCtx, where: str) -> list[str]:
    if not isinstance(args, list):
        return []
    errors: list[str] = []
    for idx, item in enumerate(args):
        item_where = f"{where}[{idx}]"
        if isinstance(item, str):
            errors.extend(_string_arg_problems(item, vctx, item_where))
        elif isinstance(item, Mapping) and "outdir" in item:
            errors.extend(_outdir_mapping_problems(item, vctx.declared_params, item_where))
        elif isinstance(item, Mapping) and "ensure_prefix" in item:
            errors.extend(_ensure_prefix_problems(item, vctx.declared_params, item_where))
        elif isinstance(item, Mapping) and "fallback_root_ref" in item:
            errors.extend(_root_ref_item_problems(item, "fallback_root_ref", vctx, item_where))
        elif isinstance(item, Mapping) and "root_ref" in item:
            errors.extend(_root_ref_item_problems(item, "root_ref", vctx, item_where))
        elif isinstance(item, Mapping) and "join_pathsep" in item:
            errors.extend(_join_pathsep_problems(item, vctx, item_where))
        elif isinstance(item, Mapping):
            errors.extend(
                _cond_semantic_problems(item.get("when"), vctx.groups, vctx.declared_params, f"{item_where}.when"),
            )
            errors.extend(_args_problems(item.get("args"), vctx, f"{item_where}.args"))
    return errors


def steps_args_problems(
    args: Any,
    groups: Mapping[str, Any],
    declared_params: set[str],
    where: str,
    *,
    has_jvm_heap: bool | None = None,
    declared_roots: set[str] | None = None,
) -> list[str]:
    """Semantic problems in raw step ``args``, walked in the same order ``compile_piece`` dispatches."""
    vctx = _StepsValidationCtx(
        groups=groups, declared_params=declared_params,
        declared_roots=declared_roots, has_jvm_heap=has_jvm_heap,
    )
    return _args_problems(args, vctx, where)


def meta_steps_problems(
    data: Mapping[str, Any], *, suite_data: Mapping[str, Any] | None = None,
) -> list[str]:
    """Semantic validation for ``run.steps`` fields declared in ``meta.yml``."""
    from . import steps_items

    run = data.get("run")
    steps_sec = run.get("steps") if isinstance(run, Mapping) else None
    if not isinstance(steps_sec, Mapping):
        return []
    raw_params = data.get("params")
    declared = (
        {p["name"] for p in raw_params if isinstance(p, Mapping) and isinstance(p.get("name"), str)}
        if isinstance(raw_params, list)
        else set()
    )
    groups = steps_sec.get("inputs") if isinstance(steps_sec.get("inputs"), Mapping) else {}
    resources = data.get("resources")
    vctx = _StepsValidationCtx(
        groups=groups,
        declared_params=declared,
        declared_roots=_declared_pack_roots(data),
        has_jvm_heap=isinstance(resources.get("jvm_heap"), Mapping) if isinstance(resources, Mapping) else False,
        default_launcher=steps_items.resolve_declared_launcher(data, suite_data),
        check_launcher=True,
    )
    errors: list[str] = []
    keep_null = steps_sec.get("keep_null")
    if isinstance(keep_null, list) and declared:
        unknown = sorted(p for p in keep_null if isinstance(p, str) and p not in declared)
        if unknown:
            errors.append(f"run.steps.keep_null: references undeclared param(s) {unknown}")
    errors.extend(_prepare_semantic_problems(steps_sec.get("prepare"), vctx))
    guard_allowed = declared | {"all_names"} | {f"{g}_names" for g in groups}
    for idx, guard in enumerate(steps_sec.get("build_guards") or ()):
        if not isinstance(guard, Mapping):
            continue
        g_where = f"run.steps.build_guards[{idx}]"
        errors.extend(_cond_semantic_problems(guard.get("when"), groups, declared, f"{g_where}.when"))
        if isinstance(guard.get("message"), str):
            errors.extend(
                message_templates.validate_template(guard["message"], guard_allowed, field_path=f"{g_where}.message"),
            )
    for idx, entry in enumerate(steps_sec.get("steps") or ()):
        if not isinstance(entry, Mapping):
            continue
        s_where = f"run.steps.steps[{idx}]"
        errors.extend(_cond_semantic_problems(entry.get("when"), groups, declared, f"{s_where}.when"))
        errors.extend(_args_problems(entry.get("args"), vctx, f"{s_where}.args"))
    return errors
