"""Pack-native JSON Schema and semantic validation for L4 ``checks`` declarations."""
from __future__ import annotations

import os
import stat
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator

from topdown_agent import yaml_fast

from .. import beneath_io, toolsandbox
from ..message_templates import validate_template
from ..result_checks.models import (
    PLATFORM_FACT_KEYS,
    L4EffectiveParamBinding,
    L4KeyParamBinding,
    resolve_pack_check_file,
)
from . import schema_rules
from .schema_probe import format_errors as _format_errors
from .schema_suite import _BOOL, _STR, _STRS, _obj

_MAX_CHECK_YAML_BYTES = 256 << 10

_CONDITION_MAP = schema_rules.CONDITION_MAP

_CHECK_ID = {"type": "string", "pattern": r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"}
_NO_PARENT_REF = {"not": {"pattern": r"(^|/)\.\.(/|$)"}}
_CHECK_YAML_PATH = {"type": "string", "pattern": r"^checks/[A-Za-z0-9._/-]+\.ya?ml$", **_NO_PARENT_REF}
_CHECK_SCRIPT_PATH = {"type": "string", "pattern": r"^checks/[A-Za-z0-9._/-]+\.(py|sh)$", **_NO_PARENT_REF}
_NO_ADVISORY_FAIL_RUN = {
    "if": {"properties": {"advisory": {"const": True}}, "required": ["advisory"]},
    "then": {"properties": {"fail_run": {"const": False}}},
}
_CHECK_KEY_PARAM_ENTRY = _obj({
    "fact_key": _CHECK_ID,
    "as": _CHECK_ID,
    "replaces": {"type": "array", "minItems": 1, "items": _STR, "uniqueItems": True},
}, required=("fact_key",))
_CHECK_KEY_PARAMETERS = {
    "type": "array",
    "minItems": 1,
    "items": {"oneOf": [_CHECK_ID, _CHECK_KEY_PARAM_ENTRY]},
}
_CHECK_EFFECTIVE_PARAM_ENTRY = _obj({
    "fact_key": _CHECK_ID,
    "param": _CHECK_ID,
}, required=("fact_key", "param"))
_CHECK_EFFECTIVE_PARAMS = {
    "type": "array",
    "minItems": 1,
    "items": {"oneOf": [_CHECK_ID, _CHECK_EFFECTIVE_PARAM_ENTRY]},
}
_CHECK_EXTRACT_RULE = _obj({
    "pattern": {"type": "string", "minLength": 1, "maxLength": 1024},
    "types": {"type": "object", "additionalProperties": {"enum": ["str", "int", "float", "bool"]}},
    "ignore_case": _BOOL,
}, required=("pattern",))
_CHECK_FILE_REF = _obj({
    "id": _CHECK_ID, "file": _CHECK_YAML_PATH, "fail_run": _BOOL,
    "key_parameters": _CHECK_KEY_PARAMETERS, "effective_params": _CHECK_EFFECTIVE_PARAMS,
}, required=("file",))
_CHECK_LOG_REGEX = {
    **_obj({
        "id": _CHECK_ID, "kind": {"const": "log_regex"},
        "mode": {"enum": ["require_match", "forbid_match", "facts_only"]},
        "pattern": {"type": "string", "minLength": 1, "maxLength": 1024}, "ignore_case": _BOOL, "message": _STR,
        "max_bytes": {"type": "integer", "minimum": 1}, "fact_key": _CHECK_ID, "static_facts": {"type": "object"},
        "extract": {"type": "array", "items": _CHECK_EXTRACT_RULE}, "fail_run": _BOOL,
        "advisory": _BOOL, "key_parameters": _CHECK_KEY_PARAMETERS, "effective_params": _CHECK_EFFECTIVE_PARAMS,
    }, required=("id", "kind", "pattern")),
    "allOf": [_NO_ADVISORY_FAIL_RUN],
}
_TAIL_BLOCK_NEEDS_TAIL_BYTES = {
    "if": {"properties": {"match": {"const": "tail_block"}}, "required": ["match"]},
    "then": {"required": ["tail_bytes"]},
}
_CHECK_ARTIFACT = {
    **_obj({
        "id": _CHECK_ID, "kind": {"const": "artifact"}, "glob": {"type": "string", "minLength": 1},
        "required": _BOOL, "min_files": {"type": "integer", "minimum": 0}, "non_empty": _BOOL,
        "scope": {"enum": ["all", "any"]}, "require_contains": {"type": "string", "minLength": 1},
        "forbid_contains": {"type": "string", "minLength": 1}, "ignore_case": _BOOL, "message": _STR,
        "require_regex": {"type": "string", "minLength": 1, "maxLength": 1024},
        "forbid_regex": {"type": "string", "minLength": 1, "maxLength": 1024},
        "max_bytes": {"type": "integer", "minimum": 1}, "tail_bytes": {"type": "integer", "minimum": 1},
        "match": {"enum": ["lines", "tail_block"]},
        "when": _CONDITION_MAP, "fact_key": _CHECK_ID, "static_facts": {"type": "object"},
        "extract": {"type": "array", "items": _CHECK_EXTRACT_RULE}, "fail_run": _BOOL,
        "key_parameters": _CHECK_KEY_PARAMETERS, "effective_params": _CHECK_EFFECTIVE_PARAMS,
    }, required=("id", "kind", "glob")),
    "allOf": [_TAIL_BLOCK_NEEDS_TAIL_BYTES],
}
_CHECK_MOD_STAGE = _obj(
    {"match": {"type": "string", "minLength": 1}, "suffixes": _STRS, "stage": {"type": "string", "minLength": 1}},
    required=("match", "stage"),
)
_CHECK_MOD_SECTION = _obj(
    {"begin": {"type": "string", "minLength": 1}, "end": {"type": "string", "minLength": 1}},
    required=("begin", "end"),
)
_CHECK_MODIFICATIONS_LOG = _obj({
    "id": _CHECK_ID, "kind": {"const": "modifications_log"},
    "stage_markers": {"type": "array", "items": _CHECK_MOD_STAGE},
    "sections": {"type": "object", "propertyNames": {"enum": ["Variable", "Fixed", "Localization"]},
                 "additionalProperties": _CHECK_MOD_SECTION},
    "row_regex": {"type": "string", "minLength": 1, "maxLength": 1024},
    "max_bytes": {"type": "integer", "minimum": 1}, "fail_run": _BOOL,
}, required=("id", "kind", "sections", "row_regex"))
_CHECK_SCRIPT = {
    **_obj({
        "id": _CHECK_ID, "kind": {"const": "script"}, "script": _CHECK_SCRIPT_PATH,
        "interpreter": {"enum": list(toolsandbox.SCRIPT_INTERPRETERS)},
        "timeout_seconds": {"type": "number", "exclusiveMinimum": 0, "maximum": 300}, "fail_run": _BOOL,
        "advisory": _BOOL, "key_parameters": _CHECK_KEY_PARAMETERS, "effective_params": _CHECK_EFFECTIVE_PARAMS,
    }, required=("id", "kind", "script")),
    "allOf": [_NO_ADVISORY_FAIL_RUN],
}
_CHECK_INLINE_VARIANTS = (_CHECK_LOG_REGEX, _CHECK_ARTIFACT, _CHECK_MODIFICATIONS_LOG, _CHECK_SCRIPT)
_CHECK_DECL_VALIDATOR = Draft202012Validator({"oneOf": list(_CHECK_INLINE_VARIANTS)})


def meta_checks_schema() -> dict[str, Any]:
    """JSON Schema for ``meta.yml`` ``checks``."""
    return {"type": "array", "items": {"oneOf": [_CHECK_YAML_PATH, _CHECK_FILE_REF, *_CHECK_INLINE_VARIANTS]}}


#: What an artifact check's ``message`` may name: the matched file names, truncated.
ARTIFACT_MESSAGE_PLACEHOLDERS = ("files",)


def normalize_key_param_entries(raw: Any) -> list[tuple[str, str, tuple[str, ...]]]:
    """Parse ``checks[].key_parameters`` into ``(fact_key, target_key, replaces)`` tuples."""
    if not isinstance(raw, list):
        return []
    out: list[tuple[str, str, tuple[str, ...]]] = []
    for item in raw:
        if isinstance(item, str):
            out.append((item, item, ()))
        elif isinstance(item, Mapping) and isinstance(item.get("fact_key"), str):
            fk = item["fact_key"]
            target = item["as"] if isinstance(item.get("as"), str) else fk
            replaces = tuple(str(r) for r in (item.get("replaces") or ()))
            out.append((fk, target, replaces))
    return out


def _check_message_problems(decl: Mapping[str, Any], where: str) -> list[str]:
    message = decl.get("message")
    if decl.get("kind") != "artifact" or not isinstance(message, str):
        return []
    return validate_template(message, ARTIFACT_MESSAGE_PLACEHOLDERS, field_path=f"{where}message")


def _static_facts_problems(decl: Mapping[str, Any], declared: Collection[str], where: str) -> list[str]:
    static_facts = decl.get("static_facts")
    if not isinstance(static_facts, Mapping):
        return []
    errors: list[str] = []
    for key, val in static_facts.items():
        if isinstance(val, str):
            errors.extend(validate_template(val, declared, field_path=f"{where}static_facts.{key}"))
    return errors


def _key_param_problems(
    decl: Mapping[str, Any],
    declared: Collection[str] | None,
    where: str,
    seen_targets: set[str],
) -> list[str]:
    entries = normalize_key_param_entries(decl.get("key_parameters"))
    if not entries:
        return []
    errors: list[str] = []
    kind = decl.get("kind")
    declared_fk = decl.get("fact_key") if isinstance(decl.get("fact_key"), str) else None
    for idx, (fact_key, target_key, replaces) in enumerate(entries):
        path = f"{where}key_parameters.{idx}"
        if fact_key in PLATFORM_FACT_KEYS:
            errors.append(f"{path}: fact_key {fact_key!r} is a reserved platform fact key")
        if kind in ("log_regex", "artifact") and fact_key != declared_fk:
            errors.append(f"{path}: fact_key {fact_key!r} must match check fact_key {declared_fk!r}")
        if declared is not None and (unknown := sorted(set(replaces) - set(declared))):
            errors.append(f"{path}.replaces: references undeclared param(s) {unknown}")
        if target_key in seen_targets:
            errors.append(f"{path}: duplicate key_parameters target {target_key!r}")
        seen_targets.add(target_key)
    return errors


def normalize_effective_param_entries(raw: Any) -> list[tuple[str, str]]:
    """Parse ``checks[].effective_params`` into ``(fact_key, param)`` tuples."""
    if not isinstance(raw, list):
        return []
    out: list[tuple[str, str]] = []
    for item in raw:
        if isinstance(item, str):
            out.append((item, item))
        elif isinstance(item, Mapping) and isinstance(item.get("fact_key"), str) and isinstance(item.get("param"), str):
            out.append((item["fact_key"], item["param"]))
    return out


def _effective_param_problems(
    decl: Mapping[str, Any],
    declared: Collection[str] | None,
    where: str,
    seen_params: set[str],
) -> list[str]:
    entries = normalize_effective_param_entries(decl.get("effective_params"))
    if not entries:
        return []
    errors: list[str] = []
    kind = decl.get("kind")
    declared_fk = decl.get("fact_key") if isinstance(decl.get("fact_key"), str) else None
    for idx, (fact_key, param) in enumerate(entries):
        path = f"{where}effective_params.{idx}"
        if fact_key in PLATFORM_FACT_KEYS:
            errors.append(f"{path}: fact_key {fact_key!r} is a reserved platform fact key")
        if kind in ("log_regex", "artifact") and fact_key != declared_fk:
            errors.append(f"{path}: fact_key {fact_key!r} must match check fact_key {declared_fk!r}")
        if declared is not None and param not in declared:
            errors.append(f"{path}.param: references undeclared param {param!r}")
        if param in seen_params:
            errors.append(f"{path}: duplicate effective_params target {param!r}")
        seen_params.add(param)
    return errors


def _load_check_yaml_file(suite_dir: Path, rel_path: str) -> tuple[dict[str, Any] | None, str | None, bool]:
    """Read a pack ``checks/*.yml`` regular file without following symlinks."""
    path, err = resolve_pack_check_file(suite_dir, rel_path)
    if err is not None or path is None:
        return None, (None if err == "file does not exist" else err), err == "file does not exist"
    try:
        rel = beneath_io.rel_from_path(suite_dir, path)
        fd = beneath_io.open_read(suite_dir, rel)
    except (FileNotFoundError, beneath_io.BeneathPathError, IsADirectoryError, NotADirectoryError, OSError) as exc:
        return None, f"unable to open {rel_path!r}: {exc}", False
    try:
        if not stat.S_ISREG(beneath_io.fstat_fd(fd).st_mode):
            os.close(fd)
            return None, f"check declaration {rel_path!r} is not a regular file", False
    except BaseException:
        os.close(fd)
        raise
    with os.fdopen(fd, "rb") as fh:
        raw = fh.read(_MAX_CHECK_YAML_BYTES + 1)
    if len(raw) > _MAX_CHECK_YAML_BYTES:
        return None, f"check declaration {rel_path!r} exceeds size limit", False
    try:
        data = yaml_fast.safe_load(raw.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        return None, f"invalid YAML in {rel_path!r}: {exc}", False
    if not isinstance(data, dict):
        return None, f"check declaration {rel_path!r} must be a mapping, got {type(data).__name__}", False
    return dict(data), None, False


def _merge_file_ref_overrides(entry: Any, decl: dict[str, Any]) -> dict[str, Any]:
    out = dict(decl)
    if isinstance(entry, Mapping):
        if isinstance(entry.get("id"), str):
            out["id"] = entry["id"]
        if "fail_run" in entry:
            out["fail_run"] = bool(entry["fail_run"])
        if "key_parameters" in entry:
            out["key_parameters"] = entry["key_parameters"]
        if "effective_params" in entry:
            out["effective_params"] = entry["effective_params"]
    return out


def _validate_check_body(
    decl: Mapping[str, Any],
    declared: Collection[str],
    where: str,
    seen: tuple[set[str], set[str]],
) -> list[str]:
    seen_kp, seen_ep = seen
    errors = [
        *_check_message_problems(decl, where),
        *_static_facts_problems(decl, declared, where),
        *_key_param_problems(decl, declared, where, seen_kp),
        *_effective_param_problems(decl, declared, where, seen_ep),
    ]
    when = decl.get("when")
    if isinstance(when, Mapping) and (unknown := sorted(set(when) - set(declared))):
        errors.append(f"{where}when: references undeclared param(s) {unknown}")
    return errors


def _validate_file_ref_entry(
    entry: Any,
    declared: Collection[str],
    where: str,
    seen: tuple[set[str], set[str]],
    suite_dir: Path | None,
) -> list[str]:
    seen_kp, seen_ep = seen
    fallback = (
        [
            *_key_param_problems(entry, declared, where, seen_kp),
            *_effective_param_problems(entry, declared, where, seen_ep),
        ]
        if isinstance(entry, Mapping) else []
    )
    if suite_dir is None:
        return fallback
    rel = entry if isinstance(entry, str) else str(entry["file"])
    loaded, err, missing = _load_check_yaml_file(suite_dir, rel)
    if err is not None:
        return [f"{where}file: {err}"]
    if missing or loaded is None:
        return fallback
    merged = _merge_file_ref_overrides(entry, loaded)
    if merged.get("advisory") and merged.get("fail_run"):
        return [f"{where}fail_run: advisory check {rel!r} cannot set fail_run"]
    if schema_errs := _format_errors(_CHECK_DECL_VALIDATOR, merged):
        return [f"{where}{msg}" for msg in schema_errs]
    return _validate_check_body(merged, declared, where, seen)


def check_decl_problems(data: Any, *, declared_params: Collection[str] | None = None) -> list[str]:
    """Validate one standalone YAML check declaration loaded from ``checks/``."""
    if not isinstance(data, dict):
        return [f"<top level>: check declaration must be a mapping, got {type(data).__name__}"]
    if schema_errs := _format_errors(_CHECK_DECL_VALIDATOR, data):
        return schema_errs
    errors = [
        *_check_message_problems(data, ""),
        *_key_param_problems(data, declared_params, "", set()),
        *_effective_param_problems(data, declared_params, "", set()),
    ]
    if declared_params is not None:
        errors.extend(_static_facts_problems(data, declared_params, ""))
    return errors


def meta_check_problems(data: Mapping[str, Any], *, suite_dir: Path | None = None) -> list[str]:
    """Validate ``checks`` entries (inline and file refs) against params, templates, and bindings."""
    raw_params = data.get("params")
    raw_checks = data.get("checks")
    if not isinstance(raw_params, list) or not isinstance(raw_checks, list):
        return []
    declared = {p["name"] for p in raw_params if isinstance(p, Mapping) and isinstance(p.get("name"), str)}
    errors: list[str] = []
    seen: tuple[set[str], set[str]] = (set(), set())
    for idx, entry in enumerate(raw_checks):
        where = f"checks.{idx}."
        if isinstance(entry, str) or (isinstance(entry, Mapping) and "file" in entry):
            errors.extend(_validate_file_ref_entry(entry, declared, where, seen, suite_dir))
        elif isinstance(entry, Mapping):
            errors.extend(_validate_check_body(entry, declared, where, seen))
    return errors


def _resolve_check_field(entry: Any, field: str, suite_dir: Path | None) -> Any:
    raw = entry.get(field) if isinstance(entry, Mapping) else None
    if raw is None and suite_dir is not None and (
        isinstance(entry, str) or (isinstance(entry, Mapping) and "file" in entry)
    ):
        rel = entry if isinstance(entry, str) else str(entry["file"])
        loaded, err, _ = _load_check_yaml_file(suite_dir, rel)
        raw = loaded.get(field) if (err is None and isinstance(loaded, Mapping)) else None
    return raw


def resolve_key_parameter_bindings(
    meta: Mapping[str, Any], *, suite_dir: Path | None = None,
) -> tuple[L4KeyParamBinding, ...]:
    """Pre-resolve all ``checks[].key_parameters`` bindings at pack load time so runtime does zero disk I/O."""
    raw_checks = meta.get("checks")
    if not isinstance(raw_checks, list):
        return ()
    bindings: list[L4KeyParamBinding] = []
    for entry in raw_checks:
        raw_kp = _resolve_check_field(entry, "key_parameters", suite_dir)
        for fk, target, replaces in normalize_key_param_entries(raw_kp):
            bindings.append(L4KeyParamBinding(fact_key=fk, target_key=target, replaces=replaces))
    return tuple(bindings)


def resolve_effective_parameter_bindings(
    meta: Mapping[str, Any], *, suite_dir: Path | None = None,
) -> tuple[L4EffectiveParamBinding, ...]:
    """Pre-resolve all ``checks[].effective_params`` bindings at pack load time so runtime does zero disk I/O."""
    raw_checks = meta.get("checks")
    if not isinstance(raw_checks, list):
        return ()
    bindings: list[L4EffectiveParamBinding] = []
    for entry in raw_checks:
        raw_ep = _resolve_check_field(entry, "effective_params", suite_dir)
        for fk, param in normalize_effective_param_entries(raw_ep):
            bindings.append(L4EffectiveParamBinding(fact_key=fk, param=param))
    return tuple(bindings)
