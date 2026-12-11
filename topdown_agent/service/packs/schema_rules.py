"""Pack-native JSON Schema fragments for inputs, input_rules, param_rules, progress, and golden."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .. import input_rules_checks, safe_regex, staging
from . import golden_pins, schema_common

_MAX_INPUT_HEAD_BYTES = 1 << 20

_STR = {"type": "string"}
_BOOL = {"type": "boolean"}
_STRS = {"type": "array", "items": _STR}
_SCALAR = {"type": ["string", "number", "boolean"]}
SCALAR_OR_NULL = {"type": ["string", "number", "boolean", "null"]}
_NONEMPTY_STR = {"type": "string", "minLength": 1}
_NONEMPTY_STRS = {"type": "array", "minItems": 1, "items": _STR}
_NONEMPTY_STR_LIST = {"type": "array", "minItems": 1, "items": _NONEMPTY_STR}
_POS_INT = {"type": "integer", "minimum": 1}
_ERROR_TYPE = {"enum": ["input", "param"]}


def _obj(props: dict[str, Any], *, required: tuple[str, ...] = ()) -> dict[str, Any]:
    out: dict[str, Any] = {"type": "object", "properties": props, "additionalProperties": False}
    if required:
        out["required"] = list(required)
    return out


_SPLIT_COUNT = {
    **_obj(
        {
            "sep": _NONEMPTY_STR,
            "equals_param": _STR,
            "exact": {"type": "integer", "minimum": 0},
            "min": {"type": "integer", "minimum": 0},
            "max": {"type": "integer", "minimum": 0},
            "ignore_empty": _BOOL,
        },
        required=("sep",),
    ),
    "anyOf": [
        {"required": ["equals_param"]},
        {"required": ["exact"]},
        {"required": ["min"]},
        {"required": ["max"]},
    ],
}

_CONDITION_OP = {
    **_obj({
        "set": _BOOL,
        "truthy": _BOOL,
        "non_blank": _BOOL,
        "equals": SCALAR_OR_NULL,
        "not_equals": SCALAR_OR_NULL,
        "in": {"type": "array", "minItems": 1, "items": _SCALAR},
        "not_in": {"type": "array", "minItems": 1, "items": _SCALAR},
        "gt": {"type": "number"},
        "lt": {"type": "number"},
        "gte": {"type": "number"},
        "lte": {"type": "number"},
        "split_count": _SPLIT_COUNT,
    }),
    "minProperties": 1,
}
_CONDITION_VALUE = {"oneOf": [SCALAR_OR_NULL, _CONDITION_OP]}
CONDITION_MAP = {"type": "object", "minProperties": 1, "additionalProperties": _CONDITION_VALUE}
_DEFAULT_WHEN_INPUT_HEAD = _obj(
    {
        "role": _NONEMPTY_STR,
        "contains": _NONEMPTY_STR,
        "first_line": _BOOL,
        "max_bytes": {"type": "integer", "minimum": 1, "maximum": 1 << 20},
    },
    required=("role", "contains"),
)
_DEFAULT_WHEN_ENTRY = {
    "type": "object",
    "required": ["value"],
    "minProperties": 2,
    "properties": {
        "value": {"type": ["string", "number", "boolean", "array"]},
        "input_head": _DEFAULT_WHEN_INPUT_HEAD,
        "override": _BOOL,
    },
    "additionalProperties": _CONDITION_VALUE,
}
DEFAULT_WHEN = {
    "oneOf": [
        _DEFAULT_WHEN_ENTRY,
        {"type": "array", "minItems": 1, "items": _DEFAULT_WHEN_ENTRY},
    ],
}


def meta_param_rules_schema() -> dict[str, Any]:
    """JSON Schema for ``meta.yml`` ``param_rules``."""
    rule_base = {
        "params": _NONEMPTY_STRS,
        "when": CONDITION_MAP,
        "at": {"enum": ["always", "submit"]},
        "unset": _STRS,
        "code": {"type": "string", "pattern": "^[A-Z][A-Z0-9_]*$"},
        "message": _NONEMPTY_STR,
        "error_type": _ERROR_TYPE,
    }
    requires_rule = _obj(
        {
            **rule_base,
            "run_input": {"enum": ["annotation", "fasta"]},
            "satisfied_by_input": {"oneOf": [_STR, _NONEMPTY_STRS]},
        },
        required=("params", "code", "message"),
    )
    conflicts_rule = _obj(rule_base, required=("params", "code", "message"))
    constraint_ops = ("in", "not_in", "gt", "lt", "gte", "lte", "split_count")
    constraint_rule = {
        **_obj(
            {
                "param": _STR,
                "when": CONDITION_MAP,
                "at": {"enum": ["always", "submit"]},
                "skip_unset": _BOOL,
                "in": {"type": "array", "minItems": 1, "items": _SCALAR},
                "not_in": {"type": "array", "minItems": 1, "items": _SCALAR},
                "gt": {"type": "number"},
                "lt": {"type": "number"},
                "gte": {"type": "number"},
                "lte": {"type": "number"},
                "split_count": _SPLIT_COUNT,
                "code": {"type": "string", "pattern": "^[A-Z][A-Z0-9_]*$"},
                "message": _NONEMPTY_STR,
                "error_type": _ERROR_TYPE,
            },
            required=("param", "code", "message"),
        ),
        "anyOf": [{"required": [op]} for op in constraint_ops],
    }
    alt_rule = _obj(
        {
            "when": CONDITION_MAP,
            "patterns": {"type": "array", "minItems": 1, "items": _NONEMPTY_STR},
        },
        required=("when", "patterns"),
    )
    return _obj({
        "requires": {"type": "array", "minItems": 1, "items": requires_rule},
        "conflicts": {"type": "array", "minItems": 1, "items": conflicts_rule},
        "constraints": {"type": "array", "minItems": 1, "items": constraint_rule},
        "required_alt_when": {"type": "array", "minItems": 1, "items": alt_rule},
    })


_RULE_META = {"id": _STR, "code": _STR, "message": _STR, "error_type": _ERROR_TYPE}


def _count_spec(min_val: int) -> dict[str, Any]:
    bound = {"type": "integer", "minimum": min_val}
    return {
        **_obj({"exact": bound, "min": bound, "max": bound, "missing_message": _STR, **_RULE_META}),
        "anyOf": [{"required": ["exact"]}, {"required": ["min"]}, {"required": ["max"]}],
    }


_COUNT_SPEC = _count_spec(0)
_DISTINCT_PARENTS_SPEC = _count_spec(1)
_EXISTS_MODES = {"enum": ["file", "path", "dir", "none"]}
_EXISTS_SPEC = {
    "oneOf": [
        _EXISTS_MODES,
        _obj(
            {
                "mode": _EXISTS_MODES,
                "missing_message": _STR,
                "wrong_kind_message": _STR,
                **_RULE_META,
            },
            required=("mode",),
        ),
    ],
}
_SIBLING_DIR_SPEC = {
    "oneOf": [
        _NONEMPTY_STR,
        _obj({"name": _NONEMPTY_STR, "scope": {"enum": ["all", "first"]}, **_RULE_META}, required=("name",)),
    ],
}
_UNIQUE_BASENAMES_SPEC = {
    "oneOf": [_BOOL, _obj({"allow_same_path": _BOOL, "case_insensitive": _BOOL, **_RULE_META})],
}
_REQUIRED_WHEN_SPEC = _obj({"when": CONDITION_MAP, **_RULE_META}, required=("when",))
_GROUP_RULE_SPEC = {
    **_obj(
        {
            "group": _NONEMPTY_STR,
            "roles": _NONEMPTY_STRS,
            "label": _NONEMPTY_STR,
            "names": _NONEMPTY_STR_LIST,
            "name_contains": _NONEMPTY_STR_LIST,
            "match_extensions": _NONEMPTY_STR_LIST,
            "exclude_names": _NONEMPTY_STR_LIST,
            "match_all": _BOOL,
            "case_sensitive": _BOOL,
            "count": _COUNT_SPEC,
            "when": CONDITION_MAP,
            "missing_message": _STR,
            **_RULE_META,
        },
        required=("count",),
    ),
    "oneOf": [{"required": ["group"]}, {"required": ["roles"]}],
}
_ALL_INPUT_CHECK_IDS = sorted(set(schema_common.INPUT_CHECKS) | set(input_rules_checks.CONTENT_CHECKS))
_INPUT_CHECK_ENTRY = _obj(
    {
        "id": {"enum": _ALL_INPUT_CHECK_IDS},
        "rule_id": _STR,
        "code": _STR,
        "message": _STR,
        "error_type": _ERROR_TYPE,
        "prefix": _STR,
        "prefix_param": _STR,
        "sample_size": _POS_INT,
        "sample_param": _STR,
        "head_bytes": _POS_INT,
        "markers": _NONEMPTY_STR_LIST,
        "max_bytes": {
            "type": "integer",
            "minimum": 1,
            "maximum": input_rules_checks.HEAD_CONTAINS_MAX_BYTES,
        },
        "named_values": _STRS,
        "param": _STR,
        "when": CONDITION_MAP,
    },
    required=("id",),
)


_COLLECT_SPEC = {
    "oneOf": [_BOOL, _obj({"join": _STR, "include_checks": _BOOL, **_RULE_META})],
}
_REJECT_UNMATCHED_CASE = _obj(
    {
        "when": _obj({"missing_input": _NONEMPTY_STR}, required=("missing_input",)),
        "message": _STR,
        "id": _STR,
        "code": _STR,
        "error_type": _ERROR_TYPE,
    },
    required=("when", "message"),
)
_REJECT_UNMATCHED_SPEC = {
    "oneOf": [
        _BOOL,
        _obj({
            "after_slots": _BOOL,
            "cases": {"type": "array", "minItems": 1, "items": _REJECT_UNMATCHED_CASE},
            **_RULE_META,
        }),
    ],
}


_UNIQUE_COLUMN_SPEC = _obj(
    {
        "column": {"type": "integer", "minimum": 0},
        "sep": {"oneOf": [_NONEMPTY_STR, {"type": "null"}]},
        "max_split": _POS_INT,
        "comment_prefix": _STR,
        "strip": _BOOL,
        "case_sensitive": _BOOL,
        "max_bytes": {
            "type": "integer",
            "minimum": 1,
            "maximum": input_rules_checks.HEAD_CONTAINS_MAX_BYTES,
        },
        **_RULE_META,
    },
    required=("column",),
)
_PATH_PARAM_SPEC = _obj(
    {
        "param": _NONEMPTY_STR,
        "mode": {"enum": ["file", "path", "dir"]},
        "base": {"enum": ["workspace", "absolute"]},
        "when": CONDITION_MAP,
        "relative_note": _NONEMPTY_STR,
        "keyed": _BOOL,
        "format_message": _STR,
        "unique_column": _UNIQUE_COLUMN_SPEC,
        **_RULE_META,
    },
    required=("param",),
)
_COUNT_BOUNDS = {
    **_obj({
        "exact": {"type": "integer", "minimum": 0},
        "min": {"type": "integer", "minimum": 0},
        "max": {"type": "integer", "minimum": 0},
    }),
    "anyOf": [{"required": ["exact"]}, {"required": ["min"]}, {"required": ["max"]}],
}
_COVERAGE_HINT_WHEN = {
    **_obj({
        "input_count": _COUNT_BOUNDS,
        "entry_count": _COUNT_BOUNDS,
        "unmatched_count": _COUNT_BOUNDS,
        "params": CONDITION_MAP,
    }),
    "minProperties": 1,
}
_COVERAGE_HINT_SPEC = _obj({"when": _COVERAGE_HINT_WHEN, "text": _NONEMPTY_STR}, required=("when", "text"))
_LIST_COVERAGE_SPEC = {
    **_obj({
        "role": _NONEMPTY_STR,
        "group": _NONEMPTY_STR,
        "pattern_group": _NONEMPTY_STR,
        "strip_suffixes": _NONEMPTY_STR_LIST,
        "strip_prefixes": _NONEMPTY_STR_LIST,
        "strip_suffix_regex": {
            "type": "string",
            "minLength": 1,
            "maxLength": safe_regex.MAX_REGEX_LENGTH,
        },
        "case_sensitive": _BOOL,
        "prefix_boundary": _BOOL,
        "hints": {"type": "array", "minItems": 1, "items": _COVERAGE_HINT_SPEC},
        **_RULE_META,
    }),
    "oneOf": [{"required": ["role"]}, {"required": ["group"]}],
}
_LIST_PARAM_SPEC = {
    **_obj(
        {
            "param": _NONEMPTY_STR,
            "when": CONDITION_MAP,
            "entry_regex": {
                "type": "string",
                "minLength": 1,
                "maxLength": safe_regex.MAX_REGEX_LENGTH,
            },
            "ignore_case": _BOOL,
            "strip": _BOOL,
            "format_message": _STR,
            "coverage": _LIST_COVERAGE_SPEC,
            "id": _STR,
            "code": _STR,
            "error_type": _ERROR_TYPE,
        },
        required=("param",),
    ),
    "anyOf": [{"required": ["entry_regex"]}, {"required": ["coverage"]}],
}
_REQUIRES_PARAM_ENTRY = _obj(
    {
        "param": _NONEMPTY_STR,
        "in": {"type": "array", "minItems": 1, "items": _SCALAR},
        "when": CONDITION_MAP,
        **_RULE_META,
    },
    required=("param", "in"),
)
_REQUIRES_PARAM_SPEC = {
    "oneOf": [
        _REQUIRES_PARAM_ENTRY,
        {"type": "array", "minItems": 1, "items": _REQUIRES_PARAM_ENTRY},
    ],
}
_SIBLING_FILE_SPEC = _obj(
    {
        "from_role": _NONEMPTY_STR,
        "suffix": _NONEMPTY_STR,
        "or_role": _NONEMPTY_STR,
        "when": CONDITION_MAP,
        "unless_head_contains": _NONEMPTY_STR,
        **_RULE_META,
    },
    required=("from_role", "suffix"),
)
_PTM_GROUP_SPEC = _obj({"params": _NONEMPTY_STRS, "missing_message": _STR, **_RULE_META})


def meta_input_rules_schema() -> dict[str, Any]:
    """JSON Schema for top-level ``meta.yml`` ``input_rules``."""
    return _obj({
        "order": {"enum": ["by_slot", "per_input"]},
        "count": _COUNT_SPEC,
        "groups": {"type": "array", "minItems": 1, "items": _GROUP_RULE_SPEC},
        "collect": _COLLECT_SPEC,
        "exists": _EXISTS_SPEC,
        "path_params": {"type": "array", "minItems": 1, "items": _PATH_PARAM_SPEC},
        "list_params": {"type": "array", "minItems": 1, "items": _LIST_PARAM_SPEC},
        "sibling_files": {"type": "array", "minItems": 1, "items": _SIBLING_FILE_SPEC},
        "reject_unmatched": _REJECT_UNMATCHED_SPEC,
        "unique_basenames": _UNIQUE_BASENAMES_SPEC,
        "distinct_parents": _DISTINCT_PARENTS_SPEC,
        "sibling_dir": _SIBLING_DIR_SPEC,
        "ptm_params": {
            "oneOf": [
                _BOOL,
                _PTM_GROUP_SPEC,
                {"type": "array", "minItems": 1, "items": {**_PTM_GROUP_SPEC, "required": ["params"]}},
            ],
        },
    })


def meta_input_extra_props() -> dict[str, Any]:
    """Pack-native validation and matching properties merged into ``inputs[]``."""
    return {
        "label": _NONEMPTY_STR,
        "name_contains": _NONEMPTY_STR_LIST,
        "names": _NONEMPTY_STR_LIST,
        "exclude_names": _NONEMPTY_STR_LIST,
        "match_all": _BOOL,
        "case_sensitive": _BOOL,
        "match_extensions": _NONEMPTY_STR_LIST,
        "count": _COUNT_SPEC,
        "exists": _EXISTS_SPEC,
        "allow_empty": _BOOL,
        "distinct_parents": _DISTINCT_PARENTS_SPEC,
        "sibling_dir": _SIBLING_DIR_SPEC,
        "unique_basenames": _UNIQUE_BASENAMES_SPEC,
        "required_when": _REQUIRED_WHEN_SPEC,
        "requires_param": _REQUIRES_PARAM_SPEC,
        "validate_only": {"type": "boolean", "description": schema_common.VALIDATE_ONLY_DESCRIPTION},
        "checks": {"type": "array", "items": {"oneOf": [{"enum": _ALL_INPUT_CHECK_IDS}, _INPUT_CHECK_ENTRY]}},
    }


_PROGRESS_PATTERN = _obj(
    {
        "regex": _NONEMPTY_STR,
        "status": {"enum": ["running", "completed", "failed"]},
        "percent": {"type": "number", "minimum": 0, "maximum": 100},
        "total": _POS_INT,
        "max_percent": {"type": "number", "minimum": 0, "maximum": 100},
        "ignore_case": _BOOL,
        "message": _NONEMPTY_STR,
        "max_message_len": _POS_INT,
        "max_log_line": _POS_INT,
    },
    required=("regex",),
)

META_PROGRESS = _obj({
    "tty": _BOOL,
    "patterns": {"type": "array", "minItems": 1, "items": _PROGRESS_PATTERN},
})

#: Builtin-only golden harness pins: wrapper machine probes (``pin_probes``)
#: return declared values during golden dry-run captures.
META_GOLDEN = {
    **_obj({
        "pin_probes": {"type": "object", "minProperties": 1,
                       "propertyNames": {"pattern": golden_pins.PROBE_KEY_RE.pattern}},
    }),
    "minProperties": 1,
}


META_INPUT_PLACE: dict[str, Any] = {
    "enum": ["link", "copy", "path", "real"],
    "description": (
        "link (default): symlink into step dir; copy: copy into step dir; "
        "real: independent real file (clone -> copy, never hardlink/symlink) into step dir; "
        "path: leave at original path"
    ),
}
_REAL_PARAM_TYPES = frozenset({"str", "file", "str_list"})


def _real_param_slot_problems(
    idx: int, slot: Mapping[str, Any], declared_params: Mapping[str, str],
) -> list[str]:
    param_name = input_rules_checks.slot_param_name(slot)
    if param_name is None:
        return []
    where = f"inputs[{idx}]"
    ptype = declared_params.get(param_name)
    if ptype is None:
        return [f"{where}.as: place='real' references undeclared param {param_name!r}"]
    if ptype not in _REAL_PARAM_TYPES:
        return [f"{where}.as: place='real' param {param_name!r} must be str/file/str_list (got {ptype!r})"]
    stage_as = slot.get("stage_as")
    if stage_as is None:
        return []
    if slot.get("multiple") is True or ptype == "str_list":
        return [f"{where}.stage_as: cannot combine with multiple/str_list param slot {param_name!r}"]
    raw_name = str(stage_as)
    if "{" in raw_name or "}" in raw_name:
        return [f"{where}.stage_as: param slot cannot use template placeholders ({raw_name!r})"]
    from ..declarative import DeclarationError, check_output_name

    try:
        check_output_name(raw_name, f"{where}.stage_as")
    except DeclarationError as exc:
        return [str(exc)]
    return []


def _path_slot_staging_problems(
    where: str, slot: Mapping[str, Any], reason: Any, tool_reason: Any,
) -> list[str]:
    errs: list[str] = []
    if "writes_beside_inputs" in (tool_reason, reason):
        errs.append(f"{where}.place: 'path' cannot combine with copy_reason='writes_beside_inputs'")
    for label, val in (("staging.copy_reason", tool_reason), ("copy_reason", reason)):
        if val in ("modifies_inputs", "resolves_links"):
            errs.append(f"{where}.place: 'path' cannot combine with {label}='{val}'")
    derive_stage_as = isinstance(slot.get("derive"), Mapping) and slot["derive"].get("stage_as")
    if slot.get("stage_as") or derive_stage_as:
        errs.append(f"{where}.place: 'path' cannot combine with stage_as")
    return errs


def _slot_staging_problems(
    idx: int,
    slot: Mapping[str, Any],
    staging_flags: tuple[Any, bool, bool],
    declared: Mapping[str, str],
) -> list[str]:
    tool_reason, keep_dirs, modifies = staging_flags
    where = f"inputs[{idx}]"
    out: list[str] = []
    raw_stage_as = slot.get("stage_as")
    if isinstance(raw_stage_as, str) and (reserved := staging.reserved_output_dir(raw_stage_as)) is not None:
        out.append(f"{where}.stage_as: cannot target platform-reserved directory {reserved!r} ({raw_stage_as!r})")
    place, reason = slot.get("place"), slot.get("copy_reason")
    if place == "link" and reason in ("modifies_inputs", "resolves_links"):
        out.append(f"{where}.place: 'link' cannot combine with copy_reason='{reason}'")
        return out
    if keep_dirs and reason == "writes_beside_inputs":
        out.append(
            f"{where}.copy_reason: 'writes_beside_inputs' cannot combine with "
            "staging.keeps_input_directories (keeps original input paths)",
        )
    if place == "path":
        out.extend(_path_slot_staging_problems(where, slot, reason, tool_reason))
        return out
    if place != "real":
        return out
    for label, val in (("resources.staging.copy_reason", tool_reason), ("copy_reason", reason)):
        if val in ("modifies_inputs", "resolves_links"):
            out.append(f"{where}.place: 'real' cannot combine with {label}='{val}'")
    if modifies:
        out.append(f"{where}.place: 'real' cannot combine with resources.staging.modifies_inputs")
    if keep_dirs:
        out.append(f"{where}.place: 'real' cannot combine with resources.staging.keeps_input_directories")
    out.extend(_real_param_slot_problems(idx, slot, declared))
    return out


def meta_staging_problems(data: Mapping[str, Any]) -> list[str]:
    """Validate pack-native staging and ``inputs[].place`` cross-field constraints."""
    resources = data.get("resources")
    staging_cfg = resources.get("staging") if isinstance(resources, Mapping) else None
    tool_reason = (
        staging_cfg.get("copy_reason")
        or ("writes_beside_inputs" if staging_cfg.get("writes_beside_inputs") is True else None)
    ) if isinstance(staging_cfg, Mapping) else None
    keep_dirs = isinstance(staging_cfg, Mapping) and staging_cfg.get("keeps_input_directories") is True
    modifies = isinstance(staging_cfg, Mapping) and staging_cfg.get("modifies_inputs") is True
    out: list[str] = []
    if keep_dirs and tool_reason == "writes_beside_inputs":
        out.append(
            "staging.keeps_input_directories: cannot combine with copy_reason='writes_beside_inputs' "
            "(keeps original input paths)",
        )
    raw_inputs = data.get("inputs")
    if not isinstance(raw_inputs, list):
        return out
    raw_params = data.get("params")
    declared = {
        str(p["name"]): str(p.get("type") or "")
        for p in (raw_params if isinstance(raw_params, list) else ())
        if isinstance(p, Mapping) and isinstance(p.get("name"), str)
    }
    flags = (tool_reason, keep_dirs, modifies)
    for idx, slot in enumerate(raw_inputs):
        if isinstance(slot, Mapping):
            out.extend(_slot_staging_problems(idx, slot, flags, declared))
    return out


def meta_golden_problems(data: Mapping[str, Any]) -> list[str]:
    """Validate ``golden.pin_probes`` values, size cap, and wrapper-context requirements (fail-closed)."""
    golden = data.get("golden")
    if not isinstance(golden, Mapping) or "pin_probes" not in golden:
        return []
    out = golden_pins.probe_pins_problems(golden["pin_probes"])
    run = data.get("run")
    if not isinstance(run, Mapping):
        return out
    if run.get("form") != "wrapper":
        out.append("golden.pin_probes: only supported for run.form='wrapper' packs")
        return out
    args = run.get("args")
    if isinstance(args, list) and args and not any(isinstance(tok, str) and "{context}" in tok for tok in args):
        out.append("golden.pin_probes: requires wrapper context (omit run.args or include {context})")
    return out


_MOUNT_ROOT_PATH: dict[str, Any] = {
    "type": "string",
    "minLength": 1,
    "pattern": r"^(?!/)(?!\\)(?![A-Za-z]:)(?!.*(?:^|[\\/])\.\.(?:[\\/]|$))[^\x00]+$",
}
META_MOUNT_ROOTS: dict[str, Any] = {
    "type": "array",
    "minItems": 1,
    "items": _obj({"root": _NONEMPTY_STR, "path": _MOUNT_ROOT_PATH}, required=("root",)),
    "uniqueItems": True,
}
_WRAPPER_PROGRAM_NAME: dict[str, Any] = {
    "type": "string",
    "minLength": 1,
    "pattern": r"^[A-Za-z0-9][A-Za-z0-9_.-]*$",
}
META_WRAPPER_PROGRAMS: dict[str, Any] = {
    "type": "array",
    "minItems": 1,
    "items": _WRAPPER_PROGRAM_NAME,
    "uniqueItems": True,
}


def meta_run_programs_problems(data: Mapping[str, Any]) -> list[str]:
    """Reject CR/LF in ``run.programs`` entries (Python ``re`` matches ``$`` before trailing ``\\n``)."""
    run = data.get("run")
    programs = run.get("programs") if isinstance(run, Mapping) else None
    if not isinstance(programs, list):
        return []
    return [
        f"run.programs.{idx}: program name must not contain line breaks (got {prog!r})"
        for idx, prog in enumerate(programs)
        if isinstance(prog, str) and ("\n" in prog or "\r" in prog)
    ]


_CAPABILITY_ENUM = {"enum": sorted(schema_common.CAPABILITIES)}


def _param_matcher_schema() -> dict[str, Any]:
    return {
        "oneOf": [
            _SCALAR,
            {
                **_obj({
                    "truthy": _BOOL,
                    "equals": _SCALAR,
                    "not_equals": _SCALAR,
                    "in": {"type": "array", "minItems": 1, "items": _SCALAR},
                }),
                "minProperties": 1,
                "maxProperties": 1,
            },
        ],
    }


def _when_schema() -> dict[str, Any]:
    param_map = {"type": "object", "minProperties": 1, "additionalProperties": _param_matcher_schema()}
    return {
        **_obj({
            "param": param_map,
            "ancestor_capability": _CAPABILITY_ENUM,
            "parent_capability": _CAPABILITY_ENUM,
            "min_spectra": {"type": "integer", "minimum": 1},
            "at": {"enum": ["always", "submit"]},
        }),
        "minProperties": 1,
    }


def _node_clause_schema(*, with_scope: bool = False) -> dict[str, Any]:
    param_map = {"type": "object", "minProperties": 1, "additionalProperties": _param_matcher_schema()}
    props: dict[str, Any] = {
        "capability": _CAPABILITY_ENUM,
        "param": param_map,
        "match": {"enum": ["any", "all", "none"]},
        "allow_empty": _BOOL,
    }
    if with_scope:
        props["scope"] = {"enum": ["parent", "ancestor"]}
    return _obj(props, required=("capability", "match"))


def _graph_clause_props() -> dict[str, Any]:
    param_map = {"type": "object", "minProperties": 1, "additionalProperties": _param_matcher_schema()}
    return {
        "ancestor_capability": _CAPABILITY_ENUM,
        "ancestor": _node_clause_schema(),
        "parent": _node_clause_schema(),
        "graph_has": _obj(
            {
                "capability": _CAPABILITY_ENUM,
                "param": param_map,
                "match": {"enum": ["any", "all", "none"]},
            },
            required=("capability",),
        ),
        "ancestor_mods": _obj(
            {
                "contains_mass": {"type": "number"},
                "tolerance": {"type": "number", "minimum": 0},
                "capability": _CAPABILITY_ENUM,
                "param": _STR,
                "scope": {"enum": ["ancestor", "graph"]},
                "match": {"enum": ["any", "all"]},
            },
            required=("contains_mass", "match"),
        ),
        "input_binding": {
            **_obj({
                "role": _STR,
                "exclude_roles": {"type": "array", "minItems": 1, "items": _STR, "uniqueItems": True},
                "required": _BOOL,
                "source": _STR,
                "not_from_capability": _CAPABILITY_ENUM,
            }),
            "minProperties": 1,
        },
    }


def meta_where_schema() -> dict[str, Any]:
    """JSON Schema for ``inputs[].where`` upstream-provenance constraints."""
    return {
        **_obj({
            "id": _STR,
            "code": _STR,
            "message": _STR,
            "severity": {"enum": ["error", "warning"]},
            "late": _BOOL,
            "skip_reused": _BOOL,
            "when": _when_schema(),
            "merged": _BOOL,
            "source": _STR,
            "not_from_capability": _CAPABILITY_ENUM,
            "upstream": _node_clause_schema(with_scope=True),
        }),
        "anyOf": [
            {"required": ["merged"]},
            {"required": ["source"]},
            {"required": ["not_from_capability"]},
            {"required": ["upstream"]},
        ],
    }


def meta_graph_requires_item_schema() -> dict[str, Any]:
    """JSON Schema for one item in ``meta.graph_requires``."""
    clause_props = _graph_clause_props()
    subclause = {**_obj(clause_props), "minProperties": 1, "maxProperties": 1}
    rule_keys = (*clause_props.keys(), "any_of")
    return {
        **_obj({
            "id": _STR,
            "code": _STR,
            "message": _STR,
            "severity": {"enum": ["error", "warning"]},
            "field": _STR,
            "late": _BOOL,
            "skip_reused": _BOOL,
            "when": _when_schema(),
            **clause_props,
            "any_of": {"type": "array", "minItems": 2, "items": subclause},
        }),
        "oneOf": [{"required": [key]} for key in rule_keys],
    }
