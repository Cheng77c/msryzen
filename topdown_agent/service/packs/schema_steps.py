"""JSON Schema fragments for declarative ``run.steps`` definitions."""
from __future__ import annotations

from typing import Any

from .. import safe_regex
from .schema_rules import (
    _BOOL,
    _MAX_INPUT_HEAD_BYTES,
    _NONEMPTY_STR,
    _SCALAR,
    _STR,
    _STRS,
    SCALAR_OR_NULL,
    _obj,
)

_ROOT_REF_SPEC = _obj(
    {
        "root": {"type": "string", "minLength": 1, "pattern": r"^[A-Za-z0-9][A-Za-z0-9_.-]*$"},
        "path": _NONEMPTY_STR,
    },
    required=("root", "path"),
)

#: Dict-form ``run.steps`` arg item that emits a param value or falls back to a declared ``root_ref``.
STEPS_FALLBACK_ROOT_REF_ITEM: dict[str, Any] = _obj(
    {
        "param": _NONEMPTY_STR,
        "flag": _NONEMPTY_STR,
        "attached": _BOOL,
        "fallback_root_ref": _ROOT_REF_SPEC,
    },
    required=("param", "fallback_root_ref"),
)

#: Dict-form ``run.steps`` arg item resolving a declared deployment ``root_ref``.
STEPS_ROOT_REF_ITEM: dict[str, Any] = _obj(
    {
        "root_ref": _ROOT_REF_SPEC,
        "flag": _NONEMPTY_STR,
        "attached": _BOOL,
    },
    required=("root_ref",),
)

_STEPS_JOIN_PATHSEP_INNER = {
    "oneOf": [
        _NONEMPTY_STR,
        _obj({"param": _NONEMPTY_STR, "fallback_root_ref": _ROOT_REF_SPEC}, required=("param", "fallback_root_ref")),
        _obj({"root_ref": _ROOT_REF_SPEC}, required=("root_ref",)),
    ],
}

#: Dict-form ``run.steps`` arg item joining multiple path/jar entries with ``os.pathsep``.
STEPS_JOIN_PATHSEP_ITEM: dict[str, Any] = _obj(
    {
        "join_pathsep": {"type": "array", "minItems": 1, "items": _STEPS_JOIN_PATHSEP_INNER},
        "flag": _NONEMPTY_STR,
        "attached": _BOOL,
    },
    required=("join_pathsep",),
)

_EXTRA_TOKEN_CLAUSE = _obj(
    {
        "param": _NONEMPTY_STR,
        "matches": {"type": "string", "minLength": 1, "maxLength": safe_regex.MAX_REGEX_LENGTH},
    },
    required=("param", "matches"),
)
_INPUT_HEAD_CLAUSE = _obj(
    {
        "group": _NONEMPTY_STR,
        "contains": _NONEMPTY_STR,
        "max_bytes": {"type": "integer", "minimum": 1, "maximum": _MAX_INPUT_HEAD_BYTES},
        "first_line": _BOOL,
    },
    required=("group", "contains"),
)
_INPUT_COUNT_BOUND = {"type": "integer", "minimum": 0}
_INPUT_COUNT_CLAUSE = {
    **_obj({
        "group": _NONEMPTY_STR,
        "exact": _INPUT_COUNT_BOUND,
        "min": _INPUT_COUNT_BOUND,
        "max": _INPUT_COUNT_BOUND,
    }),
    "anyOf": [{"required": ["exact"]}, {"required": ["min"]}, {"required": ["max"]}],
}
_ASCII_NAME_CLAUSE = {
    "oneOf": [
        _NONEMPTY_STR,
        _obj({"group": _NONEMPTY_STR, "match": _BOOL}, required=("group",)),
    ],
}
_STEP_CONDITION_OP = {
    **_obj({
        "set": _BOOL, "truthy": _BOOL, "non_blank": _BOOL,
        "in": {"type": "array", "minItems": 1, "items": _SCALAR},
        "not_in": {"type": "array", "minItems": 1, "items": _SCALAR},
        "not_equals": SCALAR_OR_NULL,
        "gt": {"type": "number"}, "gte": {"type": "number"},
        "lt": {"type": "number"}, "lte": {"type": "number"},
    }),
    "minProperties": 1, "maxProperties": 1,
}
_STEP_CONDITION_MAP = {
    "type": "object",
    "minProperties": 1,
    "properties": {
        "missing_input": _NONEMPTY_STR,
        "has_input": _NONEMPTY_STR,
        "extra_token": _EXTRA_TOKEN_CLAUSE,
        "input_head": _INPUT_HEAD_CLAUSE,
        "input_count": _INPUT_COUNT_CLAUSE,
        "ascii_name": _ASCII_NAME_CLAUSE,
    },
    "additionalProperties": {"oneOf": [SCALAR_OR_NULL, _STEP_CONDITION_OP]},
}
_STEPS_SORT = {
    "oneOf": [
        {"enum": ["name", "name_ci", "path"]},
        _obj({
            "by": {"enum": ["name", "name_ci", "path"]},
            "first_contains": _STRS, "last_contains": _STRS, "reverse": _BOOL,
        }),
    ],
}
_STEPS_INPUT_GROUP = _obj({
    "suffixes": _STRS, "name_contains": _STRS, "names": _STRS, "exclude_names": _STRS,
    "required": _BOOL, "match_all": _BOOL, "case_sensitive": _BOOL,
    "strip_suffix_regex": {"type": "string", "minLength": 1, "maxLength": safe_regex.MAX_REGEX_LENGTH},
    "sort": _STEPS_SORT,
})
_STAGE_ASCII_VAL = {
    "oneOf": [
        _NONEMPTY_STR,
        _obj({"group": _NONEMPTY_STR, "fallback": _NONEMPTY_STR}, required=("group",)),
    ],
}
_GATHER_DIR_VAL = {
    "oneOf": [
        _NONEMPTY_STR,
        _obj({"group": _NONEMPTY_STR, "dir": _NONEMPTY_STR}, required=("group",)),
    ],
}
_STAGE_VAL = {
    "oneOf": [
        _NONEMPTY_STR,
        _obj({"group": _NONEMPTY_STR, "when": _STEP_CONDITION_MAP}, required=("group",)),
    ],
}
_STAGE_AS_VAL = _obj(
    {"group": _NONEMPTY_STR, "name": _NONEMPTY_STR, "when": _STEP_CONDITION_MAP},
    required=("group", "name"),
)
_RENDER_CONFIG_VALUE = {
    "oneOf": [
        _NONEMPTY_STR,
        _obj({"param": _NONEMPTY_STR, "fallback_root_ref": _ROOT_REF_SPEC}, required=("param", "fallback_root_ref")),
        _obj({"root_ref": _ROOT_REF_SPEC}, required=("root_ref",)),
        _obj({"join_pathsep": {"type": "array", "minItems": 1, "items": _STEPS_JOIN_PATHSEP_INNER}},
             required=("join_pathsep",)),
    ],
}
_RENDER_CONFIG_FIELD = _obj(
    {
        "key": _NONEMPTY_STR,
        "value": _RENDER_CONFIG_VALUE,
        "omit": {"enum": ["none", "blank"]},
        "strip": _BOOL,
        "default_if_blank": _STR,
        "when": _STEP_CONDITION_MAP,
    },
    required=("key", "value"),
)
_RENDER_CONFIG_VAL = _obj(
    {
        "filename": _NONEMPTY_STR,
        "format": {"enum": ["keyvalue"]},
        "extra_param": _NONEMPTY_STR,
        "when": _STEP_CONDITION_MAP,
        "fields": {"type": "array", "minItems": 1, "items": _RENDER_CONFIG_FIELD},
    },
    required=("filename", "fields"),
)
_STEPS_PREPARE_ITEM = {
    "oneOf": [
        {"const": "init_workspace"},
        _obj({"seed_from": _NONEMPTY_STR}, required=("seed_from",)),
        _obj({"stage": _STAGE_VAL}, required=("stage",)),
        _obj({"stage_scan_indexed": _NONEMPTY_STR}, required=("stage_scan_indexed",)),
        _obj({"stage_as": _STAGE_AS_VAL}, required=("stage_as",)),
        _obj({"stage_ascii": _STAGE_ASCII_VAL}, required=("stage_ascii",)),
        _obj({"gather_dir": _GATHER_DIR_VAL}, required=("gather_dir",)),
        _obj({"render_config": _RENDER_CONFIG_VAL}, required=("render_config",)),
    ],
}
_STEPS_BUILD_GUARD = _obj(
    {
        "id": _NONEMPTY_STR, "code": {"type": "string", "pattern": "^[A-Z][A-Z0-9_]*$"},
        "when": _STEP_CONDITION_MAP, "missing_path": _NONEMPTY_STR,
        "error": {"enum": ["param", "input"]}, "message": _NONEMPTY_STR,
    },
    required=("when", "error", "message"),
)
_STEPS_OUTDIR_ITEM = _obj(
    {
        "outdir": _NONEMPTY_STR,
        "default": _NONEMPTY_STR,
        "id": _NONEMPTY_STR,
        "code": {"type": "string", "pattern": "^[A-Z][A-Z0-9_]*$"},
        "message": _NONEMPTY_STR,
    },
    required=("outdir",),
)
_STEPS_ENSURE_PREFIX_ITEM = _obj(
    {
        "ensure_prefix": _NONEMPTY_STR,
        "param": _NONEMPTY_STR,
        "flag": _NONEMPTY_STR,
        "attached": _BOOL,
    },
    required=("ensure_prefix", "param"),
)
_STEPS_ENTRY = _obj(
    {
        "when": {
            **_obj({
                "missing_input": _NONEMPTY_STR,
                "has_input": _NONEMPTY_STR,
                "input_head": _INPUT_HEAD_CLAUSE,
                "input_count": _INPUT_COUNT_CLAUSE,
                "ascii_name": _ASCII_NAME_CLAUSE,
            }),
            "minProperties": 1,
        },
        "args": {"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/steps_arg_item"}},
    },
    required=("args",),
)
STEPS_ARG_ITEM_DEF: dict[str, Any] = {
    "oneOf": [
        _STR,
        _obj(
            {
                "when": _STEP_CONDITION_MAP,
                "args": {"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/steps_arg_item"}},
            },
            required=("when", "args"),
        ),
        _STEPS_OUTDIR_ITEM,
        _STEPS_ENSURE_PREFIX_ITEM,
        STEPS_FALLBACK_ROOT_REF_ITEM,
        STEPS_ROOT_REF_ITEM,
        STEPS_JOIN_PATHSEP_ITEM,
    ],
}


def meta_run_steps_schema(*, for_override: bool = False) -> dict[str, Any]:
    """Return the JSON Schema fragment for ``run.steps`` (and platform overrides)."""
    props = {
        "keep_null": {"type": "array", "items": _NONEMPTY_STR, "uniqueItems": True},
        "inputs": {"type": "object", "additionalProperties": _STEPS_INPUT_GROUP},
        "prepare": {"type": "array", "items": _STEPS_PREPARE_ITEM},
        "build_guards": {"type": "array", "items": _STEPS_BUILD_GUARD},
        "steps": {"type": "array", "minItems": 1, "items": _STEPS_ENTRY},
        "chain": {"enum": ["none", "bash"]},
    }
    return _obj(props, required=() if for_override else ("steps",))
