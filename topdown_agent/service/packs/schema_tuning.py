"""Schema and semantic validation for ``tuning.yml`` (including optional ``tools.<id>.knobs``)."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from jsonschema import Draft202012Validator

from . import schema_rules
from .schema_probe import PACK_SCHEMA, format_errors
from .schema_suite import _BOOL, _NAME, _STR, _STRS, _obj

_SCALAR = {"type": ["string", "number", "boolean"]}
_SCALAR_OR_NULL = schema_rules.SCALAR_OR_NULL
_KNOB_CLASS = {"enum": ["tunable", "fixed_dataset", "fixed_infra", "low_leverage"]}
_KNOB_TYPE = {"enum": ["float", "int", "bool", "str", "list", "symbolic"]}
_PREDICATE_OPS = ("gte", "truthy", "not_in")

_KNOB_PREDICATE = _obj(
    {
        "param": _STR,
        "default": _SCALAR_OR_NULL,
        "gte": {"type": "number"},
        "truthy": _BOOL,
        "not_in": {"type": "array", "minItems": 1, "items": _SCALAR},
    },
    required=("param",),
)

_KNOB_CONDITION = _obj(
    {
        "label": _STR,
        "all": {"type": "array", "minItems": 1, "items": _KNOB_PREDICATE},
        "any": {"type": "array", "minItems": 1, "items": _KNOB_PREDICATE},
    },
    required=("label",),
)

TUNING_KNOB_SCHEMA: dict[str, Any] = _obj(
    {
        "param": _STR,
        "class": _KNOB_CLASS,
        "flag": {"oneOf": [_STR, {"type": "null"}]},
        "type": _KNOB_TYPE,
        "default": _SCALAR_OR_NULL,
        "min": {"type": "number"},
        "max": {"type": "number"},
        "choices": {"type": "array", "minItems": 1, "items": _SCALAR_OR_NULL},
        "members": {"type": "array", "minItems": 1, "items": _STR},
        "heuristic": {"type": "string"},
        "ladder": {"type": "array", "minItems": 1, "items": _SCALAR_OR_NULL},
        "confounds": {"type": "array", "minItems": 1, "items": _STR},
        "condition": _KNOB_CONDITION,
    },
    required=("param", "class"),
)


def _check_condition(cond: Mapping[str, Any], known: set[str], cpath: str) -> list[str]:
    has_all, has_any = "all" in cond, "any" in cond
    if has_all == has_any:
        return [f"{cpath}: condition must specify exactly one of 'all' or 'any'"]
    preds = cond["all"] if has_all else cond["any"]
    errs: list[str] = []
    for idx, pred in enumerate(preds):
        ppath = f"{cpath}.{idx}"
        if pred["param"] not in known:
            errs.append(f"{ppath}.param: unknown parameter {pred['param']!r}")
        if not any(op in pred for op in _PREDICATE_OPS):
            errs.append(f"{ppath}: predicate must specify one of {_PREDICATE_OPS}")
    return errs


def _check_one_knob(
    knob: Mapping[str, Any],
    kpath: str,
    params: Mapping[str, Mapping[str, Any]],
    comp_locked: set[str],
    known: set[str],
) -> list[str]:
    pname = str(knob["param"])
    errs: list[str] = []
    if knob.get("type") != "symbolic" and pname not in params:
        errs.append(f"{kpath}: unknown parameter not declared in meta.yml")
    if pname in comp_locked and knob["class"] != "fixed_infra":
        errs.append(f"{kpath}: comparability-locked parameter must have class 'fixed_infra'")
    lo, hi = knob.get("min"), knob.get("max")
    if lo is not None and hi is not None and lo > hi:
        errs.append(f"{kpath}: knob min {lo!r} exceeds max {hi!r}")
    errs.extend(f"{kpath}.confounds: unknown parameter {c!r}" for c in knob.get("confounds") or () if c not in known)
    if cond := knob.get("condition"):
        errs.extend(_check_condition(cond, known, f"{kpath}.condition"))
    return errs


def check_tool_knobs(
    tool_id: str,
    entry: Mapping[str, Any],
    params: Mapping[str, Mapping[str, Any]],
    comp_locked: set[str],
) -> list[str]:
    """Validate optional ``knobs`` list against ``meta.yml`` params and comparability locks."""
    raw_knobs = entry.get("knobs")
    if not raw_knobs:
        return []
    symbolic = {k["param"] for k in raw_knobs if k.get("type") == "symbolic"}
    known = set(params) | symbolic
    seen: set[str] = set()
    errs: list[str] = []
    for idx, knob in enumerate(raw_knobs):
        pname = str(knob["param"])
        kpath = f"tools.{tool_id}.knobs.{idx}({pname})"
        if pname in seen:
            errs.append(f"{kpath}: duplicate knob param {pname!r}")
        seen.add(pname)
        errs.extend(_check_one_knob(knob, kpath, params, comp_locked, known))
    return errs


_COMP_SUBSTRINGS: tuple[str, ...] = ("decoy", "qvalue", "qval", "fdr")
_TUNING_COMPARABILITY = _obj(
    {
        "locked": {"type": "array", "items": _STR, "uniqueItems": True},
        "defaults": {"type": "object", "additionalProperties": _SCALAR},
    },
    required=("locked",),
)
_TUNING_AXIS = _obj({
    "locked": _BOOL,
    "default": {"oneOf": [_SCALAR_OR_NULL, _STRS]},
    "min": {"type": "number"},
    "max": {"type": "number"},
    "exclusive_min": _BOOL,
    "values": {"type": "array", "minItems": 1, "items": _SCALAR},
})
_TUNING_TOOL = _obj(
    {
        "comparability_locks": _TUNING_COMPARABILITY,
        "path_params": {"type": "array", "items": _STR, "uniqueItems": True},
        "non_tunable": {"type": "array", "items": _STR, "uniqueItems": True},
        "axes": {"type": "object", "additionalProperties": _TUNING_AXIS},
        "knobs": {"type": "array", "items": TUNING_KNOB_SCHEMA},
    },
    required=("comparability_locks",),
)


def tuning_json_schema() -> dict[str, Any]:
    """JSON Schema for packs/<suite>/<version>/tuning.yml."""
    tools = {"type": "object", "minProperties": 1, "propertyNames": _NAME, "additionalProperties": _TUNING_TOOL}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"tuning.yml (pack_schema {PACK_SCHEMA})",
        **_obj({"pack_schema": {"const": PACK_SCHEMA}, "tools": tools}, required=("pack_schema", "tools")),
    }


_TUNING_VALIDATOR = Draft202012Validator(tuning_json_schema())


def _pdef_get(pdef: Any, key: str, attr: str | None = None) -> Any:
    if isinstance(pdef, Mapping):
        return pdef.get(key)
    return getattr(pdef, attr or key, None)


def pdef_enum_values(pdef: Any) -> tuple[Any, ...]:
    """Return allowed enum values for either a meta.yml param mapping or a ParamDef."""
    raw = _pdef_get(pdef, "enum_values") or _pdef_get(pdef, "values")
    return tuple(raw) if raw else ()


def enum_contains(allowed: tuple[Any, ...], value: Any) -> bool:
    """Return True if *value* equals an item in *allowed* with matching bool-ness."""
    return any(isinstance(value, bool) == isinstance(item, bool) and item == value for item in allowed)


def _classify_comparability_param(pname: str, ptype: str, enums: tuple[Any, ...]) -> tuple[bool, bool, Any]:
    low = str(pname).lower()
    if low == "decoy":
        return True, ptype == "bool", True
    if low == "tda":
        return True, ptype == "int", 1
    if low.endswith("_cutoff_type"):
        return True, "FDR" in enums, "FDR"
    if low.endswith("_cutoff_value"):
        return True, ptype in ("int", "float"), 0.01
    if any(tok in low for tok in _COMP_SUBSTRINGS):
        return True, False, None
    return False, False, None


def infer_required_comparability_locks(params: Mapping[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Derive required FDR/decoy/q-value comparability defaults and locked parameter names."""
    defaults: dict[str, Any] = {}
    locked: list[str] = []
    for pname, pdef in params.items():
        ptype = str(_pdef_get(pdef, "type") or "")
        is_locked, has_default, default_val = _classify_comparability_param(pname, ptype, pdef_enum_values(pdef))
        if not is_locked:
            continue
        locked.append(pname)
        if has_default:
            defaults[pname] = default_val
    return defaults, tuple(locked)


def tuning_problems(data: Any) -> list[str]:
    """Validate tuning.yml structure, pack_schema generation, and reject unknown keys."""
    if not isinstance(data, dict):
        return [f"<top level>: tuning.yml must be a mapping, got {type(data).__name__}"]
    gen = data.get("pack_schema")
    if isinstance(gen, bool) or gen != PACK_SCHEMA:
        return [f"pack_schema: unsupported pack_schema {gen!r} (expected {PACK_SCHEMA})"]
    return format_errors(_TUNING_VALIDATOR, data)
