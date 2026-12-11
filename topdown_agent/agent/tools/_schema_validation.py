"""Shared schema validation, enum normalization, strict budget checks, and tool examples."""
from __future__ import annotations

import types
from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.fields import FieldInfo

EDIT_WORKFLOW_OPS: tuple[str, ...] = (
    "add_step",
    "set_params",
    "connect",
    "disconnect",
    "bind_input",
    "remove_step",
    "fork_step",
    "pin_run",
    "load_template",
    "save_template",
    "propose_samples",
    "set_samples",
    "withdraw_samples",
    "set_map_over",
    "clone_tab",
)

STRICT_LIMITS: dict[str, int] = {
    "max_tools": 20,
    "max_optional_params": 22,
    "max_union_params": 14,
}

# Provisional initial strict-mode candidate table; L10-3 will re-rank using measured invalid-argument rates.
STRICT_CANDIDATES: tuple[str, ...] = ("find_tools",)

def _build_tool_input_examples() -> dict[str, list[dict[str, Any]]]:
    from topdown_agent.runtime.experimentalist import tool_roles

    converter = tool_roles.CONVERTER_TOOL
    deconv = tool_roles.DECONV_TOOL
    search = tool_roles.SEARCH_TOOL
    return {
        "edit_workflow": [
            {
                "ops": [
                    {"op": "add_step", "tool": converter, "step_id": "convert"},
                    {"op": "add_step", "tool": deconv, "step_id": "deconv"},
                    {"op": "connect", "from": "convert", "to": "deconv"},
                    {"op": "bind_input", "step_id": "convert", "role": "spectra", "source": "workflow.raw"},
                ],
            },
            {
                "ops": [
                    {"op": "clone_tab", "source_tab_id": "tab-main", "title": "shift-1", "share_upstream_of": "search"},
                    {"op": "set_params", "step_id": "search", "params": {"num_shift": 1}},
                ],
            },
        ],
        "start_autosearch": [
            {
                "mode": search,
                "dataset_path": "/workspace/data/sample_ms2.msalign",
                "fasta_path": "/workspace/data/uniprot.fasta",
                "max_wall_clock_hours": 4.0,
            },
            {
                "mode": "joint",
                "mzml_path": "/workspace/data/sample.mzML",
                "fasta_path": "/workspace/data/uniprot.fasta",
                "goal_value": 1500.0,
                "validation": "holdout",
            },
        ],
        "visualize": [
            {"action": "prepare", "node_id": search},
            {"action": "open", "slug": f"run-{search}", "view": "prsms"},
        ],
    }


TOOL_INPUT_EXAMPLES: dict[str, list[dict[str, Any]]] = _build_tool_input_examples()


def strip_null_defaults(node: Any) -> None:
    """Recursively strip `"default": null` and normalize single-value `const` to `enum`."""
    if isinstance(node, dict):
        if node.get("default", ...) is None:
            node.pop("default", None)
        if "const" in node and "enum" not in node:
            node["enum"] = [node.pop("const")]
        for value in node.values():
            strip_null_defaults(value)
    elif isinstance(node, list):
        for item in node:
            strip_null_defaults(item)


def _merge_case_map(target: dict[str, str], source: dict[str, str]) -> None:
    for key, value in source.items():
        if key in target and target[key] != value:
            raise ValueError(f"Ambiguous casefold enum values: {target[key]!r} vs {value!r}")
        target[key] = value


def _literal_case_map(annotation: Any) -> dict[str, str]:
    """Extract `{casefolded_value: canonical_value}` from string `Literal` annotations."""
    origin = get_origin(annotation)
    if origin is Annotated:
        args = get_args(annotation)
        return _literal_case_map(args[0]) if args else {}
    if origin in (Union, types.UnionType):
        merged: dict[str, str] = {}
        for member in get_args(annotation):
            _merge_case_map(merged, _literal_case_map(member))
        return merged
    if origin is Literal:
        out: dict[str, str] = {}
        for arg in get_args(annotation):
            if isinstance(arg, str):
                _merge_case_map(out, {arg.casefold(): arg})
        return out
    return {}


class PreserveBlankString:
    """Field metadata marker keeping empty or whitespace-only strings instead of mapping to None."""


PRESERVE_BLANK_STRING = PreserveBlankString()


def _allows_none(annotation: Any) -> bool:
    origin = get_origin(annotation)
    if origin is Annotated:
        args = get_args(annotation)
        return _allows_none(args[0]) if args else False
    if origin in (Union, types.UnionType):
        return any(_allows_none(member) for member in get_args(annotation))
    return annotation is type(None)


def _preserves_blank(field_info: FieldInfo) -> bool:
    return any(isinstance(meta, PreserveBlankString) for meta in field_info.metadata)


def _normalize_str_value(field_info: FieldInfo, raw: str) -> Any:
    case_map = _literal_case_map(field_info.annotation)
    if (
        not raw.strip()
        and _allows_none(field_info.annotation)
        and not _preserves_blank(field_info)
        and raw not in case_map.values()
    ):
        return None
    if not case_map or raw in case_map.values():
        return raw
    return case_map.get(raw.casefold(), raw)


def normalize_literal_case(model_cls: type[BaseModel], values: Any) -> Any:
    """Normalize optional blank strings to None and match `Literal` fields case-insensitively."""
    if not isinstance(values, dict):
        return values
    updated: dict[str, Any] | None = None
    for field_name, field_info in model_cls.model_fields.items():
        raw = values.get(field_name)
        if not isinstance(raw, str):
            continue
        normalized = _normalize_str_value(field_info, raw)
        if normalized is None or normalized != raw:
            if updated is None:
                updated = dict(values)
            updated[field_name] = normalized
    return updated if updated is not None else values


def assert_unambiguous_enum_fields(model_cls: type[BaseModel]) -> None:
    """Verify every `Literal` field on `model_cls` has unique casefolded strings."""
    for field_info in model_cls.model_fields.values():
        _literal_case_map(field_info.annotation)


# Level-1 operation item constraining `op` to valid operations while keeping per-op keys open.
class EditWorkflowOp(BaseModel):
    model_config = ConfigDict(extra="allow")

    op: Literal[EDIT_WORKFLOW_OPS] = Field()

    @model_validator(mode="before")
    @classmethod
    def _normalize_op_case(cls, values: Any) -> Any:
        return normalize_literal_case(cls, values)


def dump_ops(ops: Sequence[BaseModel | Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert validated operation models back to plain dicts while preserving explicit nulls."""
    return [op.model_dump(exclude_unset=True) if isinstance(op, BaseModel) else dict(op) for op in ops]


def _record_dict_node(
    node: dict[str, Any],
    path: str,
    open_dicts: list[str],
    collisions: list[str],
) -> tuple[int, int]:
    """Inspect a single dict schema node for optional/union counts, open dicts, and case collisions."""
    union_inc = 1 if ("anyOf" in node or "oneOf" in node) else 0
    enum_vals = node.get("enum")
    if isinstance(enum_vals, list) and len({str(v).casefold() for v in enum_vals}) != len(enum_vals):
        collisions.append(path)
    props = node.get("properties")
    add_props = node.get("additionalProperties")
    is_open = (
        node.get("type") == "object"
        and (
            (not isinstance(props, dict) and add_props is not False)
            or add_props is True
            or isinstance(add_props, dict)
        )
    )
    if is_open:
        open_dicts.append(path)
    if not isinstance(props, dict):
        return 0, union_inc
    req = set(node.get("required") or ())
    return sum(1 for k in props if k not in req), union_inc


def _inspect_param_tree(node: Any, path: str = "$") -> tuple[int, int, list[str], list[str]]:
    """Return `(optional_params, union_params, open_dict_paths, case_collisions)` for a schema tree."""
    opt_count = 0
    union_count = 0
    open_dicts: list[str] = []
    collisions: list[str] = []
    if isinstance(node, dict):
        opt_inc, union_inc = _record_dict_node(node, path, open_dicts, collisions)
        opt_count += opt_inc
        union_count += union_inc
        children = [(f"{path}.{k}", v) for k, v in node.items()]
    elif isinstance(node, list):
        children = [(f"{path}[{idx}]", item) for idx, item in enumerate(node)]
    else:
        return 0, 0, [], []
    for child_path, child in children:
        sub_opt, sub_uni, sub_od, sub_col = _inspect_param_tree(child, child_path)
        opt_count += sub_opt
        union_count += sub_uni
        open_dicts.extend(sub_od)
        collisions.extend(sub_col)
    return opt_count, union_count, open_dicts, collisions


def measure_tool_strict_metrics(tool: Any) -> dict[str, Any]:
    """Measure optional parameters, union parameters, open dicts, and enum ambiguity for one tool."""
    args_schema = getattr(tool, "args_schema", None)
    if args_schema is not None and not isinstance(tool, dict):
        schema = convert_to_openai_tool(args_schema)
        params = schema.get("function", {}).get("parameters", {})
    else:
        schema = convert_to_openai_tool(tool)
        params = schema.get("function", {}).get("parameters", {})
    strip_null_defaults(params)
    opt, union, open_dicts, collisions = _inspect_param_tree(params)
    return {
        "name": getattr(tool, "name", schema.get("function", {}).get("name", "")),
        "optional_params": opt,
        "union_params": union,
        "open_dicts": open_dicts,
        "case_collisions": collisions,
        "total_chars": len(str(schema)),
    }


def check_strict_budget(
    tools: Iterable[Any],
    candidates: Sequence[str] | None = None,
    limits: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Validate candidate tools against strict-schema compatibility and parameter budget limits."""
    cand = list(STRICT_CANDIDATES if candidates is None else candidates)
    lim = STRICT_LIMITS if limits is None else limits
    by_name = {t.name: t for t in tools}
    missing = [name for name in cand if name not in by_name]
    if missing:
        raise ValueError(f"Unknown strict candidate tool(s): {missing}")
    total_opt = 0
    total_union = 0
    per_tool: dict[str, dict[str, Any]] = {}
    for name in cand:
        metrics = measure_tool_strict_metrics(by_name[name])
        if metrics["case_collisions"]:
            raise ValueError(f"Ambiguous enum casing in {name}: {metrics['case_collisions']}")
        if metrics["open_dicts"]:
            raise ValueError(f"Strict candidate {name} contains open dict: {metrics['open_dicts']}")
        total_opt += metrics["optional_params"]
        total_union += metrics["union_params"]
        per_tool[name] = metrics
    detail = ", ".join(
        f"{n}(opt={m['optional_params']},union={m['union_params']})" for n, m in per_tool.items()
    )
    if len(cand) > lim["max_tools"]:
        raise ValueError(f"Too many strict tools: {len(cand)} > {lim['max_tools']} [{detail}]")
    if total_opt > lim["max_optional_params"]:
        raise ValueError(
            f"Strict optional params budget exceeded: {total_opt} > {lim['max_optional_params']} [{detail}]"
        )
    if total_union > lim["max_union_params"]:
        raise ValueError(
            f"Strict union params budget exceeded: {total_union} > {lim['max_union_params']} [{detail}]"
        )
    return {
        "candidates": cand,
        "tool_count": len(cand),
        "optional_params": total_opt,
        "union_params": total_union,
        "open_dicts": [],
        "per_tool": per_tool,
    }


__all__ = [
    "EDIT_WORKFLOW_OPS",
    "EditWorkflowOp",
    "PRESERVE_BLANK_STRING",
    "PreserveBlankString",
    "STRICT_CANDIDATES",
    "STRICT_LIMITS",
    "TOOL_INPUT_EXAMPLES",
    "assert_unambiguous_enum_fields",
    "check_strict_budget",
    "dump_ops",
    "measure_tool_strict_metrics",
    "normalize_literal_case",
    "strip_null_defaults",
]
