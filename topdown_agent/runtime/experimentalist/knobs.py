"""Registry- and tuning.yml-backed knob table for AutoSearch v1.

Every tunable dimension — its CLI flag, domain, class, ladder, confounds,
heuristic, and activation condition — is declared once in the owning tool
pack's ``tuning.yml`` and loaded through ``service.registry`` rather than
hardcoded in platform code.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .tool_roles import DECONV_TOOL, PIPELINE_ORDER, SEARCH_TOOL, tuning_knob_specs


class ParamClass(str, Enum):
    TUNABLE = "tunable"
    FIXED_DATASET = "fixed_dataset"
    FIXED_INFRA = "fixed_infra"
    LOW_LEVERAGE = "low_leverage"


@dataclass(frozen=True, slots=True)
class Knob:
    """One tunable dimension, from its domain through to its CLI flag."""

    param: str
    cls: ParamClass
    flag: str | None = None
    type: str = "float"
    default: Any = None
    min: float | None = None
    max: float | None = None
    choices: tuple = ()
    #: Free-form members allowed for list-valued knobs.
    members: tuple = ()
    #: Shown to the reasoning stages. Says what the knob does mechanically and
    #: when moving it is expected to pay off.
    heuristic: str = ""
    #: Coarse ladder for a first pass, ordered by how often it is worth trying.
    ladder: tuple = ()
    #: Names of knobs that must be held fixed to attribute this one's effect.
    confounds: tuple = ()
    tool: str = SEARCH_TOOL


def _build_knob(tool_id: str, raw: Mapping[str, Any], pdef: Any) -> Knob:
    ktype = str(raw.get("type") or (getattr(pdef, "type", None) if pdef is not None else None) or "float")
    return Knob(
        param=str(raw["param"]),
        cls=ParamClass(str(raw["class"])),
        flag=raw.get("flag"),
        type=ktype,
        default=raw.get("default"),
        min=raw.get("min"),
        max=raw.get("max"),
        choices=tuple(raw.get("choices") or ()),
        members=tuple(raw.get("members") or ()),
        heuristic=str(raw.get("heuristic") or ""),
        ladder=tuple(raw.get("ladder") or ()),
        confounds=tuple(raw.get("confounds") or ()),
        tool=tool_id,
    )


def _eval_predicate(tool_cfg: Mapping[str, Any], pred: Mapping[str, Any]) -> bool:
    pname = str(pred["param"])
    val = tool_cfg[pname] if pname in tool_cfg else pred.get("default")
    if "gte" in pred:
        try:
            return float(val) >= float(pred["gte"])
        except (TypeError, ValueError):
            fallback = pred.get("default")
            return fallback is not None and float(fallback) >= float(pred["gte"])
    if "truthy" in pred:
        return bool(val) is bool(pred["truthy"])
    if "not_in" in pred:
        return val is not None and val not in pred["not_in"]
    return True


def _compile_condition(
    tool_id: str, cond: Mapping[str, Any],
) -> tuple[str, Callable[[dict[str, dict[str, Any]]], bool]]:
    label = str(cond["label"])
    mode = "all" if "all" in cond else "any"
    preds = tuple(dict(p) for p in cond[mode])

    def _check(cfg: dict[str, dict[str, Any]]) -> bool:
        tcfg = cfg.get(tool_id) or {}
        if mode == "all":
            return all(_eval_predicate(tcfg, p) for p in preds)
        return any(_eval_predicate(tcfg, p) for p in preds)

    return label, _check


def _load_tables() -> tuple[
    dict[str, dict[str, Knob]],
    dict[tuple[str, str], tuple[str, Callable[[dict[str, dict[str, Any]]], bool]]],
]:
    by_tool: dict[str, dict[str, Knob]] = {}
    conditions: dict[tuple[str, str], tuple[str, Callable[[dict[str, dict[str, Any]]], bool]]] = {}
    for tool_id, (spec, tuning) in tuning_knob_specs().items():
        pdefs = getattr(spec, "param_defs", {}) or {}
        tool_knobs: dict[str, Knob] = {}
        for raw in tuning.get("knobs") or ():
            knob = _build_knob(tool_id, raw, pdefs.get(raw["param"]))
            tool_knobs[knob.param] = knob
            if cond := raw.get("condition"):
                conditions[(tool_id, knob.param)] = _compile_condition(tool_id, cond)
        by_tool[tool_id] = tool_knobs
    return by_tool, conditions


_BY_TOOL, _CONDITIONS = _load_tables()
TOOLS: tuple[str, ...] = PIPELINE_ORDER
KNOBS: tuple[Knob, ...] = tuple(_BY_TOOL.get(SEARCH_TOOL, {}).values())
KNOB_BY_NAME: dict[str, Knob] = dict(_BY_TOOL.get(SEARCH_TOOL, {}))
TOPFD_KNOBS: tuple[Knob, ...] = tuple(_BY_TOOL.get(DECONV_TOOL, {}).values())


def conditions_map() -> dict[tuple[str, str], tuple[str, Callable[[dict[str, dict[str, Any]]], bool]]]:
    """Return compiled activation conditions declared in pack ``tuning.yml`` files."""
    return dict(_CONDITIONS)


def knobs_for(tool: str) -> tuple[Knob, ...]:
    """Every knob registered for ``tool`` (empty for an unknown tool)."""
    return tuple(_BY_TOOL.get(tool, {}).values())


def get(tool: str, param: str) -> Knob | None:
    """The knob ``param`` of ``tool``. Names are only unique within a tool."""
    return _BY_TOOL.get(tool, {}).get(param)


def tunable(tool: str = SEARCH_TOOL) -> tuple[Knob, ...]:
    return tuple(k for k in knobs_for(tool) if k.cls is ParamClass.TUNABLE)


def class_of(param: str, tool: str = SEARCH_TOOL) -> ParamClass | None:
    k = get(tool, param)
    return k.cls if k else None


def flag_of(param: str, tool: str = SEARCH_TOOL) -> str | None:
    k = get(tool, param)
    return k.flag if k else None


def executable(param: str, tool: str = SEARCH_TOOL) -> bool:
    """Whether the executor can turn this knob into a command-line argument.

    Symbolic knobs resolve to generated modification files at run time.
    """
    k = get(tool, param)
    if k is None:
        return False
    return k.flag is not None or k.type == "symbolic"


__all__ = [
    "ParamClass", "Knob", "KNOBS", "KNOB_BY_NAME", "TOPFD_KNOBS", "TOOLS",
    "conditions_map", "knobs_for", "get", "tunable", "class_of", "flag_of", "executable",
]
