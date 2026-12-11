"""Lazy-loaded live LLM proposer adapter and hybrid fallback policy for SearchHarness."""
from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from topdown_agent.common import jsonio

from .contracts import Action, ProgramMetadata, SearchAxis, TuneParamsAction
from .protocols import Policy
from .world_state import WorldState

logger = logging.getLogger(__name__)

ModelInvoker = Callable[[str, str], Awaitable[Any]]

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_SYSTEM_PROMPT = (
    "You are an optimization proposer for a scientific search harness. "
    "Return ONLY a strict JSON object with schema "
    '{"proposals": [{"step_id": "<step>", "params": {"<param>": <value>}, "rationale": "<short reason>"}]}. '
    "Only propose unlocked parameters listed in unlocked_axes within their declared types and bounds. "
    "Do not include markdown commentary outside JSON."
)


def _extract_response_text(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, Mapping):
        return jsonio.dumps(dict(raw), ensure_ascii=True)
    content = getattr(raw, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(block["text"])
            for block in content
            if isinstance(block, Mapping) and isinstance(block.get("text"), str)
        ]
        return "\n".join(parts)
    raise ValueError(f"unsupported model response type: {type(raw).__name__}")


def _parse_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if match := _FENCE_RE.search(cleaned):
        cleaned = match.group(1).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError(f"proposer response must be a JSON object, got {type(parsed).__name__}")
    return parsed


def _enum_matches(allowed: tuple[str | int, ...], value: Any) -> bool:
    return any(isinstance(value, bool) == isinstance(item, bool) and value == item for item in allowed)


def _validate_numeric_value(axis: SearchAxis, value: Any) -> tuple[bool, Any]:
    if isinstance(value, bool):
        return False, None
    if axis.value_type == "int":
        if not isinstance(value, int):
            return False, None
        num: int | float = value
    elif isinstance(value, (int, float)):
        num = float(value)
        if not math.isfinite(num):
            return False, None
    else:
        return False, None
    if axis.min_value is not None:
        too_low = num <= axis.min_value if axis.exclusive_min else num < axis.min_value
        if too_low:
            return False, None
    if axis.max_value is not None and num > axis.max_value:
        return False, None
    return True, num


def _validate_axis_value(axis: SearchAxis, value: Any) -> tuple[bool, Any]:
    if axis.value_type == "int" and (isinstance(value, bool) or not isinstance(value, int)):
        return False, None
    if axis.value_type == "enum" or axis.enum_values:
        return (_enum_matches(axis.enum_values, value), value) if axis.enum_values else (False, None)
    if axis.value_type == "bool":
        return (isinstance(value, bool), value)
    if axis.value_type in ("int", "float"):
        return _validate_numeric_value(axis, value)
    if axis.value_type == "str":
        return (isinstance(value, str), value)
    if axis.value_type == "str_list":
        ok = isinstance(value, list) and all(isinstance(item, str) for item in value)
        return (ok, list(value)) if ok else (False, None)
    return False, None


def _validate_candidate(
    item: Any,
    axis_map: Mapping[tuple[str, str], SearchAxis],
    known_steps: frozenset[str],
) -> TuneParamsAction | None:
    if not isinstance(item, Mapping):
        return None
    step_id = item.get("step_id")
    raw_params = item.get("params")
    if not isinstance(step_id, str) or step_id not in known_steps:
        return None
    if not isinstance(raw_params, Mapping) or not raw_params:
        return None
    validated: dict[str, Any] = {}
    for pname, raw_val in raw_params.items():
        if not isinstance(pname, str):
            return None
        axis = axis_map.get((step_id, pname))
        if axis is None or axis.locked:
            return None
        ok, coerced = _validate_axis_value(axis, raw_val)
        if not ok:
            return None
        validated[pname] = coerced
    rationale = str(item.get("rationale") or "").strip()
    return TuneParamsAction(step_id=step_id, params=validated, rationale=rationale)


def _serialize_axis(axis: SearchAxis) -> dict[str, Any]:
    return {
        "step_id": axis.step_id,
        "name": axis.name,
        "value_type": axis.value_type,
        "default": axis.default,
        "min_value": axis.min_value,
        "max_value": axis.max_value,
        "exclusive_min": axis.exclusive_min,
        "enum_values": list(axis.enum_values),
        "description": axis.description,
    }


def _build_user_payload(
    context: Mapping[str, Any],
    unlocked_axes: list[SearchAxis],
    metadata: ProgramMetadata | None,
    max_candidates: int,
) -> str:
    payload: dict[str, Any] = {
        "max_candidates": max_candidates,
        "program": metadata.to_dict() if metadata is not None else None,
        "world_context": dict(context),
        "unlocked_axes": [_serialize_axis(a) for a in unlocked_axes],
    }
    return jsonio.dumps(payload, sort_keys=True, ensure_ascii=True)


async def _invoke_platform_model(role: str, system_prompt: str, user_prompt: str) -> Any:
    # Lazy import keeps topdown_agent.runtime.search_harness cold-start free of heavy model SDKs.
    from topdown_agent.models.factory import get_model

    model = get_model(role, thinking_off=True)  # type: ignore[arg-type]  # role validated by models.factory
    return await model.ainvoke([("system", system_prompt), ("human", user_prompt)])


class ModelProposerHook:
    """Async live LLM proposer emitting fail-closed validated TuneParamsAction candidates."""

    def __init__(
        self,
        *,
        program_metadata: ProgramMetadata | None = None,
        role: str = "aux",
        invoker: ModelInvoker | None = None,
    ) -> None:
        self._metadata = program_metadata
        self._role = role
        self._invoker = invoker
        self.last_degraded: bool = False

    async def __call__(
        self,
        context: dict[str, Any],
        axes: tuple[SearchAxis, ...],
        max_candidates: int,
    ) -> tuple[TuneParamsAction, ...]:
        self.last_degraded = False
        if max_candidates < 1:
            return ()
        unlocked = [axis for axis in axes if not axis.locked]
        if not unlocked:
            return ()
        user_prompt = _build_user_payload(context, unlocked, self._metadata, max_candidates)
        try:
            raw = (
                await self._invoker(_SYSTEM_PROMPT, user_prompt)
                if self._invoker is not None
                else await _invoke_platform_model(self._role, _SYSTEM_PROMPT, user_prompt)
            )
            doc = _parse_json_object(_extract_response_text(raw))
        except Exception:
            # isolation point: degrade gracefully to deterministic fallback policy on model or parse faults
            logger.exception("ModelProposerHook failed; returning empty candidates for deterministic fallback")
            self.last_degraded = True
            return ()
        raw_proposals = doc.get("proposals")
        if not isinstance(raw_proposals, list):
            logger.warning("ModelProposerHook received non-list proposals; degrading to fallback")
            self.last_degraded = True
            return ()
        axis_map = {(a.step_id, a.name): a for a in axes}
        known_steps = frozenset(a.step_id for a in axes)
        accepted: list[TuneParamsAction] = []
        seen: set[str] = set()
        for item in raw_proposals:
            cand = _validate_candidate(item, axis_map, known_steps)
            if cand is None:
                continue
            sig = jsonio.dumps({"step_id": cand.step_id, "params": cand.params}, sort_keys=True, ensure_ascii=True)
            if sig in seen:
                continue
            seen.add(sig)
            accepted.append(cand)
            if len(accepted) >= max_candidates:
                break
        return tuple(accepted)


def _config_sig(config: Mapping[str, Mapping[str, Any]]) -> str:
    return jsonio.dumps({str(k): dict(v) for k, v in config.items()}, sort_keys=True, ensure_ascii=True)


def _filter_novel_proposals(state: WorldState, proposals: tuple[Action, ...]) -> tuple[Action, ...]:
    inc = state.get_trial(state.incumbent_id)
    inc_cfg = inc.config if inc is not None else {}
    tried = {_config_sig(t.config) for t in state.query_trials(split="selection")}
    if inc_cfg:
        tried.add(_config_sig(inc_cfg))
    novel: list[Action] = []
    for act in proposals:
        if not isinstance(act, TuneParamsAction):
            novel.append(act)
            continue
        merged = {s: dict(p) for s, p in inc_cfg.items()}
        merged.setdefault(act.step_id, {}).update(act.params)
        sig = _config_sig(merged)
        if sig in tried:
            continue
        tried.add(sig)
        novel.append(act)
    return tuple(novel)


class HybridProposerPolicy:
    """Policy that queries a live LLM proposer first and falls back deterministically when empty."""

    def __init__(self, *, hook: Callable[..., Awaitable[Any]], fallback: Policy) -> None:
        self._hook = hook
        self._fallback = fallback
        self.last_degraded: bool = False

    async def propose(
        self,
        state: WorldState,
        axes: tuple[SearchAxis, ...],
        *,
        phase: str,
        cycle: int,
        max_candidates: int,
    ) -> tuple[Action, ...]:
        context = state.fold_context()
        context["phase"] = phase
        context["cycle"] = cycle
        proposed = tuple(await self._hook(context, axes, max_candidates))
        self.last_degraded = bool(getattr(self._hook, "last_degraded", False))
        novel = _filter_novel_proposals(state, proposed)
        if novel:
            return novel[:max_candidates]
        return await self._fallback.propose(
            state, axes, phase=phase, cycle=cycle, max_candidates=max_candidates,
        )


def build_llm_proposer(
    *,
    program_metadata: ProgramMetadata | None = None,
    role: str = "aux",
    invoker: ModelInvoker | None = None,
) -> ModelProposerHook:
    """Construct a lazy-loaded ModelProposerHook bound to *program_metadata* and *role*."""
    return ModelProposerHook(program_metadata=program_metadata, role=role, invoker=invoker)


__all__ = [
    "HybridProposerPolicy",
    "ModelInvoker",
    "ModelProposerHook",
    "build_llm_proposer",
]
