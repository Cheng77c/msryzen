"""Generic LangChain structured-call helper for LLM stages.

Mirrors topdown_agent/runtime/param_suggester/subagent.py's forced
tool_choice pattern; refactored so each Stage can register its own
(tool_name, schema). The chat model comes from ``get_model("aux")``
(the configured auxiliary model).

Caches a per-(tool_name, schema_hash) chain to avoid rebuilding on every
call.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Type, TypeVar

from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMCallFailed(Exception):
    """LLM call failure (network / schema / no tool_call). Caller decides
    whether to fall back to deterministic stage."""


_chains: dict[str, Any] = {}


def _inline_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Inline ``$ref``/``$defs`` so the tool-parameter schema carries no JSON
    Schema references.

    Pydantic emits ``$defs`` + ``$ref`` for nested models / enums. The aux
    pool's fallback reaches Gemini through an OpenAI-compatible endpoint that
    forwards the schema verbatim, and Gemini rejects ``$defs``/``$ref``
    ("Invalid JSON payload ... Unknown name \"$defs\""). Resolving the
    references in place keeps the structured-output contract identical while
    staying provider-agnostic.
    """
    defs = schema.get("$defs") or schema.get("definitions") or {}

    def resolve(node: Any, seen: frozenset[str]) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and "/" in ref:
                key = ref.rsplit("/", 1)[-1]
                if key in seen:
                    # Self-referential model — break the cycle with an open object.
                    return {"type": "object"}
                target = resolve(defs.get(key, {}), seen | {key})
                if isinstance(target, dict):
                    # Keep any sibling keywords the $ref node carried (e.g.
                    # an overriding description) alongside the resolved body.
                    siblings = {
                        k: resolve(v, seen) for k, v in node.items() if k != "$ref"
                    }
                    return {**target, **siblings}
                return target
            return {
                k: resolve(v, seen)
                for k, v in node.items()
                if k not in ("$defs", "definitions")
            }
        if isinstance(node, list):
            return [resolve(x, seen) for x in node]
        return node

    out = resolve(schema, frozenset())
    return out if isinstance(out, dict) else schema


def _build_chain(tool_name: str, schema_cls: Type[BaseModel]) -> Any:
    """Build (and cache) a chain bound to a single structured-output tool."""
    from topdown_agent.models.factory import get_model

    tool_def = {
        "type": "function",
        "function": {
            "name": tool_name,
            "description": f"Emit {schema_cls.__name__}.",
            "parameters": _inline_refs(schema_cls.model_json_schema()),
        },
    }
    return get_model("aux", tools=[tool_def], strict=False)


def _get_chain(tool_name: str, schema_cls: Type[BaseModel]) -> Any:
    from topdown_agent.models.factory import config_revision

    key = f"{config_revision()}|{tool_name}|{schema_cls.__name__}"
    if key not in _chains:
        _chains[key] = _build_chain(tool_name, schema_cls)
    return _chains[key]


async def _call_structured_once(
    *, tool_name: str, schema: Type[T], system: str, user: str,
) -> T:
    """One attempt — raises LLMCallFailed on any failure."""
    chain = _get_chain(tool_name, schema)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    try:
        ai_msg = await chain.ainvoke(messages)
    except Exception as e:
        raise LLMCallFailed(f"chain.ainvoke failed: {e}") from e

    tool_calls = getattr(ai_msg, "tool_calls", None) or []
    if not tool_calls:
        raise LLMCallFailed("no tool_call returned (forced choice ignored?)")
    args = tool_calls[0].get("args") or {}
    try:
        return schema.model_validate(args)
    except Exception as e:
        raise LLMCallFailed(f"invalid {schema.__name__} payload: {e}") from e


async def call_structured(
    *,
    tool_name: str,
    schema: Type[T],
    system: str,
    user: str,
) -> T:
    """Invoke the LLM with forced tool_choice + validation, retrying transient
    failures with exponential backoff.

    Retries ``LLM_MAX_RETRIES`` times (default 2 → 3 attempts total) before
    giving up; on persistent failure the LLMCallFailed propagates → the
    controller records a degraded cycle (and aborts after the streak limit).
    """
    import asyncio

    max_retries = int(os.environ.get("LLM_MAX_RETRIES", "2"))
    base_delay = float(os.environ.get("LLM_RETRY_BASE_DELAY_S", "1.0"))
    last_exc: LLMCallFailed | None = None
    for attempt in range(max_retries + 1):
        try:
            return await _call_structured_once(
                tool_name=tool_name, schema=schema, system=system, user=user,
            )
        except LLMCallFailed as e:
            last_exc = e
            if attempt < max_retries:
                delay = base_delay * (2 ** attempt)
                logger.warning(
                    "call_structured(%s) attempt %d/%d failed: %s — retrying in %.1fs",
                    tool_name, attempt + 1, max_retries + 1, e, delay,
                )
                await asyncio.sleep(delay)
    assert last_exc is not None
    raise last_exc


def reset_chains_for_tests() -> None:
    _chains.clear()


__all__ = ["LLMCallFailed", "call_structured", "reset_chains_for_tests"]
