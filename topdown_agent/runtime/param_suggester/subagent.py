"""LangChain wrapper around the param-suggestion LLM call.

The chat model comes from ``get_model("aux")``, so credentials, routing,
and the per-request timeout ceiling come from ``<state_dir>/config/models.yaml``.

The model is bound with a forced ``tool_choice`` for our ``Suggestion``
schema. Plain ``with_structured_output`` was unreliable on DeepSeek
(model returned empty content with no tool_calls); the explicit binding
guarantees a structured response.

Failures bubble up as :class:`SubagentFailed` so the API layer can map
them to HTTP 502.
"""
from __future__ import annotations

import logging

from .prompts import SYSTEM_PROMPT, render_user_prompt
from .schema import PromptContext, Suggestion

logger = logging.getLogger(__name__)


class SubagentFailed(Exception):
    """The subagent's LLM call failed (timeout, network, schema-validation,
    missing API key, etc.). Surfaces as HTTP 502 to the client."""


_chain = None  # lazily built and invalidated when active model revision changes
_chain_rev = -1


_TOOL_NAME = "emit_suggestion"


def _build_chain():
    """Build a tool-bound runnable for parameter suggestion from the active ``aux`` model."""
    from topdown_agent.models.factory import get_model, model_record

    rec = model_record("aux")
    tool_def = {
        "type": "function",
        "function": {
            "name": _TOOL_NAME,
            "description": "Emit parameter suggestions for the target tool node.",
            "parameters": Suggestion.model_json_schema(),
        },
    }
    bound = get_model("aux", tools=[tool_def], strict=False)
    if rec.capabilities.reasoning == "none":
        choice = (
            {"type": "tool", "name": _TOOL_NAME}
            if rec.protocol == "anthropic"
            else {"type": "function", "function": {"name": _TOOL_NAME}}
        )
        bound = bound.bind(tool_choice=choice)
    return bound


def _get_chain():
    from topdown_agent.models.factory import config_revision

    global _chain, _chain_rev
    rev = config_revision()
    if _chain is None or _chain_rev != rev:
        _chain = _build_chain()
        _chain_rev = rev
    return _chain


async def run(ctx: PromptContext) -> Suggestion:
    """Invoke the subagent and return the validated ``Suggestion``."""
    chain = _get_chain()
    user_prompt = render_user_prompt(ctx)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    try:
        ai_msg = await chain.ainvoke(messages)
    except Exception as e:
        logger.warning(
            "param_suggester subagent call failed: %s", e, exc_info=False,
        )
        raise SubagentFailed(str(e)) from e

    tool_calls = getattr(ai_msg, "tool_calls", None) or []
    if not tool_calls:
        raise SubagentFailed(
            "model returned no tool_call (forced tool_choice ignored)",
        )
    args = tool_calls[0].get("args") or {}
    try:
        result = Suggestion.model_validate(args)
    except Exception as e:
        raise SubagentFailed(f"invalid suggestion payload: {e}") from e
    return _sanitize(result)


_NULLISH_NOTES = frozenset({"null", "none", "n/a", "na", "-", "—"})


def _sanitize(s: Suggestion) -> Suggestion:
    """Defensive post-processing for LLM quirks the schema can't catch.

    `overall_note: str | None` accepts the *string* "null" as a valid
    value, but the UI renders it as visible noise. Same for empty
    strings. Coerce these to actual None.
    """
    note = s.overall_note
    if note is not None:
        cleaned = note.strip()
        if not cleaned or cleaned.lower() in _NULLISH_NOTES:
            s.overall_note = None
    return s


def reset_chain_for_tests() -> None:
    """Test helper: clear the cached chain so a freshly-monkeypatched
    LangChain class is picked up on next call."""
    global _chain
    _chain = None


__all__ = ["SubagentFailed", "run", "reset_chain_for_tests"]
