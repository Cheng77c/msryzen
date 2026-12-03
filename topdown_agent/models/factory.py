"""Build official LangChain chat models from the active configuration, using public parameters only."""
from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from langchain_anthropic import ChatAnthropic
from langchain_anthropic.chat_models import convert_to_anthropic_tool
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI

from topdown_agent.models.config import ModelRecord, ModelsConfig, Protocol, Role
from topdown_agent.models.errors import ModelCallError
from topdown_agent.models.secrets import EnvGetter, parse_key_ref, resolve_api_key
from topdown_agent.obs.usage import read_usage

SDK_MAX_RETRIES = 2
WRITE_TIMEOUT_S = 30.0
POOL_TIMEOUT_S = 10.0
THINKING_BINDING_BETA = "thinking-binding-controls-2026-08-01"
# Haiku-class models accept thinking={"type": "disabled"} only at these efforts.
_THINKING_OFF_EFFORTS = frozenset({"low", "medium", "high"})
# SDK clients refuse an empty key; local endpoints configured with ``api_key: none`` ignore this one.
_NO_KEY_PLACEHOLDER = "none"


@dataclass
class _Active:
    config: ModelsConfig | None = None
    state_dir: Path = Path()
    env_getter: EnvGetter = lambda _name: None
    revision: int = 0
    instances: dict[tuple[Role, bool], BaseChatModel] = field(default_factory=dict)


_active = _Active()


def activate(config: ModelsConfig | None, *, state_dir: Path, env_getter: EnvGetter) -> int:
    """Make ``config`` current and return the new revision.

    Cached model instances are dropped; calls already holding an instance keep using it.
    ``None`` means nothing is configured and every ``get_model`` raises ``not_configured``.
    """
    global _active
    _active = _Active(config, state_dir, env_getter, _active.revision + 1)
    return _active.revision


def config_revision() -> int:
    """Revision of the active configuration; it increases on every ``activate``."""
    return _active.revision


def model_record(role: Role) -> ModelRecord:
    """The active record for ``role`` (it holds a key reference, never key material).

    Raises:
        ModelCallError: kind ``not_configured`` when the role has no record.
    """
    record = _active.config.models.get(role) if _active.config else None
    if record is None:
        raise ModelCallError("not_configured")
    return record


def _int_value(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def model_limits(model: Any, role: Role) -> tuple[int | None, str | None]:
    """Return ``(max_tokens, effort)`` from a bound runnable, falling back to the active role."""
    bound = getattr(model, "bound", model)
    kwargs = getattr(model, "kwargs", None)
    max_candidates = (
        kwargs.get("max_tokens") if isinstance(kwargs, dict) else None,
        kwargs.get("max_output_tokens") if isinstance(kwargs, dict) else None,
        getattr(bound, "max_tokens", None),
        getattr(bound, "max_output_tokens", None),
    )
    max_tokens = next((val for cand in max_candidates if (val := _int_value(cand)) is not None), None)
    raw_effort = getattr(bound, "effort", None)
    if not isinstance(raw_effort, str):
        raw_effort = getattr(bound, "reasoning_effort", None)
    effort = raw_effort if isinstance(raw_effort, str) else None
    if max_tokens is None or effort is None:
        try:
            rec = model_record(role)
        except ModelCallError:
            return max_tokens, effort
        max_tokens = rec.capabilities.max_output_tokens if max_tokens is None else max_tokens
        effort = rec.reasoning.effort if effort is None else effort
    return max_tokens, effort


def http_timeout(record: ModelRecord) -> httpx.Timeout:
    """Per-request httpx timeout: ``connect`` and ``idle`` from the record, fixed write and pool."""
    return httpx.Timeout(
        connect=record.timeout.connect, read=record.timeout.idle, write=WRITE_TIMEOUT_S, pool=POOL_TIMEOUT_S
    )


def _anthropic_thinking(record: ModelRecord, thinking_off: bool) -> dict[str, Any]:
    effort = record.reasoning.effort
    if thinking_off and effort in _THINKING_OFF_EFFORTS:
        return {"thinking": {"type": "disabled"}, "effort": effort, "betas": None}
    thinking = {
        "type": "adaptive",
        "display": record.reasoning.display,
        "block_binding": {"prefix_mismatch_behavior": "drop_block"},
    }
    return {"thinking": thinking, "effort": "low" if thinking_off else effort, "betas": [THINKING_BINDING_BETA]}


def _build_anthropic(record: ModelRecord, api_key: str, thinking_off: bool) -> BaseChatModel:
    # ``timeout`` here is only the fallback; the per-request httpx.Timeout is bound in get_model.
    return ChatAnthropic(
        model=record.model,
        base_url=record.base_url,
        api_key=api_key,
        max_tokens=record.capabilities.max_output_tokens,
        max_retries=SDK_MAX_RETRIES,
        timeout=record.timeout.idle,
        streaming=True,
        **_anthropic_thinking(record, thinking_off),
    )


def _build_openai_compat(record: ModelRecord, api_key: str) -> BaseChatModel:
    params: dict[str, Any] = {
        "model": record.model,
        "base_url": record.base_url,
        "api_key": api_key,
        "max_tokens": record.capabilities.max_output_tokens,
        "max_retries": SDK_MAX_RETRIES,
        "timeout": http_timeout(record),
        "stream_chunk_timeout": record.timeout.idle,
        "streaming": True,
        "stream_usage": True,
        "http_async_client": httpx.AsyncClient(follow_redirects=False, trust_env=True),
    }
    if record.capabilities.reasoning == "effort":
        params["reasoning_effort"] = record.reasoning.effort
    model_class = ChatDeepSeek if record.provider == "deepseek" else ChatOpenAI
    return model_class(**params)


def _gemini_thinking(record: ModelRecord, thinking_off: bool) -> dict[str, Any]:
    if record.capabilities.reasoning == "effort":
        effort = "low" if thinking_off else record.reasoning.effort
        return {"thinking_level": effort, "include_thoughts": False}
    if thinking_off:
        return {"thinking_budget": 0, "include_thoughts": False}
    return {}


def _build_gemini(record: ModelRecord, api_key: str, thinking_off: bool) -> BaseChatModel:
    # Imported here so the google-genai SDK loads only when a Gemini model is actually built.
    from langchain_google_genai import ChatGoogleGenerativeAI

    # Google GenAI HttpRetryOptions.attempts counts total tries (initial + retries).
    # ChatGoogleGenerativeAI exposes only a single scalar `timeout`, so it is mapped from
    # `timeout.idle`; `timeout.connect` has no corresponding public parameter. With aiohttp
    # installed, google-genai applies this value as a whole-request timeout, not a per-chunk idle limit.
    return ChatGoogleGenerativeAI(
        model=record.model,
        base_url=record.base_url,
        google_api_key=api_key,
        max_output_tokens=record.capabilities.max_output_tokens,
        max_retries=SDK_MAX_RETRIES + 1,
        timeout=record.timeout.idle,
        streaming=True,
        **_gemini_thinking(record, thinking_off),
    )


def _build_from_key(record: ModelRecord, api_key: str, thinking_off: bool) -> BaseChatModel:
    if record.protocol == "anthropic":
        return _build_anthropic(record, api_key, thinking_off)
    if record.protocol == "openai_compat":
        return _build_openai_compat(record, api_key)
    return _build_gemini(record, api_key, thinking_off)


def _build(record: ModelRecord, thinking_off: bool) -> BaseChatModel:
    key = resolve_api_key(
        parse_key_ref(record.api_key), state_dir=_active.state_dir, env_getter=_active.env_getter
    )
    return _build_from_key(record, key or _NO_KEY_PLACEHOLDER, thinking_off)


def _strict_candidates() -> frozenset[str]:
    # Local import avoids a top-level import cycle between models.factory and agent.tools.
    from topdown_agent.agent.tools._schema_validation import STRICT_CANDIDATES

    return frozenset(STRICT_CANDIDATES)


_NON_ANTHROPIC_TOOL_KEYS = ("strict", "input_examples", "defer_loading")


def _tool_metadata(tool: Mapping[str, Any] | BaseTool) -> Mapping[str, Any]:
    if isinstance(tool, BaseTool):
        return tool.metadata if isinstance(tool.metadata, Mapping) else {}
    return tool


def _tool_input_examples(tool: Mapping[str, Any] | BaseTool) -> list[dict[str, Any]]:
    raw = _tool_metadata(tool).get("input_examples")
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and raw:
        return [copy.deepcopy(dict(ex)) for ex in raw if isinstance(ex, Mapping)]
    return []


def _with_description_example(desc: object, examples: list[dict[str, Any]]) -> str:
    base = str(desc or "")
    if not examples:
        return base
    line = f"Example: {json.dumps(examples[0], ensure_ascii=False)}"
    return f"{base}\n{line}" if base else line


def _prepare_anthropic_tool(
    tool: dict[str, Any] | BaseTool,
    record: ModelRecord,
    *,
    use_strict: bool,
    strict_names: frozenset[str],
) -> dict[str, Any]:
    entry = dict(convert_to_anthropic_tool(tool))
    entry.setdefault("description", "")
    entry.pop("strict", None)
    if use_strict and entry.get("name") in strict_names:
        entry["strict"] = True
    examples = _tool_input_examples(tool)
    if record.capabilities.input_examples and examples:
        entry["input_examples"] = examples
    else:
        entry.pop("input_examples", None)
        entry["description"] = _with_description_example(entry.get("description"), examples)
    defer = _tool_metadata(tool).get("defer_loading")
    if record.capabilities.defer_loading and isinstance(defer, bool):
        entry["defer_loading"] = defer
    else:
        entry.pop("defer_loading", None)
    return entry


def _prepare_openai_tool(tool: dict[str, Any] | BaseTool) -> dict[str, Any]:
    entry = copy.deepcopy(convert_to_openai_tool(tool))
    fn = entry.get("function")
    examples = _tool_input_examples(tool) or (_tool_input_examples(fn) if isinstance(fn, Mapping) else [])
    for key in _NON_ANTHROPIC_TOOL_KEYS:
        entry.pop(key, None)
        if isinstance(fn, dict):
            fn.pop(key, None)
    if examples and isinstance(fn, dict):
        fn["description"] = _with_description_example(fn.get("description"), examples)
    return entry


def _prepare_tools(
    record: ModelRecord, tools: Sequence[dict[str, Any] | BaseTool], *, strict: bool | None = None,
) -> list[dict[str, Any]]:
    if record.protocol == "anthropic":
        use_strict = record.capabilities.strict_tools if strict is None else strict
        strict_names = _strict_candidates() if use_strict else frozenset()
        prepared = [
            _prepare_anthropic_tool(t, record, use_strict=use_strict, strict_names=strict_names) for t in tools
        ]
        if prepared and all(entry.get("defer_loading") is True for entry in prepared):
            raise ValueError("Anthropic requires at least one non-deferred tool when defer_loading is enabled")
        return prepared
    return [_prepare_openai_tool(t) for t in tools]


def output_token_cap_kwargs(protocol: Protocol, max_tokens: int) -> dict[str, int]:
    """Return the per-call keyword argument that caps output tokens for ``protocol``."""
    if protocol == "gemini":
        return {"max_output_tokens": max_tokens}
    return {"max_tokens": max_tokens}


def tool_bind_options(record: ModelRecord) -> dict[str, Any]:
    """Keyword arguments passed to ``bind_tools`` for ``record``."""
    if record.protocol == "gemini":
        return {}
    return {"parallel_tool_calls": record.capabilities.parallel_tool_calls}


def has_strict_tools(model: Any) -> bool:
    """Whether ``model`` has any bound tool carrying ``strict=True``."""
    cur = model
    while cur is not None:
        kwargs = getattr(cur, "kwargs", None)
        if isinstance(kwargs, Mapping) and "tools" in kwargs:
            tools = kwargs["tools"]
            return isinstance(tools, Sequence) and any(
                isinstance(t, Mapping) and t.get("strict") is True for t in tools
            )
        cur = getattr(cur, "bound", None)
    return False


def bind_request_timeout(bound: Runnable, record: ModelRecord) -> Runnable:
    """Attach the per-request httpx timeout after tool binding (L10 F15)."""
    return bound.bind(timeout=http_timeout(record)) if record.protocol == "anthropic" else bound.bind()


def build_model(
    record: ModelRecord,
    *,
    api_key: str | None,
    thinking_off: bool = False,
) -> BaseChatModel:
    """Build an ephemeral chat model instance for ``record`` with an explicit in-memory ``api_key``."""
    return _build_from_key(record, api_key or _NO_KEY_PLACEHOLDER, thinking_off)


def get_model(
    role: Role,
    *,
    tools: Sequence[dict[str, Any] | BaseTool] | None = None,
    strict: bool | None = None,
    thinking_off: bool = False,
) -> Runnable:
    """A ready-to-call ``RunnableBinding`` for ``role`` under the active configuration.

    Tools are bound first and the per-request timeout second; the reverse order silently drops the
    timeout, so callers must not call ``bind_tools`` on the result (``bind`` is fine).
    ``strict`` defaults to ``capabilities.strict_tools`` and only applies to the anthropic protocol.
    ``thinking_off`` is for single calls with ``max_tokens <= 4096`` and no tools.

    Raises:
        ModelCallError: kind ``not_configured`` when the role has no record.
        topdown_agent.models.secrets.SecretError: The key reference no longer resolves.
        ValueError: Every bound tool is marked ``defer_loading=True`` on an Anthropic model.
    """
    record = model_record(role)
    instance = _active.instances.get((role, thinking_off))
    if instance is None:
        instance = _active.instances[(role, thinking_off)] = _build(record, thinking_off)
    bound: Runnable = instance
    if tools is not None:
        prepared = _prepare_tools(record, tools, strict=strict)
        bound = instance.bind_tools(prepared, **tool_bind_options(record))
    return bind_request_timeout(bound, record)


def cache_supported(message: AIMessage) -> bool:
    """Whether the provider reported cache reads (``input_token_details`` has a ``cache_read`` key)."""
    return read_usage(message).cache_supported is True
