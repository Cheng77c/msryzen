"""Read provider usage from live messages and checkpoint message dictionaries."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite

from langchain_core.messages import AIMessage


@dataclass(frozen=True, slots=True)
class Usage:
    """Numeric usage as reported by the provider, before caller-specific bounds."""

    input_tokens: int | float = 0
    output_tokens: int | float = 0
    cache_read_tokens: int | float = 0
    cache_write_tokens: int | float = 0
    cache_supported: bool | None = None
    cache_exclusive: bool = False


def _as_dict(value: object) -> dict[str, object] | None:
    return value if isinstance(value, dict) else None


def _finite_number(value: object) -> int | float | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float) and isfinite(value):
        return value
    return None


def _first_count(*candidates: tuple[Mapping[str, object] | None, str]) -> int | float:
    for mapping, key in candidates:
        if mapping is None or key not in mapping:
            continue
        val = _finite_number(mapping[key])
        if val is not None:
            return val
    return 0


def _has_non_null(mapping: Mapping[str, object] | None, *keys: str) -> bool:
    return mapping is not None and any(mapping.get(key) is not None for key in keys)


def _has_cache_signal(
    details: Mapping[str, object] | None,
    token_usage: Mapping[str, object] | None,
    prompt_details: Mapping[str, object] | None,
    raw_usage: Mapping[str, object] | None,
) -> bool:
    if details is not None and ("cache_read" in details or "cache_creation" in details):
        return True
    if _has_non_null(prompt_details, "cached_tokens"):
        return True
    if _has_non_null(token_usage, "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"):
        return True
    return _has_non_null(raw_usage, "cache_read_input_tokens", "cache_creation_input_tokens")


def effective_input_tokens(usage: Usage) -> int | float:
    """Return non-negative cache-inclusive input tokens for a single usage record."""
    tokens = max(0, usage.input_tokens)
    cache = max(0, usage.cache_read_tokens) + max(0, usage.cache_write_tokens)
    if usage.cache_exclusive:
        return tokens + cache
    return tokens if tokens >= cache else tokens + cache


def read_usage(msg: AIMessage | dict) -> Usage:
    """Return raw numeric counts from a live AI message or replay dict.

    Reads LangChain ``usage_metadata`` first and falls back to provider-specific
    fields under ``response_metadata.token_usage`` and ``response_metadata.usage``.
    Missing, nonnumeric, boolean, and non-finite values count as zero. Finite
    values retain their sign and precision for each caller's accounting rules.
    """
    is_dict = isinstance(msg, dict)
    usage_meta = _as_dict(msg.get("usage_metadata") if is_dict else getattr(msg, "usage_metadata", None))
    resp_meta = _as_dict(msg.get("response_metadata") if is_dict else getattr(msg, "response_metadata", None))
    token_usage = _as_dict(resp_meta.get("token_usage")) if resp_meta is not None else None
    raw_usage = _as_dict(resp_meta.get("usage")) if resp_meta is not None else None
    if usage_meta is None and token_usage is None and raw_usage is None:
        return Usage()
    details = _as_dict(usage_meta.get("input_token_details")) if usage_meta is not None else None
    prompt_details = _as_dict(token_usage.get("prompt_tokens_details")) if token_usage is not None else None
    cache_exclusive = (
        usage_meta is None
        and token_usage is None
        and _has_non_null(raw_usage, "cache_read_input_tokens", "cache_creation_input_tokens")
    )
    return Usage(
        input_tokens=_first_count(
            (usage_meta, "input_tokens"),
            (token_usage, "prompt_tokens"),
            (raw_usage, "input_tokens"),
        ),
        output_tokens=_first_count(
            (usage_meta, "output_tokens"),
            (token_usage, "completion_tokens"),
            (raw_usage, "output_tokens"),
        ),
        cache_read_tokens=_first_count(
            (details, "cache_read"),
            (prompt_details, "cached_tokens"),
            (token_usage, "prompt_cache_hit_tokens"),
            (raw_usage, "cache_read_input_tokens"),
        ),
        cache_write_tokens=_first_count(
            (details, "cache_creation"),
            (raw_usage, "cache_creation_input_tokens"),
        ),
        cache_supported=_has_cache_signal(details, token_usage, prompt_details, raw_usage),
        cache_exclusive=cache_exclusive,
    )
