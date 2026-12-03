"""Read provider usage from live messages and checkpoint message dictionaries."""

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


def _count(value: object) -> int | float:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float) and isfinite(value):
        return value
    return 0


def read_usage(msg: AIMessage | dict) -> Usage:
    """Return the raw numeric counts from a live AI message or replay dict.

    Missing, nonnumeric, boolean, and non-finite values count as zero. Finite
    values retain their sign and precision for each caller's accounting rules.
    """
    metadata = msg.get("usage_metadata") if isinstance(msg, dict) else getattr(msg, "usage_metadata", None)
    if not isinstance(metadata, dict):
        return Usage()
    details = metadata.get("input_token_details")
    if not isinstance(details, dict):
        return Usage(
            input_tokens=_count(metadata.get("input_tokens")),
            output_tokens=_count(metadata.get("output_tokens")),
            cache_supported=False,
        )
    return Usage(
        input_tokens=_count(metadata.get("input_tokens")),
        output_tokens=_count(metadata.get("output_tokens")),
        cache_read_tokens=_count(details.get("cache_read")),
        cache_write_tokens=_count(details.get("cache_creation")),
        cache_supported="cache_read" in details,
    )
