"""Re-export friendly model error rendering alongside provider Retry-After parsing."""
from __future__ import annotations

from topdown_agent.models.user_error import friendly_llm_error

__all__ = ["friendly_llm_error", "retry_after_seconds"]


def retry_after_seconds(exc: BaseException) -> float | None:
    """The wait the provider asked for (`Retry-After`), in seconds, if any.

    A local proxy in quota cooldown (cai2019: an hour) says so in the header;
    without it the goal backed off on a fixed doubling schedule, spent three
    turns retrying into the cooldown and then overshot its end by 25 minutes.
    """
    import time as _time
    from email.utils import parsedate_to_datetime

    headers = getattr(exc, "headers", None) or getattr(
        getattr(exc, "response", None), "headers", None)
    if not headers:
        return None
    try:
        raw = headers.get("retry-after") or headers.get("Retry-After")
    except AttributeError:
        return None
    if not raw:
        return None
    raw = str(raw).strip()
    try:
        seconds = float(raw)
    except ValueError:
        try:
            seconds = parsedate_to_datetime(raw).timestamp() - _time.time()
        except (TypeError, ValueError):
            return None
    return seconds if seconds > 0 else None
