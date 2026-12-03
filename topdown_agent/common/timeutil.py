"""Canonical UTC timestamp formatting for SQLite columns and state files."""
from __future__ import annotations

from datetime import UTC, datetime

_ISO_Z_FMT = "%Y-%m-%dT%H:%M:%S.%fZ"


def isoformat_z(dt: datetime | None = None) -> str:
    """Return a fixed-width UTC ISO-8601 string ending in ``Z``.

    Args:
        dt: Timezone-aware datetime to format. Uses current UTC time when ``None``.

    Returns:
        Fixed-width 27-character timestamp suitable for lexical sorting.

    Raises:
        ValueError: If ``dt`` is naive (lacks ``tzinfo`` or UTC offset).
    """
    if dt is None:
        dt = datetime.now(UTC)
    elif dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("dt must be timezone-aware")
    return dt.astimezone(UTC).strftime(_ISO_Z_FMT)


def utcnow() -> str:
    """Return the current UTC timestamp in canonical fixed-width ``Z`` format."""
    return isoformat_z()
