"""Canonical panel type mapping for threads (OQ-2).

Default: 'top-down' (legacy behaviour). Threads created after the
dual-panel rollout should write `thread.metadata.panel_type` explicitly
on creation. Old threads read None → fall back to 'top-down' so existing
sessions keep rendering the same way.

The mapping is intentionally trivial — this module exists so the rule
lives in one place and tests can pin the behaviour.
"""
from __future__ import annotations

from typing import Literal

PanelType = Literal["top-down", "bottom-up"]

_VALID: frozenset[str] = frozenset({"top-down", "bottom-up"})
_DEFAULT: PanelType = "top-down"


def normalize(value: str | None) -> PanelType:
    """Return a valid PanelType, defaulting to top-down for None / invalid."""
    if value in _VALID:
        return value  # type: ignore[return-value]
    return _DEFAULT


def is_valid(value: str | None) -> bool:
    return value in _VALID


def default() -> PanelType:
    return _DEFAULT
