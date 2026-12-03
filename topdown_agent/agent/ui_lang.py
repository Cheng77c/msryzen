"""The interface language the frontend sends with every run.

The chat UI puts its current language into ``configurable.ui_lang`` (``"zh"``
or ``"en"``). Anything else — including a run started without it (scripts,
older frontends) — reads as ``None``, and callers keep their old behaviour.
"""
from __future__ import annotations

from typing import Any, Literal

UiLang = Literal["zh", "en"]


def ui_lang_from_config(config: Any) -> UiLang | None:
    if not isinstance(config, dict):
        return None
    value = (config.get("configurable") or {}).get("ui_lang")
    return value if value in ("zh", "en") else None
