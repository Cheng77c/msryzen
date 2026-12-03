"""Stable hash for a hypothesis dict — shared by Hypothesize and Reflect.

Same input dict ⇒ same id so a hypothesis can be tracked across cycles.
"""
from __future__ import annotations

import hashlib
from typing import Any


def hypothesis_id(h: dict[str, Any]) -> str:
    if "_id" in h:
        return str(h["_id"])
    key = f"{h.get('knob')}|{h.get('expected_direction')}|{h.get('mechanism', '')[:40]}"
    return "h-" + hashlib.sha256(key.encode()).hexdigest()[:8]


__all__ = ["hypothesis_id"]
