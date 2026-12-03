"""Encoding of persisted JSON columns in the shared state database."""
from __future__ import annotations

import json
from typing import Any

from topdown_agent.common.jsonio import dumps


def dump_json(value: Any) -> str:
    """Encode a value with stable key order and ASCII escaping."""
    return dumps(value, ensure_ascii=True, sort_keys=True)


def load_json(payload: str | None, default: Any) -> Any:
    """Decode a stored value, using the default for an empty column."""
    if payload in (None, ""):
        return default
    return json.loads(payload)
