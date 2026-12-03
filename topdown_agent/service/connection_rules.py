"""Bottom-up DAG connection rules loaded from one cross-layer schema."""
from __future__ import annotations

import json
from pathlib import Path


_SCHEMA_PATH = (
    Path(__file__).resolve().parents[1] / "schemas" / "dag-connections.json"
)
_SCHEMA = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))

if _SCHEMA.get("schema_version") != 1:
    raise RuntimeError(
        f"unsupported DAG connection schema: {_SCHEMA.get('schema_version')!r}"
    )

BU_TOOLS: frozenset[str] = frozenset(_SCHEMA["bottom_up_tools"])
BU_CONNECTION_RULES: dict[str, frozenset[str]] = {
    source: frozenset(targets)
    for source, targets in _SCHEMA["rules"].items()
}


def is_connection_allowed(from_tool: str, to_tool: str) -> bool:
    """Whether one BU tool may directly feed another."""
    return to_tool in BU_CONNECTION_RULES.get(from_tool, frozenset())


def both_are_bu_tools(from_tool: str, to_tool: str) -> bool:
    """Whether the BU-only connection policy applies to both endpoints."""
    return from_tool in BU_TOOLS and to_tool in BU_TOOLS
