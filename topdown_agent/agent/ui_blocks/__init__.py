"""Backend half of the `ui_block` channel (M10 design §5).

The frontend has a **pre-approved component catalogue**
(`agent-chat-ui/src/components/thread/shell/blocks/catalog.ts`): the agent may
name a component from it and hand it data, but may never ship frontend code.
`catalog.json` next to this file is this side's half of that contract — one
structured record per component (purpose, field meanings, a minimal valid
example, the full JSON Schema).

**One file, three readers**: the tool description is built from it, `describe`
answers out of it, and `show` validates against it. A component list written
somewhere else as well would drift from the one that actually validates, and
the drift would only surface as a fallback card in the user's browser.

Deliberately *not* here: anything that reads the frontend catalogue. The two
sides are transcribed independently and compared by the cross-end contract test
(`blocks/contract.test.ts`); generating one from the other would make the test
compare a value with itself.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

_CATALOG_PATH = Path(__file__).with_name("catalog.json")


@lru_cache(maxsize=1)
def catalogue() -> dict[str, Any]:
    """The catalogue file, parsed once."""
    return json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))


def block_version() -> int:
    """The `data.block_version` the frontend is asked to accept."""
    return int(catalogue()["block_version"])


def entries() -> list[dict[str, Any]]:
    """Every component record, in catalogue order (which is reading order)."""
    return list(catalogue()["components"])


def component_ids() -> list[str]:
    return [entry["id"] for entry in entries()]


def entry_for(component: str) -> dict[str, Any] | None:
    for entry in entries():
        if entry["id"] == component:
            return entry
    return None


@lru_cache(maxsize=None)
def _validator(component: str) -> Draft202012Validator:
    entry = entry_for(component)
    if entry is None:
        raise KeyError(component)
    return Draft202012Validator(entry["schema"])


def validate_props(component: str, props: Any) -> list[dict[str, str]]:
    """Check `props` against the component's schema. `[]` means it is valid.

    Each failure says **where** (a JSON pointer), **what is wrong** and **what
    was expected** — the three things the agent needs to fix the call without
    guessing. The frontend validates too, but its verdict is a card in the
    browser: it never travels back to the agent
    (`blocks/renderBlock.tsx` renders the fallback and stops there).
    """
    if not isinstance(props, dict):
        return [{
            "path": "/",
            "reason": f"props must be an object, got {type(props).__name__}",
            "expected": "object",
        }]
    failures = []
    for err in sorted(_validator(component).iter_errors(props), key=lambda e: list(e.path)):
        pointer = "/" + "/".join(str(part) for part in err.path)
        failures.append({
            "path": pointer,
            "reason": err.message,
            "expected": f"{err.validator}: {json.dumps(err.validator_value, ensure_ascii=False)}",
        })
    return failures


def catalogue_lines() -> str:
    """`id — purpose`, one per line, for the tool description.

    Built from the catalogue rather than typed into the description, because a
    hand-kept copy is a second list that nothing validates against.
    """
    return "\n".join(f"- {e['id']}: {e['purpose']}" for e in entries())
