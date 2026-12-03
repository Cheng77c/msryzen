"""v1 ⇄ v2 normaliser for draft_dag snapshot JSON.

Spec: docs/design/bottom-up-multi-tab-x6.md §2.

v1 shape (post-mig 004, pre-tabs):
    {panel, steps, edges, selection, source, updated_at}

v2 shape (post-tabs):
    {schema_version: 2,
     active_tab_id: str,
     tabs: [{tab_id, title, origin, created_at, updated_at,
             steps, edges, positions, runs, selection}],
     source, updated_at}

Migration is *read-time only* — no DB job. v1 rows are rewritten as v2 on
the next user POST.
"""
from __future__ import annotations

import uuid
from typing import Any

from topdown_agent.runtime.models import _utcnow


def _make_tab_id() -> str:
    return f"tab_{uuid.uuid4().hex[:8]}"


def normalise_draft_dag(raw: dict | None) -> dict | None:
    """Return a v2 snapshot, upgrading a v1 row in place if needed.

    None passes through (no snapshot at all).
    """
    if raw is None:
        return None
    if raw.get("schema_version") == 2 and isinstance(raw.get("tabs"), list):
        return raw

    # Treat anything else as v1 — wrap as a single tab.
    now = raw.get("updated_at") or _utcnow()

    tab: dict[str, Any] = {
        "tab_id": _make_tab_id(),
        "title": "Untitled-1",
        "origin": "user",
        "created_at": now,
        "updated_at": now,
        "steps": list(raw.get("steps") or []),
        "edges": list(raw.get("edges") or []),
        "positions": {},
        "runs": [],
        "selection": list(raw.get("selection") or []),
    }

    return {
        "schema_version": 2,
        "active_tab_id": tab["tab_id"],
        "tabs": [tab],
        "source": raw.get("source", "user"),
        "updated_at": now,
    }


def make_v2_snapshot(
    *,
    tabs: list[dict],
    active_tab_id: str | None = None,
    source: str = "user",
) -> dict:
    """Helper for new v2 snapshots written by the API."""
    if not tabs:
        empty = make_empty_tab("Untitled-1")
        tabs = [empty]
    if active_tab_id is None or active_tab_id not in {t["tab_id"] for t in tabs}:
        active_tab_id = tabs[0]["tab_id"]
    return {
        "schema_version": 2,
        "active_tab_id": active_tab_id,
        "tabs": tabs,
        "source": source,
        "updated_at": _utcnow(),
    }


def make_empty_tab(title: str, *, origin: str = "user") -> dict:
    now = _utcnow()
    return {
        "tab_id": _make_tab_id(),
        "title": title,
        "origin": origin,
        "created_at": now,
        "updated_at": now,
        "steps": [],
        "edges": [],
        "positions": {},
        "runs": [],
        "selection": [],
    }


def make_tab(
    *,
    title: str,
    origin: str,
    steps: list[dict],
    edges: list[dict],
    positions: dict | None = None,
    selection: list[str] | None = None,
) -> dict:
    now = _utcnow()
    return {
        "tab_id": _make_tab_id(),
        "title": title,
        "origin": origin,
        "created_at": now,
        "updated_at": now,
        "steps": list(steps),
        "edges": list(edges),
        "positions": dict(positions or {}),
        "runs": [],
        "selection": list(selection or []),
    }


def append_tab(snapshot: dict, tab: dict, *, activate: bool = True) -> dict:
    """Return a new snapshot with `tab` appended (immutable-ish)."""
    next_tabs = [*snapshot["tabs"], tab]
    return {
        **snapshot,
        "tabs": next_tabs,
        "active_tab_id": tab["tab_id"] if activate else snapshot["active_tab_id"],
        "updated_at": _utcnow(),
    }


def flatten_to_v1(raw: dict | None, *, panel: str = "bottom-up") -> dict | None:
    """Project a v2 snapshot down to v1-flattened shape for legacy callers.

    v1 shape: {panel, steps, edges, selection, source, updated_at}

    During phased rollout (design §6.3), GET /dag-snapshots defaults to this
    shape so the unmodified `useDraftSync` hook keeps working. New clients
    opt into v2 via `?schema=v2`.
    """
    if raw is None:
        return None
    if raw.get("schema_version") != 2:
        # Already v1 (or close to it) — return as-is.
        return raw

    active_id = raw.get("active_tab_id")
    tabs = raw.get("tabs") or []
    active = next(
        (t for t in tabs if t.get("tab_id") == active_id),
        tabs[0] if tabs else None,
    )
    if active is None:
        return {
            "panel": panel,
            "steps": [],
            "edges": [],
            "selection": [],
            "source": raw.get("source", "user"),
            "updated_at": raw.get("updated_at"),
        }
    out: dict[str, Any] = {
        "panel": panel,
        "steps": list(active.get("steps") or []),
        "edges": list(active.get("edges") or []),
        "selection": list(active.get("selection") or []),
        "source": raw.get("source", "user"),
        "updated_at": raw.get("updated_at") or active.get("updated_at"),
    }
    return out
