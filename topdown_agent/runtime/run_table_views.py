"""Read-only projection views over ``runs`` for thread job listings."""
from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from topdown_agent.db.connection import ReadConn


def _parse_metadata(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _display_name(row: Mapping[str, Any], meta: dict[str, Any]) -> str:
    for key in ("name", "display_name", "input_display_name"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return str(row["tab_id"] or row["job_group_id"] or row["run_id"])


def _safe_label_text(value: str, *, fallback: str) -> str:
    """Strip filesystem directory prefixes from job label tokens."""
    tokens: list[str] = []
    for raw in value.split():
        if "/" in raw or "\\" in raw:
            base = raw.replace("\\", "/").strip("/").rsplit("/", 1)[-1]
            if base:
                tokens.append(base)
        else:
            tokens.append(raw)
    cleaned = " ".join(tokens).strip()
    return cleaned[:120] if cleaned else fallback


def _job_label(row: Mapping[str, Any], meta: dict[str, Any]) -> str:
    """Return a safe display label for a ``runs`` row."""
    for key in ("label", "name", "display_name", "input_display_name", "tool"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            return _safe_label_text(val, fallback=str(row["kind"] or row["run_id"]))
    raw_fallback = str(row["tab_id"] or row["job_group_id"] or row["kind"] or row["run_id"])
    return _safe_label_text(raw_fallback, fallback=str(row["kind"] or row["run_id"]))


async def list_thread_jobs(
    db: ReadConn, thread_id: str, *, request_id: str | None = None, limit: int = 20,
) -> list[dict[str, Any]]:
    """Return curated jobs for focus view: non-final jobs plus current request's finished jobs."""
    from topdown_agent.runtime.run_table import ACTIVE_STATES, RESUMABLE_STATES

    non_final_sql = ", ".join(f"'{state}'" for state in sorted(ACTIVE_STATES | RESUMABLE_STATES))
    scope_clause = (
        f"(state IN ({non_final_sql}) OR request_id = ?)" if request_id is not None
        else f"state IN ({non_final_sql})"
    )
    params: list[Any] = [thread_id, request_id, limit] if request_id is not None else [thread_id, limit]
    sql = (
        "SELECT run_id, kind, request_id, state, error_code, submitted_at, started_at, backgrounded_at, "
        f"finished_at, notify, metadata_json, tab_id, job_group_id FROM runs WHERE thread_id = ? AND {scope_clause} "
        f"ORDER BY CASE WHEN state IN ({non_final_sql}) THEN 0 ELSE 1 END ASC, "
        "COALESCE(finished_at, started_at, submitted_at) DESC, submitted_at DESC, rowid DESC LIMIT ?"
    )
    async with db.execute(sql, params) as cur:
        rows = await cur.fetchall()
    return [
        {
            "id": str(r["run_id"]),
            "kind": str(r["kind"]),
            "label": _job_label(r, _parse_metadata(r["metadata_json"])),
            "state": str(r["state"]),
            "request_id": r["request_id"],
            "will_wake": bool(r["notify"]),
            "submitted_at": r["submitted_at"],
            "started_at": r["started_at"],
            "backgrounded_at": r["backgrounded_at"],
            "ended_at": r["finished_at"],
            "error_code": r["error_code"],
        }
        for r in rows
    ]
