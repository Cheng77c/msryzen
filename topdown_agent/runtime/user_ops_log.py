"""Bounded per-thread user operations log."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from topdown_agent.repos import user_ops
from topdown_agent.runtime.models import _utcnow

if TYPE_CHECKING:
    from topdown_agent.runtime.store import JobStore


class UserOpsLog:
    """Per-thread bounded log of user (and agent) operations.

    Writes are cheap — one INSERT plus one bounded DELETE. Reads are a
    single ORDER BY ... LIMIT with the thread-scoped index.
    """

    def __init__(self, store: "JobStore") -> None:
        self._store = store

    async def record(
        self,
        thread_id: str | None,
        op: str,
        node_id: str | None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        """Append one op row for *thread_id*. No-op when thread_id is falsy.

        Anonymous operations (``thread_id in (None, "")``) are discarded: the
        agent context injection has no thread to hang them on, so persisting
        them only grows the table without any consumer.
        """
        if not thread_id:
            return
        payload = json.dumps(detail or {}, ensure_ascii=True, sort_keys=True)
        at = _utcnow()
        async with self._store.transaction() as db:
            await user_ops.record(db, thread_id, op, node_id, payload, at)

    async def recent(
        self, thread_id: str, limit: int = user_ops.TRIM_LIMIT,
    ) -> list[dict[str, Any]]:
        """Return newest-first op rows for *thread_id* (at most *limit*)."""
        if not thread_id:
            return []
        async with self._store.read() as db:
            rows = await user_ops.recent(db, thread_id, limit)
        out: list[dict[str, Any]] = []
        for row in rows:
            try:
                detail = json.loads(row["detail_json"]) if row["detail_json"] else {}
            except Exception:
                detail = {}
            out.append({
                "op": row["op"],
                "node_id": row["node_id"],
                "detail": detail,
                "at": row["at"],
            })
        return out


__all__ = ["UserOpsLog"]
