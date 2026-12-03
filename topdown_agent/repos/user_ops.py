"""Persistence of the bounded user operation log."""
from __future__ import annotations

from collections.abc import Iterable
from sqlite3 import Row

from topdown_agent.db.connection import ReadConn, WriteTx

TRIM_LIMIT = 50


async def record(db: WriteTx, thread_id: str, op: str, node_id: str | None, payload: str, at: str) -> None:
    """Append an operation and trim this thread's log in the same transaction."""
    await db.execute(
        "INSERT INTO recent_user_ops(thread_id, op, node_id, detail_json, at) "
        "VALUES (?, ?, ?, ?, ?)",
        (thread_id, op, node_id, payload, at),
    )
    # Trim to last 50 rows per thread. SQLite needs the subquery
    # materialised up-front since IN-subquery sees the live row set.
    await db.execute(
        """
        DELETE FROM recent_user_ops
        WHERE thread_id = ?
          AND id NOT IN (
            SELECT id FROM recent_user_ops
            WHERE thread_id = ?
            ORDER BY id DESC
            LIMIT ?
          )
        """,
        (thread_id, thread_id, TRIM_LIMIT),
    )


async def recent(db: ReadConn, thread_id: str, limit: int) -> Iterable[Row]:
    """Fetch the thread's most recent operations in descending insertion order."""
    cursor = await db.execute(
        "SELECT op, node_id, detail_json, at FROM recent_user_ops "
        "WHERE thread_id = ? ORDER BY id DESC LIMIT ?",
        (thread_id, int(limit)),
    )
    return await cursor.fetchall()
