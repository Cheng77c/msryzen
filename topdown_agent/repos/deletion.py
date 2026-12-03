"""Bookkeeping writes for session deletion and cleanup."""
from __future__ import annotations

import json

from topdown_agent.db.connection import WriteTx


async def enqueue(
    db: WriteTx, thread_id: str, target_root: str, target_rel: str, root_kind: str, now: str,
) -> None:
    """Queue a cleanup path before its session inventory is deleted."""
    await db.execute(
        "INSERT OR IGNORE INTO cleanup_queue "
        "(thread_id, target_root_id, target_rel, root_kind, attempts, created_at) "
        "VALUES (?, ?, ?, ?, 0, ?)",
        (thread_id, target_root, target_rel, root_kind, now),
    )


async def mark_rows_deleted(db: WriteTx, thread_id: str, now: str) -> None:
    """Advance the stage and record the tombstone in the session inventory transaction."""
    await db.execute(
        "UPDATE pending_deletions SET stage = 'db_deleted', last_error = NULL WHERE thread_id = ?",
        (thread_id,),
    )
    await db.execute(
        "INSERT OR REPLACE INTO deleted_threads (thread_id, deleted_at) VALUES (?, ?)", (thread_id, now),
    )


async def mark_pending(db: WriteTx, thread_id: str, now: str) -> bool:
    """Write the stopping marker and report whether it was new."""
    cur = await db.execute(
        "INSERT OR IGNORE INTO pending_deletions (thread_id, stage, started_at) VALUES (?, 'stopping', ?)",
        (thread_id, now))
    return cur.rowcount == 1


async def set_error(db: WriteTx, thread_id: str, error: str | None) -> None:
    """Record the latest error on a pending deletion."""
    await db.execute("UPDATE pending_deletions SET last_error = ? WHERE thread_id = ?",
                     (error, thread_id))


async def clear_pending(db: WriteTx, thread_id: str) -> None:
    """Remove a pending marker and all of its queued paths."""
    await db.execute("DELETE FROM pending_deletions WHERE thread_id = ?", (thread_id,))
    await db.execute("DELETE FROM cleanup_queue WHERE thread_id = ?", (thread_id,))


async def save_undo(db: WriteTx, thread_id: str, undo: dict) -> None:
    """Persist the stop-phase actions needed to undo a refusal."""
    await db.execute("UPDATE pending_deletions SET undo_json = ? WHERE thread_id = ?",
                     (json.dumps(undo), thread_id))


async def save_refused(db: WriteTx, thread_id: str, refused: list[dict]) -> None:
    """Record the paths left after a completed deletion."""
    await db.execute("UPDATE deleted_threads SET refused_json = ? WHERE thread_id = ?",
                     (json.dumps(refused), thread_id))


async def queue_done(db: WriteTx, row_id: int) -> None:
    """Remove an entry whose cleanup succeeded."""
    await db.execute("DELETE FROM cleanup_queue WHERE id = ?", (row_id,))


async def queue_failed(db: WriteTx, row_id: int, error: str) -> None:
    """Increment the cleanup attempt count and store its latest error."""
    await db.execute(
        "UPDATE cleanup_queue SET attempts = attempts + 1, last_error = ? WHERE id = ?",
        (error[:500], row_id))


async def complete(db: WriteTx, thread_id: str) -> None:
    """Remove the pending marker and queue entries that need no refusal record."""
    await db.execute("DELETE FROM pending_deletions WHERE thread_id = ?", (thread_id,))
    await db.execute(
        "DELETE FROM cleanup_queue WHERE thread_id = ? "
        "AND (last_error IS NULL OR (last_error NOT LIKE 'REFUSED%' AND last_error NOT LIKE 'GAVE UP%'))",
        (thread_id,),
    )
