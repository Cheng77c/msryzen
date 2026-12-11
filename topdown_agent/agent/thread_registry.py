"""Rebuild langgraph dev's thread registry from checkpoints.db at startup (D143).

``langgraph dev`` (langgraph_runtime_inmem) keeps its thread registry — the
list behind ``GET /threads/{id}``, ``/threads/search`` and the 404 check in
``GET /threads/{id}/state`` — in ``GLOBAL_STORE``, a ``PersistentDict`` that a
daemon thread pickles to ``.langgraph_api/.langgraph_ops.pckl`` every 10 s
(``langgraph_runtime_inmem/_persistence.py``: ``_flush_interval = 10``). A
backend killed between two flushes comes back without the threads created or
updated in the last seconds: ``/state`` answers 404 (thread missing) or empty
values (thread present but its ``graph_id`` metadata, set when the run started,
was not flushed). The conversation itself is not lost — every checkpoint was
committed to checkpoints.db before the client was told the run succeeded.

So checkpoints.db is the durable record and the registry is a cache of it:
langgraph's lifespan runs ``start_pool()`` (loads the pickle) before it enters
our checkpointer factory, and the server serves nothing until the lifespan has
started, so ``generate_checkpointer`` calls ``rebuild_thread_registry`` to put
back every root thread the pickle is missing and to restore a missing
``graph_id`` / ``assistant_id`` (both are in each checkpoint's metadata).

Not recovered: a thread's user metadata (only ``graph_id`` / ``assistant_id``
are in checkpoint metadata), its ``values`` summary until its next run, and a
thread that never ran (no checkpoint to rebuild from). A thread deleted through
the API is not resurrected: the delete removes its checkpoints too.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import sys
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from topdown_agent.db.bootstrap import sqlite_uri_path
from topdown_agent.db.legacy_data import old_data_paths, read_legacy_database

logger = logging.getLogger(__name__)

#: 100-ns ticks between the UUID epoch (1582-10-15) and the Unix epoch.
_UUID_EPOCH_OFFSET = 0x01B21DD213814000
#: The thread metadata langgraph-api also writes into every checkpoint's metadata.
_THREAD_METADATA_KEYS = ("graph_id", "assistant_id")


def checkpoint_time(checkpoint_id: str) -> datetime:
    """When a checkpoint was written: langgraph ids are UUIDv6 (time-ordered)."""
    top = uuid.UUID(checkpoint_id).int >> 64
    ticks = ((top >> 32) << 28) | (((top >> 16) & 0xFFFF) << 12) | (top & 0x0FFF)
    return datetime.fromtimestamp((ticks - _UUID_EPOCH_OFFSET) / 1e7, timezone.utc)


def scan_checkpoints(db_path: str, skip: set[str]) -> list[dict[str, Any]]:
    """One entry per root thread in checkpoints.db whose id is not in ``skip``."""
    if not os.path.exists(db_path):
        return []
    conn = sqlite3.connect(f"{sqlite_uri_path(Path(db_path).resolve()).as_uri()}?mode=ro", uri=True, timeout=10)
    try:
        try:
            spans = conn.execute(
                "SELECT thread_id, MIN(checkpoint_id), MAX(checkpoint_id) "
                "FROM checkpoints WHERE checkpoint_ns = '' GROUP BY thread_id"
            ).fetchall()
        except sqlite3.OperationalError:  # a fresh file: setup() has not run yet
            return []
        found = []
        for thread_id, first, last in spans:
            if thread_id in skip:
                continue
            (raw,) = conn.execute(
                "SELECT metadata FROM checkpoints "
                "WHERE thread_id = ? AND checkpoint_ns = '' AND checkpoint_id = ?",
                (thread_id, last),
            ).fetchone()
            interrupted = conn.execute(
                "SELECT 1 FROM writes WHERE thread_id = ? AND checkpoint_ns = '' "
                "AND checkpoint_id = ? AND channel = '__interrupt__' LIMIT 1",
                (thread_id, last),
            ).fetchone() is not None
            try:
                meta = json.loads(raw) if raw else {}
            except (TypeError, ValueError):
                meta = {}
            found.append({
                "thread_id": thread_id,
                "created_at": checkpoint_time(first),
                "updated_at": checkpoint_time(last),
                "metadata": {k: meta[k] for k in _THREAD_METADATA_KEYS if meta.get(k)},
                "interrupted": interrupted,
            })
        return found
    finally:
        conn.close()


def reconcile(threads: list[dict[str, Any]], found: list[dict[str, Any]]) -> tuple[int, int]:
    """Add missing threads to the registry list; fill in a missing graph_id.

    Records are shaped like ``langgraph_runtime_inmem.ops.Threads.put`` makes
    them. Returns (added, repaired).
    """
    by_id = {str(t["thread_id"]): t for t in threads}
    added = repaired = 0
    for f in found:
        try:
            thread_id = uuid.UUID(f["thread_id"])
        except ValueError:
            continue  # the API only makes UUID thread ids
        existing = by_id.get(str(thread_id))
        if existing is None:
            threads.append({
                "thread_id": thread_id,
                "created_at": f["created_at"],
                "updated_at": f["updated_at"],
                "state_updated_at": f["updated_at"],
                "metadata": dict(f["metadata"]),
                "status": "interrupted" if f["interrupted"] else "idle",
                "config": {},
                "values": None,
                "interrupts": {},
            })
            added += 1
        elif not existing.get("metadata", {}).get("graph_id") and f["metadata"].get("graph_id"):
            metadata = existing.setdefault("metadata", {})
            for key, value in f["metadata"].items():
                metadata.setdefault(key, value)
            repaired += 1
    return added, repaired


def _current_thread_ids(path: Path, table: str) -> set[str]:
    if not path.is_file():
        return set()
    with closing(sqlite3.connect(f"{sqlite_uri_path(path.resolve()).as_uri()}?mode=ro", uri=True, timeout=10)) as conn:
        exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone()
        return {row[0] for row in conn.execute(f"SELECT DISTINCT thread_id FROM {table}")} if exists else set()


def _old_checkpoint_threads(path: Path) -> set[str]:
    if path.is_symlink() or not path.is_file():
        return set()
    try:
        with read_legacy_database(path) as conn:
            return {row[0] for row in conn.execute("SELECT DISTINCT thread_id FROM checkpoints")}
    except (OSError, sqlite3.Error) as exc:
        logger.warning("could not scan checkpoints in %s: %s", path.parent.name, type(exc).__name__)
        return set()


def _ghost_threads(state: Path, checkpoints: Path, registered: set[str]) -> set[str]:
    legacy = set().union(*(_old_checkpoint_threads(path / "checkpoints.db") for path in old_data_paths(state)))
    candidates = registered & legacy
    if not candidates:
        return set()
    try:
        current = _current_thread_ids(checkpoints, "checkpoints")
        current.update(_current_thread_ids(checkpoints.with_name("jobs.db"), "threads"))
    except sqlite3.Error:
        logger.warning("could not verify the current thread records", exc_info=True)
        return set()
    return candidates - current


async def rebuild_thread_registry(checkpoints_db: str, *, state: Path | None = None) -> None:
    """Reconcile langgraph dev's in-memory thread registry with checkpoints.db.

    A no-op outside the in-memory runtime (unit tests, the CLI, a server whose
    threads live in Postgres). When given the state root, drop registered
    threads that are present only in old checkpoint databases.
    """
    inmem = sys.modules.get("langgraph_runtime_inmem.database")
    registry = getattr(inmem, "GLOBAL_STORE", {})
    threads = registry.get("threads")
    if threads is None:
        return
    if state is not None and threads:
        registered = {str(t["thread_id"]) for t in threads}
        ghosts = await asyncio.to_thread(_ghost_threads, state, Path(checkpoints_db), registered)
        if ghosts:
            # LangGraph's periodic writer owns the registry file and its temporary path.
            threads[:] = [t for t in threads if str(t["thread_id"]) not in ghosts]
            logger.info("removed %d old-version threads from the registry", len(ghosts))
    complete = {str(t["thread_id"]) for t in threads if t.get("metadata", {}).get("graph_id")}
    found = await asyncio.to_thread(scan_checkpoints, checkpoints_db, complete)
    # Mutate on the event loop, like every langgraph op does.
    added, repaired = reconcile(threads, found)
    if added or repaired:
        logger.warning(
            "thread registry rebuilt from checkpoints.db: %d thread(s) restored, "
            "%d missing graph_id restored (registry flush lost them in a crash)",
            added, repaired,
        )
