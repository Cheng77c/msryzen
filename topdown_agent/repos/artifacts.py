"""Artifact version writes and source bindings."""
from __future__ import annotations

import os
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path

from topdown_agent.db.bootstrap import sqlite_uri_path
from topdown_agent.db.connection import WriteTx
from topdown_agent.path_bounds import is_link_or_junction, is_within, is_within_nofollow, str_within
from topdown_agent.repos.threads import locate, rel_under, root_join
from topdown_agent.workspace import WorkspaceNotSelectedError, layout

_MANAGED_DIRS = (layout.PRODUCT_DIR,)


async def snapshot_relative_path(db: WriteTx, thread_id: str, path: str) -> str:
    """``path`` relative to the thread's workspace root (where snapshots live)."""
    async with db.execute(
        "SELECT r.abs_path FROM threads t JOIN roots r ON r.root_id = t.workspace_root_id "
        "WHERE t.thread_id = ?", (thread_id,),
    ) as cur:
        row = await cur.fetchone()
    if row is None:
        raise WorkspaceNotSelectedError(f"conversation {thread_id!r} has no workspace")
    rel = rel_under(row[0], path)
    if rel is None:
        raise ValueError(f"artifact snapshot {path} is not inside the workspace {row[0]}")
    return rel


async def source_key(db: WriteTx, thread_id: str, source: str | None,
                      reals: Mapping[str, str]) -> tuple[str | None, str | None]:
    """Resolve the optional source using the transaction that records the artifact."""
    return await locate(db, thread_id, source, reals) if source else (None, None)


async def insert_version(db: WriteTx, values: tuple) -> None:
    """Insert a prepared artifact version row on the existing write handle."""
    await db.execute(
        """
        INSERT INTO artifacts (
            artifact_id, version, thread_id, title, kind, mime, snapshot_rel, sha256, bytes,
            created_at, provenance, source_root_id, source_rel, source_state
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        values,
    )


async def claim_binding(
    db: WriteTx, artifact_id: str, *, thread_id: str, source: tuple[str | None, str | None]
) -> None:
    """At most one artifact may hold a binding on a given workspace file.

    Two artifacts bound to one path would take turns overwriting it, each
    seeing the other's content as an outside edit. The path goes to the
    newcomer; the previous bound holder drops to 'none' while keeping its
    source coordinates as provenance.
    """
    if not source[0] or source[1] is None:
        return
    await db.execute(
        "UPDATE artifacts SET source_state = 'none' "
        "WHERE thread_id = ? AND source_root_id = ? AND source_rel = ? "
        "AND artifact_id <> ? AND source_state = 'bound'",
        (thread_id, *source, artifact_id),
    )


async def bind_source(db: WriteTx, artifact_id: str, thread_id: str, source: tuple[str, str]) -> None:
    """Reassign the source and update every version on the same write handle."""
    await claim_binding(db, artifact_id, thread_id=thread_id, source=source)
    await db.execute(
        "UPDATE artifacts SET source_root_id = ?, source_rel = ?, source_state = 'bound' "
        "WHERE artifact_id = ?",
        (*source, artifact_id),
    )


async def delete_versions_after(db: WriteTx, artifact_id: str, version: int) -> int:
    """Remove versions after the supplied version and report the number removed."""
    cursor = await db.execute(
        "DELETE FROM artifacts WHERE artifact_id = ? AND version > ?",
        (artifact_id, version),
    )
    return cursor.rowcount


def bound_source_sync(
    artifact_id: str,
    *,
    thread_id: str | None = None,
    database: Path | None = None,
) -> Path | None:
    """Look up an artifact's bound workspace source path using a read-only SQLite connection."""
    from topdown_agent.runtime.state_db import studio_db_path

    db_path = sqlite_uri_path(Path(database if database is not None else studio_db_path()).resolve())
    with closing(sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True, timeout=2)) as connection:
        row = connection.execute(
            "SELECT a.thread_id, a.source_state, r.abs_path, a.source_rel "
            "FROM artifacts a LEFT JOIN roots r ON r.root_id = a.source_root_id "
            "WHERE a.artifact_id = ? ORDER BY a.version DESC LIMIT 1",
            (artifact_id,),
        ).fetchone()
    if row is None:
        return None
    row_thread_id, state, source_abs, source_rel = row
    if thread_id and row_thread_id != thread_id:
        return None
    if state != "bound" or source_abs is None or source_rel is None:
        return None
    return Path(root_join(str(source_abs), str(source_rel)))


def has_symlink_component(workspace_root: str | Path, target: str | Path) -> bool:
    """Return True if ``target`` or any component at or below ``workspace_root`` is a symlink."""
    if is_link_or_junction(target):
        return True
    raw = Path(os.path.abspath(target))
    for base in (Path(os.path.abspath(workspace_root)), Path(workspace_root).resolve()):
        if not str_within(str(base), str(raw)):
            continue
        cur = base
        for part in raw.parts[len(base.parts):]:
            cur = cur / part
            if is_link_or_junction(cur):
                return True
        return False
    return False


def validate_writeback_target(
    workspace_root: str | Path, target: str | Path
) -> tuple[str | None, Path | None]:
    """Ensure a write-back target is a non-symlink path strictly outside managed dirs."""
    if has_symlink_component(workspace_root, target):
        return "symlink", None
    if not is_within_nofollow(workspace_root, target):
        return "outside", None
    try:
        root = Path(workspace_root).resolve()
        resolved = Path(target).resolve()
    except (OSError, RuntimeError, ValueError):
        return "outside", None
    if not is_within(root, resolved):
        return "outside", None
    if any(is_within(root / rel, resolved) for rel in _MANAGED_DIRS):
        return "outside", None
    return None, resolved
