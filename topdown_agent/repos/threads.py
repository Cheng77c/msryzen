"""Thread, demo session, project, and root records on the shared state database."""
from __future__ import annotations

import asyncio
import ntpath
import os
import posixpath
import secrets
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

from topdown_agent.common.timeutil import isoformat_z
from topdown_agent.db.bootstrap import sqlite_uri_path
from topdown_agent.db.connection import ReadConn, WriteTx
from topdown_agent.workspace import WorkspaceNotSelectedError


@dataclass(frozen=True)
class ThreadRecord:
    """A thread and its registered workspace."""

    thread_id: str
    workspace_root: str
    created_at: str
    panel_type: str = "top-down"  # 'top-down' | 'bottom-up'


class DemoWorkspaceLimitError(Exception):
    """Raised when the configured demo workspace count ceiling is reached."""


def _is_win_path(path: str) -> bool:
    return (len(path) >= 2 and path[1] == ":" and path[0].isalpha()) or path.startswith("\\\\")


def _win_rel_under(root: str, path: str) -> str | None:
    r_parts = PureWindowsPath(ntpath.normpath(root.replace("/", "\\"))).parts
    p_parts = PureWindowsPath(ntpath.normpath(path.replace("/", "\\"))).parts
    if not r_parts or len(p_parts) < len(r_parts):
        return None
    if tuple(p.lower() for p in p_parts[:len(r_parts)]) != tuple(p.lower() for p in r_parts):
        return None
    return "/".join(p_parts[len(r_parts):])


def root_join(abs_path: str, rel: str) -> str:
    """The absolute path of ``rel`` under the root at ``abs_path`` (``rel`` '' is the root)."""
    if rel == "":
        return abs_path
    if _is_win_path(abs_path):
        return ntpath.normpath(ntpath.join(abs_path, rel.replace("/", "\\")))
    return posixpath.join(abs_path, rel)


def rel_under(root: str, path: str) -> str | None:
    """``path`` relative to ``root`` when it is the root or lies under it (both normalized)."""
    if not root or not path:
        return None
    if _is_win_path(root) or _is_win_path(path):
        return _win_rel_under(root, path)
    if path == root:
        return ""
    prefix = root if root.endswith("/") else root + "/"
    return path[len(prefix):] if path.startswith(prefix) else None


def _deepest(roots: Sequence[tuple[str, str]], path: str) -> tuple[str, str] | None:
    best: tuple[str, str, int] | None = None
    for root_id, abs_path in roots:
        rel = rel_under(abs_path, path)
        if rel is not None and (best is None or len(abs_path) > best[2]):
            best = (root_id, rel, len(abs_path))
    return (best[0], best[1]) if best else None


async def _thread_roots(conn: ReadConn | WriteTx, thread_id: str) -> tuple[str, str, list[tuple[str, str]]]:
    """``(workspace root id, workspace path, [(root_id, abs_path)] incl. its external roots)``."""
    async with conn.execute(
        "SELECT r.root_id, r.abs_path FROM threads t JOIN roots r ON r.root_id = t.workspace_root_id "
        "WHERE t.thread_id = ?", (thread_id,),
    ) as cur:
        ws = await cur.fetchone()
    if ws is None:
        raise WorkspaceNotSelectedError(
            f"conversation {thread_id!r} has no workspace; select one before storing files for it")
    async with conn.execute(
        "SELECT root_id, abs_path FROM roots WHERE kind = 'external' AND workspace_id = ?", (ws[0],),
    ) as cur:
        external = [(r[0], r[1]) for r in await cur.fetchall()]
    return ws[0], ws[1], [(ws[0], ws[1]), *external]


_REALPATH_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="realpaths")


def _realpath_or_self(path: str) -> str:
    try:
        return os.path.realpath(path)
    except (OSError, ValueError):       # a name the OS refuses (a NUL byte): compared as given
        return path


async def realpaths(paths: Iterable[str | None]) -> dict[str, str]:
    """``{path as compared: realpath}`` for the absolute paths among ``paths``.

    Read in one worker thread before the write transaction that stores them opens, so
    :func:`locate` does no file IO inside it (L8 §5.3). A relative path is the workspace's
    and is compared as joined to it.
    """
    wanted = sorted({os.path.normpath(p) for p in paths if p and os.path.isabs(p)})
    if not wanted:
        return {}
    # One worker, first in first out: concurrent writers (a step's shards) reach the database
    # in the order they asked, as they did before this read moved out of the transaction.
    resolved = await asyncio.get_running_loop().run_in_executor(
        _REALPATH_WORKER, lambda: [_realpath_or_self(p) for p in wanted])
    return dict(zip(wanted, resolved, strict=True))


async def _match(conn: ReadConn | WriteTx, thread_id: str, abs_path: str,
                 reals: Mapping[str, str]) -> tuple[str, str, str, tuple[str, str] | None]:
    """``(workspace root id, path as compared, realpath, deepest covering root or None)``."""
    ws_id, ws_path, roots = await _thread_roots(conn, thread_id)
    path = os.path.normpath(abs_path if os.path.isabs(abs_path) else os.path.join(ws_path, abs_path))
    hit = _deepest(roots, path)
    if hit is not None:
        return ws_id, path, path, hit
    if not os.path.isabs(abs_path):
        return ws_id, path, path, None
    if path not in reals:
        raise ValueError(f"{path} was not resolved before the write that stores it (realpaths)")
    real = reals[path]
    return ws_id, path, real, _deepest(roots, real) if real != path else None


async def locate(tx: WriteTx, thread_id: str, abs_path: str,
                 reals: Mapping[str, str]) -> tuple[str, str]:
    """``(root_id, rel)`` for a path about to be stored for ``thread_id``.

    The deepest of the thread's workspace root and the external roots of that
    workspace that covers the path (compared as given, then after ``realpath``:
    ``reals``, which :func:`realpaths` read before ``tx`` began). When none does, the
    directory holding the path is registered as an external root (``origin='auto'``)
    in ``tx``, so it is rolled back with the caller's write.

    Raises:
        WorkspaceNotSelectedError: The thread has no workspace.
    """
    ws_id, _path, real, hit = await _match(tx, thread_id, abs_path, reals)
    if hit is not None:
        return hit
    parent = os.path.dirname(real)
    root_id = await register_external_root(tx, ws_id, parent, "auto")
    return root_id, rel_under(parent, real) or ""


async def register_workspace_root(tx: WriteTx, abs_path: str) -> str:
    """The root id of the workspace root at ``abs_path`` (already resolved), registering it once."""
    await tx.execute(
        "INSERT OR IGNORE INTO roots (root_id, kind, abs_path, workspace_id, origin, created_at) "
        "VALUES (?, 'workspace', ?, NULL, NULL, ?)",
        (f"w_{secrets.token_hex(6)}", abs_path, isoformat_z()),
    )
    async with tx.execute(
        "SELECT root_id FROM roots WHERE kind = 'workspace' AND abs_path = ?", (abs_path,),
    ) as cur:
        return (await cur.fetchone())[0]


async def register_external_root(tx: WriteTx, workspace_root_id: str, abs_path: str, origin: str) -> str:
    """The id of the external root ``abs_path`` of a workspace, registering it once.

    A directory the user adds (``origin='user'``) that was registered automatically
    before becomes a user root; a user root never turns back into an automatic one.
    """
    await tx.execute(
        "INSERT INTO roots (root_id, kind, abs_path, workspace_id, origin, created_at) "
        "VALUES (?, 'external', ?, ?, ?, ?) "
        "ON CONFLICT (kind, abs_path, workspace_id) DO UPDATE SET origin = 'user' "
        "WHERE excluded.origin = 'user'",
        (f"x_{secrets.token_hex(6)}", abs_path, workspace_root_id, origin, isoformat_z()),
    )
    async with tx.execute(
        "SELECT root_id FROM roots WHERE kind = 'external' AND abs_path = ? AND workspace_id = ?",
        (abs_path, workspace_root_id),
    ) as cur:
        return (await cur.fetchone())[0]


async def root_paths(conn: ReadConn | WriteTx, root_ids: Sequence[str | None]) -> dict[str, str]:
    """``{root_id: abs_path}`` for the given ids (None entries ignored)."""
    ids = sorted({r for r in root_ids if r})
    if not ids:
        return {}
    marks = ", ".join("?" for _ in ids)
    async with conn.execute(f"SELECT root_id, abs_path FROM roots WHERE root_id IN ({marks})", ids) as cur:
        return {r[0]: r[1] for r in await cur.fetchall()}


async def covering_keys(conn: ReadConn | WriteTx, abs_path: str,
                        reals: Mapping[str, str]) -> list[tuple[str, str]]:
    """Every ``(root_id, rel)`` naming ``abs_path`` under any root, for a lookup with no thread.

    Compared as given and after ``realpath`` (``reals``, which :func:`realpaths` read before
    ``conn`` was taken: no file IO under the lock, L8 §9.2); nothing is registered.
    """
    path = os.path.normpath(abs_path)
    real = reals.get(path, path)
    keys: list[tuple[str, str]] = []
    async with conn.execute("SELECT root_id, abs_path FROM roots") as cur:
        roots = [(r[0], r[1]) for r in await cur.fetchall()]
    for candidate in dict.fromkeys((path, real)):
        for root_id, root_abs in roots:
            rel = rel_under(root_abs, candidate)
            if rel is not None:
                keys.append((root_id, rel))
    return list(dict.fromkeys(keys))


def key_filter(root_col: str, rel_col: str, keys: Sequence[tuple[str, str]]) -> tuple[str, list[str]]:
    """``(SQL condition, params)`` matching any of ``keys`` on the two columns (never true for none)."""
    if not keys:
        return "0", []
    cond = " OR ".join(f"({root_col} = ? AND {rel_col} = ?)" for _ in keys)
    return f"({cond})", [v for key in keys for v in key]


async def set_workspace(tx: WriteTx, thread_id: str, resolved: str, now: str) -> ThreadRecord | None:
    """Bind the thread to a resolved workspace while preserving its panel preference."""
    root_id = await register_workspace_root(tx, resolved)
    await tx.execute(
        "INSERT INTO threads (thread_id, workspace_root_id, created_at) VALUES (?, ?, ?) "
        "ON CONFLICT(thread_id) DO UPDATE SET "
        "  workspace_root_id = excluded.workspace_root_id, created_at = excluded.created_at",
        (thread_id, root_id, now),
    )
    return await get_thread(tx, thread_id)


async def mark_demo(tx: WriteTx, thread_id: str, resolved: str) -> None:
    """Record the thread's resolved workspace as a managed demo workspace."""
    root_id = await register_workspace_root(tx, resolved)
    await tx.execute(
        "INSERT INTO demo_sessions (thread_id, workspace_root_id) VALUES (?, ?)",
        (thread_id, root_id),
    )


async def is_demo(conn: ReadConn, thread_id: str) -> bool:
    """Whether the thread has a demo registration."""
    sql = "SELECT 1 FROM demo_sessions WHERE thread_id = ?"
    async with conn.execute(sql, (thread_id,)) as cur:
        return await cur.fetchone() is not None


async def demo_threads(conn: ReadConn) -> list[str]:
    """List the threads registered as demos."""
    async with conn.execute("SELECT thread_id FROM demo_sessions") as cur:
        return [row[0] for row in await cur.fetchall()]


async def set_panel_type(tx: WriteTx, thread_id: str, panel_type: str) -> ThreadRecord | None:
    """Set the panel preference, raising WorkspaceNotSelectedError if the thread has no workspace."""
    cur = await tx.execute(
        "UPDATE threads SET panel_type = ? WHERE thread_id = ?", (panel_type, thread_id))
    if cur.rowcount == 0:
        raise WorkspaceNotSelectedError(f"conversation {thread_id!r} has no workspace; select one first")
    return await get_thread(tx, thread_id)


async def data_roots(conn: ReadConn, thread_id: str) -> list[str]:
    """List the external roots the user added to the thread's workspace."""
    async with conn.execute(
        "SELECT r.abs_path FROM threads t JOIN roots r ON r.workspace_id = t.workspace_root_id "
        "WHERE t.thread_id = ? AND r.kind = 'external' AND r.origin = 'user' ORDER BY r.abs_path",
        (thread_id,),
    ) as cur:
        return [row[0] for row in await cur.fetchall()]


async def add_data_roots(tx: WriteTx, thread_id: str, directories: Sequence[str]) -> None:
    """Register resolved directories for an existing workspace."""
    ws_id, _ws_path, _roots = await _thread_roots(tx, thread_id)
    for directory in directories:
        await register_external_root(tx, ws_id, directory, "user")


async def add_project(tx: WriteTx, resolved: str) -> sqlite3.Row | None:
    """Register a resolved project folder and return its persisted timestamp."""
    root_id = await register_workspace_root(tx, resolved)
    await tx.execute(
        "INSERT OR IGNORE INTO projects (root_id, added_at) VALUES (?, ?)",
        (root_id, isoformat_z()),
    )
    async with tx.execute("SELECT added_at FROM projects WHERE root_id = ?", (root_id,)) as cur:
        return await cur.fetchone()


async def remove_project(tx: WriteTx, path: str) -> None:
    """Remove the project registration while retaining its root and threads."""
    await tx.execute(
        "DELETE FROM projects WHERE root_id IN "
        "(SELECT root_id FROM roots WHERE kind = 'workspace' AND abs_path = ?)", (path,))


async def get_thread(conn: ReadConn | WriteTx, thread_id: str) -> ThreadRecord | None:
    """Find a registered thread and resolve its workspace root."""
    async with conn.execute(
        "SELECT t.thread_id, r.abs_path, t.created_at, t.panel_type "
        "FROM threads t JOIN roots r ON r.root_id = t.workspace_root_id WHERE t.thread_id = ?",
        (thread_id,),
    ) as cur:
        row = await cur.fetchone()
    if row is None:
        return None
    return ThreadRecord(thread_id=row[0], workspace_root=row[1], created_at=row[2], panel_type=row[3])


async def claim_rows(conn: ReadConn | WriteTx, thread_id: str) -> tuple[Any, dict[str, str], list[dict[str, str]]]:
    """What a demo claim's check sees: ``(the thread's record, every workspace, the projects)``."""
    registrations = [{"path": p["path"]} for p in await projects(conn)]
    return await get_thread(conn, thread_id), await workspaces(conn), registrations


async def demo_refused(conn: ReadConn | WriteTx, thread_id: str, resolved: str, existing: ThreadRecord | None,
                        mark_demo: bool, max_demo_workspaces: int | None) -> bool:
    """A demo claim of another folder than the thread's demo one, or of a thread that is not
    a demo; raises :class:`DemoWorkspaceLimitError` when a new one would pass the ceiling."""
    if not mark_demo:
        return False
    async with conn.execute(
        "SELECT r.abs_path FROM demo_sessions d JOIN roots r ON r.root_id = d.workspace_root_id "
        "WHERE d.thread_id = ?", (thread_id,),
    ) as cursor:
        demo = await cursor.fetchone()
    if (demo and demo[0] != resolved) or (existing and not demo):
        return True
    if demo is None and max_demo_workspaces is not None:
        async with conn.execute("SELECT COUNT(*) FROM demo_sessions") as cursor:
            count_row = await cursor.fetchone()
        if (count_row[0] if count_row else 0) >= max_demo_workspaces:
            raise DemoWorkspaceLimitError
    return False


async def register_claim(tx: WriteTx, thread_id: str, resolved: str, mark_demo: bool) -> ThreadRecord | None:
    """Register a validated workspace and its optional demo identity in one transaction."""
    root_id = await register_workspace_root(tx, resolved)
    await tx.execute(
        "INSERT INTO threads (thread_id, workspace_root_id, created_at) VALUES (?, ?, ?) "
        "ON CONFLICT(thread_id) DO UPDATE SET workspace_root_id = excluded.workspace_root_id, "
        "created_at = excluded.created_at", (thread_id, root_id, isoformat_z()),
    )
    if mark_demo:
        await tx.execute(
            "INSERT OR IGNORE INTO demo_sessions (thread_id, workspace_root_id) VALUES (?, ?)",
            (thread_id, root_id),
        )
    return await get_thread(tx, thread_id)


async def workspaces(conn: ReadConn | WriteTx) -> dict[str, str]:
    """List the workspace path of every configured thread."""
    async with conn.execute(
        "SELECT t.thread_id, r.abs_path FROM threads t JOIN roots r ON r.root_id = t.workspace_root_id"
    ) as cur:
        return {r[0]: r[1] for r in await cur.fetchall()}


async def projects(conn: ReadConn | WriteTx) -> list[dict[str, str]]:
    """List registered project folders in registration order."""
    async with conn.execute(
        "SELECT r.abs_path, p.added_at FROM projects p JOIN roots r ON r.root_id = p.root_id "
        "ORDER BY p.added_at"
    ) as cur:
        return [{"path": r[0], "added_at": r[1]} for r in await cur.fetchall()]


def find_demo_workspace(database: Path, condition: str, value: str) -> str | None:
    """Look up a demo workspace synchronously using a read-only SQLite connection.

    The caller supplies an internal SQL column expression and handles SQLite errors.
    """
    with closing(sqlite3.connect(f"{sqlite_uri_path(database).as_uri()}?mode=ro", uri=True, timeout=2)) as connection:
        row = connection.execute(
            "SELECT root.abs_path FROM demo_sessions AS demo "
            "JOIN threads ON threads.thread_id = demo.thread_id "
            "AND threads.workspace_root_id = demo.workspace_root_id "
            "JOIN roots AS root ON root.root_id = demo.workspace_root_id "
            f"WHERE {condition} = ?", (value,),
        ).fetchone()
    return str(row[0]) if row else None


def owns_run(database: Path, thread_id: str, run_id: str, *, sweep: bool = False) -> bool:
    """Check run ownership synchronously using a read-only SQLite connection."""
    if not database.is_file():
        return False
    table, column = ("sweep_runs", "run_id") if sweep else ("runs", "job_group_id")
    try:
        with closing(sqlite3.connect(
            f"{sqlite_uri_path(database).as_uri()}?mode=ro", uri=True, timeout=2,
        )) as connection:
            row = connection.execute(
                f"SELECT 1 FROM {table} WHERE {column} = ? AND thread_id = ?", (run_id, thread_id),
            ).fetchone()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc):
            return False
        raise
    return row is not None
