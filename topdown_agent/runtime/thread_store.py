"""ThreadStore facade for thread and workspace repositories."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from topdown_agent.common.timeutil import isoformat_z
from topdown_agent.db.bootstrap import ensure_open
from topdown_agent.db.connection import Database
from topdown_agent.repos import threads
from topdown_agent.repos.threads import (
    DemoWorkspaceLimitError as DemoWorkspaceLimitError,
)
from topdown_agent.repos.threads import (
    ThreadRecord as ThreadRecord,
)
from topdown_agent.repos.threads import (
    covering_keys as covering_keys,
)
from topdown_agent.repos.threads import (
    key_filter as key_filter,
)
from topdown_agent.repos.threads import (
    locate as locate,
)
from topdown_agent.repos.threads import (
    realpaths as realpaths,
)
from topdown_agent.repos.threads import (
    register_external_root as register_external_root,
)
from topdown_agent.repos.threads import (
    register_workspace_root as register_workspace_root,
)
from topdown_agent.repos.threads import (
    rel_under as rel_under,
)
from topdown_agent.repos.threads import (
    root_join as root_join,
)
from topdown_agent.repos.threads import (
    root_paths as root_paths,
)


class ThreadStoreError(Exception):
    """Base for ThreadStore errors."""


class WorkspaceAlreadySetError(ThreadStoreError):
    """Workspace for this thread is already configured and cannot change."""


class ThreadNotFoundError(ThreadStoreError):
    """Operation requires an existing thread (with a workspace) but none found."""


# Recheck a demo claim when registrations change during filesystem validation.
_CLAIM_ATTEMPTS = 3


def _resolved_dir(path: str) -> str:
    return str(Path(path).expanduser().resolve())


# ── the store ────────────────────────────────────────────────────────────────


async def _rows_unchanged(db: Database, thread_id: str, seen: Any) -> bool:
    """Whether the rows a demo claim was checked on are still those (read again, no write)."""
    async with db.read() as conn:
        return await threads.claim_rows(conn, thread_id) == seen


class ThreadStore:
    """Delegate thread operations on the Database shared with JobStore."""

    def __init__(self, database: Database) -> None:
        self._database = database
        self._claim_locks: dict[str, tuple[asyncio.Lock, int]] = {}

    @asynccontextmanager
    async def _claim_guard(self, thread_id: str) -> AsyncIterator[None]:
        entry = self._claim_locks.get(thread_id)
        lock = asyncio.Lock() if entry is None else entry[0]
        self._claim_locks[thread_id] = (lock, 1 if entry is None else entry[1] + 1)
        try:
            async with lock:
                yield
        finally:
            cur_lock, cur_waiters = self._claim_locks[thread_id]
            if cur_waiters <= 1:
                self._claim_locks.pop(thread_id, None)
            else:
                self._claim_locks[thread_id] = (cur_lock, cur_waiters - 1)

    @property
    def database(self) -> Database:
        """The state database this store reads and writes."""
        return self._database

    async def __aenter__(self) -> ThreadStore:
        await self.initialize()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def initialize(self) -> None:
        """Open the state database (bootstrap checks) if it is not open."""
        await ensure_open(self._database)

    async def close(self) -> None:
        """Close the shared state database connection."""
        await self._database.close()

    # ── Workspace ──────────────────────────────────────────────────────────

    async def set_workspace(self, thread_id: str, workspace_root: str) -> ThreadRecord:
        """Register the workspace of a thread, creating its row (L9 §3.1).

        The workspace becomes a root (``w_…``). A row that exists keeps its
        ``panel_type``; whether the workspace may still change is the caller's rule.
        """
        resolved = await asyncio.to_thread(_resolved_dir, workspace_root)
        now = isoformat_z()
        await ensure_open(self._database)
        async with self._database.write() as tx:
            record = await threads.set_workspace(tx, thread_id, resolved, now)
        assert record is not None
        return record

    async def claim_demo_workspace(
        self, thread_id: str, workspace_root: str, validate: Any, *, mark_demo: bool = False,
        max_demo_workspaces: int | None = None, cleanup: Any = None,
    ) -> ThreadRecord | None:
        """Check and register a demo workspace.

        ``validate(existing, workspaces, projects)`` may touch the file system, so it runs with
        no transaction open (L8 §5.3) on the rows read first; the write registers only when
        those rows are unchanged, and checks again otherwise. ``cleanup`` runs when nothing
        was registered.
        """
        resolved = await asyncio.to_thread(_resolved_dir, workspace_root)
        # Serialize concurrent claims for the same thread outside DB transactions (L8 §5.3).
        async with self._claim_guard(thread_id):
            return await self._claim_with_cleanup(
                thread_id, resolved, validate, mark_demo, max_demo_workspaces, cleanup,
            )

    async def _claim_with_cleanup(
        self, thread_id: str, resolved: str, validate: Any, mark_demo: bool,
        max_demo_workspaces: int | None, cleanup: Any,
    ) -> ThreadRecord | None:
        try:
            record = await self._claim(thread_id, resolved, validate, mark_demo, max_demo_workspaces)
        except BaseException:
            if cleanup is not None:
                await cleanup()
            raise
        if record is None and cleanup is not None:
            await cleanup()
        return record

    async def _claim(self, thread_id: str, resolved: str, validate: Any, mark_demo: bool,
                     max_demo_workspaces: int | None) -> ThreadRecord | None:
        await ensure_open(self._database)
        for _attempt in range(_CLAIM_ATTEMPTS):
            async with self._database.read() as conn:
                seen = await threads.claim_rows(conn, thread_id)
                refused = await threads.demo_refused(conn, thread_id, resolved, seen[0], mark_demo, max_demo_workspaces)
            if refused:
                return None
            if not await validate(*seen):
                if await _rows_unchanged(self._database, thread_id, seen):
                    return None
                continue        # another claim landed while this one checked: judge on its rows
            async with self._database.write() as tx:
                if await threads.claim_rows(tx, thread_id) != seen:
                    continue
                if await threads.demo_refused(tx, thread_id, resolved, seen[0], mark_demo, max_demo_workspaces):
                    return None
                return await threads.register_claim(tx, thread_id, resolved, mark_demo)
        raise ThreadStoreError(f"the workspaces kept changing while {thread_id}'s demo workspace was checked")

    async def get_thread(self, thread_id: str) -> ThreadRecord | None:
        """Return the thread record once it has a workspace."""
        await ensure_open(self._database)
        async with self._database.read() as conn:
            return await threads.get_thread(conn, thread_id)

    async def mark_demo(self, thread_id: str, workspace_root: str) -> None:
        """Record that ``thread_id``'s workspace at ``workspace_root`` is a managed demo workspace."""
        resolved = await asyncio.to_thread(_resolved_dir, workspace_root)
        await ensure_open(self._database)
        async with self._database.write() as tx:
            await threads.mark_demo(tx, thread_id, resolved)

    async def register_demo_workspace(self, thread_id: str, workspace_root: str) -> ThreadRecord:
        """Register a demo workspace thread and its demo marker in one transaction."""
        resolved = await asyncio.to_thread(_resolved_dir, workspace_root)
        await ensure_open(self._database)
        async with self._database.write() as tx:
            record = await threads.register_claim(tx, thread_id, resolved, mark_demo=True)
        assert record is not None
        return record

    async def is_demo(self, thread_id: str) -> bool:
        """Whether the thread has a demo registration."""
        await ensure_open(self._database)
        async with self._database.read() as conn:
            return await threads.is_demo(conn, thread_id)

    async def demo_threads(self) -> list[str]:
        """List the threads registered as demos."""
        await ensure_open(self._database)
        async with self._database.read() as conn:
            return await threads.demo_threads(conn)

    async def list_workspaces(self) -> dict[str, str]:
        """thread_id → workspace_root for every thread (sidebar grouping)."""
        await ensure_open(self._database)
        async with self._database.read() as conn:
            return await threads.workspaces(conn)

    async def set_panel_type(self, thread_id: str, panel_type: str) -> ThreadRecord:
        """Persist the UI panel preference of a thread that has a workspace.

        Raises:
            ValueError: Not 'top-down' or 'bottom-up'.
            WorkspaceNotSelectedError: The thread has no row yet (rows are created
                when a workspace is selected; nothing is written).
        """
        if panel_type not in ("top-down", "bottom-up"):
            raise ValueError(
                f"panel_type must be 'top-down' or 'bottom-up', got {panel_type!r}"
            )
        await ensure_open(self._database)
        async with self._database.write() as tx:
            record = await threads.set_panel_type(tx, thread_id, panel_type)
        assert record is not None
        return record

    # ── Data directories (external roots the user added, L9 §3.2) ─────────

    async def data_roots(self, thread_id: str) -> list[str]:
        """The directories the user added outside the thread's workspace (``origin='user'``)."""
        await ensure_open(self._database)
        async with self._database.read() as conn:
            return await threads.data_roots(conn, thread_id)

    async def add_data_roots(self, thread_id: str, directories: Sequence[str]) -> list[str]:
        """Register resolved ``directories`` as user data roots of the thread's workspace.

        Returns the thread's data roots afterwards. Raises ``WorkspaceNotSelectedError``
        when the thread has no workspace.
        """
        await ensure_open(self._database)
        async with self._database.write() as tx:
            await threads.add_data_roots(tx, thread_id, directories)
        return await self.data_roots(thread_id)

    # ── Projects (sidebar registrations) ───────────────────────────────────

    async def add_project(self, path: str) -> dict[str, str]:
        """Register a project folder (resolved like a workspace); idempotent. Returns the stored row."""
        resolved = await asyncio.to_thread(_resolved_dir, path)
        await ensure_open(self._database)
        async with self._database.write() as tx:
            row = await threads.add_project(tx, resolved)
        return {"path": resolved, "added_at": row[0]}

    async def list_projects(self) -> list[dict[str, str]]:
        """Registered projects ``{path, added_at}``, oldest first."""
        await ensure_open(self._database)
        async with self._database.read() as conn:
            return await threads.projects(conn)

    async def remove_project(self, path: str) -> None:
        """Drop the registration only — the folder, its root and its threads are untouched."""
        await ensure_open(self._database)
        async with self._database.write() as tx:
            await threads.remove_project(tx, path)
