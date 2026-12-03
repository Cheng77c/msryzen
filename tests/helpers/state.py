"""The one place tests build the state database and register a thread's workspace.

Tests open stores, point the backend at a state directory and register threads only through
these functions, so a change of the state layout or of what a thread needs before lineage,
nodes or runs are written for it is made here and nowhere else.

Layout under a test's ``tmp_path``: ``state/`` is the state directory (the database is
``state/db-v{N}/jobs.db``), ``ws/`` is the default workspace.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from topdown_agent.db.bootstrap import data_dir_of, ensure_open, state_database
from topdown_agent.db.connection import Database
from topdown_agent.runtime.store import JobStore
from topdown_agent.runtime.thread_store import ThreadStore

# One Database per state directory, so a test's JobStore and ThreadStore share one
# connection the way the backend's do.
_DATABASES: dict[Path, Database] = {}


def _state_dir(tmp_path: Path) -> Path:
    return Path(tmp_path) / "state"


def state_db_file(tmp_path: Path) -> Path:
    """The state database file under ``tmp_path``, for tests that open the database directly."""
    return data_dir_of(_state_dir(tmp_path)) / "jobs.db"


def state_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the backend's state at ``<tmp_path>/state`` and its workspace at ``<tmp_path>/ws``.

    Returns the state directory. It is not created: the backend creates it, and a test that
    needs it beforehand creates it itself. A test that needs another workspace sets
    ``STUDIO_WORKSPACE`` after this call.
    """
    monkeypatch.setenv("STUDIO_STATE_DIR", str(_state_dir(tmp_path)))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(Path(tmp_path) / "ws"))
    return _state_dir(tmp_path)


async def _database(tmp_path: Path) -> Database:
    key = Path(os.path.abspath(_state_dir(tmp_path)))
    db = _DATABASES.get(key)
    if db is None:
        db = _DATABASES[key] = state_database(key)
    await ensure_open(db)
    return db


async def make_job_store(tmp_path: Path) -> JobStore:
    """An initialized ``JobStore`` on the state database under ``tmp_path``; the caller closes it."""
    return JobStore(await _database(tmp_path))


async def make_thread_store(tmp_path: Path) -> ThreadStore:
    """An initialized ``ThreadStore`` on the same database as ``make_job_store(tmp_path)``.

    The caller closes it.
    """
    return ThreadStore(await _database(tmp_path))


async def seed_thread(
    store: JobStore | ThreadStore, thread_id: str, workspace: Path | None = None
) -> Path:
    """Register ``thread_id`` with a workspace in ``store``'s database; return the workspace.

    Call it before writing lineage, nodes or runs for the thread. The default workspace is
    ``<tmp_path>/ws`` (created) for a store made by ``make_job_store`` or
    ``make_thread_store`` or a backend pointed there by ``state_env``; for a backend whose
    state directory is the deployment workspace (no ``STUDIO_STATE_DIR``) it is that
    directory. Tests of the no-workspace behavior do not call it.
    """
    database = store.database
    if workspace is None:
        state = database.data_dir.parent
        workspace = state.parent / "ws" if state.name == "state" else state
        await asyncio.to_thread(workspace.mkdir, parents=True, exist_ok=True)
    await ThreadStore(database).set_workspace(thread_id, str(workspace))
    return Path(workspace)


async def record_tab_run(
    store: JobStore, *, run_id: str, thread_id: str, panel: str, tab_id: str,
    job_group_id: str, dag_snapshot: dict | None = None, metadata: dict | None = None,
    submitted_at: str | None = None, ended: str | None = None,
    step_errors: dict | None = None,
) -> str:
    """Record a tab run as a submission does (``JobStore.create_run``, QUEUED); return its
    ``submitted_at``. ``submitted_at`` sets the time for tests that order a tab's history;
    ``ended`` books its end with that summary word (a tab holds one run in flight at a time),
    with ``step_errors`` for the steps that never got a node."""
    snapshot = dag_snapshot if dag_snapshot is not None else {"steps": [], "edges": []}
    await store.create_run(run_id=run_id, thread_id=thread_id, panel=panel, tab_id=tab_id,
                           job_group_id=job_group_id, plan=snapshot, dag_snapshot=snapshot,
                           metadata=metadata)
    if ended is not None:
        await store.finish_run(run_id, aggregate_status=ended, step_errors=step_errors)
    async with store.transaction() as db:
        if submitted_at is not None:
            await db.execute("UPDATE runs SET submitted_at = ? WHERE run_id = ?", (submitted_at, run_id))
        async with db.execute("SELECT submitted_at FROM runs WHERE run_id = ?", (run_id,)) as cur:
            return (await cur.fetchone())[0]
