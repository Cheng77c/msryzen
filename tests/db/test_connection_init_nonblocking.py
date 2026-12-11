"""Tests verifying Database.__init__ avoids blocking Path.resolve / os.getcwd calls."""
from __future__ import annotations

import os
from pathlib import Path

from tests._links import symlink_or_skip
from topdown_agent.agent import goal_store
from topdown_agent.db.bootstrap import SCHEMA_VERSION, ensure_open
from topdown_agent.db.connection import Database
from topdown_agent.runtime import state_db
from topdown_agent.runtime.store import JobStore


def test_database_init_skips_resolve_and_getcwd_for_absolute_path(tmp_path: Path, monkeypatch) -> None:
    """Database(abs_path) must not resolve or call os.getcwd during __init__."""
    db_file = tmp_path / "state" / "jobs.db"

    def _forbid_getcwd() -> str:
        raise AssertionError("Database.__init__ must not trigger os.getcwd")

    orig_resolve = Path.resolve

    def _forbid_resolve(self: Path, strict: bool = False) -> Path:
        if self == db_file or self == db_file.expanduser():
            raise AssertionError("Database.__init__ must not call Path.resolve for absolute paths")
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(os, "getcwd", _forbid_getcwd)
    monkeypatch.setattr(Path, "resolve", _forbid_resolve)

    db = Database(db_file)
    expected = Path(os.path.normpath(os.fspath(db_file)))
    assert db.db_path == expected
    assert db.matches_path(expected)


async def test_database_open_resolves_symlink_and_updates_job_store_db_path(tmp_path: Path) -> None:
    """Database.open() resolves symlinks off-loop and JobStore.db_path reflects the resolved path."""
    real_dir = tmp_path / "real_state"
    real_dir.mkdir()
    link_dir = tmp_path / "link_state"
    symlink_or_skip(link_dir, real_dir, target_is_directory=True)

    db_file = link_dir / "jobs.db"
    db = Database(db_file)
    store = JobStore(db)
    assert store.db_path == os.path.normpath(os.fspath(db_file))
    await db.open()
    try:
        resolved = (real_dir / "jobs.db").resolve()
        assert db.db_path == resolved
        assert db.data_dir == real_dir.resolve()
        assert store.db_path == str(resolved)
        assert store._db_path == str(resolved)
        assert db.matches_path(Path(os.path.normpath(os.fspath(db_file))))
    finally:
        await db.close()


async def test_shared_database_and_goal_store_share_one_instance_across_symlink(tmp_path: Path, monkeypatch) -> None:
    """state_db._shared_database and goal_store._resolve_main_db agree in both call orders."""
    real_state = tmp_path / "real"
    real_state.mkdir()
    link_state = tmp_path / "linked"
    symlink_or_skip(link_state, real_state, target_is_directory=True)

    monkeypatch.setenv("STUDIO_STATE_DIR", str(link_state))

    # Order A: get_job_store() creates unopened Database before goal_store._resolve_main_db().
    await state_db.aclose_stores()
    try:
        shared = state_db.get_job_store().database
        from_goal = await goal_store._resolve_main_db(goal_store.db_path())
        assert from_goal is shared
        await shared.open()
        assert shared.db_path == (real_state / f"db-v{SCHEMA_VERSION}" / "jobs.db").resolve()
        assert state_db.get_thread_store().database is shared
    finally:
        await state_db.aclose_stores()

    # Order B: goal_store._resolve_main_db() opens Database before get_job_store() / get_thread_store().
    await state_db.aclose_stores()
    try:
        from_goal = await goal_store._resolve_main_db(goal_store.db_path())
        await ensure_open(from_goal)
        assert state_db.get_job_store().database is from_goal
        assert state_db.get_thread_store().database is from_goal
    finally:
        await state_db.aclose_stores()
