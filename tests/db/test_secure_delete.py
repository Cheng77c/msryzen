from __future__ import annotations

import logging
import sqlite3
from contextlib import asynccontextmanager, closing
from pathlib import Path

import pytest
from langgraph.checkpoint.base import empty_checkpoint

from tests.helpers.state import state_env
from topdown_agent.agent import checkpointer
from topdown_agent.db.bootstrap import open_state
from topdown_agent.runtime import deletion_gate, session_delete
from topdown_agent.runtime.store import JobStore

THREAD_ID = "11111111-1111-1111-1111-111111111111"
MARKER = b"unique storage deletion marker 3dc137"


def _wal(path: Path) -> Path:
    return path.with_name(f"{path.name}-wal")


async def _write_checkpoint(saver, thread_id: str, message: str) -> dict:
    config = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = {"message": message}
    checkpoint["channel_versions"] = {"message": "1"}
    saved = await saver.aput(config, checkpoint, {}, checkpoint["channel_versions"])
    await saver.aput_writes(saved, [("message", message)], "task")
    return config


async def _write_job(database) -> None:
    async with database.write() as tx:
        await tx.execute(
            "INSERT INTO runs (run_id, thread_id, kind, state, submitted_at, error_message) "
            "VALUES (?, ?, 'bash', 'FAILED', ?, ?)",
            ("owned-run", THREAD_ID, "2026-11-20T00:00:00Z", MARKER.decode()),
        )


@pytest.fixture(autouse=True)
def _clear_delete_gate():
    deletion_gate.clear()
    yield
    deletion_gate.clear()


async def test_deleted_marker_absent_in_db_and_wal(tmp_path, monkeypatch):
    state = state_env(monkeypatch, tmp_path)
    async with await open_state(state) as database, checkpointer.generate_checkpointer() as saver:
        await _write_job(database)
        config = await _write_checkpoint(saver, THREAD_ID, MARKER.decode())
        survivor = await _write_checkpoint(saver, "survivor", "unrelated content")
        paths = [database.db_path, database.data_dir / "checkpoints.db"]
        for path in paths:
            with closing(sqlite3.connect(path)) as conn:
                conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
            assert MARKER in path.read_bytes() and MARKER in _wal(path).read_bytes()

        # The local saver can hold a thread even when there is no registry entry to delete.
        out = await session_delete.delete(session_delete.Services(JobStore(database)), THREAD_ID)

        assert out.status == "deleted"
        assert [(_wal(path).stat().st_size if _wal(path).exists() else 0) for path in paths] == [0, 0]
        assert all(MARKER not in path.read_bytes() for path in paths)
        assert await saver.aget_tuple(config) is None
        assert await saver.aget_tuple(survivor) is not None


async def test_checkpoint_database_configuration_and_startup_stats(tmp_path, monkeypatch, caplog):
    state = state_env(monkeypatch, tmp_path)
    connect = checkpointer.aiosqlite.connect

    @asynccontextmanager
    async def connect_with_secure_delete_off(path):
        async with connect(path) as conn:
            await conn.execute("PRAGMA secure_delete=OFF")
            assert await conn.execute_fetchall("PRAGMA secure_delete") == [(0,)]
            yield conn

    with caplog.at_level(logging.INFO):
        async with await open_state(state):
            monkeypatch.setattr(checkpointer.aiosqlite, "connect", connect_with_secure_delete_off)
            async with checkpointer.generate_checkpointer() as saver:
                assert await saver.conn.execute_fetchall("PRAGMA secure_delete") == [(1,)]
                assert (await saver.conn.execute_fetchall("PRAGMA journal_size_limit"))[0][0] == 64 * 1024 * 1024
    for name in ("jobs.db", "checkpoints.db"):
        assert any(
            name in line and all(field in line for field in ("size_bytes=", "page_count=", "freelist_count="))
            for line in caplog.messages
        )


async def test_busy_checkpoint_is_retried_at_shutdown(tmp_path, monkeypatch, caplog):
    state = state_env(monkeypatch, tmp_path)
    database = await open_state(state)
    wal = _wal(database.db_path)
    with closing(sqlite3.connect(database.db_path)) as reader:
        async with database:
            reader.execute("BEGIN")
            reader.execute("SELECT * FROM runs").fetchall()
            await _write_job(database)
            out = await session_delete.delete(session_delete.Services(JobStore(database)), THREAD_ID)
            assert out.status == "deleted"
            assert "jobs.db WAL checkpoint busy" in caplog.text
            assert wal.stat().st_size > 0
            reader.rollback()
        assert not wal.exists() or wal.stat().st_size == 0
