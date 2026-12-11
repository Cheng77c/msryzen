"""Tests verifying remaining read-only SQLite URI callers normalize Windows extended prefixes."""
from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import pytest

from topdown_agent.agent import goal_store, thread_registry
from topdown_agent.repos import artifacts as repo_artifacts
from topdown_agent.repos import goals as repo_goals
from topdown_agent.repos import threads as repo_threads
from topdown_agent.workspace import paths as ws_paths


def test_ro_sqlite_sites_route_paths_through_sqlite_uri_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """All remaining .as_uri() SQLite sites normalize via sqlite_uri_path before connecting."""
    db_file = tmp_path / "jobs.db"
    sqlite3.connect(db_file).close()

    targets = [
        (goal_store, "sqlite_uri_path"),
        (thread_registry, "sqlite_uri_path"),
        (repo_artifacts, "sqlite_uri_path"),
        (repo_goals, "sqlite_uri_path"),
        (repo_threads, "sqlite_uri_path"),
        (ws_paths, "sqlite_uri_path"),
    ]
    calls: dict[str, int] = {}
    for mod, attr in targets:
        orig = getattr(mod, attr)

        def _make_spy(fn, label: str):
            def _spy(p: Path) -> Path:
                calls[label] = calls.get(label, 0) + 1
                return fn(p)
            return _spy

        monkeypatch.setattr(mod, attr, _make_spy(orig, mod.__name__))

    with goal_store._connect_ro(db_file):
        pass
    assert thread_registry._current_thread_ids(db_file, "runs") == set()
    with pytest.raises(sqlite3.OperationalError):
        repo_artifacts.bound_source_sync("a1", database=db_file)
    assert repo_threads.owns_run(db_file, "t1", "r1") is False

    seen: list[str] = []

    class _FakeCursor:
        def fetchall(self):
            return []

    class _FakeConn:
        def execute(self, *args, **kwargs):
            return _FakeCursor()

        def close(self) -> None:
            return None

    class _FakeAsyncConn:
        row_factory = None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc) -> None:
            return None

    def _capture_sync(target: str, *args, **kwargs):
        seen.append(target)
        return _FakeConn()

    def _capture_async(target: str, *args, **kwargs):
        seen.append(target)
        return _FakeAsyncConn()

    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    monkeypatch.setattr(ws_paths.sqlite3, "connect", _capture_sync)
    monkeypatch.setattr(repo_goals.aiosqlite, "connect", _capture_async)
    ws_paths.workspace_registered_roots(ws_dir, database=db_file)

    asyncio.run(repo_goals.run_ro(db_file, lambda conn: asyncio.sleep(0, result="ok")))

    assert len(calls) == len(targets)
    assert all("%3F" not in uri for uri in seen)
    assert all(calls.get(mod.__name__, 0) >= 1 for mod, _ in targets)
