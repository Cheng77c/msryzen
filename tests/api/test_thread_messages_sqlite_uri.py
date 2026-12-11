"""Tests verifying /thread-messages routes SQLite paths through sqlite_uri_path."""
from __future__ import annotations

from pathlib import Path, PureWindowsPath

import pytest

from topdown_agent.api import thread_messages as tm
from topdown_agent.db import bootstrap


async def test_thread_messages_sqlite_uri_routes_through_sqlite_uri_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """thread_tip and thread_messages_with_tip normalize paths with sqlite_uri_path before connecting."""
    db_file = tmp_path / "checkpoints#v1.db"
    db_file.write_bytes(b"")
    uri_calls: list[Path] = []
    seen_uris: list[str] = []
    orig = tm.sqlite_uri_path

    def _spy_uri_path(path: Path) -> Path:
        uri_calls.append(path)
        return orig(path)

    class _FakeConn:
        async def close(self) -> None:
            return None

    async def _fake_connect(target: str, *args, **kwargs):
        seen_uris.append(target)
        return _FakeConn()

    async def _no_tip(_conn, _tid: str) -> None:
        return None

    monkeypatch.setattr(tm, "_checkpoints_db", lambda: str(db_file))
    monkeypatch.setattr(tm, "sqlite_uri_path", _spy_uri_path)
    monkeypatch.setattr(tm.aiosqlite, "connect", _fake_connect)
    monkeypatch.setattr(tm, "_tip_checkpoint_id", _no_tip)

    assert await tm.thread_tip("t-1") is None
    assert await tm.thread_messages_with_tip("t-1") == (None, [])

    assert uri_calls == [db_file, db_file]
    assert len(seen_uris) == 2
    assert all(u.startswith("file:///") and u.endswith("?mode=ro") and "%23" in u for u in seen_uris)


def test_sqlite_uri_path_strips_extended_prefix_for_thread_messages_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A resolved \\\\?\\ checkpoints path produces a clean file:/// URI without %3F."""
    class _FakeWinPath:
        def __init__(self, text: str) -> None:
            self._text = text

        def resolve(self) -> str:
            return self._text

    monkeypatch.setattr(bootstrap, "Path", PureWindowsPath)
    cleaned = bootstrap.sqlite_uri_path(
        _FakeWinPath("\\\\?\\C:\\Users\\demo\\checkpoints.db"),  # type: ignore[arg-type]: stub matches Path.resolve contract
    )
    uri = cleaned.as_uri()
    assert uri == "file:///C:/Users/demo/checkpoints.db"
    assert "%3F" not in uri
