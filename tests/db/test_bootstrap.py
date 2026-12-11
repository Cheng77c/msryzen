"""Tests for database bootstrap, version checks, and schema fingerprint validation."""
from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pytest

from topdown_agent.db import bootstrap
from topdown_agent.db.bootstrap import APP_ID, SCHEMA_VERSION, StateBootstrapError, open_state


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def test_empty_dir_creates_30_strict_tables(tmp_path: Path) -> None:
    db = await open_state(tmp_path)
    try:
        db_file = tmp_path / f"db-v{SCHEMA_VERSION}" / "jobs.db"
        assert db_file.is_file()
        assert db.db_path == db_file.resolve()

        async with db.read() as conn:
            cur = await conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
            table_names = [row["name"] for row in await cur.fetchall()]
            assert len(table_names) == 31

            cur = await conn.execute(
                "SELECT name, strict FROM pragma_table_list "
                "WHERE schema = 'main' AND type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
            table_list = await cur.fetchall()
            assert len(table_list) == 31
            assert all(row["strict"] == 1 for row in table_list)

            uv_cur = await conn.execute("PRAGMA user_version")
            assert (await uv_cur.fetchone())[0] == SCHEMA_VERSION

            app_cur = await conn.execute("PRAGMA application_id")
            assert (await app_cur.fetchone())[0] == APP_ID

            jm_cur = await conn.execute("PRAGMA journal_mode")
            assert (await jm_cur.fetchone())[0].lower() == "wal"

            sync_cur = await conn.execute("PRAGMA synchronous")
            assert (await sync_cur.fetchone())[0] == 2

            fk_cur = await conn.execute("PRAGMA foreign_keys")
            assert (await fk_cur.fetchone())[0] == 1

            bt_cur = await conn.execute("PRAGMA busy_timeout")
            assert (await bt_cur.fetchone())[0] == 10000

            sd_cur = await conn.execute("PRAGMA secure_delete")
            assert (await sd_cur.fetchone())[0] == 1

            jsl_cur = await conn.execute("PRAGMA journal_size_limit")
            assert (await jsl_cur.fetchone())[0] == 64 * 1024 * 1024
    finally:
        await db.close()


async def test_reopen_existing_state_preserves_data(tmp_path: Path) -> None:
    db = await open_state(tmp_path)
    try:
        async with db.write() as tx:
            await tx.execute(
                "INSERT INTO roots (root_id, kind, abs_path, created_at) VALUES (?, ?, ?, ?)",
                ("w_1", "workspace", "/tmp/ws1", "2026-11-18T00:00:00.000000Z"),
            )
    finally:
        await db.close()

    reopened = await open_state(tmp_path)
    try:
        async with reopened.read() as conn:
            cur = await conn.execute("SELECT root_id, abs_path FROM roots WHERE root_id = ?", ("w_1",))
            row = await cur.fetchone()
            assert row is not None
            assert row["abs_path"] == "/tmp/ws1"
    finally:
        await reopened.close()


def _seed_mismatched_db(state_dir: Path, kind: str) -> Path:
    data_dir = state_dir / f"db-v{SCHEMA_VERSION}"
    data_dir.mkdir(parents=True, exist_ok=True)
    db_file = data_dir / "jobs.db"
    if kind == "non_sqlite_garbage":
        db_file.write_bytes(b"not-a-sqlite-file")
        return db_file
    if kind == "legacy_untagged_db":
        conn = sqlite3.connect(db_file)
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("CREATE TABLE legacy_table (id INTEGER PRIMARY KEY)")
        conn.commit()
        conn.close()
        return db_file
    raise AssertionError(f"unsupported seed kind: {kind}")


@pytest.mark.parametrize(
    ("kind", "expected_code"),
    [
        ("version", "STATE_SCHEMA_VERSION"),
        ("application_id", "STATE_NOT_MSRYZEN"),
        ("fingerprint", "STATE_SCHEMA_DRIFT"),
        ("legacy_untagged_db", "STATE_NOT_MSRYZEN"),
        ("non_sqlite_garbage", "STATE_NOT_MSRYZEN"),
    ],
)
async def test_mismatch_refuses_and_keeps_file_hash(tmp_path: Path, kind: str, expected_code: str) -> None:
    if kind in {"legacy_untagged_db", "non_sqlite_garbage"}:
        db_file = _seed_mismatched_db(tmp_path, kind)
    else:
        db = await open_state(tmp_path)
        db_file = db.db_path
        await db.close()
        conn = sqlite3.connect(db_file)
        if kind == "version":
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
        elif kind == "application_id":
            conn.execute("PRAGMA application_id = 305419896")
        elif kind == "fingerprint":
            conn.execute("CREATE TABLE rogue_table (id INTEGER PRIMARY KEY)")
        conn.commit()
        conn.close()

    before_hash = _sha256(db_file)
    with pytest.raises(StateBootstrapError) as exc_info:
        await open_state(tmp_path)

    assert exc_info.value.code == expected_code
    assert "no data was modified" in str(exc_info.value).lower()
    assert str(db_file.parent) in str(exc_info.value)
    assert _sha256(db_file) == before_hash


async def test_old_sqlite_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 36, 9))
    with pytest.raises(StateBootstrapError) as exc_info:
        await open_state(tmp_path)
    assert exc_info.value.code == "STATE_SQLITE_VERSION"
    assert not (tmp_path / f"db-v{SCHEMA_VERSION}").exists()


async def test_zero_byte_db_file_is_initialized(tmp_path: Path) -> None:
    data_dir = tmp_path / f"db-v{SCHEMA_VERSION}"
    data_dir.mkdir(parents=True)
    (data_dir / "jobs.db").write_bytes(b"")

    db = await open_state(tmp_path)
    try:
        async with db.read() as conn:
            cur = await conn.execute(
                "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
            assert (await cur.fetchone())[0] == 31
    finally:
        await db.close()


async def test_failed_ddl_rolls_back_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad_schema = tmp_path / "bad_schema.sql"
    bad_schema.write_text("CREATE TABLE first_t (id TEXT PRIMARY KEY) STRICT;\nNOT VALID SQL;\n", encoding="utf-8")
    monkeypatch.setattr(bootstrap, "SCHEMA_PATH", bad_schema)

    with pytest.raises(sqlite3.Error):
        await open_state(tmp_path)

    db_file = tmp_path / f"db-v{SCHEMA_VERSION}" / "jobs.db"
    conn = sqlite3.connect(db_file)
    try:
        tables = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        assert tables == []
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 0
        assert conn.execute("PRAGMA application_id").fetchone()[0] == 0
    finally:
        conn.close()
