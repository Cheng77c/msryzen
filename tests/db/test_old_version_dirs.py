"""Upgrade and deletion preserve everything outside old version directories."""
from __future__ import annotations

import hashlib
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from tests.helpers.state import state_env
from tests.runtime._session_seed import write
from topdown_agent.api import system
from topdown_agent.db import bootstrap, legacy_data

LEGACY_URL = "/api/state/legacy-data"


def _hashes(root: Path) -> dict[Path, str]:
    return {p.relative_to(root): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file() and not p.is_symlink()}


def _legacy_jobs_db(state: Path, version: int) -> Path:
    old = state / f"db-v{version}"
    old.mkdir(parents=True)
    with closing(sqlite3.connect(old / "jobs.db")) as conn:
        conn.execute(f"PRAGMA user_version={version}")
    return old


@pytest.fixture
async def legacy_client():
    app = FastAPI()
    app.include_router(system.router)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


async def test_upgrade_and_confirmed_delete_preserve_directory_hashes(tmp_path, monkeypatch, legacy_client):
    state = state_env(monkeypatch, tmp_path)
    previous = bootstrap.SCHEMA_VERSION
    old = _legacy_jobs_db(state, previous)
    older = _legacy_jobs_db(state, previous - 1)
    retained = [state / name for name in ("memory/user", "config", "secrets", "backups", "secrets/models", "tmp")]
    retained.append(tmp_path / "ws" / ".msryzen" / "runs")
    for directory in retained:
        write(directory / "sentinel.txt", directory.name.encode())
    (old / "external").symlink_to(retained[-1], target_is_directory=True)
    before = {directory: _hashes(directory) for directory in [old, older, *retained]}
    monkeypatch.setattr(bootstrap, "SCHEMA_VERSION", previous + 1)

    db = await bootstrap.open_state(state)
    try:
        async with db.read() as conn:
            assert await (await conn.execute("SELECT thread_id FROM threads")).fetchall() == []
        listing = await legacy_client.get(LEGACY_URL)
        assert listing.status_code == 200
        assert {row["path"]: (row["version"], row["bytes"]) for row in listing.json()} == {
            str(p): (v, (p / "jobs.db").stat().st_size) for p, v in ((old, previous), (older, previous - 1))
        }
        for body in ({}, {"confirmed": False}, {"confirmed": "true"}):
            assert (await legacy_client.post(f"{LEGACY_URL}/delete", json=body)).status_code == 400
        assert {directory: _hashes(directory) for directory in before} == before

        assert (await legacy_client.post(f"{LEGACY_URL}/delete", json={"confirmed": True})).is_success
        assert (await legacy_client.get(LEGACY_URL)).json() == []
        assert not old.exists()
        assert not older.exists()
        assert db.db_path.is_file()
        assert {directory: _hashes(directory) for directory in retained} == {p: before[p] for p in retained}
    finally:
        await db.close()


async def test_legacy_data_routes_use_neutral_version_wording(legacy_client):
    response = await legacy_client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]
    assert "data directories from other versions" in paths[LEGACY_URL]["get"]["description"]
    assert "data directories from other versions" in paths[f"{LEGACY_URL}/delete"]["post"]["description"]


@pytest.mark.parametrize("kind", ["ordinary", "lookalike", "current", "nested", "outside", "symlink"])
def test_delete_old_dir_rejects_foreign_path(tmp_path, kind):
    from topdown_agent.db.legacy_data import delete_old_data_dir

    state = tmp_path / "state"
    old_name = f"db-v{bootstrap.SCHEMA_VERSION + 1}"
    if kind == "symlink":
        sentinel = write(state / "config" / "sentinel.txt")
        target = state / old_name
        target.symlink_to(sentinel.parent, target_is_directory=True)
    else:
        target = {
            "ordinary": state / "config",
            "lookalike": state / f"{old_name}-backup",
            "current": bootstrap.data_dir_of(state),
            "nested": state / "config" / old_name,
            "outside": tmp_path / old_name,
        }[kind]
        sentinel = write(target / "sentinel.txt")

    with pytest.raises(ValueError):
        delete_old_data_dir(state, target)
    assert sentinel.read_bytes() == b"data"


async def test_legacy_deletion_stays_pending_when_bootstrap_refuses(tmp_path, monkeypatch):
    state = state_env(monkeypatch, tmp_path)
    current = _legacy_jobs_db(state, bootstrap.SCHEMA_VERSION)
    staged = state / f".deleting-db-v{bootstrap.SCHEMA_VERSION + 1}"
    write(staged / "jobs.db", b"confirmed but not yet removed")
    before = {path: _hashes(path) for path in (current, staged)}

    with pytest.raises(bootstrap.StateBootstrapError) as refusal:
        await bootstrap.open_state(state)

    assert refusal.value.code == "STATE_NOT_MSRYZEN"
    assert {path: _hashes(path) for path in before} == before


async def test_legacy_delete_renames_before_cleanup_and_resumes_at_boot(tmp_path, monkeypatch, legacy_client):
    state = state_env(monkeypatch, tmp_path)
    version = bootstrap.SCHEMA_VERSION + 1
    old = _legacy_jobs_db(state, version)
    untouched = _legacy_jobs_db(state, version + 1)
    staged = state / f".deleting-{old.name}"

    def interrupted(path, *args, **kwargs):
        assert Path(path) == staged
        assert not old.exists()
        raise PermissionError("simulated interrupted cleanup")

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "rmtree", interrupted)
        response = await legacy_client.post(f"{LEGACY_URL}/delete", json={"confirmed": True})
    assert response.status_code == 500
    assert set(response.json()) == {"code", "message", "details"}
    assert response.json()["code"] == "LEGACY_DATA_DELETE_FAILED"
    assert response.json()["message"]
    assert isinstance(response.json()["details"], list)
    assert (staged / "jobs.db").exists()

    db = await bootstrap.open_state(state)
    try:
        assert not staged.exists()
        assert (untouched / "jobs.db").exists()
    finally:
        await db.close()


async def test_legacy_delete_continues_past_failed_staged_directory(tmp_path, monkeypatch, legacy_client, caplog):
    state = state_env(monkeypatch, tmp_path)
    version = bootstrap.SCHEMA_VERSION
    blocked, resumable = sorted(state / f".deleting-db-v{version + n}" for n in (1, 2))
    for path in (blocked, resumable):
        write(path / "jobs.db")
    other = _legacy_jobs_db(state, version + 3)
    rmtree = shutil.rmtree

    def remove(path, *args, **kwargs):
        if path == blocked:
            raise PermissionError("simulated resume failure")
        rmtree(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "rmtree", remove)
        response = await legacy_client.post(f"{LEGACY_URL}/delete", json={"confirmed": True})

    assert response.status_code == 204
    assert (blocked / "jobs.db").exists()
    assert not resumable.exists()
    assert not other.exists()
    assert any(record.levelname == "WARNING" and blocked.name in record.message for record in caplog.records)


async def test_legacy_listing_reads_uncheckpointed_wal_without_creating_sidecars(tmp_path, monkeypatch, legacy_client):
    state = state_env(monkeypatch, tmp_path)
    version = bootstrap.SCHEMA_VERSION + 1
    live = tmp_path / "live.db"
    with closing(sqlite3.connect(live)) as writer:
        writer.execute("PRAGMA user_version=0")
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute(f"PRAGMA user_version={version}")
        old = state / f"db-v{version}"
        write(old / "jobs.db", live.read_bytes())
        wal = write(old / "jobs.db-wal", live.with_name("live.db-wal").read_bytes())
    original = _hashes(old)

    response = await legacy_client.get(LEGACY_URL)

    assert response.status_code == 200
    assert response.json() == [{"path": str(old), "version": version,
                                "bytes": (old / "jobs.db").stat().st_size + wal.stat().st_size}]
    assert _hashes(old) == original


def test_legacy_wal_copy_failure_logs_warning(tmp_path, monkeypatch, caplog):
    old = _legacy_jobs_db(tmp_path, bootstrap.SCHEMA_VERSION + 1)
    write(old / "jobs.db-wal", b"pending WAL frames")

    def fail_copy(source, destination):
        raise PermissionError("cannot copy WAL database")

    monkeypatch.setattr(shutil, "copyfile", fail_copy)
    with (
        pytest.raises(PermissionError, match="cannot copy WAL database"),
        legacy_data.read_legacy_database(old / "jobs.db"),
    ):
        pytest.fail("a connection was opened despite a failed copy")

    assert any(
        record.levelname == "WARNING" and "WAL" in record.message and old.name in record.message
        for record in caplog.records
    )


def test_legacy_user_version_distinguishes_missing_and_unreadable_database(tmp_path):
    path = tmp_path / "jobs.db"
    assert legacy_data._user_version(path) is None

    write(path, b"not a SQLite database")
    with pytest.raises(sqlite3.DatabaseError):
        legacy_data._user_version(path)


def test_legacy_delete_logs_success_for_new_and_resumed_removals(tmp_path, caplog):
    version = bootstrap.SCHEMA_VERSION
    old = _legacy_jobs_db(tmp_path, version + 1)
    other_name = f"db-v{version + 2}"
    staged = tmp_path / f".deleting-{other_name}"
    write(staged / "jobs.db")

    with caplog.at_level("INFO", logger=legacy_data.__name__):
        legacy_data.delete_legacy_data_dirs(tmp_path)

    assert not old.exists() and not staged.exists()
    assert {record.message for record in caplog.records if record.levelname == "INFO"} >= {
        f"deleted data directory {old.name}",
        f"deleted data directory {other_name}",
    }
