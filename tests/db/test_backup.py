from __future__ import annotations

import hashlib
import json
import logging
import shutil
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest
from langgraph.checkpoint.base import empty_checkpoint

from tests.helpers.state import state_env
from topdown_agent.agent.checkpointer import generate_checkpointer
from topdown_agent.db.bootstrap import APP_ID, SCHEMA_VERSION, data_dir_of, open_state

VERSION = "0123456789abcdef0123456789abcdef01234567"
CONFIG = {"configurable": {"thread_id": "saved-thread", "checkpoint_ns": ""}}
OPS = Path(__file__).resolve().parents[2] / "scripts" / "ops"


@pytest.fixture
async def state(tmp_path, monkeypatch) -> Path:
    state_dir = state_env(monkeypatch, tmp_path)
    async with await open_state(state_dir) as db, generate_checkpointer() as saver:
        async with db.write() as tx:
            await tx.execute(
                "INSERT INTO roots (root_id, kind, abs_path, created_at) "
                "VALUES ('original', 'workspace', '/data/original', 'now')"
            )
        checkpoint = empty_checkpoint()
        checkpoint["channel_values"] = {"result": "saved"}
        checkpoint["channel_versions"] = {"result": "1"}
        config = await saver.aput(CONFIG, checkpoint, {}, checkpoint["channel_versions"])
        await saver.aput_writes(config, [("result", "write")], "test-task")
    return state_dir


def _write_jobs(path: Path, committed: threading.Event, stop: threading.Event) -> None:
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA wal_autocheckpoint=0")
        index = 0
        while not stop.wait(0.002):
            ids = (f"writer-{index}-first", f"writer-{index}-second")
            conn.executemany(
                "INSERT INTO roots (root_id, kind, abs_path, created_at) VALUES (?, 'workspace', ?, 'now')",
                [(i, f"/{i}") for i in ids],
            )
            conn.commit()
            index += 1
            committed.set()


def test_backup_under_writes_integrity_ok(state):
    from topdown_agent.db import backup

    source = data_dir_of(state) / "jobs.db"
    committed, stop = threading.Event(), threading.Event()
    with closing(sqlite3.connect(source)) as reader, ThreadPoolExecutor(max_workers=1) as pool:
        reader.execute("BEGIN")
        assert reader.execute("SELECT count(*) FROM roots").fetchone() == (1,)
        writer = pool.submit(_write_jobs, source, committed, stop)
        try:
            assert committed.wait(5)
            snapshot = backup.backup_state(state, state / "backups", app_version=VERSION)
        finally:
            stop.set()
            writer.result(timeout=5)

    manifest = json.loads((snapshot / "manifest.json").read_text())
    assert manifest["app_version"] == VERSION
    assert manifest["schema_version"] == SCHEMA_VERSION
    assert snapshot.name == f"{manifest['created_at']}-v{SCHEMA_VERSION}"
    assert set(manifest["files"]) == {"jobs.db", "checkpoints.db"}
    assert {path.name for path in snapshot.iterdir()} == {"jobs.db", "checkpoints.db", "manifest.json"}
    for name, metadata in manifest["files"].items():
        copy = snapshot / name
        assert metadata["size_bytes"] == copy.stat().st_size
        assert metadata["sha256"] == hashlib.sha256(copy.read_bytes()).hexdigest()
        with closing(sqlite3.connect(copy)) as conn:
            assert conn.execute("PRAGMA journal_mode").fetchone() == ("delete",)
            assert conn.execute("PRAGMA integrity_check").fetchall() == [(metadata["integrity_check"],)] == [("ok",)]
            assert conn.execute("PRAGMA application_id").fetchone() == (metadata["application_id"],)
            assert conn.execute("PRAGMA user_version").fetchone() == (metadata["user_version"],)
            if name == "jobs.db":
                count = conn.execute("SELECT count(*) FROM roots WHERE root_id LIKE 'writer-%'").fetchone()[0]
                assert count >= 2 and count % 2 == 0


async def test_backup_boots_in_empty_version_dir(state, tmp_path, monkeypatch):
    from topdown_agent.db import backup

    snapshot = backup.backup_state(state, state / "backups", app_version=VERSION)
    restored = state_env(monkeypatch, tmp_path / "restored")
    target = data_dir_of(restored)
    target.mkdir(parents=True)
    for name in ("jobs.db", "checkpoints.db"):
        shutil.copyfile(snapshot / name, target / name)

    async with await open_state(restored) as db, generate_checkpointer() as saver:
        async with db.read() as conn:
            assert (await (await conn.execute("PRAGMA application_id")).fetchone())[0] == APP_ID
            assert (await (await conn.execute("SELECT root_id FROM roots")).fetchone())[0] == "original"
        saved = await saver.aget_tuple(CONFIG)
        assert saved is not None and saved.checkpoint["channel_values"] == {"result": "saved"}


def test_backup_rotation_keeps_two(state, monkeypatch):
    from topdown_agent.db import backup

    out = state / "backups"
    first = backup.backup_state(state, out, app_version=VERSION)
    second = backup.backup_state(state, out, app_version=VERSION)
    old_manifests = {path: (path / "manifest.json").read_bytes() for path in (first, second)}
    copy_database = backup._copy_database

    def fail_checkpoints(source: Path, target: Path):
        if source.name == "checkpoints.db":
            raise sqlite3.DatabaseError("injected failure during the second copy")
        return copy_database(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(backup, "_copy_database", fail_checkpoints)
        with pytest.raises(sqlite3.DatabaseError, match="injected failure"):
            backup.backup_state(state, out, app_version=VERSION)
    assert set(out.iterdir()) == {first, second}
    for path, manifest in old_manifests.items():
        assert (path / "manifest.json").read_bytes() == manifest

    third = backup.backup_state(state, out, app_version=VERSION)
    assert set(out.iterdir()) == {second, third}


def test_backup_cli_skips_checkpoints_for_postgres(state, tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_CHECKPOINT_BACKEND", "postgres")
    out = tmp_path / "release snapshots"
    result = subprocess.run(
        [sys.executable, str(OPS / "backup_state.py"), "--out", str(out)],
        cwd=tmp_path, check=True, text=True, capture_output=True, timeout=20,
    )
    snapshot = Path(result.stdout.strip())
    assert snapshot.parent == out
    assert {path.name for path in snapshot.iterdir()} == {"jobs.db", "manifest.json"}
    manifest = json.loads((snapshot / "manifest.json").read_bytes())
    assert len(manifest["app_version"]) == 40
    assert set(manifest["files"]) == {"jobs.db"}


@pytest.mark.parametrize(
    ("package_version", "expected_version"),
    [(None, "unknown"), ("1.2.3", "1.2.3")],
    ids=["no-version", "package-version"],
)
def test_backup_cli_records_application_version(
    state, tmp_path, monkeypatch, capsys, caplog, package_version, expected_version,
):
    import topdown_agent
    from scripts.ops import backup_state as backup_cli
    from topdown_agent.config import preflight

    if package_version is None:
        monkeypatch.delattr(topdown_agent, "__version__", raising=False)
        monkeypatch.setattr(preflight, "_REPO", tmp_path)
        monkeypatch.setattr(backup_cli, "_RELEASE_ROOT", tmp_path, raising=False)
    else:
        monkeypatch.setattr(topdown_agent, "__version__", package_version, raising=False)
    out = tmp_path / "backups"
    monkeypatch.setattr(sys, "argv", ["backup_state.py", "--out", str(out)])

    backup_cli.main()

    snapshot = Path(capsys.readouterr().out.strip())
    assert snapshot.parent == out
    manifest = json.loads((snapshot / "manifest.json").read_bytes())
    assert manifest["app_version"] == expected_version
    warned = any(
        name == backup_cli.__name__ and level == logging.WARNING and "unknown" in message
        for name, level, message in caplog.record_tuples
    )
    assert warned == (package_version is None)


def test_storage_report_counts_rows_and_payload_bytes(state, tmp_path):
    with closing(sqlite3.connect(data_dir_of(state) / "checkpoints.db")) as conn:
        expected = conn.execute(
            "SELECT (SELECT length(checkpoint) FROM checkpoints), (SELECT length(value) FROM writes)"
        ).fetchone()
    result = subprocess.run(
        [sys.executable, str(OPS / "storage_report.py")],
        cwd=tmp_path, check=True, text=True, capture_output=True, timeout=20,
    )
    _, row = result.stdout.splitlines()
    assert row.split("\t") == ["saved-thread", "1", str(expected[0]), "1", str(expected[1]), str(sum(expected))]
