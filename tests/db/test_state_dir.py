"""State directory, data directory and opening checks (L8-S2a X4, X5, X11, X13; L8 §4, §9)."""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from topdown_agent.db import bootstrap
from topdown_agent.db.bootstrap import SCHEMA_VERSION, StateBootstrapError
from topdown_agent.models import config as model_config
from topdown_agent.models import secrets as model_secrets
from topdown_agent.runtime import state_db
from topdown_agent.runtime.store import JobStore
from topdown_agent.runtime.thread_store import ThreadStore


async def test_journal_mode_wal(tmp_path: Path) -> None:
    store = JobStore(bootstrap.state_database(tmp_path / "state"))
    try:
        async with store.read() as db, db.execute("PRAGMA journal_mode") as cur:
            assert (await cur.fetchone())[0].lower() == "wal"
    finally:
        await store.close()


async def test_restart_keeps_data(tmp_path: Path) -> None:
    state = tmp_path / "state"
    ws = tmp_path / "ws"
    ws.mkdir()
    threads = ThreadStore(bootstrap.state_database(state))
    await threads.set_workspace("t1", str(ws))
    await threads.add_project(str(ws))
    await threads.close()
    reopened = ThreadStore(bootstrap.state_database(state))
    try:
        record = await reopened.get_thread("t1")
        assert record is not None and record.workspace_root == str(ws.resolve())
        assert [p["path"] for p in await reopened.list_projects()] == [str(ws.resolve())]
    finally:
        await reopened.close()


async def test_job_and_thread_store_share_one_connection(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state"))
    await state_db.aclose_stores()
    try:
        assert state_db.get_job_store().database is state_db.get_thread_store().database
        assert state_db.get_job_store().database.db_path == (
            tmp_path / "state" / f"db-v{SCHEMA_VERSION}" / "jobs.db").resolve()
    finally:
        await state_db.aclose_stores()


def test_data_dir_is_versioned_and_model_config_stays_in_state_dir(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state"))
    assert state_db.state_dir() == tmp_path / "state"
    assert state_db.data_dir() == tmp_path / "state" / f"db-v{SCHEMA_VERSION}"
    assert model_config.config_path(state_db.state_dir()) == tmp_path / "state" / "config" / "models.yaml"
    assert model_secrets.secrets_dir(state_db.state_dir()) == tmp_path / "state" / "secrets" / "models"


def test_state_dir_on_share_is_redirected_off_the_network_mount(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    monkeypatch.setenv("STUDIO_WORKSPACE", "/share/some/workspace")
    assert not str(state_db.state_dir()).startswith("/share")
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws"))
    assert state_db.state_dir() == tmp_path / "ws"


def test_second_backend_refused(tmp_path: Path) -> None:
    state = tmp_path / "state"
    holder = subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(f"""
            import sys, time
            from topdown_agent.runtime.backend_lock import hold_data_dir
            hold_data_dir({str(state)!r})
            print("held", flush=True)
            sys.stdin.read()
        """)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        probe = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(f"""
                import asyncio
                from topdown_agent.db.bootstrap import open_state
                from topdown_agent.runtime.backend_lock import DataDirBusy
                try:
                    asyncio.run(open_state({str(state)!r}))
                except DataDirBusy:
                    print("refused")
            """)],
            capture_output=True, text=True, timeout=60,
        )
        assert probe.stdout.strip() == "refused", probe.stderr
        assert not (state / f"db-v{SCHEMA_VERSION}" / "jobs.db").exists()
    finally:
        holder.communicate("", timeout=30)


@pytest.mark.parametrize("fstype, refused", [("nfs4", True), ("cifs", True), ("fuse.sshfs", True),
                                             ("smb3", True), ("ext4", False), ("overlay", False)])
async def test_network_fs_refused(tmp_path: Path, monkeypatch, fstype: str, refused: bool) -> None:
    mountinfo = tmp_path / "mountinfo"
    state = tmp_path / "with space" / "state"
    escaped = str(tmp_path / "with space").replace(" ", "\\040")
    mountinfo.write_text(
        "22 1 0:21 / / rw - ext4 /dev/root rw\n"
        f"30 22 0:40 / {escaped} rw,relatime - {fstype} server:/x rw\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(bootstrap, "MOUNTINFO", mountinfo)
    if refused:
        with pytest.raises(StateBootstrapError) as err:
            await bootstrap.open_state(state)
        assert err.value.code == "STATE_DIR_ON_NETWORK_FS"
        assert not (state / f"db-v{SCHEMA_VERSION}" / "jobs.db").exists()
    else:
        db = await bootstrap.open_state(state)
        await db.close()
