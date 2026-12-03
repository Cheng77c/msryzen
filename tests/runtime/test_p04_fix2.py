"""P0-4 fix round 2, review C1: a database error at startup is the moment's, not the
record's — the tab run stays open and the next start sums it up (DEC-012c §7)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from tests.runtime.test_closeout import _node, manager, process_layer, store, svc  # noqa: F401
from tests.runtime.test_p04_followups import _finish_node, _manifest, _tab_run
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.store import JobStore


async def _good_run(store: JobStore, tmp_path: Path) -> str:
    base = tmp_path / "wf"
    await _node(store, "a", base / "s1", group="g-ok", step="s1")
    await _finish_node(store, "a", base / "s1")
    _manifest(base, "g-ok", {"job_group_id": "g-ok", "template_id": "t", "steps": [
        {"step_id": "s1", "tool": "toppic", "status": "COMPLETED", "node_id": "a"}]})
    return await _tab_run(store, "g-ok")


@pytest.mark.asyncio
async def test_a_locked_database_leaves_the_run_for_the_next_start(
    manager: JobManager, store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    run_id = await _good_run(store, tmp_path)
    real = store.list_nodes_by_job_group
    calls = {"n": 0}

    async def flaky(group):
        calls["n"] += 1
        if calls["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        return await real(group)

    monkeypatch.setattr(store, "list_nodes_by_job_group", flaky)
    await manager.recover_tab_runs()
    row = await store.get_tab_run(run_id)
    assert row is not None and row["finished_at"] is None, "a locked database made it FAILED for ever"
    await manager.recover_tab_runs()                       # the next start
    row = await store.get_tab_run(run_id)
    assert row["finished_at"] is not None and row["aggregate_status"] == "COMPLETED"


@pytest.mark.asyncio
async def test_a_broken_record_is_still_closed_as_failed(
    manager: JobManager, store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    run_id = await _good_run(store, tmp_path)

    async def broken(group):
        raise TypeError("steps is not a list")

    monkeypatch.setattr(store, "list_nodes_by_job_group", broken)
    await manager.recover_tab_runs()
    row = await store.get_tab_run(run_id)
    assert row["aggregate_status"] == "FAILED" and "运行记录损坏" in row["end_reason"]
