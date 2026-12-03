"""A tab's run history is its ``runs`` rows (L3 §2.5; there is no history table).

These cover: the run as recorded and read back, its end with the reason and the steps that
never got a node, list ordering newest-first and paging, and that no history table exists, so a
reader left behind fails loudly (L3 §2.7 A11).
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, record_tab_run
from topdown_agent.runtime.store import JobStore


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:  # type: ignore[misc]
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


@pytest.mark.asyncio
async def test_a11_there_is_no_history_table(store: JobStore) -> None:
    """A11: the schema has no second copy of a run; a reader or writer of the old table that was
    left behind raises instead of reading nothing."""
    async with store.read() as db:
        cursor = await db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'dag_tab%'")
        assert await cursor.fetchall() == []
        with pytest.raises(sqlite3.OperationalError, match="no such table"):
            await db.execute("SELECT run_id FROM dag" + "_tab_runs")


@pytest.mark.asyncio
async def test_insert_and_get_roundtrip(store: JobStore) -> None:
    submitted = await record_tab_run(store, run_id="run-1",
        thread_id="t-1",
        panel="bottom-up",
        tab_id="tab-1",
        job_group_id="jg-1",
        dag_snapshot={"steps": [{"step_id": "a"}], "edges": []},
        metadata={"raw_paths": ["/data/x.raw"]},
    )
    assert isinstance(submitted, str)

    row = await store.get_tab_run("run-1")
    assert row is not None
    assert row["run_id"] == "run-1"
    assert row["thread_id"] == "t-1"
    assert row["panel"] == "bottom-up"
    assert row["tab_id"] == "tab-1"
    assert row["job_group_id"] == "jg-1"
    assert row["dag_snapshot"]["steps"][0]["step_id"] == "a"
    assert row["metadata"]["raw_paths"] == ["/data/x.raw"]
    assert row["submitted_at"] == submitted
    assert row["finished_at"] is None
    assert row["aggregate_status"] is None


@pytest.mark.asyncio
async def test_get_missing_returns_none(store: JobStore) -> None:
    assert await store.get_tab_run("nope") is None


@pytest.mark.asyncio
async def test_finish_run_sets_terminal_status_and_timestamp(store: JobStore) -> None:
    await record_tab_run(store, run_id="run-finished",
        thread_id="t-1", panel="bottom-up", tab_id="tab-1",
        job_group_id="jg-finished", dag_snapshot={},
    )

    assert await store.finish_run(
        "run-finished", aggregate_status="COMPLETED",
    ) is True

    row = await store.get_tab_run("run-finished")
    assert row is not None
    assert row["aggregate_status"] == "COMPLETED"
    assert row["finished_at"]
    assert await store.finish_run(
        "run-finished", aggregate_status="FAILED",
    ) is False
    row = await store.get_tab_run("run-finished")
    assert row is not None
    assert row["aggregate_status"] == "COMPLETED"
    assert await store.finish_run(
        "missing", aggregate_status="FAILED",
    ) is False


@pytest.mark.asyncio
async def test_the_end_keeps_its_reason_and_the_steps_that_never_ran_on_the_run(store: JobStore) -> None:
    """L3 §10 S2 acceptance 2: ``end_reason``, ``step_errors_json`` and ``tab_snapshot_json``
    are on the run, and read back as the run history's fields."""
    await record_tab_run(store, run_id="run-r", thread_id="t-1", panel="bottom-up",
                         tab_id="tab-1", job_group_id="jg-r",
                         dag_snapshot={"steps": [{"step_id": "a"}], "edges": []})
    errors = {"b": {"tool": "x", "status": "SUBMIT_FAILED", "error": "refused"}}
    assert await store.finish_run("run-r", aggregate_status="SUBMIT_FAILED", reason="why",
                                  step_errors=errors) is True
    async with store.read() as db, db.execute(
            "SELECT state, error_code, end_reason, step_errors_json, tab_snapshot_json "
            "FROM runs WHERE run_id = 'run-r'") as cur:
        r = dict(await cur.fetchone())
    assert (r["state"], r["error_code"], r["end_reason"]) == ("FAILED", "SUBMIT_FAILED", "why")
    assert r["step_errors_json"] and r["tab_snapshot_json"]
    row = await store.get_tab_run("run-r")
    assert row["aggregate_status"] == "SUBMIT_FAILED"
    assert row["step_errors"] == errors and row["end_reason"] == "why"
    assert row["dag_snapshot"] == {"steps": [{"step_id": "a"}], "edges": []}


@pytest.mark.asyncio
async def test_an_interrupted_run_shows_as_interrupted_with_its_end(store: JobStore) -> None:
    await record_tab_run(store, run_id="run-i", thread_id="t-1", panel="bottom-up",
                         tab_id="tab-1", job_group_id="jg-i")
    await store.transition_run(run_id="run-i", to="RUNNING")
    await store.transition_run(run_id="run-i", to="INTERRUPTED", error_code="BACKEND_SHUTDOWN")
    (row,) = await store.list_tab_runs(thread_id="t-1", panel="bottom-up", tab_id="tab-1")
    assert row["aggregate_status"] == "INTERRUPTED" and row["finished_at"]


@pytest.mark.asyncio
async def test_list_newest_first(store: JobStore) -> None:
    # Insert with explicit timestamps to control order independent of clock.
    await record_tab_run(store, run_id="run-old",
        thread_id="t-1", panel="bottom-up", tab_id="tab-1",
        job_group_id="jg-old", dag_snapshot={"steps": [], "edges": []},
        submitted_at="2026-05-17T10:00:00Z", ended="COMPLETED",
    )
    await record_tab_run(store, run_id="run-new",
        thread_id="t-1", panel="bottom-up", tab_id="tab-1",
        job_group_id="jg-new", dag_snapshot={"steps": [], "edges": []},
        submitted_at="2026-05-18T10:00:00Z",
    )
    rows = await store.list_tab_runs(
        thread_id="t-1", panel="bottom-up", tab_id="tab-1",
    )
    assert [r["run_id"] for r in rows] == ["run-new", "run-old"]
    # list_tab_runs deliberately omits the heavy dag_snapshot field
    assert "dag_snapshot" not in rows[0]


@pytest.mark.asyncio
async def test_list_filters_by_tab(store: JobStore) -> None:
    for i, tab in enumerate(("tab-A", "tab-A", "tab-B")):
        await record_tab_run(store, run_id=f"run-{i}",
            thread_id="t-1", panel="bottom-up", tab_id=tab,
            job_group_id=f"jg-{i}", dag_snapshot={}, ended="COMPLETED",
        )
    rows_a = await store.list_tab_runs(
        thread_id="t-1", panel="bottom-up", tab_id="tab-A",
    )
    assert len(rows_a) == 2
    assert all(r["tab_id"] == "tab-A" for r in rows_a)


@pytest.mark.asyncio
async def test_list_pagination(store: JobStore) -> None:
    for i in range(5):
        await record_tab_run(store, run_id=f"r-{i}",
            thread_id="t-1", panel="bottom-up", tab_id="tab-1",
            job_group_id=f"jg-{i}", dag_snapshot={},
            submitted_at=f"2026-05-{10+i:02d}T10:00:00Z", ended="COMPLETED",
        )
    page1 = await store.list_tab_runs(
        thread_id="t-1", panel="bottom-up", tab_id="tab-1",
        limit=2, offset=0,
    )
    page2 = await store.list_tab_runs(
        thread_id="t-1", panel="bottom-up", tab_id="tab-1",
        limit=2, offset=2,
    )
    assert [r["run_id"] for r in page1] == ["r-4", "r-3"]
    assert [r["run_id"] for r in page2] == ["r-2", "r-1"]


@pytest.mark.asyncio
async def test_invalid_panel_rejected(store: JobStore) -> None:
    with pytest.raises(ValueError, match="panel must be"):
        await record_tab_run(store, run_id="r-x",
            thread_id="t-1", panel="middle", tab_id="tab-1",
            job_group_id="jg-1", dag_snapshot={},
        )
