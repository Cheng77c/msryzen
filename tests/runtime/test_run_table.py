"""P2-M1 run table: the state machine (G2-1) and the submission key (G2-2, DB level).

The oracle below is written out here, apart from ``run_table.TRANSITIONS``: a change to the
production table that the design did not ask for makes these tests fail (rule 17: the
mutated-table test shows the property test does go red).
"""
from __future__ import annotations

import asyncio
import itertools
import json
import random
import sqlite3

import aiosqlite
import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.db.bootstrap import SCHEMA_PATH, split_statements
from topdown_agent.runtime import run_table

STATES = ["QUEUED", "RUNNING", "CANCEL_REQUESTED", "NEEDS_DECISION", "INTERRUPTED",
          "COMPLETED", "FAILED", "CANCELLED"]
ORACLE = {
    "QUEUED": {"RUNNING", "CANCEL_REQUESTED", "CANCELLED", "FAILED", "INTERRUPTED"},
    "RUNNING": {"CANCEL_REQUESTED", "COMPLETED", "FAILED", "CANCELLED", "NEEDS_DECISION", "INTERRUPTED"},
    "CANCEL_REQUESTED": {"CANCELLED", "FAILED", "COMPLETED"},
    "NEEDS_DECISION": {"RUNNING", "CANCELLED", "FAILED"},
    # L3 §2.2: resumed, given up, or found not resumable
    "INTERRUPTED": {"RUNNING", "CANCELLED", "FAILED"},
    "COMPLETED": set(), "FAILED": set(), "CANCELLED": set(),
}


async def _mem_db() -> aiosqlite.Connection:
    """An in-memory database with the product schema (``db/schema.sql``)."""
    db = await aiosqlite.connect(":memory:")
    db.row_factory = aiosqlite.Row
    await db.execute("PRAGMA foreign_keys=ON")
    for stmt in split_statements(SCHEMA_PATH.read_text(encoding="utf-8")):
        await db.execute(stmt)
    await db.commit()
    return db


async def _insert(db, run_id: str, tab: str = "tab", key: str | None = None, thread: str = "t") -> None:
    await run_table.insert_run(db, run_id=run_id, job_group_id=f"g-{run_id}", thread_id=thread,
                               panel="bottom-up", tab_id=tab, plan={}, idempotency_key=key)


async def _force_state(db, run_id: str, state: str) -> None:
    """Test set-up only: put a row in ``state`` without going through the table."""
    await db.execute("UPDATE runs SET state = ? WHERE run_id = ?", (state, run_id))


async def _state(db, run_id: str) -> str:
    async with db.execute("SELECT state FROM runs WHERE run_id = ?", (run_id,)) as cur:
        return (await cur.fetchone())["state"]


async def _run_sequences(n: int, seed: int, ops_per: int = 9) -> tuple[int, int, list[str]]:
    """``n`` random operation sequences; returns (sequences, operations, violations)."""
    rng = random.Random(seed)
    db = await _mem_db()
    bad: list[str] = []
    ops = 0
    for i in range(n):
        rid = f"r{i}"
        await _insert(db, rid, tab=f"tab{i}")
        model = "QUEUED"
        trail = []
        for _ in range(ops_per):
            to = rng.choice(STATES)
            trail.append(to)
            ops += 1
            legal = to in ORACLE[model]
            try:
                changed = await run_table.apply_transition(db, rid, to)
                raised = False
            except run_table.IllegalRunTransition:
                changed, raised = False, True
            if to == model:
                ok = (not changed) and (not raised)
            elif legal:
                ok = changed and not raised
                model = to
            else:
                ok = raised and not changed
            actual = await _state(db, rid)
            if not ok or actual != model:
                bad.append(f"seq {i} {trail}: model={model} actual={actual} changed={changed} raised={raised}")
                break
    await db.close()
    return n, ops, bad


@pytest.mark.asyncio
async def test_g2_1_random_sequences_never_make_an_illegal_transition() -> None:
    n, ops, bad = await _run_sequences(1200, seed=20261003)
    assert n >= 1000 and ops >= 10000
    assert bad == [], bad[:3]


@pytest.mark.asyncio
async def test_g2_1_the_property_test_goes_red_on_a_loosened_table(monkeypatch) -> None:
    """Rule 17: a table that lets a final state move again is caught by the same test."""
    loosened = {**run_table.TRANSITIONS, "COMPLETED": frozenset({"RUNNING"})}
    monkeypatch.setattr(run_table, "TRANSITIONS", loosened)
    _n, _ops, bad = await _run_sequences(300, seed=7)
    assert bad, "a COMPLETED -> RUNNING table must be reported"


@pytest.mark.asyncio
async def test_g2_1_the_property_test_goes_red_on_a_missing_edge(monkeypatch) -> None:
    tightened = {**run_table.TRANSITIONS, "RUNNING": frozenset({"COMPLETED", "FAILED"})}
    monkeypatch.setattr(run_table, "TRANSITIONS", tightened)
    _n, _ops, bad = await _run_sequences(300, seed=8)
    assert bad


@pytest.mark.asyncio
@pytest.mark.parametrize("frm,to", list(itertools.product(STATES, STATES)))
async def test_the_whole_matrix(frm: str, to: str) -> None:
    db = await _mem_db()
    await _insert(db, "r")
    await _force_state(db, "r", frm)
    if frm == to:
        assert await run_table.apply_transition(db, "r", to) is False
    elif to in ORACLE[frm]:
        assert await run_table.apply_transition(db, "r", to) is True
    else:
        with pytest.raises(run_table.IllegalRunTransition):
            await run_table.apply_transition(db, "r", to)
        assert await _state(db, "r") == frm
    await db.close()


@pytest.mark.asyncio
async def test_an_unknown_state_is_refused_and_the_table_rejects_one_too() -> None:
    db = await _mem_db()
    await _insert(db, "r")
    with pytest.raises(run_table.IllegalRunTransition):
        await run_table.apply_transition(db, "r", "PAUSED")
    with pytest.raises(sqlite3.IntegrityError):
        await _force_state(db, "r", "PAUSED")
    await db.close()


@pytest.mark.asyncio
async def test_compare_and_set_and_missing_run() -> None:
    db = await _mem_db()
    await _insert(db, "r")
    assert await run_table.apply_transition(db, "r", "RUNNING", expect="RUNNING") is False
    assert await run_table.apply_transition(db, "r", "RUNNING", expect="QUEUED") is True
    assert await run_table.apply_transition(db, "nope", "RUNNING") is False
    await db.close()


@pytest.mark.asyncio
async def test_a_finished_run_summary_books_the_right_final_state() -> None:
    db = await _mem_db()
    for i, (summary, want) in enumerate([("COMPLETED", "COMPLETED"), ("CANCELLED", "CANCELLED"),
                                         ("FAILED", "FAILED"), ("SUBMIT_FAILED", "FAILED"),
                                         ("MIXED", "FAILED")]):
        await _insert(db, f"r{i}", tab=f"t{i}")
        assert await run_table.finish_with_summary(db, f"r{i}", summary) is True
        assert await _state(db, f"r{i}") == want
        # a second report on a final run changes nothing
        assert await run_table.finish_with_summary(db, f"r{i}", "FAILED") is False
        assert await _state(db, f"r{i}") == want
    await db.close()


@pytest.mark.asyncio
async def test_cancel_after_failure_never_turns_a_failed_run_cancelled() -> None:
    db = await _mem_db()
    await _insert(db, "r")
    await run_table.apply_transition(db, "r", "RUNNING")
    await run_table.apply_transition(db, "r", "FAILED")
    with pytest.raises(run_table.IllegalRunTransition):
        await run_table.apply_transition(db, "r", "CANCEL_REQUESTED")
    with pytest.raises(run_table.IllegalRunTransition):
        await run_table.apply_transition(db, "r", "CANCELLED")
    assert await _state(db, "r") == "FAILED"
    await db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("final", ["COMPLETED", "FAILED"])
async def test_cancel_race_lost_to_a_non_cancel_end_clears_user_cancelled(final: str) -> None:
    db = await _mem_db()
    await _insert(db, "r")
    await run_table.apply_transition(db, "r", "RUNNING")
    await run_table.apply_transition(db, "r", "CANCEL_REQUESTED", reason="stop", end_reason=run_table.USER_CANCELLED)
    assert await run_table.apply_transition(db, "r", final) is True
    async with db.execute("SELECT state, end_reason FROM runs WHERE run_id = 'r'") as cur:
        row = await cur.fetchone()
    assert row["state"] == final and row["end_reason"] is None
    await db.close()


@pytest.mark.asyncio
async def test_cancel_request_still_ends_as_user_cancelled() -> None:
    db = await _mem_db()
    await _insert(db, "r")
    await run_table.apply_transition(db, "r", "RUNNING")
    await run_table.apply_transition(db, "r", "CANCEL_REQUESTED", reason="stop", end_reason=run_table.USER_CANCELLED)
    assert await run_table.apply_transition(db, "r", "CANCELLED") is True
    async with db.execute("SELECT end_reason FROM runs WHERE run_id = 'r'") as cur:
        assert (await cur.fetchone())["end_reason"] == run_table.USER_CANCELLED
    await db.close()


# ── G2-2, database level: one submission key, one run ────────────────────────

@pytest_asyncio.fixture
async def store(tmp_path):
    st = await make_job_store(tmp_path)
    yield st
    await st.close()


def _create(store, i: int, *, key: str | None, tab: str | None):
    return store.create_run(
        run_id=f"run-{i}", job_group_id=f"grp-{i}", thread_id="th", panel="bottom-up",
        tab_id=tab, plan={"steps": [], "i": i}, idempotency_key=key)


@pytest.mark.asyncio
async def test_g2_2_a_hundred_concurrent_submissions_with_one_key_make_one_run(store) -> None:
    await seed_thread(store, "th")
    results = await asyncio.gather(
        *(_create(store, i, key="K", tab=None) for i in range(100)), return_exceptions=True)
    won = [r for r in results if not isinstance(r, BaseException)]
    replays = [r for r in results if isinstance(r, run_table.IdempotentReplay)]
    other = [r for r in results if isinstance(r, BaseException)
             and not isinstance(r, run_table.IdempotentReplay)]
    assert len(won) == 1 and len(replays) == 99 and not other, (len(won), len(replays), other[:2])
    assert len({r.run["run_id"] for r in replays}) == 1
    async with store.read() as db, db.execute("SELECT count(*) AS n FROM runs") as cur:
        assert (await cur.fetchone())["n"] == 1


@pytest.mark.asyncio
async def test_the_same_key_in_two_threads_is_two_runs(store) -> None:
    await seed_thread(store, "t1")
    await store.create_run(run_id="a", job_group_id="ga", thread_id="t1", panel="bottom-up",
                           tab_id=None, plan={}, idempotency_key="K")
    await seed_thread(store, "t2")
    await store.create_run(run_id="b", job_group_id="gb", thread_id="t2", panel="bottom-up",
                           tab_id=None, plan={}, idempotency_key="K")


@pytest.mark.asyncio
async def test_a_tab_with_an_active_run_refuses_the_next_one_until_it_ends(store) -> None:
    await seed_thread(store, "th")
    await _create(store, 1, key=None, tab="tab")
    with pytest.raises(run_table.RunActive) as ei:
        await _create(store, 2, key=None, tab="tab")
    assert ei.value.code == "RUN_ACTIVE" and ei.value.run_id == "run-1"
    assert "该流程已有运行在进行，请等待或先取消" in str(ei.value)
    await store.create_run(run_id="x", job_group_id="gx", thread_id="th", panel="bottom-up",
                           tab_id="other", plan={})                 # another tab: fine
    await store.transition_run(run_id="run-1", to="RUNNING")
    with pytest.raises(run_table.RunActive):
        await _create(store, 3, key=None, tab="tab")
    await store.transition_run(run_id="run-1", to="COMPLETED")
    await _create(store, 4, key=None, tab="tab")                    # the tab is free again


@pytest.mark.asyncio
async def test_a_hundred_concurrent_runs_on_one_tab_make_one(store) -> None:
    await seed_thread(store, "th")
    results = await asyncio.gather(
        *(_create(store, i, key=None, tab="tab") for i in range(100)), return_exceptions=True)
    assert sum(not isinstance(r, BaseException) for r in results) == 1
    assert all(isinstance(r, run_table.RunActive) for r in results if isinstance(r, BaseException))


async def _tab_snapshots(store) -> list[tuple[str, dict | None]]:
    async with store.read() as db, db.execute(
            "SELECT run_id, tab_snapshot_json FROM runs ORDER BY run_id") as cur:
        return [(r["run_id"], json.loads(r["tab_snapshot_json"]) if r["tab_snapshot_json"] else None)
                for r in await cur.fetchall()]


@pytest.mark.asyncio
async def test_a_tab_run_keeps_the_tabs_graph_on_its_run_row(store) -> None:
    """L3 §2.5: the run is the one record; the graph the tab submitted is on it (no history table)."""
    await seed_thread(store, "th")
    await store.create_run(run_id="run-1", job_group_id="grp-1", thread_id="th", panel="bottom-up",
                           tab_id="tab", plan={"steps": [], "frozen": True},
                           dag_snapshot={"steps": [{"step_id": "a"}], "edges": []})
    await _create(store, 2, key=None, tab=None)
    assert await _tab_snapshots(store) == [
        ("run-1", {"steps": [{"step_id": "a"}], "edges": []}), ("run-2", None)]


@pytest.mark.asyncio
async def test_a_replayed_create_writes_nothing(store) -> None:
    await seed_thread(store, "th")
    await _create(store, 1, key="K", tab="tab")
    with pytest.raises(run_table.IdempotentReplay):
        await _create(store, 2, key="K", tab="tab")
    assert await _tab_snapshots(store) == [("run-1", {"steps": [], "i": 1})]


@pytest.mark.asyncio
async def test_insert_non_workflow_run_and_mark_backgrounded_db() -> None:
    db = await _mem_db()
    try:
        await run_table.insert_run(
            db, run_id="bash-1", job_group_id=None, thread_id="t",
            panel=None, tab_id=None, plan={"command": "sleep 5"},
            idempotency_key="tc:call-1", kind="bash",
        )
        row = await run_table.get_run(db, run_id="bash-1")
        assert row is not None
        assert row["kind"] == "bash"
        assert row["panel"] is None
        assert row["job_group_id"] is None
        assert "backgrounded_at" in row and row["backgrounded_at"] is None
        assert row["notify"] == 0

        ts = await run_table.mark_backgrounded(db, "bash-1", at="2026-01-01T00:00:02.000000Z")
        assert ts == "2026-01-01T00:00:02.000000Z"
        after = await run_table.get_run(db, run_id="bash-1")
        assert after is not None
        assert after["notify"] == 1
        assert after["backgrounded_at"] == "2026-01-01T00:00:02.000000Z"
        assert await run_table.mark_backgrounded(db, "bash-1", at="2099-01-01T00:00:00.000000Z") == ts
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_store_create_job_run_and_mark_backgrounded_publish_and_stop(store) -> None:
    from topdown_agent.runtime import task_lifecycle, thread_events

    await seed_thread(store, "th")
    created = await store.create_job_run(
        run_id="bash-s1", kind="bash", thread_id="th",
        options={"idempotency_key": "tc:c1", "plan": {"cmd": "echo hi"}, "state": run_table.RUNNING},
    )
    assert created["kind"] == "bash"
    assert created["state"] == run_table.RUNNING
    assert created["backgrounded_at"] is None

    active = await store.list_active_run_records()
    by_id = {r["run_id"]: r for r in active}
    assert by_id["bash-s1"]["kind"] == "bash"

    sub = thread_events.subscribe()
    try:
        bg_at = await store.mark_backgrounded("bash-s1", at="2026-01-01T00:00:05.000000Z")
        assert bg_at == "2026-01-01T00:00:05.000000Z"
        ev = await asyncio.wait_for(anext(sub), timeout=1.0)
        assert (ev.thread_id, ev.topic) == ("th", "jobs")
    finally:
        await sub.aclose()

    kicks: list[str] = []
    unreg = run_table.register_outbox_kick(kicks.append)
    try:
        await store.create_job_run(
            run_id="bash-s2", kind="bash", thread_id="th",
            options={"state": run_table.RUNNING, "notify": 0},
        )
        assert await store.transition_run(run_id="bash-s2", to=run_table.COMPLETED) is True
        assert kicks == []
        assert await store.mark_backgrounded("bash-s2") is not None
        assert kicks == ["th"]
    finally:
        unreg()

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(task_lifecycle, "shutting_down", lambda: True)
        with pytest.raises(run_table.BackendStopping):
            await store.create_job_run(run_id="bash-s3", kind="bash", thread_id="th")


@pytest.mark.asyncio
async def test_interrupted_resume_updates_owner_checks_active_and_enqueues_notice(store) -> None:
    from topdown_agent.runtime import supervision

    await seed_thread(store, "t")
    async with store.transaction() as db:
        await _insert(db, "r-prev", tab="tab1", key="k-prev")
        await run_table.apply_transition(
            db, "r-prev", run_table.INTERRUPTED, error_code=run_table.BACKEND_CRASH,
            error_message="stale error", end_reason="crashed",
        )
        await db.execute("UPDATE runs SET owner_pid = 999999, owner_ctime = 1.0 WHERE run_id = 'r-prev'")
        await _insert(db, "r-new", tab="tab1", key="k-new")
        with pytest.raises(run_table.RunActive):
            await run_table.apply_transition(db, "r-prev", run_table.RUNNING, expect=run_table.INTERRUPTED)

        await run_table.apply_transition(db, "r-new", run_table.CANCELLED)
        updated = await run_table.resume_run(db, "r-prev", auto=True)
        assert updated is not None
        assert updated["state"] == run_table.RUNNING and updated["attempt"] == 2
        assert (updated["owner_pid"], updated["owner_ctime"]) == supervision.self_owner()
        assert updated["error_message"] is None and updated["end_reason"] is None

        async with db.execute("SELECT event, facts_json FROM wake_outbox WHERE run_id = 'r-prev'") as cur:
            events = [dict(r) for r in await cur.fetchall()]
        assert [e["event"] for e in events] == ["resumed"]


@pytest.mark.asyncio
async def test_resume_impossible_enqueues_final_notice_when_request_id_present(store) -> None:
    await seed_thread(store, "t")
    async with store.transaction() as db:
        await db.execute(
            "INSERT INTO agent_request (request_id, thread_id, opened_by, state, created_at, updated_at) "
            "VALUES ('req-1', 't', 'goal', 'working', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
        )
        await run_table.insert_run(
            db, run_id="r-imp", job_group_id="g-imp", thread_id="t",
            panel="bottom-up", tab_id="tab1", plan={}, request_id="req-1", notify=0,
        )
        await run_table.apply_transition(
            db, "r-imp", run_table.INTERRUPTED, error_code=run_table.BACKEND_CRASH,
        )
        await run_table.apply_transition(
            db, "r-imp", run_table.FAILED, error_code="RESUME_IMPOSSIBLE",
            error_message="plan damaged", release_key=True,
        )
        async with db.execute("SELECT event FROM wake_outbox WHERE run_id = 'r-imp'") as cur:
            events = [r["event"] for r in await cur.fetchall()]
        assert events == ["interrupted", "final"]


@pytest.mark.asyncio
async def test_merge_run_metadata_preserves_existing_and_updates_fields(store) -> None:
    await seed_thread(store, "t-meta")
    await store.create_job_run(
        run_id="r-sub-1", kind="subagent", thread_id="t-meta",
        options={"metadata": {"tool_name": "topfd", "workspace_root": "/w"}},
    )
    async with store.transaction() as db:
        ok_direct = await run_table.merge_run_metadata(
            db, "r-sub-1", {"result_path": ".msryzen/runs/r-sub-1/result.json"},
        )
        missing = await run_table.merge_run_metadata(db, "no-such-run", {"x": 1})
    assert ok_direct is True
    assert missing is False

    ok_store = await store.merge_run_metadata("r-sub-1", {"usage": {"input_tokens": 120, "output_tokens": 45}})
    assert ok_store is True
    meta = await store.get_run_metadata("r-sub-1")
    assert meta == {
        "tool_name": "topfd",
        "workspace_root": "/w",
        "result_path": ".msryzen/runs/r-sub-1/result.json",
        "usage": {"input_tokens": 120, "output_tokens": 45},
    }
    assert await store.merge_run_metadata("r-sub-1", {}) is False
