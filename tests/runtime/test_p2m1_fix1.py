"""P2-M1 fix round 1: the run record is the authority for RUN_ACTIVE, so every way a run can
leave it active with nothing running must end in a final state (opus B1/B2, cx 1-6).

Product path (real JobManager / adapter / REST, fixture ``env``) and start-up reconciliation
(fixtures ``store`` / ``manager``). Each test names the blocking finding it answers.
"""
from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import pytest

from tests.helpers.state import seed_thread
from tests.runtime.test_closeout import _node, manager, process_layer, store, svc  # noqa: F401
from tests.runtime.test_group_cancel_and_tables import (  # noqa: F401  (env is a fixture)
    _await_pid,
    _gone,
    _start,
    _until,
    env,
)
from tests.runtime.test_p04_followups import _finish_node, _manifest
from topdown_agent.runtime import run_table

TH, TAB = "th-cancel", "tab-cancel"


async def _sql(store, sql: str, args: tuple = ()) -> list[dict]:
    async with store.transaction() as db, db.execute(sql, args) as cur:
        rows = [dict(r) for r in await cur.fetchall()]
    return rows


async def _runs(store) -> list[dict]:
    return await _sql(store, "SELECT run_id, job_group_id, state, error_code, idempotency_key, "
                      "plan_json, plan_hash, finished_at FROM runs ORDER BY submitted_at")


async def _history(store) -> list[dict]:
    """The tab runs as the run history shows them (their ``runs`` rows)."""
    rows = await _sql(store, "SELECT run_id, state, error_code, finished_at FROM runs "
                      "WHERE tab_id IS NOT NULL ORDER BY submitted_at")
    return [{"run_id": r["run_id"], "aggregate_status": run_table.summary_word(r["state"], r["error_code"]),
             "finished_at": r["finished_at"]} for r in rows]


def _submit_kwargs(**kw):
    base = dict(steps=[{"step_id": "s0", "tool": "msconvert"}], edges=[], raw_paths=[],
                fasta_path=None, overrides=None, idempotency_key=None, thread_id=TH,
                panel="bottom-up", tab_id=TAB)
    base.update(kw)
    return base


async def _final(store, group: str) -> dict:
    async def done():
        r = await store.get_run(job_group_id=group)
        return r is not None and r["state"] in run_table.FINAL_STATES
    await _until(done, "the run to reach a final state")
    return await store.get_run(job_group_id=group)


# ── blocking 1: no record, no run (opus B2, cx 1) ─────────────────────────────────────────────

@pytest.mark.asyncio
async def test_b2_a_run_that_cannot_be_recorded_is_not_started(env, monkeypatch) -> None:
    async def boom(**kw):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(env["store"], "create_run", boom)
    with pytest.raises(Exception) as ei:
        await _start(env, key="K-B2")
    assert getattr(ei.value, "code", None) == "RUN_RECORD_FAILED", repr(ei.value)
    assert env["ctl"]["submitted"] == [], "nothing may start without a record"
    assert not env["adapter"]._tables.tasks
    assert await _runs(env["store"]) == []


@pytest.mark.asyncio
async def test_b2_rest_answers_503_with_the_code(env, monkeypatch) -> None:
    monkeypatch.setattr("topdown_agent.api.dag._get_adapter", lambda: env["adapter"])

    async def boom(**kw):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(env["store"], "create_run", boom)
    body = {"thread_id": TH, "panel": "bottom-up", "tab_id": TAB,
            "steps": [{"step_id": "s0", "tool": "msconvert"}]}
    resp = await env["client"].post("/dag/submit", json=body)
    assert resp.status_code == 503, resp.text
    assert resp.json()["error_code"] == "RUN_RECORD_FAILED"
    assert env["ctl"]["submitted"] == []


# ── blocking 2: any step that fails books the run (opus B1, cx 2, cx 6) ───────────────────────

@pytest.mark.asyncio
async def test_b1_a_failure_before_the_runner_exists_books_the_run_and_frees_tab_and_key(
    env, monkeypatch,
) -> None:
    """opus L2: the record is written, then the submission is cancelled while it writes the
    tab's inputs, before its runner exists."""
    from topdown_agent.agent.adapter import AgentAdapter
    good = AgentAdapter.set_tab_raw_paths

    async def bad(*a, **kw):
        raise asyncio.CancelledError()
    monkeypatch.setattr(AgentAdapter, "set_tab_raw_paths", bad)
    raw = env["tmp"] / "ws" / "l2.raw"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text("raw")
    with pytest.raises(asyncio.CancelledError):
        await env["adapter"].submit_dag_oneshot(**_submit_kwargs(idempotency_key="K-L2", raw_paths=[str(raw)]))
    (row,) = await _runs(env["store"])
    assert row["state"] == "FAILED" and row["error_code"] == "SUBMIT_FAILED", row
    assert row["finished_at"] and row["idempotency_key"] is None, "the key is free for the retry"
    assert [h["aggregate_status"] for h in await _history(env["store"])] == ["SUBMIT_FAILED"]

    monkeypatch.setattr(AgentAdapter, "set_tab_raw_paths", good)
    pre_ref, _task = await env["adapter"].submit_dag_oneshot(   # the client's retry really runs
        **_submit_kwargs(idempotency_key="K-L2", raw_paths=[str(raw)]))
    assert pre_ref.get("replayed") is None
    await _await_pid(env, 0)
    assert env["ctl"]["submitted"] == ["sleep"]
    await env["client"].post(f"/dag/runs/{pre_ref['job_group_id']}/cancel")


@pytest.mark.asyncio
async def test_b1_a_failure_after_the_workflow_returned_still_books_the_run(env, monkeypatch) -> None:
    env["ctl"]["plan"] = ["fail"]

    def boom(*a, **k):
        raise RuntimeError("summary exploded")
    monkeypatch.setattr("topdown_agent.runtime.tab_summary.aggregate_tab_status", boom)
    pre_ref, task = await _start(env)
    with pytest.raises(RuntimeError):
        await task
    row = await _final(env["store"], pre_ref["job_group_id"])
    assert row["state"] == "FAILED", row


@pytest.mark.asyncio
async def test_b1_a_closing_write_that_fails_once_is_retried(env, monkeypatch) -> None:
    """opus L3: the end-of-run booking hits a locked database once."""
    env["ctl"]["plan"] = ["fail"]
    orig = env["store"].finish_run
    calls = {"n": 0}

    async def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        return await orig(*a, **k)
    monkeypatch.setattr(env["store"], "finish_run", flaky)
    pre_ref, task = await _start(env)
    await task
    row = await _final(env["store"], pre_ref["job_group_id"])
    assert row["state"] == "FAILED" and calls["n"] >= 2


@pytest.mark.asyncio
async def test_b1_a_cancel_closes_a_run_whose_closing_write_never_landed(env, monkeypatch) -> None:
    env["ctl"]["plan"] = ["fail"]
    orig = env["store"].finish_run

    async def locked(*a, **k):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(env["store"], "finish_run", locked)
    pre_ref, task = await _start(env)
    await task
    group = pre_ref["job_group_id"]
    assert (await env["store"].get_run(job_group_id=group))["state"] == "RUNNING"
    monkeypatch.setattr(env["store"], "finish_run", orig)      # the database is back
    resp = await env["client"].post(f"/dag/runs/{group}/cancel")
    assert resp.status_code == 200, resp.text
    row = await env["store"].get_run(job_group_id=group)
    assert row["state"] in run_table.FINAL_STATES, row                 # not CANCEL_REQUESTED


@pytest.mark.asyncio
async def test_b1_cancel_of_a_run_with_no_runner_closes_it_instead_of_404(env) -> None:
    await seed_thread(env["store"], "th-cancel")
    await env["store"].create_run(
        run_id="r-orphan", thread_id=TH, panel="bottom-up", tab_id=TAB, job_group_id="g-orphan",
        plan={})
    resp = await env["client"].post("/dag/runs/g-orphan/cancel")
    assert resp.status_code == 200, resp.text
    row = await env["store"].get_run(job_group_id="g-orphan")
    # DEC-072 R3 + supplement: nothing runs it, no node, no step reused: through the cancel
    # entry that is CANCELLED (the reason says "未启动"), never FAILED
    assert row["state"] == "CANCELLED" and row["finished_at"]
    assert "未启动" in (row["error_message"] or "")
    assert [h["aggregate_status"] for h in await _history(env["store"])] == ["CANCELLED"]


@pytest.mark.asyncio
async def test_b1_cancel_of_a_running_run_with_no_runner_ends_cancelled_not_cancel_requested(env) -> None:
    await seed_thread(env["store"], "th-cancel")
    await env["store"].create_run(
        run_id="r-dead", thread_id=TH, panel="bottom-up", tab_id=TAB, job_group_id="g-dead", plan={})
    await env["store"].transition_run(run_id="r-dead", to=run_table.RUNNING)
    resp = await env["client"].post("/dag/runs/g-dead/cancel")
    assert resp.status_code == 200, resp.text
    row = await env["store"].get_run(job_group_id="g-dead")
    assert row["state"] == "CANCELLED", row   # DEC-072 R3 via cancel: CANCELLED, not CANCEL_REQUESTED
    # the tab is free again
    await env["store"].create_run(
        run_id="r-next", thread_id=TH, panel="bottom-up", tab_id=TAB, job_group_id="g-next", plan={})


@pytest.mark.asyncio
async def test_b1_a_replayed_run_cancelled_before_the_winner_registers_never_starts(env, monkeypatch) -> None:
    """cx 2: the key's winner has written the record and not registered its runner; another
    process answers the same key with that run, the client cancels it: the winner must not
    start it afterwards."""
    from topdown_agent.agent.adapter import AgentAdapter
    entered, release = asyncio.Event(), asyncio.Event()
    real = AgentAdapter.set_tab_raw_paths

    async def slow(adapter_self, **kw):     # the winner writes the tab's inputs: it waits there
        entered.set()
        await release.wait()
        return await real(adapter_self, **kw)
    monkeypatch.setattr(AgentAdapter, "set_tab_raw_paths", slow)
    raw = env["tmp"] / "ws" / "w.raw"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text("raw")
    adapter = env["adapter"]
    winner = asyncio.create_task(adapter.submit_dag_oneshot(
        **_submit_kwargs(idempotency_key="K-W", raw_paths=[str(raw)])))
    await asyncio.wait_for(entered.wait(), 20)
    raw_submit = adapter.submit_dag_oneshot.__wrapped__      # another process has no in-memory table
    replay_ref, _ = await raw_submit(adapter, **_submit_kwargs(idempotency_key="K-W", raw_paths=[str(raw)]))
    assert replay_ref.get("replayed") == "true"
    group = replay_ref["job_group_id"]
    resp = await env["client"].post(f"/dag/runs/{group}/cancel")
    assert resp.status_code == 200, resp.text
    release.set()
    _pre, task = await winner
    await asyncio.wait([task], timeout=10)
    await asyncio.sleep(0.3)
    assert env["ctl"]["submitted"] == [], "the winner started a run that was cancelled"
    assert (await env["store"].get_run(job_group_id=group))["state"] == "CANCELLED"


# ── blocking 3-5: start-up reconciliation (opus B1 回滚后再升级, cx 3, cx 4) ───────────────────

async def _active_run(store, group: str, *, tab: str | None = "tab") -> str:
    run_id = f"run-{group}"
    await seed_thread(store, "th")
    await store.create_run(run_id=run_id, thread_id="th", panel="bottom-up", tab_id=tab,
                           job_group_id=group, plan={})
    await store.transition_run(run_id=run_id, to=run_table.RUNNING)
    return run_id


async def _completed_group(store, tmp_path: Path, group: str, node: str) -> None:
    base = tmp_path / f"wf-{group}"
    await _node(store, node, base / "s1", group=group, step="s1")
    await _finish_node(store, node, base / "s1")
    _manifest(base, group, {"job_group_id": group, "template_id": "t", "steps": [
        {"step_id": "s1", "tool": "toppic", "status": "COMPLETED", "node_id": node}]})


@pytest.mark.asyncio
async def test_b3_every_active_run_is_looked_at(
    manager, store, tmp_path,
) -> None:
    await _active_run(store, "g-nohist")
    await _completed_group(store, tmp_path, "g-nohist", "n1")
    await manager.recover_tab_runs()
    (row,) = await _runs(store)
    assert row["state"] == "COMPLETED", row


@pytest.mark.asyncio
async def test_b5_a_run_without_a_tab_is_judged_like_one_with_a_tab(manager, store, tmp_path) -> None:
    await _active_run(store, "g-notab", tab=None)
    await _completed_group(store, tmp_path, "g-notab", "n2")
    await manager.recover_tab_runs()
    (row,) = await _runs(store)
    assert row["state"] == "COMPLETED", "every step had finished: not FAILED"


@pytest.mark.asyncio
async def test_b5_a_run_without_a_tab_that_never_ran_is_failed(manager, store) -> None:
    await _active_run(store, "g-notab2", tab=None)
    await manager.recover_tab_runs()
    (row,) = await _runs(store)
    assert row["state"] == "FAILED"


# ── blocking 6: overrides and annotation are execution inputs (cx 5, opus N5) ──────────────────

@pytest.mark.asyncio
async def test_b6_the_snapshot_and_the_hash_cover_overrides_and_the_annotation(env, tmp_path) -> None:
    await seed_thread(env["store"], "th-cancel")
    ann = tmp_path / "ann.tsv"
    ann.write_text("x\n")
    pre1, _ = await env["adapter"].submit_dag_oneshot(**_submit_kwargs(
        overrides={"s0": {"threads": 1}}, annotation_path=str(ann)))
    g1 = pre1["job_group_id"]
    await env["client"].post(f"/dag/runs/{g1}/cancel")
    await _final(env["store"], g1)
    pre2, _ = await env["adapter"].submit_dag_oneshot(**_submit_kwargs(
        overrides={"s0": {"threads": 2}}, annotation_path=str(ann)))
    g2 = pre2["job_group_id"]
    await env["client"].post(f"/dag/runs/{g2}/cancel")
    rows = {r["job_group_id"]: r for r in await _runs(env["store"])}
    import json
    snap1 = json.loads(rows[g1]["plan_json"])
    assert snap1.get("overrides") == {"s0": {"threads": 1}}, snap1.keys()
    assert snap1.get("annotation_path") == str(ann.resolve())
    assert rows[g1]["plan_hash"] != rows[g2]["plan_hash"], "same hash for different parameters"


@pytest.mark.asyncio
async def test_b6_a_missing_annotation_is_refused_before_anything_starts(env, tmp_path) -> None:
    with pytest.raises(Exception) as ei:
        await env["adapter"].submit_dag_oneshot(**_submit_kwargs(
            annotation_path=str(tmp_path / "nope.tsv")))
    from topdown_agent.workspace import WorkspacePathNotFoundError
    assert isinstance(ei.value, WorkspacePathNotFoundError), repr(ei.value)   # REST: 400 INPUT_NOT_FOUND
    assert env["ctl"]["submitted"] == [] and await _runs(env["store"]) == []


# ── non-blocking ───────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_n1_a_finished_step_is_no_longer_marked_queued(store, tmp_path) -> None:
    from topdown_agent.service.models import ToolResult
    await _node(store, "q1", tmp_path / "q1", group="g-q", step="s1", status="PENDING")
    await store.set_node_queued("q1", True)
    await store.finalize_node("q1", ToolResult(
        tool="toppic", run_id="run-q1", status="cancelled", output_dir=str(tmp_path / "q1"),
        output_files=(), params_used={}, exit_code=None, started_at="2026-01-01T00:00:00Z",
        finished_at="2026-01-01T00:01:00Z", duration_seconds=1.0))
    node = await store.get_node("q1")
    assert node.status == "CANCELLED" and "queued" not in (node.metadata or {}), node.metadata


@pytest.mark.asyncio
async def test_n_a_final_transition_is_the_end_the_run_history_shows(store) -> None:
    await seed_thread(store, "th")
    await store.create_run(run_id="r-m", thread_id="th", panel="bottom-up", tab_id="tab",
                           job_group_id="g-m", plan={})
    await store.transition_run(run_id="r-m", to=run_table.CANCELLED, reason="user")
    (h,) = await _history(store)
    assert h["aggregate_status"] == "CANCELLED" and h["finished_at"], h
