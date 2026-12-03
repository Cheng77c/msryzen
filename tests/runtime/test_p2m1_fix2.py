"""P2-M1 fix round 2 (cx recheck of c14c10df): the four blocking findings.

1. (the history table and its damaged JSON are gone: the run history is the ``runs`` rows,
   whose JSON columns the schema checks);
2. a failed compensating write is retried in the background until it lands, and a replay of a
   run nothing runs closes it first;
3. a cancel respects a run another live backend executes;
4. (an older build's history word is gone with the history table.)
"""
from __future__ import annotations

import asyncio

import sqlite3
import subprocess
import sys

import psutil
import pytest

from topdown_agent.runtime import run_table
from tests.runtime.test_closeout import TH as NODE_TH
from tests.runtime.test_closeout import _node, manager, process_layer, store, svc  # noqa: F401
from tests.runtime.test_group_cancel_and_tables import _start, _until, env  # noqa: F401
from tests.runtime.test_p2m1_fix1 import (
    TAB, TH, _runs, _submit_kwargs,
)
from tests.helpers.state import seed_thread


@pytest.fixture(autouse=True)
def _fast_backoff(monkeypatch):
    from topdown_agent.agent.adapter import AgentAdapter
    monkeypatch.setattr(AgentAdapter, "_COMPENSATE_BACKOFF", (0.05, 0.05, 0.1), raising=False)


# ── 2: compensation, no orphan ────────────────────────────────────────────────────────────────

class _Flaky:
    """Fails the first ``n`` calls of ``finish_run`` like a locked database."""

    def __init__(self, store, monkeypatch, n: int) -> None:
        self.calls, self.n, self.orig = 0, n, store.finish_run
        monkeypatch.setattr(store, "finish_run", self)

    async def __call__(self, *a, **k):
        self.calls += 1
        if self.calls <= self.n:
            raise sqlite3.OperationalError("database is locked")
        return await self.orig(*a, **k)


@pytest.mark.asyncio
async def test_f2_a_failed_bookkeeping_of_an_unstarted_run_is_retried_until_it_lands(
    env, monkeypatch,
) -> None:
    from topdown_agent.agent.adapter import AgentAdapter

    async def bad(*a, **kw):        # the run is recorded, then cancelled before its runner exists
        raise asyncio.CancelledError()
    monkeypatch.setattr(AgentAdapter, "set_tab_raw_paths", bad)
    raw = env["tmp"] / "ws" / "f2.raw"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text("raw")
    flaky = _Flaky(env["store"], monkeypatch, 4)
    with pytest.raises(asyncio.CancelledError):
        await env["adapter"].submit_dag_oneshot(**_submit_kwargs(idempotency_key="K-F2A", raw_paths=[str(raw)]))

    async def closed():
        rows = await _runs(env["store"])
        return bool(rows) and rows[0]["state"] in run_table.FINAL_STATES
    await _until(closed, "the compensation to book the unstarted run", timeout=10)
    (row,) = await _runs(env["store"])
    assert row["state"] == "FAILED" and row["idempotency_key"] is None, row
    assert flaky.calls >= 5


@pytest.mark.asyncio
async def test_f2_a_closing_write_that_fails_past_the_inline_retries_still_lands(
    env, monkeypatch,
) -> None:
    env["ctl"]["plan"] = ["fail"]
    flaky = _Flaky(env["store"], monkeypatch, 5)          # the inline loop gives up after 3
    pre_ref, task = await _start(env)
    await task

    async def closed():
        r = await env["store"].get_run(job_group_id=pre_ref["job_group_id"])
        return r["state"] in run_table.FINAL_STATES
    await _until(closed, "the background compensation", timeout=10)
    assert flaky.calls >= 6
    assert (await env["store"].get_run(job_group_id=pre_ref["job_group_id"]))["state"] == "FAILED"


@pytest.mark.asyncio
async def test_f2_a_replay_of_a_run_nothing_runs_closes_it_first(env) -> None:
    """The record is active, no runner, no node: the answer must not be 'running'."""
    await seed_thread(env["store"], TH)
    await env["store"].create_run(
        run_id="r-orph", thread_id=TH, panel="bottom-up", tab_id=TAB, job_group_id="g-orph",
        plan={}, idempotency_key="K-ORPH")
    await env["store"].transition_run(run_id="r-orph", to=run_table.RUNNING)
    pre_ref, _task = await env["adapter"].submit_dag_oneshot(**_submit_kwargs(idempotency_key="K-ORPH"))
    row = await env["store"].get_run(run_id="r-orph")
    assert row["state"] == "FAILED" and row["finished_at"], row
    assert "未启动" in (row["error_message"] or ""), row
    assert row["idempotency_key"] is None
    assert pre_ref["job_group_id"] == "g-orph" and pre_ref.get("replayed") == "true"
    assert env["ctl"]["submitted"] == []


@pytest.mark.asyncio
async def test_f2_a_replay_of_a_run_that_is_really_running_is_left_alone(env) -> None:
    pre_ref, _task = await _start(env, key="K-LIVE")
    again, _ = await env["adapter"].submit_dag_oneshot(**_submit_kwargs(idempotency_key="K-LIVE"))
    assert again["job_group_id"] == pre_ref["job_group_id"]
    row = await env["store"].get_run(job_group_id=pre_ref["job_group_id"])
    assert row["state"] not in run_table.FINAL_STATES, row
    await env["client"].post(f"/dag/runs/{pre_ref['job_group_id']}/cancel")


# ── 3: cancel respects another live backend ───────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_f3_cancel_leaves_a_run_another_live_backend_executes(env, tmp_path) -> None:
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        assert other.pid > 1
        ctime = psutil.Process(other.pid).create_time()
        store = env["store"]
        await seed_thread(store, TH)
        await seed_thread(store, NODE_TH)
        await store.create_run(
            run_id="r-far", thread_id=TH, panel="bottom-up", tab_id=TAB, job_group_id="g-far", plan={})
        await store.transition_run(run_id="r-far", to=run_table.RUNNING)
        await _node(store, "n-far", tmp_path / "far" / "s1", group="g-far", step="s1", register=False)
        await store.upsert_active_run("n-far", "run-n-far", node_run_id="nr", owner_pid=other.pid,
                                      owner_ctime=ctime)
        resp = await env["client"].post("/dag/runs/g-far/cancel")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body.get("foreign_owner") is True and body["nodes_cancelled"] == [], body
        row = await store.get_run(job_group_id="g-far")
        assert row["state"] == "CANCEL_REQUESTED" and not row["finished_at"], row
        assert (await store.get_node("n-far")).status == "RUNNING"
        with pytest.raises(run_table.RunActive):              # the tab is not released
            await store.create_run(run_id="r-next", thread_id=TH, panel="bottom-up", tab_id=TAB,
                                   job_group_id="g-next", plan={})
    finally:
        other.terminate()
        other.wait(10)


@pytest.mark.asyncio
async def test_f3_cancel_closes_a_run_whose_owner_is_gone(env, tmp_path) -> None:
    other = subprocess.Popen([sys.executable, "-c", "pass"])
    other.wait(10)                                            # a dead owner
    store = env["store"]
    await seed_thread(store, TH)
    await seed_thread(store, NODE_TH)
    await store.create_run(
        run_id="r-dead2", thread_id=TH, panel="bottom-up", tab_id=TAB, job_group_id="g-dead2", plan={})
    await store.transition_run(run_id="r-dead2", to=run_table.RUNNING)
    await _node(store, "n-dead2", tmp_path / "d2" / "s1", group="g-dead2", step="s1", register=False)
    await store.upsert_active_run("n-dead2", "run-n-dead2", node_run_id="nr", owner_pid=other.pid,
                                  owner_ctime=1.0)
    resp = await env["client"].post("/dag/runs/g-dead2/cancel")
    assert resp.status_code == 200 and not resp.json().get("foreign_owner"), resp.text
    assert (await store.get_run(job_group_id="g-dead2"))["state"] in run_table.FINAL_STATES


