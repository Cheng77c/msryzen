"""P2-M1 through the product path: submission key, RUN_ACTIVE, cancel, queued steps.

Uses the fixture of the group-cancel tests (the real JobManager and real child
processes; the workflow runner is replaced by one that submits the steps of
``ctl['plan']``).
"""
from __future__ import annotations

import asyncio
import sqlite3
import time
from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread, state_db_file
from tests.runtime._real_backend import real_input
from tests.runtime.test_group_cancel_and_tables import (  # noqa: F401  (env is a fixture)
    _await_pid,
    _gone,
    _start,
    _until,
    env,
)
from topdown_agent.runtime import run_table


async def _run_row(env, group: str) -> dict:
    row = await env["store"].get_run(job_group_id=group)
    assert row is not None, f"no runs row for {group}"
    return row


@pytest.mark.asyncio
async def test_g2_2_a_hundred_concurrent_submissions_with_one_key_start_one_run(env) -> None:
    """The in-memory table is bypassed (the unwrapped method): the database decides."""
    await seed_thread(env["store"], "th-cancel")
    env["ctl"]["plan"] = ["sleep"]
    adapter = env["adapter"]
    raw = adapter.submit_dag_oneshot.__wrapped__

    async def one():
        return await raw(
            adapter, steps=[{"step_id": "s0", "tool": "msconvert"}], edges=[], raw_paths=[],
            fasta_path=None, overrides=None, idempotency_key="KEY-1", thread_id="th-cancel",
            panel="bottom-up", tab_id="tab-cancel")

    results = await asyncio.gather(*(one() for _ in range(100)), return_exceptions=True)
    errs = [r for r in results if isinstance(r, BaseException)]
    # the losers either read the winner's row up front or lose the insert: both answer with it
    refs = [r[0] for r in results if not isinstance(r, BaseException)]
    assert len(refs) + len(errs) == 100
    assert not [e for e in errs if not isinstance(e, run_table.RunActive)], errs[:2]
    groups = {r["job_group_id"] for r in refs}
    assert len(groups) == 1, groups
    async with env["store"].read() as db, db.execute("SELECT count(*) AS n FROM runs") as cur:
        assert (await cur.fetchone())["n"] == 1
    await _until(lambda: len(env["ctl"]["submitted"]) >= 1, "the one run to start")
    assert env["ctl"]["submitted"] == ["sleep"]
    group = groups.pop()
    pid = await _await_pid(env, 0)
    resp = await env["client"].post(f"/dag/runs/{group}/cancel")
    assert resp.status_code == 200, resp.text
    await _until(lambda: _gone(pid), "the child to end")


@pytest.mark.asyncio
async def test_g2_2_a_key_used_before_a_restart_answers_with_the_same_run(env) -> None:
    env["ctl"]["plan"] = ["sleep"]
    first, task = await _start(env, key="KEY-R")
    group = first["job_group_id"]
    pid = await _await_pid(env, 0)
    # a restart forgets the in-memory tables; the runs row does not
    tables = env["jm"].pipeline_tables
    tables.pipeline_idem.clear() if hasattr(tables.pipeline_idem, "clear") else None
    again, _ = await _start(env, key="KEY-R")
    assert again["job_group_id"] == group
    assert env["ctl"]["submitted"] == ["sleep"], "no second run may start"
    resp = await env["client"].post(f"/dag/runs/{group}/cancel")
    assert resp.status_code == 200
    await _until(lambda: _gone(pid), "the child to end")


@pytest.mark.asyncio
async def test_g2_2_a_rest_submitted_run_is_cancelled_as_a_whole(env, monkeypatch) -> None:
    """POST /dag/submit, then POST /dag/runs/<group>/cancel: the runs row ends CANCELLED."""
    await seed_thread(env["store"], "th-cancel")
    monkeypatch.setattr("topdown_agent.api.dag._get_adapter", lambda: env["adapter"])
    env["ctl"]["plan"] = ["sleep", "sleep"]
    body = {"thread_id": "th-cancel", "panel": "bottom-up", "tab_id": "tab-cancel",
            "steps": [{"step_id": "s0", "tool": "msconvert"}], "idempotency_key": "KEY-REST"}
    resp = await env["client"].post("/dag/submit", json=body)
    assert resp.status_code == 200, resp.text
    group = resp.json()["pre_ref"]["job_group_id"]
    pid = await _await_pid(env, 0)
    row = await _run_row(env, group)
    assert row["state"] in ("QUEUED", "RUNNING") and row["idempotency_key"] == "KEY-REST"

    resp = await env["client"].post(f"/dag/runs/{group}/cancel")
    assert resp.status_code == 200, resp.text
    await _until(lambda: _gone(pid), "the child to end")

    async def final():
        return (await _run_row(env, group))["state"] in run_table.FINAL_STATES
    await _until(final, "the run to reach a final state")
    row = await _run_row(env, group)
    assert row["state"] == "CANCELLED" and row["finished_at"]
    assert env["ctl"]["submitted"] == ["sleep"], "the queued step never started"


@pytest.mark.asyncio
async def test_run_active_on_the_same_tab_is_a_409_with_the_written_reason(env, monkeypatch) -> None:
    await seed_thread(env["store"], "th-cancel")
    monkeypatch.setattr("topdown_agent.api.dag._get_adapter", lambda: env["adapter"])
    env["ctl"]["plan"] = ["sleep"]
    body = {"thread_id": "th-cancel", "panel": "bottom-up", "tab_id": "tab-cancel",
            "steps": [{"step_id": "s0", "tool": "msconvert"}]}
    first = await env["client"].post("/dag/submit", json=body)
    assert first.status_code == 200, first.text
    group = first.json()["pre_ref"]["job_group_id"]
    pid = await _await_pid(env, 0)

    second = await env["client"].post("/dag/submit", json=body)
    assert second.status_code == 409, second.text
    j = second.json()
    assert j["error_code"] == "RUN_ACTIVE" and "该流程已有运行在进行，请等待或先取消" in j["message"]
    assert env["ctl"]["submitted"] == ["sleep"]

    await env["client"].post(f"/dag/runs/{group}/cancel")
    await _until(lambda: _gone(pid), "the child to end")

    async def final():
        return (await _run_row(env, group))["state"] in run_table.FINAL_STATES
    await _until(final, "the first run to end")
    env["ctl"]["plan"] = ["sleep"]
    (env["ctl"]["dirs"][0] / "step.pid").unlink()          # both runs use the same step directory
    third = await env["client"].post("/dag/submit", json=body)       # the tab is free again
    assert third.status_code == 200, third.text
    g3 = third.json()["pre_ref"]["job_group_id"]
    pid3 = await _await_pid(env, 1)
    await env["client"].post(f"/dag/runs/{g3}/cancel")
    await _until(lambda: _gone(pid3), "the child to end")


@pytest.mark.asyncio
async def test_a_stale_tab_version_is_refused_before_anything_starts(env, monkeypatch) -> None:
    monkeypatch.setattr("topdown_agent.api.dag._get_adapter", lambda: env["adapter"])
    body = {"thread_id": "th-cancel", "panel": "bottom-up", "tab_id": "tab-cancel",
            "steps": [{"step_id": "s0", "tool": "msconvert"}], "tab_version": 41}
    resp = await env["client"].post("/dag/submit", json=body)
    assert resp.status_code == 409, resp.text
    assert resp.json()["error_code"] == "STALE_TAB_VERSION"
    assert env["ctl"]["submitted"] == []
    assert await env["store"].get_run(thread_id="th-cancel", idempotency_key="x") is None


@pytest.mark.asyncio
async def test_a_run_ends_in_the_state_the_summary_says(env) -> None:
    env["ctl"]["plan"] = ["fail"]
    pre_ref, task = await _start(env)
    group = pre_ref["job_group_id"]

    async def final():
        return (await _run_row(env, group))["state"] in run_table.FINAL_STATES
    await _until(final, "the run to end")
    row = await _run_row(env, group)
    assert row["state"] == "FAILED" and row["started_at"] and row["finished_at"]


# ── N25: a step waiting for room on the host is a visible, cancellable PENDING node ──

@pytest.mark.asyncio
async def test_n25_a_queued_step_is_pending_with_queued_and_cancel_run_cancels_it(env, monkeypatch) -> None:
    jm, store = env["jm"], env["store"]
    release = asyncio.Event()
    started: list[str] = []

    async def runner(job_manager, *, job_group_id, output_root, **kw):
        async def admit():
            await release.wait()                       # the resource gate, held by someone else
        out = Path(output_root) / "q0"
        out.mkdir(parents=True, exist_ok=True)
        started.append("q0")
        ref = await job_manager.submit_step(
            tool="toppic", input_specs=[real_input(Path(output_root).parent / "in")],
            output_dir=str(out), params={"mode": "sleep"}, job_group_id=job_group_id,
            metadata={"workflow_step_id": "s0"}, admit=admit,
            # the real runner attributes every lineage root to its conversation; the status
            # reader (p5-n1, 43f5e5e3) only shows a thread the nodes of its own roots
            thread_id="th-cancel")
        await job_manager._await_node(ref.node_id)

    monkeypatch.setattr("topdown_agent.runtime.dag_runner.submit_workflow", runner)
    pre_ref, task = await _start(env)
    group = pre_ref["job_group_id"]

    async def queued():
        nodes = await store.list_nodes_by_job_group(group)
        return len(nodes) == 1 and nodes[0].status == "PENDING" and nodes[0].metadata.get("queued") is True
    await _until(queued, "the waiting step to be a PENDING node with queued")

    monkeypatch.setattr("topdown_agent.api.trees.get_job_store", lambda: store)
    resp = await env["client"].get(
        "/dag-tab-status", params={"thread_id": "th-cancel", "tab_id": "tab-cancel",
                                   "job_group_id": group})
    assert resp.status_code == 200, resp.text
    step = resp.json()["steps"]["s0"]
    assert step["status"] == "PENDING" and step["queued"] is True

    resp = await env["client"].post(f"/dag/runs/{group}/cancel")
    assert resp.status_code == 200, resp.text
    nodes = await store.list_nodes_by_job_group(group)
    assert [n.status for n in nodes] == ["CANCELLED"]
    assert task.done()

    async def final():
        return (await _run_row(env, group))["state"] in run_table.FINAL_STATES
    await _until(final, "the run to end")
    assert (await _run_row(env, group))["state"] == "CANCELLED"


@pytest.mark.asyncio
async def test_n25_an_admitted_step_loses_its_queued_flag(env, monkeypatch) -> None:
    store = env["store"]
    seen: dict = {}

    async def runner(job_manager, *, job_group_id, output_root, **kw):
        async def admit():
            nodes = await store.list_nodes_by_job_group(job_group_id)
            seen["during"] = [(n.status, n.metadata.get("queued")) for n in nodes]
        out = Path(output_root) / "a0"
        out.mkdir(parents=True, exist_ok=True)
        ref = await job_manager.submit_step(
            tool="toppic", input_specs=[real_input(Path(output_root).parent / "in")],
            output_dir=str(out), params={"mode": "sleep"}, job_group_id=job_group_id,
            thread_id=kw.get("thread_id"), metadata={"workflow_step_id": "s0"}, admit=admit)
        seen["ref"] = ref
        await asyncio.sleep(300)

    monkeypatch.setattr("topdown_agent.runtime.dag_runner.submit_workflow", runner)
    pre_ref, task = await _start(env)
    group = pre_ref["job_group_id"]
    await _until(lambda: "ref" in seen, "the step to be admitted")
    assert seen["during"] == [("PENDING", True)]
    nodes = await store.list_nodes_by_job_group(group)
    assert nodes[0].metadata.get("queued") is None and nodes[0].status == "RUNNING"
    pid = await _await_pid_by_dir(nodes[0].output_dir)
    resp = await env["client"].post(f"/dag/runs/{group}/cancel")
    assert resp.status_code == 200
    await _until(lambda: _gone(pid), "the child to end")


async def _await_pid_by_dir(out_dir: str) -> int:
    pidfile = Path(out_dir) / "step.pid"

    async def written():
        return pidfile.exists() and pidfile.read_text() != ""
    await _until(written, "the step's process to start")
    return int(pidfile.read_text())


# ── restart: a run whose runner died with the backend is closed, with or without a tab ──

@pytest.mark.asyncio
async def test_restart_closes_runs_whose_runner_is_gone_with_or_without_a_tab(env) -> None:
    store, jm = env["store"], env["jm"]
    await seed_thread(store, "th")
    await store.create_run(run_id="with-tab", job_group_id="g-tab", thread_id="th", panel="bottom-up",
                           tab_id="tab-x", plan={})
    await store.transition_run(run_id="with-tab", to="RUNNING")
    await store.create_run(run_id="no-tab", job_group_id="g-notab", thread_id="th", panel="bottom-up",
                           tab_id=None, plan={})
    await store.transition_run(run_id="no-tab", to="RUNNING")
    done = await jm.recover_tab_runs()
    assert sorted(done) == ["no-tab", "with-tab"]
    for rid in ("with-tab", "no-tab"):
        row = await store.get_run(run_id=rid)
        assert row["state"] == "FAILED" and row["finished_at"], row
    # and the tab is free again
    await store.create_run(run_id="next", job_group_id="g-next", thread_id="th", panel="bottom-up",
                           tab_id="tab-x", plan={})


@pytest.mark.asyncio
async def test_a_run_with_a_live_runner_is_left_alone_by_recovery(env) -> None:
    env["ctl"]["plan"] = ["sleep"]
    pre_ref, task = await _start(env)
    group = pre_ref["job_group_id"]
    pid = await _await_pid(env, 0)
    assert await env["jm"].recover_tab_runs() == []
    assert (await _run_row(env, group))["state"] == "RUNNING"
    resp = await env["client"].post(f"/dag/runs/{group}/cancel")
    assert resp.status_code == 200
    await _until(lambda: _gone(pid), "the child to end")


# ── G2-2, the variants a single store and a single connection cannot show (opus N6) ──────────

def _insert_args(i: int, key: str | None = "KEY-MC") -> dict:
    return dict(run_id=f"r-{i}-{id(object())}", thread_id="th-mc", panel="bottom-up",
                tab_id=None, job_group_id=f"g-{i}-{id(object())}", plan={}, idempotency_key=key)


@pytest.mark.asyncio
async def test_g2_2_several_connections_one_key_one_row(tmp_path: Path) -> None:
    """Three stores = three connections on one file: the unique index, not a lock in one
    process, decides."""
    stores = [await make_job_store(tmp_path) for _ in range(3)]
    await seed_thread(stores[0], "th-mc")
    try:
        async def one(i: int):
            try:
                await stores[i % 3].create_run(**_insert_args(i))
                return "won"
            except run_table.IdempotentReplay:
                return "replay"
        results = await asyncio.gather(*(one(i) for i in range(60)))
        assert results.count("won") == 1 and results.count("replay") == 59, results
        async with stores[0].read() as db, db.execute("SELECT count(*) AS n FROM runs") as cur:
            assert (await cur.fetchone())["n"] == 1
    finally:
        for s in stores:
            await s.close()




@pytest.mark.asyncio
async def test_g2_2_a_held_write_lock_refuses_the_run_and_the_retry_runs_once(env) -> None:
    """Another connection holds the write lock past the busy timeout: the submission is refused
    (nothing started); once the lock is gone the same key runs, once."""
    store = env["store"]
    await store.initialize()
    await store.database._conn.execute("PRAGMA busy_timeout=200")
    blocker = sqlite3.connect(state_db_file(env["tmp"]), timeout=0)
    blocker.execute("BEGIN IMMEDIATE")
    env["ctl"]["plan"] = ["sleep"]
    t0 = time.time()
    try:
        with pytest.raises(Exception) as ei:
            await _start(env, key="KEY-LOCK")
        assert getattr(ei.value, "code", None) == "RUN_RECORD_FAILED", repr(ei.value)
    finally:
        blocker.rollback()
        blocker.close()
    assert time.time() - t0 < 10
    assert env["ctl"]["submitted"] == []
    pre_ref, _ = await _start(env, key="KEY-LOCK")
    pid = await _await_pid(env, 0)
    assert pre_ref.get("replayed") is None and env["ctl"]["submitted"] == ["sleep"]
    await env["client"].post(f"/dag/runs/{pre_ref['job_group_id']}/cancel")
    await _until(lambda: _gone(pid), "the child to end")
