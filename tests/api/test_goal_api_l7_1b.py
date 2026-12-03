"""API tests for L7-1b: GET whitelist, PUT max_hours/budget_paused, DELETE restriction, and POST /goal/end."""
from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from tests.api.conftest import _close_stores
from tests.helpers.state import state_db_file, state_env
from tests.runtime._session_seed import ins, root
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import goal_store, run_wake, thread_stop
from topdown_agent.api import deps, thread_gate
from topdown_agent.api.app import app
from topdown_agent.repos import agent_requests
from topdown_agent.repos import goals as goals_repo
from topdown_agent.runtime import deletion_gate, state_db, supervision, thread_events
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore

TID = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
OTHER_TID = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"

WHITELIST_KEYS = frozenset({
    "objective", "status", "cause", "wait", "created_at", "updated_at", "turns",
    "active_seconds", "tokens", "tokens_total_incl_cache", "budget", "ledger",
    "last_verification", "auto_approvals", "declines", "agent_note", "usage_final",
})


@pytest.fixture(autouse=True)
def _env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "state").mkdir(exist_ok=True)
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setattr(goal_mode, "available", lambda: False)
    deps.clear_sweep_manager()
    deletion_gate.clear()
    yield tmp_path
    asyncio.run(goal_mode.shutdown())
    asyncio.run(_close_stores())
    deps.clear_sweep_manager()
    deletion_gate.clear()


def _seed_running_node(db_path: Path, thread_id: str, node_id: str, tag: str = "a") -> None:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys=ON")
    ws_id = root(conn, f"ws-{tag}", Path(db_path).parent / f"proj-{tag}")
    ins(conn, "threads", thread_id=thread_id, workspace_root_id=ws_id, created_at="2027-01-01T00:00:00Z")
    ins(conn, "lineage_roots", root_id=f"root-{tag}", thread_id=thread_id,
        input_root_id=ws_id, input_rel="in.mzML", created_at="2027-01-01T00:00:00Z", tree_generation=1)
    ins(conn, "nodes", node_id=node_id, root_id=f"root-{tag}", job_group_id=f"jg-{tag}",
        tool="toppic", status="RUNNING", submitted_at="2027-01-01T00:00:00Z", params_json="{}", params_fingerprint="fp",
        output_root_id=ws_id, output_rel=f"jobs/{node_id}", parent_version=0)
    req_id = f"req-{thread_id}" if conn.execute(
        "SELECT 1 FROM agent_request WHERE request_id = ?", (f"req-{thread_id}",),
    ).fetchone() else None
    if req_id is not None:
        pid, ctime = supervision.self_owner()
        ins(conn, "runs", run_id=f"run-{tag}", kind="workflow", thread_id=thread_id, request_id=req_id,
            job_group_id=f"jg-{tag}", panel="top-down", state="RUNNING",
            owner_pid=pid, owner_ctime=ctime, submitted_at="2027-01-01T00:00:00Z")
    conn.commit()
    conn.close()


def test_get_goal_returns_exact_whitelist_without_controller_json(_env: Path) -> None:
    created = goal_mode.create(TID, "Quantify proteins", max_hours=1.5)
    goal_mode.update(TID, lambda g: g.update({
        "status": "waiting_user",
        "wait_kind": "sample_manifest",
        "wait_params": {"names": ["s1"]},
        "agent_note": "Agent explanation",
        "inflight": {"message_id": "secret-inflight"},
        "wrapup": {"message_id": "secret-wrapup"},
        "block_reports": ["r1"],
        "booked": ["m1"],
        "kicked_off": True,
    }))
    conn = sqlite3.connect(state_db_file(_env))
    conn.execute(
        "INSERT INTO goal_requirement (goal_id, req_id, ordinal, excerpt, source, check_kind, "
        "acceptance, status, last_failures_json, added_by, added_at, updated_at) "
        "VALUES (?, 'R1', 1, 'Compare A vs B', 'objective', 'artifact', 'tsv exists', "
        "'failed', '[\"MISSING_ARTIFACT\"]', 'agent', '2027-01-01T00:00:00Z', '2027-01-01T00:00:00Z')",
        (created["goal_id"],),
    )
    conn.execute(
        "INSERT INTO goal_claim (claim_id, goal_id, segment_run_id, ledger_version, evidence_json, "
        "signatures_json, state, failures_json, claimed_at, verified_at) "
        "VALUES ('c1', ?, 'seg-1', 0, '{}', '{}', 'failed', '[\"MISSING_ARTIFACT\"]', "
        "'2027-01-01T00:00:00Z', '2027-01-01T00:05:00Z')",
        (created["goal_id"],),
    )
    conn.commit()
    conn.close()

    with TestClient(app) as client:
        r = client.get(f"/threads/{TID}/goal")
    assert r.status_code == 200
    g = r.json()["goal"]
    assert frozenset(g.keys()) == WHITELIST_KEYS
    for hidden in ("controller_json", "inflight", "wrapup", "booked", "config", "completion_claim",
                   "block_reports", "goal_id", "thread_id", "kicked_off"):
        assert hidden not in g
    assert g["status"] == "waiting_user"
    assert g["cause"] is None
    assert g["wait"] == {"kind": "sample_manifest", "params": {"names": ["s1"]}}
    assert g["agent_note"] == "Agent explanation"
    assert g["budget"]["max_hours"] == pytest.approx(1.5)
    assert g["ledger"]["items"] == [{
        "id": "R1", "excerpt": "Compare A vs B", "source": "objective", "check": "artifact",
        "acceptance": "tsv exists", "added_by": "agent", "ambiguous": False, "interpretations": [],
        "status": "failed", "last_failures": ["MISSING_ARTIFACT"],
    }]
    assert g["last_verification"]["result"] == "failed"
    assert g["last_verification"]["failures"] == ["MISSING_ARTIFACT"]
    assert g["usage_final"] is not None


def test_delete_requires_terminal_goal_and_returns_409_while_open() -> None:
    goal_mode.create(TID, "Analyze")
    with TestClient(app) as client:
        for status, extra in (
            ("active", {}),
            ("paused", {"_pause_cause": "user"}),
            ("budget_paused", {"limit": "tokens"}),
            ("waiting_user", {"wait_kind": "no_progress"}),
        ):
            goal_mode.update(TID, lambda g, s=status, ex=extra: g.update({"status": s, **ex}))
            r = client.delete(f"/threads/{TID}/goal")
            assert r.status_code == 409, (status, r.text)
            assert goal_mode.load(TID) is not None

        goal_mode.update(TID, lambda g: g.update({"status": "complete"}))
        r_del = client.delete(f"/threads/{TID}/goal")
        assert r_del.status_code == 200
        assert client.get(f"/threads/{TID}/goal").json()["goal"] is None


class _FakeEndRuns:
    def __init__(self, lg_cancelled: list[tuple[str, str]]) -> None:
        self._lg_cancelled = lg_cancelled

    async def list(self, thread_id: str, limit: int = 50) -> list[dict]:
        assert thread_id == TID
        return [{"run_id": "lg-run-1", "status": "running"}, {"run_id": "lg-done", "status": "success"}]

    async def cancel(self, thread_id: str, run_id: str) -> None:
        self._lg_cancelled.append((thread_id, run_id))


class _FakeCancelHandle:
    def cancel(self) -> bool:
        return True


@pytest.mark.parametrize("cancel_runs", [True, False])
def test_post_goal_end_cancels_lg_runs_and_conditionally_cancels_jobs(
    _env: Path, monkeypatch: pytest.MonkeyPatch, cancel_runs: bool,
) -> None:
    db_path = state_db_file(_env)
    created = goal_mode.create(TID, "Finish workflow")
    asyncio.run(_seed_open_request(TID))
    _seed_running_node(db_path, TID, "node-this", "a")
    _seed_running_node(db_path, OTHER_TID, "node-other", "b")

    lg_cancelled: list[tuple[str, str]] = []
    sdk = SimpleNamespace(runs=_FakeEndRuns(lg_cancelled), threads=SimpleNamespace())
    monkeypatch.setattr(run_wake, "_client", lambda: sdk)

    published: list[tuple[str, str]] = []
    monkeypatch.setattr(thread_events, "publish", lambda tid, topic: published.append((tid, topic)) or 1)

    # Seeded DB-only RUNNING rows have no watchers; disable orphan monitor for this test.
    monkeypatch.setenv("JOB_MONITOR_ENABLED", "0")
    jm = JobManager(SimpleNamespace(), _env / "ws", deps.get_job_store(), LineageStore())
    jm._active_handles["node-this"] = _FakeCancelHandle()
    deps.set_job_manager(jm)
    gate: asyncio.Event | None = None
    runner_task: asyncio.Task[bool] | None = None

    async def _arm_runner() -> tuple[asyncio.Event, asyncio.Task[bool]]:
        ev_gate = asyncio.Event()
        task = asyncio.create_task(ev_gate.wait())
        jm.pipeline_tables.tasks["jg-a"] = task
        return ev_gate, task

    async def _disarm_runner() -> None:
        if gate is not None:
            gate.set()
        if runner_task is not None and not runner_task.done():
            runner_task.cancel()
            try:
                await runner_task
            except asyncio.CancelledError:
                pass

    try:
        with TestClient(app) as client, thread_stop.run_scope(TID):
            assert client.portal is not None
            gate, runner_task = client.portal.call(_arm_runner)
            ev = thread_stop._current_event.get()
            assert ev is not None and not ev.is_set()
            try:
                r = client.post(f"/threads/{TID}/goal/end", json={"cancel_runs": cancel_runs})
                assert ev.is_set()
            finally:
                client.portal.call(_disarm_runner)
    finally:
        deps.clear_job_manager()

    assert r.status_code == 200, r.text
    g = r.json()["goal"]
    assert frozenset(g.keys()) == WHITELIST_KEYS
    assert g["status"] == "ended"
    assert g["usage_final"] is not None
    assert goal_mode.load(TID) is None
    assert goal_mode.load_latest(TID)["goal_id"] == created["goal_id"]
    assert lg_cancelled == [(TID, "lg-run-1")]
    assert (TID, "goal") in published

    conn = sqlite3.connect(db_path)
    status_this = conn.execute("SELECT status FROM nodes WHERE node_id = 'node-this'").fetchone()[0]
    status_other = conn.execute("SELECT status FROM nodes WHERE node_id = 'node-other'").fetchone()[0]
    conn.close()
    assert status_this == ("CANCEL_REQUESTED" if cancel_runs else "RUNNING")
    assert status_other == "RUNNING"


async def _seed_open_request(thread_id: str) -> None:
    db = await thread_stop._request_database(thread_id)
    async with db.write() as tx:
        await agent_requests.insert(tx, {
            "request_id": f"req-{thread_id}", "thread_id": thread_id,
            "state": "working", "opened_by": "user", "user_message_id": "msg-1",
        })


def test_post_goal_end_validation_and_thread_gate() -> None:
    assert thread_gate.ROUTES.get("POST /threads/{thread_id}/goal/end") == "path"
    with TestClient(app) as client:
        assert client.post("/threads/bad%20id/goal/end", json={"cancel_runs": False}).status_code == 400
        assert client.post(f"/threads/{TID}/goal/end", json={"cancel_runs": False}).status_code == 404
        goal_mode.create(TID, "Work")
        assert client.post(f"/threads/{TID}/goal/end", json={}).status_code == 400
        assert client.post(f"/threads/{TID}/goal/end", json={"cancel_runs": "yes"}).status_code == 400
        assert client.post(f"/threads/{TID}/goal/end", json={"cancel_runs": False}).status_code == 200
        assert client.post(f"/threads/{TID}/goal/end", json={"cancel_runs": False}).status_code == 409


def test_put_goal_converts_max_hours_to_budget_seconds_and_patch_extend_resumes(_env: Path) -> None:
    with TestClient(app) as client:
        r = client.put(f"/threads/{TID}/goal", json={"objective": "Analyze", "max_hours": 1.5, "max_tokens": 1000})
        assert r.status_code == 201
        assert r.json()["goal"]["budget"]["max_hours"] == pytest.approx(1.5)
        conn = sqlite3.connect(state_db_file(_env))
        budget_seconds = conn.execute("SELECT budget_seconds FROM goal WHERE thread_id = ?", (TID,)).fetchone()[0]
        conn.close()
        assert budget_seconds == pytest.approx(5400.0)

        goal_mode.update(TID, lambda g: g.update({"status": "budget_paused", "limit": "tokens", "tokens": 1200}))
        assert client.put(f"/threads/{TID}/goal", json={"objective": "Analyze", "max_tokens": 5000}).status_code == 409
        r_res = client.patch(
            f"/threads/{TID}/goal",
            json={"status": "active", "extend": {"tokens": 4000}},
        )
        assert r_res.status_code == 200
        assert r_res.json()["goal"]["status"] == "active"
        assert r_res.json()["goal"]["budget"]["max_tokens"] == 5000


def test_post_goal_end_pauses_running_autosearch_sweep(_env: Path) -> None:
    goal_mode.create(TID, "Optimize search")
    ws = (_env / "ws").resolve()
    outputs_dir = ws / "autosearch_runs" / "sw-run-1"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(state_db_file(_env))
    conn.execute("PRAGMA foreign_keys=ON")
    ws_id = root(conn, "ws-sw", ws)
    ins(conn, "threads", thread_id=TID, workspace_root_id=ws_id, created_at="2027-01-01T00:00:00Z")
    conn.commit()
    conn.close()

    async def _seed_sweep() -> None:
        js = state_db.get_job_store()
        await js.initialize()
        store = ExperimentalistStore(js)
        await store.insert_run(
            "sw-run-1", json.dumps({"mode": "toppic"}), "RUNNING",
            thread_id=TID, outputs_dir=str(outputs_dir),
        )

    asyncio.run(_seed_sweep())
    with TestClient(app) as client:
        r = client.post(f"/threads/{TID}/goal/end", json={"cancel_runs": True})
    assert r.status_code == 200

    async def _read_state() -> str | None:
        row = await ExperimentalistStore(state_db.get_job_store()).get_run("sw-run-1")
        return row["state"] if row else None

    assert asyncio.run(_read_state()) == "PAUSED"


def _race_delete_put(i: int) -> None:
    goal_store.delete(TID)
    goal_mode.create(TID, f"Old {i}")
    goal_mode.update(TID, lambda g: g.update({"status": "ended"}))
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as pool:
        b = threading.Barrier(2)

        def _do_del():
            b.wait(timeout=5.0)
            return client.delete(f"/threads/{TID}/goal")

        def _do_put():
            b.wait(timeout=5.0)
            return client.put(f"/threads/{TID}/goal", json={"objective": f"New {i}"})

        f_del = pool.submit(_do_del)
        f_put = pool.submit(_do_put)
        rd, rp = f_del.result(timeout=10.0), f_put.result(timeout=10.0)
    assert rp.status_code == 201
    assert rd.status_code in (200, 409)
    live = goal_mode.load(TID)
    assert live is not None and live["objective"] == f"New {i}"


def test_delete_goal_concurrent_create_does_not_wipe_active_goal(
    _env: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_load_ro = goal_store._load_row_ro
    saw_delete_load = threading.Event()
    create_done = threading.Event()

    def tracing_load_ro(tid: str, *, include_ended: bool) -> dict | None:
        res = real_load_ro(tid, include_ended=include_ended)
        if not include_ended:
            saw_delete_load.set()
            create_done.wait(timeout=2.0)
        return res

    monkeypatch.setattr(goal_store, "_load_row_ro", tracing_load_ro)
    goal_mode.create(TID, "Old terminal goal")
    goal_mode.update(TID, lambda g: g.update({"status": "complete"}))

    with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as pool:
        barrier = threading.Barrier(2)

        def run_delete():
            barrier.wait(timeout=5.0)
            return client.delete(f"/threads/{TID}/goal")

        def run_create():
            barrier.wait(timeout=5.0)
            saw_delete_load.wait(timeout=0.05)
            try:
                return client.put(f"/threads/{TID}/goal", json={"objective": "Concurrent active goal"})
            finally:
                create_done.set()

        fut_del = pool.submit(run_delete)
        fut_put = pool.submit(run_create)
        r_del, r_put = fut_del.result(timeout=10.0), fut_put.result(timeout=10.0)

    monkeypatch.setattr(goal_store, "_load_row_ro", real_load_ro)
    assert r_put.status_code == 201, r_put.text
    if saw_delete_load.is_set():
        pytest.fail("DELETE must use single-tx delete_terminal instead of prior read + delete")
    current = goal_mode.load(TID)
    assert current is not None
    assert current["objective"] == "Concurrent active goal"
    assert r_del.status_code in (200, 409)

    # Repeated bare concurrent race between DELETE and PUT must preserve the new active goal.
    for i in range(5):
        _race_delete_put(i)


def test_delete_row_tx_refuses_to_force_end_open_row(_env: Path) -> None:
    created = goal_mode.create(TID, "Open goal")

    async def _attempt(db) -> bool:
        async with db.write() as tx:
            row = await goals_repo.get(tx, created["goal_id"])
            assert row is not None
            return await goal_store._delete_row_tx(tx, row)

    with pytest.raises(goal_store.GoalError):
        goal_store._run_write(_attempt)
    live = goal_mode.load(TID)
    assert live is not None and live["goal_id"] == created["goal_id"] and live["status"] == "active"
