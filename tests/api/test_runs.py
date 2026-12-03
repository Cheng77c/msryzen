"""BE-5: Rerun / Cancel / Batch / Version / Compare endpoints."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.helpers.state import seed_thread
from topdown_agent.api.deps import get_job_store
from topdown_agent.runtime.models import NodeFact, NodeRun, _utcnow
from topdown_agent.service.models import ToolResult


def _seed_parent_completed(api_client: TestClient, node_id: str = "p1") -> NodeFact:
    """Run the seed routine on TestClient's portal loop so the JobStore
    aiosqlite connection stays bound to one loop.
    """
    store = get_job_store()

    async def _go() -> NodeFact:
        await seed_thread(store, "t1")
        await store.ensure_lineage_root(node_id, f"/data/{node_id}.raw", thread_id="t1")
        parent = NodeFact(
            node_id=node_id, root_id=node_id, parent_node_id=None,
            job_group_id=None, tool="msconvert", params={}, status="PENDING",
        )
        await store.insert_node(parent)
        await store.update_node_running(node_id, f"run-{node_id}")
        await store.finalize_node(
            node_id,
            ToolResult(
                tool="msconvert", run_id=f"run-{node_id}", status="completed",
                output_dir=f"/out/{node_id}",
                output_files=(f"/out/{node_id}/f.mzML",),
                params_used={}, exit_code=0,
                started_at=_utcnow(), finished_at=_utcnow(), duration_seconds=0.1,
            ),
        )
        got = await store.get_node(node_id)
        assert got is not None
        return got

    return api_client.portal.call(_go)


def _create_draft(api_client: TestClient, parent: str, tool: str = "topfd") -> str:
    r = api_client.post("/drafts", json={
        "parent_node_id": parent, "tool": tool,
        "params": {"max_charge": 30} if tool == "topfd" else {},
    })
    assert r.status_code == 201, r.text
    return r.json()["node_id"]


def _await_complete(api_client: TestClient, node_id: str) -> None:
    """Block until node reaches a terminal state, running on the portal loop."""
    store = get_job_store()
    terminal = {"COMPLETED", "FAILED", "CANCELLED"}

    async def _wait() -> None:
        for _ in range(500):
            node = await store.get_node(node_id)
            if node is not None and node.status in terminal:
                return
            await asyncio.sleep(0.01)
        raise AssertionError(f"node {node_id} never reached terminal state")

    api_client.portal.call(_wait)


# ── Cancel ──────────────────────────────────────────────────────────────────

def test_cancel_rejected_on_terminal_node(api_client: TestClient) -> None:
    # Seeded parent is already COMPLETED → cancel should be rejected.
    _seed_parent_completed(api_client, "p-c")
    r = api_client.post("/nodes/p-c/cancel", json={"reason": "no"})
    assert r.status_code == 409


# ── Batch ───────────────────────────────────────────────────────────────────

def test_batch_delete_mixed(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "p-b1")
    a = _create_draft(api_client, "p-b1")
    b = _create_draft(api_client, "p-b1")
    r = api_client.post("/nodes/batch/delete", json={"node_ids": [a, b]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body["deleted"]) == {a, b}


def test_batch_delete_rejects_if_any_invalid(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "p-b2")
    a = _create_draft(api_client, "p-b2")
    r = api_client.post("/nodes/batch/delete", json={
        "node_ids": [a, "ghost"]
    })
    assert r.status_code == 409
    body = r.json()
    reasons = {rj["reason"] for rj in body["rejected"]}
    assert "not_found" in reasons


def test_batch_run(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "p-br")
    a = _create_draft(api_client, "p-br")
    r = api_client.post("/nodes/batch/run", json={"node_ids": [a]})
    assert r.status_code == 202
    body = r.json()
    assert len(body["committed"]) >= 1


def test_batch_missing_body(api_client: TestClient) -> None:
    r = api_client.post("/nodes/batch/delete", json={})
    assert r.status_code == 400


# ── Version listing ─────────────────────────────────────────────────────────

def test_list_runs_empty_for_draft(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "p-v1")
    a = _create_draft(api_client, "p-v1")
    r = api_client.get(f"/nodes/{a}/runs")
    assert r.status_code == 200
    assert r.json()["runs"] == []


def test_list_runs_after_run(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "p-v2")
    a = _create_draft(api_client, "p-v2")
    api_client.post(f"/drafts/{a}/run", json={})
    _await_complete(api_client, a)
    r = api_client.get(f"/nodes/{a}/runs")
    assert r.status_code == 200
    runs = r.json()["runs"]
    assert len(runs) == 1
    assert runs[0]["version"] == 1


def test_get_run_by_version(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "p-v3")
    a = _create_draft(api_client, "p-v3")
    api_client.post(f"/drafts/{a}/run", json={})
    _await_complete(api_client, a)
    r = api_client.get(f"/nodes/{a}/runs/1")
    assert r.status_code == 200
    assert r.json()["version"] == 1


def test_get_run_missing_version(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "p-v4")
    a = _create_draft(api_client, "p-v4")
    r = api_client.get(f"/nodes/{a}/runs/999")
    assert r.status_code == 404


def test_run_history_carries_the_result_facts(api_client: TestClient) -> None:
    """C2b: the version list shows each run's numbers, so the facts have to
    travel with the run — a run that computed none says nothing at all."""
    store = get_job_store()

    async def _go() -> None:
        await seed_thread(store, "t1")
        await store.ensure_lineage_root("p-facts", "/data/p-facts.raw", thread_id="t1")
        await store.insert_node(NodeFact(
            node_id="p-facts", root_id="p-facts", parent_node_id=None,
            job_group_id=None, tool="topfd", params={}, status="COMPLETED",
        ))
        await store.insert_node_run(NodeRun(
            run_id="run-facts", node_id="p-facts", version=1, params={},
            metadata={"execution": {"facts": {"proteoforms": {"count": 42}}}},
        ))
        await store.insert_node_run(NodeRun(
            run_id="run-plain", node_id="p-facts", version=2, params={},
        ))

    api_client.portal.call(_go)

    runs = {r["version"]: r for r in api_client.get("/nodes/p-facts/runs").json()["runs"]}
    assert runs[1]["facts"] == {"proteoforms": {"count": 42}}
    assert "facts" not in runs[2]


# ── Resume endpoint (L3-S5) ─────────────────────────────────────────────────

async def _await_resume_pass(job_group_id: str) -> None:
    """Await the background second-pass task spawned by ``resume_run``."""
    from topdown_agent.api.deps import get_job_manager

    task = get_job_manager().pipeline_tables.tasks.get(job_group_id)
    if task is not None:
        await task


def test_post_runs_resume_validation_and_state_guards(api_client: TestClient) -> None:
    from topdown_agent.runtime import deletion_gate, run_table

    assert api_client.post("/runs/does-not-exist/resume", json={}).status_code == 404
    assert api_client.post("/runs/bad..id/resume", json={}).status_code in (400, 404)
    store = get_job_store()
    root_dir = Path(store.database.data_dir).parent
    out_dir = str(root_dir / "jobs")
    raw_file = root_dir / "S1.mzML"
    raw_file.write_text("<mzML/>", encoding="utf-8")
    valid_plan = {
        "steps": [{"step_id": "s1", "tool": "msconvert", "params": {}}],
        "edges": [],
        "abs_raws": [str(raw_file)],
    }

    async def _seed() -> None:
        await seed_thread(store, "t-res")
        await seed_thread(store, "t-del")
        for rid, tid, tab, gid in [
            ("run-res-done", "t-res", "tab-done", "grp-res-done"),
            ("run-res-ok", "t-res", "tab-ok", "grp-res-ok"),
            ("run-res-del", "t-del", "tab-del", "grp-res-del"),
        ]:
            await store.create_run(
                run_id=rid, thread_id=tid, panel="bottom-up", tab_id=tab, job_group_id=gid,
                plan=valid_plan,
                metadata={"oneshot_id": f"oneshot-{gid}", "output_dir": out_dir},
            )
        await store.transition_run(run_id="run-res-done", to=run_table.RUNNING)
        await store.transition_run(run_id="run-res-done", to=run_table.COMPLETED)
        await store.transition_run(run_id="run-res-ok", to=run_table.INTERRUPTED, error_code="BACKEND_SHUTDOWN")
        await store.transition_run(run_id="run-res-del", to=run_table.INTERRUPTED, error_code="BACKEND_CRASH")
        deletion_gate.mark("t-del")

    api_client.portal.call(_seed)
    try:
        assert api_client.post("/runs/run-res-done/resume", json={}).status_code == 409
        assert api_client.post("/runs/run-res-del/resume", json={}).status_code == 409
        r = api_client.post("/runs/grp-res-ok/resume")
        assert r.status_code == 202, r.text
        assert r.json()["attempt"] == 2
        assert api_client.post("/runs/run-res-ok/resume", json={}).status_code == 409
        async def _settle() -> dict[str, Any] | None:
            await _await_resume_pass("grp-res-ok")
            return await store.get_run(run_id="run-res-ok")
        settled = api_client.portal.call(_settle)
        assert settled is not None and settled["state"] in run_table.FINAL_STATES

        # Damaged plan transitions to FAILED(RESUME_IMPOSSIBLE) and returns 409.
        async def _seed_bad() -> None:
            await store.create_run(
                run_id="run-res-bad", thread_id="t-res", panel="bottom-up", tab_id="tab-bad",
                job_group_id="grp-res-bad", plan=valid_plan,
                metadata={"oneshot_id": "oneshot-grp-res-bad", "output_dir": out_dir},
            )
            await store.transition_run(run_id="run-res-bad", to=run_table.INTERRUPTED, error_code="BACKEND_CRASH")
            async with store.transaction() as db:
                await db.execute("UPDATE runs SET plan_json = '{\"steps\":\"bad\"}' WHERE run_id = 'run-res-bad'")
        api_client.portal.call(_seed_bad)
        r_bad = api_client.post("/runs/run-res-bad/resume", json={})
        assert r_bad.status_code == 409 and r_bad.json()["error"] == "RESUME_IMPOSSIBLE"
    finally:
        deletion_gate.unmark("t-del")


@pytest.mark.asyncio
async def test_app_lifespan_calls_auto_resume_with_job_manager(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup lifespan resolves JobManager and calls auto_resume.resume_startup."""
    import importlib

    from fastapi import FastAPI

    from topdown_agent.agent import goal as goal_mode
    from topdown_agent.agent import run_wake
    from topdown_agent.api.deps import clear_job_manager, set_job_manager
    from topdown_agent.runtime import auto_resume, session_delete

    app_mod = importlib.import_module("topdown_agent.api.app")
    seen: list[Any] = []

    async def _fake_resume_startup(jm: Any, **_kw: Any) -> list[str]:
        seen.append(jm)
        return []

    sentinel_jm = object()
    monkeypatch.setenv("TOPDOWN_TOOL_DETECT", "0")
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    monkeypatch.setattr(run_wake, "available", lambda: True)
    monkeypatch.setattr(run_wake, "_client", lambda: object())
    monkeypatch.setattr(app_mod, "reconcile_stale_runs", lambda *_a, **_kw: asyncio.sleep(0))
    monkeypatch.setattr(app_mod, "_reconcile_requests", lambda *_a, **_kw: asyncio.sleep(0))
    monkeypatch.setattr(app_mod, "_interrupt_owned_runs", lambda *_a, **_kw: asyncio.sleep(0))
    monkeypatch.setattr(session_delete, "resume_pending", lambda *_a, **_kw: asyncio.sleep(0))
    monkeypatch.setattr(session_delete, "shutdown", lambda: asyncio.sleep(0))
    monkeypatch.setattr(run_wake, "resume", lambda *_a, **_kw: asyncio.sleep(0))
    monkeypatch.setattr(run_wake, "shutdown", lambda: asyncio.sleep(0))
    monkeypatch.setattr(goal_mode, "resume", lambda: asyncio.sleep(0))
    monkeypatch.setattr(goal_mode, "shutdown", lambda: asyncio.sleep(0))
    monkeypatch.setattr(auto_resume, "resume_startup", _fake_resume_startup)
    set_job_manager(sentinel_jm)
    try:
        async with app_mod.lifespan(FastAPI()):
            pass
        assert seen == [sentinel_jm]
    finally:
        clear_job_manager()


def _wake_fake_client() -> Any:
    class _WakeClient:
        def __init__(self) -> None:
            self.created: list[dict[str, Any]] = []
            self.updates: list[dict[str, Any]] = []
            self.messages: list[dict[str, Any]] = []
            outer = self

            class _Runs:
                async def list(self, _tid: str, limit: int = 20) -> list[dict[str, Any]]:
                    del limit
                    return []

                async def create(self, thread_id: str, assistant_id: str, **kw: Any) -> dict[str, Any]:
                    outer.created.append({"thread_id": thread_id, "assistant_id": assistant_id, **kw})
                    outer.messages.extend((kw.get("input") or {}).get("messages") or [])
                    return {"run_id": f"lg-{len(outer.created)}", "status": "success"}

            class _Threads:
                async def get(self, thread_id: str) -> dict[str, Any]:
                    return {"thread_id": thread_id, "metadata": {}}

                async def get_state(self, _tid: str) -> dict[str, Any]:
                    return {"values": {"messages": list(outer.messages)}, "tasks": []}

                async def update_state(self, _tid: str, values: dict[str, Any]) -> None:
                    outer.updates.append(values)
                    outer.messages.extend(values.get("messages") or [])

            self.runs, self.threads = _Runs(), _Threads()

    return _WakeClient()


@pytest.mark.parametrize(
    "req_id,init_notify,init_bg,expect_notify",
    [
        ("req-fg-rest", 0, None, 1),
        (None, 0, None, 0),
        ("req-bg-rest", 1, "2026-01-01T00:00:00Z", 1),
    ],
)
def test_post_runs_resume_sets_notify_and_delivers_wake_by_request_id(
    api_client: TestClient,
    req_id: str | None,
    init_notify: int,
    init_bg: str | None,
    expect_notify: int,
) -> None:
    from topdown_agent.agent import run_wake, wake_delivery
    from topdown_agent.repos import agent_requests
    from topdown_agent.runtime import run_table

    store = get_job_store()
    root_dir = Path(store.database.data_dir).parent
    raw_file = root_dir / "S1.mzML"
    raw_file.write_text("<mzML/>", encoding="utf-8")
    plan = {"steps": [{"step_id": "s1", "tool": "msconvert", "params": {}}], "edges": [], "abs_raws": [str(raw_file)]}
    tid = f"t-rest-{req_id or 'none'}"
    rid = f"run-rest-{req_id or 'none'}"

    async def _seed() -> None:
        await seed_thread(store, tid)
        if req_id is not None:
            async with store.transaction() as tx:
                await agent_requests.insert(tx, {
                    "thread_id": tid, "request_id": req_id, "state": "error",
                    "opened_by": "user", "user_message_id": f"u-{req_id}",
                })
        await store.create_run(
            run_id=rid, thread_id=tid, panel="bottom-up", tab_id="tab-1", job_group_id=f"grp-{rid}",
            plan=plan, request_id=req_id,
            metadata={"oneshot_id": f"oneshot-{rid}", "output_dir": str(root_dir / "jobs")},
        )
        if init_notify:
            await store.mark_backgrounded(rid, at=init_bg)
        await store.transition_run(run_id=rid, to=run_table.RUNNING)
        await store.transition_run(run_id=rid, to=run_table.INTERRUPTED, error_code=run_table.BACKEND_SHUTDOWN)

    api_client.portal.call(_seed)
    resp = api_client.post(f"/runs/{rid}/resume", json={})
    assert resp.status_code == 202, resp.text

    async def _settle_and_deliver() -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, int]]:
        mid_row = await store.get_run(run_id=rid)
        assert mid_row is not None and mid_row["notify"] == expect_notify
        assert bool(mid_row["backgrounded_at"]) is bool(expect_notify)
        if init_bg is not None:
            assert mid_row["backgrounded_at"] == init_bg
        await _await_resume_pass(f"grp-{rid}")
        done_row = await store.get_run(run_id=rid)
        assert done_row is not None and done_row["state"] == run_table.COMPLETED
        async with store.read() as db, db.execute(
            "SELECT * FROM wake_outbox WHERE run_id = ? ORDER BY created_at, notice_id", (rid,),
        ) as cur:
            outbox = [dict(r) for r in await cur.fetchall()]
        client = _wake_fake_client()
        try:
            delivered = await wake_delivery.deliver_pending(
                store.database, client=client, get_store=lambda: store, thread_id=tid,
            )
            return done_row, outbox, {"delivered": delivered, "created": client.created}
        finally:
            await run_wake.shutdown()

    done_row, outbox, wake_res = api_client.portal.call(_settle_and_deliver)
    assert done_row["notify"] == expect_notify
    finals = [r for r in outbox if r["event"] == "final"]
    if expect_notify:
        assert len(finals) == 1
        assert finals[0]["notice_id"] == f"{rid}-a2-final" and finals[0]["is_last"] == 1
        assert wake_res["delivered"].get("run") == 1 and len(wake_res["created"]) == 1
    else:
        assert finals == [] and wake_res["created"] == []


async def _seed_uc_gap_env(store: Any, ws: Path, tid: str) -> None:
    from datetime import UTC, datetime, timedelta

    from topdown_agent.agent import goal_state
    from topdown_agent.common.timeutil import isoformat_z
    from topdown_agent.repos import goals as goals_repo
    from topdown_agent.runtime import run_table

    await seed_thread(store, tid, ws)
    ws.mkdir(parents=True, exist_ok=True)
    now_str = isoformat_z(datetime.now(UTC) - timedelta(seconds=30))
    async with store.database.write() as tx:
        await goals_repo.create(tx, {
            "goal_id": "g-uc", "thread_id": tid, "objective": "Run ProMex",
            "status": goal_state.ACTIVE, "active_since": now_str,
            "ledger_state": "frozen", "ledger_confirmed_by_user": 1,
        })
        await tx.execute("UPDATE goal SET created_at = ? WHERE goal_id = 'g-uc'", (now_str,))
        await goals_repo.add_requirement(tx, {
            "goal_id": "g-uc", "req_id": "R1", "ordinal": 1, "excerpt": "Feature detect",
            "source": "objective", "check_kind": "run", "acceptance": "features detected", "added_by": "agent",
        })
    await store.create_run(
        run_id="r-op-cancel", thread_id=tid, panel="top-down", tab_id="tab-op",
        job_group_id="grp-op", plan={"tool": "promex", "params": {}},
    )
    await store.transition_run(run_id="r-op-cancel", to=run_table.RUNNING)
    await store.create_run(
        run_id="r-agent-cancel", thread_id=tid, panel="top-down", tab_id="tab-ag",
        job_group_id="grp-ag", plan={"tool": "promex", "params": {"charge": 30}},
    )
    await store.transition_run(run_id="r-agent-cancel", to=run_table.RUNNING)
    await store.finish_run("r-agent-cancel", aggregate_status="CANCELLED", reason="Cancelled by agent")


def test_post_jobs_cancel_marks_user_cancelled_and_enables_single_gap_attempt(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    from unittest.mock import AsyncMock

    from topdown_agent.agent import goal_verify
    from topdown_agent.api import deps
    from topdown_agent.repos import goals as goals_repo
    from topdown_agent.runtime import run_table

    store = get_job_store()
    ws = Path(store.database.data_dir).parent / "ws-uc"
    tid = "t-gap-uc"
    monkeypatch.setattr(deps.get_job_manager(), "cancel_group", AsyncMock(return_value={"found": True}))
    api_client.portal.call(lambda: _seed_uc_gap_env(store, ws, tid))
    cancel_reason = "\u8d85\u51fa\u672c\u793a\u4f8b\u7684\u65f6\u95f4\u9884\u7b97"
    resp = api_client.post("/jobs/r-op-cancel/cancel", json={"reason": cancel_reason, "thread_id": tid})
    assert resp.status_code == 202, resp.text

    async def _finalize_and_verify() -> tuple[dict[str, Any], dict[str, Any], Any, Any, dict[str, Any]]:
        assert await store.finish_run("r-op-cancel", aggregate_status="CANCELLED", reason="Cancelled")
        op_row, ag_row = await store.get_run(run_id="r-op-cancel"), await store.get_run(run_id="r-agent-cancel")
        assert op_row is not None and ag_row is not None
        bad = {"requirements": [{"id": "R1", "outcome": "gap", "evidence": [
            {"kind": "gap", "attempts": ["run:r-agent-cancel"], "why": "Stopped by agent"},
        ]}]}
        good = {"requirements": [{"id": "R1", "outcome": "gap", "evidence": [
            {"kind": "gap", "attempts": [f"run:r-op-cancel (ProMex; cancelled: {cancel_reason})"], "why": "Budget"},
        ]}]}
        async with store.database.read() as conn:
            ag_pre = await goal_verify.precheck_claim(conn, goal_id="g-uc", thread_id=tid, workspace=ws, claim=bad)
            op_pre = await goal_verify.precheck_claim(conn, goal_id="g-uc", thread_id=tid, workspace=ws, claim=good)
        async with store.database.write() as tx:
            g = await goals_repo.get(tx, "g-uc")
            assert g is not None
            await goals_repo.insert_claim(tx, {
                "claim_id": "c-uc-1", "goal_id": "g-uc", "segment_run_id": "seg-uc-1",
                "ledger_version": int(g["ledger_version"]), "evidence_json": json.dumps(good["requirements"]),
                "signatures_json": "{}", "note": None,
            }, expect_rev=int(g["rev"]))
        res = await goal_verify.verify_and_apply_pending_claim(store.database, goal_id="g-uc", workspace=ws)
        async with store.database.read() as conn:
            g_after = await goals_repo.get(conn, "g-uc")
        assert g_after is not None
        return op_row, ag_row, ag_pre, (op_pre, res), dict(g_after)

    op_row, ag_row, ag_pre, (op_pre, res), g_after = api_client.portal.call(_finalize_and_verify)
    assert op_row["end_reason"] == run_table.USER_CANCELLED and op_row["cancel_reason"] == cancel_reason
    assert ag_row["end_reason"] != run_table.USER_CANCELLED
    assert not ag_pre.ok and any(e["code"] == "gap_attempts_insufficient" for e in ag_pre.errors)
    assert op_pre.ok, op_pre.errors
    assert res is not None and (res.claim_state, res.proposed_label) == ("needs_user", "impossible")
    assert cancel_reason in (res.agent_note or "") and cancel_reason in (g_after["agent_note"] or "")
