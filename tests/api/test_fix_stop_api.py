"""API tests for user stop vs internal cancel, POST /threads/{id}/stop, and auto-notice gating."""
from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from tests.api.conftest import _close_stores
from tests.helpers.state import state_env
from topdown_agent.agent import thread_stop
from topdown_agent.api.app import app, reconcile_stale_runs
from topdown_agent.repos import agent_requests
from topdown_agent.runtime import deletion_gate, session_delete

A = "11111111-1111-1111-1111-111111111111"
B = "22222222-2222-2222-2222-222222222222"


async def _seed_active_requests():
    database = await thread_stop._request_database(A)
    async with database.write() as tx:
        for thread_id in (A, B):
            await agent_requests.insert(tx, {
                "thread_id": thread_id, "request_id": f"req-{thread_id}", "state": "working",
                "opened_by": "user", "user_message_id": thread_id,
            })


def _is_stopped(thread_id):
    return asyncio.run(thread_stop.is_stopped(thread_id))


@pytest.fixture(autouse=True)
def _clean(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    async def known(_thread_id):
        return True

    monkeypatch.setattr(thread_stop, "session_exists", known)
    deletion_gate.clear()
    asyncio.run(_seed_active_requests())
    yield
    asyncio.run(_close_stores())
    deletion_gate.clear()


@pytest.fixture
def client():
    return TestClient(app)


def test_user_cancel_endpoint_marks_stopped_while_internal_cancel_does_not(client):
    r = client.post(f"/threads/{A}/runs/run-1/cancel")
    # ThreadWriteGate processes stop before delegating to LG (which may 404/500 if LG isn't initialized)
    assert r.status_code != 409
    assert _is_stopped(A)

    # Internal cancel context (reconcile_stale_runs / session_delete) must NOT mark stopped
    with thread_stop.internal_cancel(B, "run-internal"):
        assert thread_stop.is_internal_cancel(B, "run-internal")
    assert not _is_stopped(B)


def test_explicit_stop_endpoint_stops_the_request(client):
    r = client.post(f"/threads/{A}/stop", json={"run_id": "run-xyz"})
    assert r.status_code == 200
    assert r.json()["stopped"] is True
    assert _is_stopped(A)


def test_gateway_leaves_stopped_request_for_graph_opening(client):
    assert client.post(f"/threads/{A}/stop").status_code == 200
    assert _is_stopped(A)

    r_wake = client.post(
        f"/threads/{A}/runs",
        json={
            "assistant_id": "agent",
            "input": {
                "messages": [
                    {"role": "user", "id": "do-not-render-run-wake-j1", "content": "job ended"}
                ]
            },
        },
    )
    assert r_wake.status_code != 409
    assert _is_stopped(A)

    # Only opening a segment in the graph changes the request state.
    client.post(
        f"/threads/{A}/runs",
        json={
            "assistant_id": "agent",
            "input": {"messages": [{"type": "human", "id": "user-msg-2", "content": "new question"}]},
        },
    )
    assert _is_stopped(A)


async def test_reconcile_stale_runs_does_not_mark_user_stopped():
    class _FakeRuns:
        def __init__(self):
            self.calls = []

        async def list(self, tid, status=None, limit=None):
            return [{"run_id": "r-stale", "status": status, "created_at": "2020-01-01T00:00:00+00:00"}]

        async def cancel(self, tid, rid, action=None):
            self.calls.append((tid, rid, action))
            assert thread_stop.is_internal_cancel(tid, rid)

    class _FakeThreads:
        async def search(self, status=None, limit=None, offset=None):
            return [{"thread_id": B}] if (offset in (None, 0) and status == "busy") else []

    class _FakeClient:
        threads = _FakeThreads()
        runs = _FakeRuns()

    client_obj = _FakeClient()
    count = await reconcile_stale_runs(client_obj, boot_ts=2e9)
    assert count == 1
    assert not await thread_stop.is_stopped(B)


def test_frontend_shaped_cancel_request_marks_stopped(client):
    # agent-chat-ui useChatSubmit.handleCancel -> runs.cancel(threadId, runId, wait=true): action defaults to interrupt
    r = client.post(f"/threads/{A}/runs/run-ui/cancel?wait=1&action=interrupt")
    assert r.status_code != 409
    assert _is_stopped(A)


def test_bulk_runs_cancel_with_thread_id_marks_stopped(client):
    client.post("/runs/cancel", json={"thread_id": B, "run_ids": ["r1"], "action": "interrupt"})
    assert _is_stopped(B)


async def test_session_delete_cancel_is_internal_and_does_not_mark_stopped():
    from types import SimpleNamespace

    seen = []

    class _Runs:
        def __init__(self):
            self.active = True

        async def list(self, tid, limit=None):
            return [{"run_id": "r-del", "status": "running"}] if self.active else []

        async def cancel(self, tid, rid, *a, **k):
            seen.append(thread_stop.is_internal_cancel(tid, rid))
            self.active = False

    sv = SimpleNamespace(client=SimpleNamespace(runs=_Runs()), stop_timeout=2.0, poll=0.01)
    assert await session_delete._cancel_langgraph_runs(sv, B) == []
    assert seen == [True]
    assert not await thread_stop.is_stopped(B)


def _user_run(tid, **extra):
    return {"assistant_id": "agent", "input": {"messages": [{"type": "human", "content": "next", "id": "u-1"}]}, **extra}


def test_new_user_message_is_refused_while_an_approval_is_pending(client, monkeypatch):
    from topdown_agent.api import thread_gate

    async def pending(_tid):
        return True

    monkeypatch.setattr(thread_gate, "has_pending_approval", pending)
    r = client.post(f"/threads/{A}/runs", json=_user_run(A))
    assert r.status_code == 409
    assert r.json()["code"] == "APPROVAL_PENDING"
    assert client.post(f"/threads/{A}/runs/stream", json=_user_run(A)).status_code == 409

    # the approval's own resume, a wake notice and a goal continuation are not refused
    for body in (
        {"assistant_id": "agent", "command": {"resume": {"approved": True}}},
        {"assistant_id": "agent", "input": {"messages": [
            {"type": "human", "content": "job ended", "id": "do-not-render-run-wake-j1"}]}},
        {"assistant_id": "agent", "input": {"messages": [
            {"type": "human", "content": "continue", "id": "do-not-render-goal-1"}]}},
    ):
        r = client.post(f"/threads/{A}/runs", json=body)
        assert r.status_code != 409 or r.json().get("code") != "APPROVAL_PENDING"


def test_user_message_passes_when_no_approval_is_pending(client, monkeypatch):
    from topdown_agent.api import thread_gate

    async def none(_tid):
        return False

    monkeypatch.setattr(thread_gate, "has_pending_approval", none)
    r = client.post(f"/threads/{A}/runs", json=_user_run(A))
    assert r.status_code != 409 or r.json().get("code") != "APPROVAL_PENDING"


async def test_has_pending_approval_reads_the_interrupts_of_the_state(monkeypatch):
    from topdown_agent.agent import run_wake
    from topdown_agent.api import thread_gate

    def fake(state):
        class _Threads:
            async def get_state(self, tid):
                if isinstance(state, Exception):
                    raise state
                return state

        class _Client:
            threads = _Threads()

        monkeypatch.setattr(run_wake, "_client", lambda: _Client())

    database = await thread_stop._request_database(A)
    async with database.write() as tx:
        request = await agent_requests.latest(tx, A)
        await agent_requests.compare_and_swap(tx, request["request_id"], {"state": "waiting_approval"},
                                              expect_rev=request["rev"])
    fake({"values": {"request_id": request["request_id"]},
          "tasks": [{"interrupts": [{"value": {"type": "params_review"}}]}]})
    assert await thread_gate.has_pending_approval(A) is True
    fake({"tasks": [{"interrupts": []}], "next": []})
    assert await thread_gate.has_pending_approval(A) is False
    fake(RuntimeError("404"))
    assert await thread_gate.has_pending_approval(A) is False
