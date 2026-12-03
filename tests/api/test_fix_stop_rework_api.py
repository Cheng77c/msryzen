"""Rework tests for user stop: request-write failure, forged ids, goal resume after a restart,
cleanup on session delete, and internal cancels that travel through the real gate."""
from __future__ import annotations

import asyncio
import errno
import uuid
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from tests.api.conftest import _close_stores
from tests.api.test_fix_stop_api import _is_stopped, _seed_active_requests
from tests.helpers.state import state_env
from topdown_agent.agent import run_wake, thread_stop
from topdown_agent.api.app import app, reconcile_stale_runs
from topdown_agent.api.thread_gate import ThreadWriteGate
from topdown_agent.repos import agent_requests
from topdown_agent.runtime import deletion_gate, session_delete, state_db

A = "11111111-1111-1111-1111-111111111111"
B = "22222222-2222-2222-2222-222222222222"


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    monkeypatch.delenv("STUDIO_DEMO_PRESETS", raising=False)
    deletion_gate.clear()
    _lg_knows(monkeypatch, A, B)
    asyncio.run(_seed_active_requests())
    yield
    asyncio.run(_close_stores())
    deletion_gate.clear()


@pytest.fixture
def client():
    return TestClient(app)


def _inner_app(calls: list):
    async def inner(scope, receive, send):
        calls.append((scope["method"], scope["path"]))
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": b"{}"})
    return inner


class _NotFound(Exception):
    def __init__(self) -> None:
        self.response = SimpleNamespace(status_code=404)


class _Threads:
    def __init__(self, known: set[str]) -> None:
        self.known = known

    async def get(self, tid: str) -> dict:
        if tid not in self.known:
            raise _NotFound()
        return {"thread_id": tid}


def _lg_knows(monkeypatch, *known: str) -> None:
    monkeypatch.setattr(run_wake, "_client", lambda: SimpleNamespace(threads=_Threads(set(known))))


# --- P1-1: request write failure --------------------------------------------------------

def test_cancel_reaches_langgraph_and_aborts_run_when_request_write_fails(monkeypatch):
    async def boom(*a, **k):
        raise OSError(errno.EDQUOT, "Disk quota exceeded")

    monkeypatch.setattr(agent_requests, "transition", boom)
    calls: list = []
    gate = TestClient(ThreadWriteGate(_inner_app(calls)), raise_server_exceptions=False)
    with thread_stop.run_scope(A):
        ev = thread_stop._current_event.get()
        r = gate.post(f"/threads/{A}/runs/run-1/cancel")
        assert r.status_code == 200                      # same as the baseline pass-through
        assert calls == [("POST", f"/threads/{A}/runs/run-1/cancel")]
        assert ev.is_set()                               # the in-process run is aborted
    assert not _is_stopped(A)


def test_bulk_cancel_and_stop_endpoint_survive_request_write_failure(monkeypatch):
    async def boom(*a, **k):
        raise OSError(errno.EIO, "I/O error")

    monkeypatch.setattr(agent_requests, "transition", boom)
    calls: list = []
    gate = TestClient(ThreadWriteGate(_inner_app(calls)), raise_server_exceptions=False)
    assert gate.post(f"/threads/{A}/runs/cancel", json={}).status_code == 200
    assert gate.post("/runs/cancel", json={"thread_id": A}).status_code == 200
    assert len(calls) == 2


def test_stop_endpoint_reports_failure_but_does_not_500(client, monkeypatch):
    async def boom(*a, **k):
        raise OSError(errno.EDQUOT, "full")

    monkeypatch.setattr(agent_requests, "transition", boom)
    r = client.post(f"/threads/{A}/stop")
    assert r.status_code == 200
    assert r.json()["stopped"] is False


# --- P2: forged and malformed ids ------------------------------------------------------

def test_cancel_and_stop_for_unknown_sessions_leave_requests_unchanged(client, monkeypatch):
    _lg_knows(monkeypatch, A)                            # B is not a conversation
    client.post(f"/threads/{B}/runs/run-x/cancel")
    client.post("/runs/cancel", json={"thread_id": B})
    assert client.post(f"/threads/{B}/stop").status_code == 404
    assert not _is_stopped(B)
    client.post(f"/threads/{A}/runs/run-1/cancel")       # A known conversation can still be stopped.
    assert _is_stopped(A)


class _Status(Exception):
    def __init__(self, code: int) -> None:
        self.response = SimpleNamespace(status_code=code)


class _LgThreads:
    """Answers like langgraph_api get_thread: 422 for a non-UUID id, 404 for an unknown UUID."""

    def __init__(self, known: set[str]) -> None:
        self.known = known

    async def get(self, tid: str) -> dict:
        try:
            uuid.UUID(tid)
        except ValueError:
            raise _Status(422) from None
        if tid not in self.known:
            raise _Status(404)
        return {"thread_id": tid}


_FORGED = ["forged0", "forged-1", "not_a_uuid", "12345", "11111111-1111-1111-1111-11111111111",
           "33333333-3333-3333-3333-333333333333", "44444444-4444-4444-4444-444444444444"]


def test_forged_ids_through_real_gateway_create_no_requests(client, monkeypatch):
    monkeypatch.setattr(run_wake, "_client", lambda: SimpleNamespace(threads=_LgThreads({A})))
    for i, tid in enumerate(_FORGED):
        client.post(f"/threads/{tid}/runs/run-{i}/cancel")
        client.post(f"/threads/{tid}/runs/run-{i}/cancel")
        assert client.post(f"/threads/{tid}/stop").status_code == 404
        assert asyncio.run(thread_stop.latest_request(tid)) is None
    client.post(f"/threads/{A}/runs/run-1/cancel")
    assert _is_stopped(A)
    assert client.post(f"/threads/{A}/stop").status_code == 200


@pytest.mark.parametrize("code,exists", [(404, False), (422, False), (400, False), (410, False),
                                         (401, True), (403, True), (408, True), (409, True),
                                         (429, True), (500, True), (502, True), (503, True)])
def test_session_exists_status_table(monkeypatch, code, exists):
    class T:
        async def get(self, tid):
            raise _Status(code)
    monkeypatch.setattr(run_wake, "_client", lambda: SimpleNamespace(threads=T()))
    assert asyncio.run(thread_stop.session_exists(A)) is exists


def test_session_exists_network_error_counts_as_existing(monkeypatch):
    class T:
        async def get(self, tid):
            raise ConnectionError("down")
    monkeypatch.setattr(run_wake, "_client", lambda: SimpleNamespace(threads=T()))
    assert asyncio.run(thread_stop.session_exists(A)) is True


@pytest.mark.parametrize("bad", ["a.b", "x" * 200, "a b", "CON"])
def test_malformed_session_id_cannot_create_a_request(bad):
    assert asyncio.run(thread_stop.stop_by_user(bad)) is None
    assert asyncio.run(thread_stop.latest_request(bad)) is None


async def test_session_delete_removes_held_notice():
    from topdown_agent.db.bootstrap import ensure_open
    from topdown_agent.repos import wake_outbox
    from topdown_agent.runtime import session_data

    store = state_db.get_job_store()
    await ensure_open(store.database)
    async with store.database.write() as tx:
        await wake_outbox.enqueue(
            tx, notice_id="j-held", thread_id=A, event="final",
            facts_json='{"job_id": "j-held", "report": "x"}',
        )
    assert run_wake.pending_for(A)
    await session_data.delete_rows(store, A, await session_data.collect(store, A))
    assert not run_wake.pending_for(A)


# --- P2-2: internal cancels through the real gate --------------------------------------

def _gate_cancelling_client(tc: TestClient, runs: list[dict]):
    """A client whose cancel is an HTTP request through the real ThreadWriteGate stack."""
    class _Runs:
        async def list(self, tid, status=None, limit=None):
            return list(runs)

        async def cancel(self, tid, rid, *a, **k):
            await asyncio.to_thread(tc.post, f"/threads/{tid}/runs/{rid}/cancel")
            runs.clear()

    class _Threads:
        async def search(self, status=None, limit=None, offset=None):
            return [{"thread_id": B}] if (offset in (None, 0) and status == "busy") else []

    return SimpleNamespace(runs=_Runs(), threads=_Threads())


@pytest.mark.asyncio
async def test_reconcile_cancel_through_real_gate_is_not_a_user_stop(client):
    lg = _gate_cancelling_client(client, [{"run_id": "r-stale", "status": "running",
                                           "created_at": "2020-01-01T00:00:00+00:00"}])
    assert await reconcile_stale_runs(lg, boot_ts=2e9) == 1
    assert not await thread_stop.is_stopped(B)


@pytest.mark.asyncio
async def test_session_delete_cancel_through_real_gate_is_not_a_user_stop(client):
    lg = _gate_cancelling_client(client, [{"run_id": "r-del", "status": "running"}])
    sv = SimpleNamespace(client=lg, stop_timeout=2.0, poll=0.01)
    await session_delete._cancel_langgraph_runs(sv, B)
    assert not await thread_stop.is_stopped(B)


@pytest.mark.asyncio
async def test_same_gate_cancel_without_internal_context_is_a_user_stop(client):
    """Control: the harness above does reach the gate, so a missing internal context shows."""
    lg = _gate_cancelling_client(client, [{"run_id": "r-ui", "status": "running"}])
    await lg.runs.cancel(B, "r-ui")
    assert await thread_stop.is_stopped(B)


def test_run_create_with_multitask_interrupt_does_not_abort_the_active_run(client):
    with thread_stop.run_scope(A):
        ev = thread_stop._current_event.get()
        client.post(f"/threads/{A}/runs", json={
            "assistant_id": "agent", "multitask_strategy": "interrupt",
            "input": {"messages": [{"type": "human", "id": "u-int", "content": "insert"}]}})
        assert not ev.is_set()
    assert not _is_stopped(A)
