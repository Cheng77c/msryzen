"""P0-11 HTTP contract of conversation deletion (the UI card builds on this)."""
from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
import types

import pytest
import pytest_asyncio
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from topdown_agent.api import thread_delete
from topdown_agent.runtime import deletion_gate, session_delete as sdel
from tests.runtime._session_seed import NOW, ins, seed_session, write
from tests.runtime.test_session_delete import FakeLG, FakeSweepManager, _Client
from tests.helpers.state import make_job_store, make_thread_store, state_db_file, state_env

A = "11111111-1111-1111-1111-111111111111"
B = "22222222-2222-2222-2222-222222222222"


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    deletion_gate.clear()
    loop = asyncio.new_event_loop()
    store = loop.run_until_complete(make_job_store(tmp_path))

    async def init():
        t = await make_thread_store(tmp_path)
        await t.close()
    loop.run_until_complete(init())
    raw = write(tmp_path / "raw" / "s.raw")
    info = {t: seed_session(state_db_file(tmp_path), t, tmp_path / "files", uploads=tmp_path / "uploads",
                            raw=raw, tag=tag)
            for t, tag in ((A, "a"), (B, "b"))}
    lg = FakeLG()
    sv = sdel.Services(store, client=_Client(lg), get_sweep_manager=lambda: FakeSweepManager(),
                       stop_timeout=0.3, poll=0.02, sleep=lambda s: None)
    monkeypatch.setattr(thread_delete, "get_services", lambda: sv)
    app = FastAPI()
    app.include_router(thread_delete.router)
    client = TestClient(app)
    client.__enter__()                       # one event loop for the whole test: a deletion's background task outlives a request
    yield types.SimpleNamespace(client=client, app=app, db=state_db_file(tmp_path), info=info, lg=lg,
                                sv=sv, loop=loop, store=store)
    client.__exit__(None, None, None)
    loop.run_until_complete(store.close())
    loop.close()
    deletion_gate.clear()


def test_preview_contract(ctx):
    r = ctx.client.get(f"/threads/{A}/deletion-preview")
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"thread_id", "will_delete", "will_keep", "blockers", "deleting"}
    w = body["will_delete"]
    assert {"conversation", "workflows", "runs", "nodes", "autosearch_runs", "output_dirs", "artifact_dirs",
            "autosearch_dirs", "uploads", "total_bytes", "rows"} <= set(w)
    assert w["workflows"] == 2 and w["runs"] == 5 and w["total_bytes"] > 0
    k = body["will_keep"]
    assert k["raw_data"] is True and {"shared_files", "skipped_paths"} <= set(k) and "unattributed" not in k
    assert body["blockers"] == [] and body["deleting"] is False
    assert ctx.client.get("/threads/not%20valid/deletion-preview").status_code == 400


def _settle(ctx, timeout=30.0):
    """Wait for the background cleanup to reach its end state (the marker is gone),
    whatever the machine's speed: an answer of 200 or 202 depends on timing, the
    end state does not."""
    import time
    end = time.time() + timeout
    while time.time() < end:
        if not ctx.client.get("/threads/deletions").json()["deletions"]:
            return
        time.sleep(0.05)
    raise AssertionError("the deletion did not settle")


def test_delete_success_and_list_filter(ctx):
    r = ctx.client.post(f"/threads/{A}/delete", json={"confirmed": True})
    assert r.status_code in (200, 202)                     # 202 only if the cleanup outlasts the request
    assert r.json()["status"] in ("deleted", "cleaning") and r.json()["thread_id"] == A
    _settle(ctx)
    assert ctx.lg.deleted == [A]
    assert not ctx.info[A]["layer"].exists() and ctx.info[B]["layer"].exists()


def test_delete_cleaning_is_202_and_listed(ctx):
    ctx.lg.fail_delete = True
    r = ctx.client.post(f"/threads/{A}/delete", json={"confirmed": True})
    assert r.status_code == 202
    body = r.json()
    assert body["status"] in ("cleaning", "stopping")
    import time
    end = time.time() + 30
    while time.time() < end:                               # poll the status: the end state does not depend on timing
        st = ctx.client.get(f"/threads/{A}/deletion-status").json()
        d = ctx.client.get("/threads/deletions").json()["deletions"]
        if st["state"] == "cleaning" and st["last_error"] and d:
            break
        time.sleep(0.05)
    assert st["state"] == "cleaning" and "LangGraph" in st["last_error"]
    assert [x["thread_id"] for x in d] == [A]
    assert d[0]["stage"] == "db_deleted" and d[0]["files_left"] == 0 and "LangGraph" in d[0]["last_error"]
    assert set(d[0]) == {"thread_id", "stage", "started_at", "last_error", "files_left"}


def test_delete_refused_unstoppable_is_409_with_code_and_nothing_deleted(ctx):
    ctx.lg.runs[A] = [{"run_id": "r1", "status": "running"}]
    ctx.lg.stuck = True
    r = ctx.client.post(f"/threads/{A}/delete", json={"confirmed": True})
    assert r.status_code == 409
    body = r.json()
    assert body["code"] == "RUN_NOT_STOPPABLE" and body["details"] and body["message"]
    assert body["details"][0]["kind"] == "agent_run" and body["details"][0]["id"] == "r1"
    assert ctx.info[A]["layer"].exists()
    assert ctx.client.get("/threads/deletions").json() == {"deletions": []}
    assert not deletion_gate.is_deleting(A)


def test_delete_refused_cross_reference_is_409(ctx):
    c = sqlite3.connect(ctx.db)
    c.execute("UPDATE nodes SET parent_node_id=? WHERE node_id=?", (ctx.info[A]["node_ids"][0], ctx.info[B]["node_ids"][1]))
    c.commit(); c.close()
    r = ctx.client.post(f"/threads/{A}/delete", json={"confirmed": True})
    assert r.status_code == 409 and r.json()["code"] == "CROSS_SESSION_REFERENCE"
    assert r.json()["details"][0]["node_id"] == ctx.info[B]["node_ids"][1]


def test_bad_id_is_400(ctx):
    r = ctx.client.post("/threads/..%2Fx/delete", json={"confirmed": True})
    assert r.status_code in (400, 404)
    r = ctx.client.post("/threads/a.b/delete", json={"confirmed": True})
    assert r.status_code == 400 and r.json()["code"] == "BAD_THREAD_ID"


def test_second_delete_of_the_same_conversation_while_running_is_409(ctx):
    async def go():
        gate = asyncio.Event()
        orig = sdel.stop_everything

        async def slow(sv, tid, undo=None):
            await gate.wait()
            return []
        sdel.stop_everything = slow
        try:
            t1 = asyncio.create_task(sdel.delete(ctx.sv, A))
            await asyncio.sleep(0.2)
            with pytest.raises(sdel.DeletionRefused) as e:
                await sdel.delete(ctx.sv, A)
            gate.set()
            await t1
            return e.value.code
        finally:
            sdel.stop_everything = orig
    assert ctx.loop.run_until_complete(go()) == "ALREADY_DELETING"


def test_search_hides_conversations_being_deleted(ctx, monkeypatch):
    rows = [{"thread_id": A, "x": 1}, {"thread_id": B, "x": 2}]
    seen = {}

    async def fake_search(request):
        seen["body"] = await request.body()
        return JSONResponse(rows, headers={"x-pagination-next": "10"})

    class ApiRequest:
        def __init__(self, scope, receive):
            from starlette.requests import Request
            self._r = Request(scope, receive)

        async def body(self):
            return await self._r.body()

    for name, attrs in (("langgraph_api", {}), ("langgraph_api.api", {}),
                        ("langgraph_api.api.threads", {"search_threads": fake_search}),
                        ("langgraph_api.route", {"ApiRequest": ApiRequest})):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)

    r = ctx.client.post("/threads/search", json={"limit": 10})
    assert r.json() == rows and json.loads(seen["body"]) == {"limit": 10}   # nothing hidden: untouched
    deletion_gate.mark(A)
    r = ctx.client.post("/threads/search", json={"limit": 10})
    assert r.json() == [{"thread_id": B, "x": 2}] and r.headers["x-pagination-next"] == "10"
    deletion_gate.unmark(A)
    deletion_gate.mark_deleted(A)                 # a tombstoned conversation rebuilt from leftover checkpoints
    r = ctx.client.post("/threads/search", json={"limit": 10})
    assert r.json() == [{"thread_id": B, "x": 2}]


def test_preview_of_a_conversation_that_exists_nowhere_is_404_and_a_deleted_one_410(ctx):
    r = ctx.client.get("/threads/33333333-3333-3333-3333-333333333333/deletion-preview")
    assert r.status_code == 404 and r.json()["code"] == "THREAD_NOT_FOUND" and r.json()["details"] == []
    assert ctx.client.post(f"/threads/{A}/delete", json={"confirmed": True}).status_code in (200, 202)
    _settle(ctx)
    r = ctx.client.get(f"/threads/{A}/deletion-preview")
    assert r.status_code == 410 and r.json()["code"] == "THREAD_DELETED"


def test_status_endpoint_and_idempotent_second_delete(ctx):
    assert ctx.client.get(f"/threads/{A}/deletion-status").json() == {"thread_id": A, "state": "none"}
    ctx.client.post(f"/threads/{A}/delete", json={"confirmed": True})
    _settle(ctx)
    assert ctx.client.get(f"/threads/{A}/deletion-status").json()["state"] == "deleted"
    r = ctx.client.post(f"/threads/{A}/delete", json={"confirmed": True})
    assert r.status_code == 200 and r.json()["status"] == "deleted" and r.json()["refused"] == []


def test_a_refusal_after_a_202_is_visible_in_the_status(ctx):
    ctx.lg.runs[A] = [{"run_id": "r1", "status": "running"}]
    ctx.lg.stuck = True
    ctx.sv.inline_wait = 0                                            # force the early 202
    r = ctx.client.post(f"/threads/{A}/delete", json={"confirmed": True})
    assert r.status_code in (202, 409)
    import time
    end = time.time() + 30
    while time.time() < end:
        st = ctx.client.get(f"/threads/{A}/deletion-status").json()
        if st["state"] == "refused":
            break
        time.sleep(0.05)
    assert st["state"] == "refused" and st["code"] == "RUN_NOT_STOPPABLE" and st["details"][0]["kind"] == "agent_run"


def test_unexpected_failure_is_a_coded_500(ctx, monkeypatch):
    async def boom(sv, tid):
        raise RuntimeError("disk on fire")
    monkeypatch.setattr(thread_delete.sdel, "delete", boom)
    r = ctx.client.post(f"/threads/{A}/delete", json={"confirmed": True})
    assert r.status_code == 500 and r.json()["code"] == "INTERNAL_ERROR" and r.json()["details"] == []
