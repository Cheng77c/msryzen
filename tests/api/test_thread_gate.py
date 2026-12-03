"""P0-11 DEC-041 item 5: the write gate and its coverage guard."""
from __future__ import annotations

import asyncio

import pytest
from fastapi import FastAPI, Request
from starlette.responses import StreamingResponse
from fastapi.testclient import TestClient

from tests.api.conftest import _close_stores
from topdown_agent.api import thread_gate
from topdown_agent.api.app import app
from topdown_agent.runtime import deletion_gate
from tests.helpers.state import seed_thread, state_env

A = "11111111-1111-1111-1111-111111111111"


@pytest.fixture(autouse=True)
def _clean():
    deletion_gate.clear()
    yield
    deletion_gate.clear()


@pytest.fixture
def client(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path).mkdir()          # the thread store opens the database in an existing directory
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    yield TestClient(app)
    asyncio.run(_close_stores())


# ── the guard: every write route is classified ───────────────────────────────


def test_every_write_route_of_the_app_is_classified():
    assert thread_gate.uncovered_write_routes(app) == []
    assert thread_gate.stale_classifications(app) == []


def test_guard_goes_red_for_a_new_write_route_nobody_classified():
    extra = FastAPI()

    @extra.post("/threads/{thread_id}/brand-new-write")
    async def brand_new(thread_id: str):
        return {}
    assert thread_gate.uncovered_write_routes(extra) == ["POST /threads/{thread_id}/brand-new-write"]


def test_guard_goes_red_when_a_classification_is_removed(monkeypatch):
    routes = dict(thread_gate.ROUTES)
    routes.pop("PUT /graph-docs")
    monkeypatch.setattr(thread_gate, "ROUTES", routes)
    assert thread_gate.uncovered_write_routes(app) == ["PUT /graph-docs"]


# ── behaviour ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("method,path,body", [
    ("POST", f"/threads/{A}/data-roots", {"paths": ["/x"]}),
    ("PUT", f"/threads/{A}/workspace", {"path": "/x"}),
    ("PUT", f"/threads/{A}/goal", {"objective": "x"}),
    ("POST", f"/threads/{A}/runs", {"assistant_id": "x"}),            # LangGraph's own route
    ("POST", f"/threads/{A}/runs/stream", {"assistant_id": "x"}),
    ("POST", "/api/presets", {"thread_id": A}),                        # thread id in the JSON body
    ("PUT", "/graph-docs", {"thread_id": A, "doc": {}}),
    ("PATCH", "/graph-docs", {"thread_id": A, "ops": []}),
    ("POST", "/drafts", {"thread_id": A}),
])
def test_writes_into_a_deleting_or_deleted_conversation_are_409(client, method, path, body):
    deletion_gate.mark(A)
    r = client.request(method, path, json=body)
    assert r.status_code == 409 and r.json()["code"] == "THREAD_DELETING" and r.json()["details"] == []
    deletion_gate.unmark(A)
    deletion_gate.mark_deleted(A)
    r = client.request(method, path, json=body)
    assert r.status_code == 409 and r.json()["code"] == "THREAD_DELETED"


def test_query_thread_id_is_gated_and_reads_are_not(client):
    deletion_gate.mark_deleted(A)
    assert client.delete(f"/dag-snapshots?thread_id={A}&panel=top-down").status_code == 409
    assert client.get(f"/threads/{A}").status_code != 409            # reads are not writes


def test_the_deletion_s_own_calls_pass(client):
    deletion_gate.mark(A)
    r = client.post(f"/threads/{A}/runs/some-run/cancel")
    assert r.status_code != 409                                       # LangGraph's cancel: passes (404 here, no server)
    # The native DELETE needs the committed tombstone as well as the pending marker.
    r = client.delete(f"/threads/{A}")
    assert r.status_code == 400
    assert r.json()["code"] == "CONFIRMATION_REQUIRED"
    r = client.post(f"/threads/{A}/delete", json={"confirmed": True})
    assert r.status_code != 409 or r.json()["code"] != "THREAD_DELETING"


@pytest.mark.parametrize("pending,tombstoned,expected", [
    (False, False, 400),
    (True, False, 400),
    (False, True, 400),
    (True, True, 200),
])
def test_native_delete_requires_confirmed_deletion_flow(pending, tombstoned, expected):
    native_app = FastAPI()
    native_app.add_middleware(thread_gate.ThreadWriteGate)
    deleted = []

    @native_app.delete("/threads/{thread_id}")
    async def native_delete(thread_id: str):
        deleted.append(thread_id)
        return {"deleted": thread_id}

    if pending:
        deletion_gate.mark(A)
    if tombstoned:
        deletion_gate.mark_deleted(A)
    client = TestClient(native_app)
    response = client.delete(f"/threads/{A}")
    assert response.status_code == expected
    if expected == 400:
        assert response.json()["code"] == "CONFIRMATION_REQUIRED"
        response = client.request("DELETE", f"/threads/{A}", json={"confirmed": True})
        assert response.status_code == 400
        assert deleted == []
    else:
        assert deleted == [A]


@pytest.mark.parametrize("strategy", ["delete", "keep_latest"])
def test_native_bulk_prune_requires_confirmation(strategy):
    native_app = FastAPI()
    native_app.add_middleware(thread_gate.ThreadWriteGate)

    @native_app.post("/threads/prune")
    async def native_prune():
        return {}

    response = TestClient(native_app).post("/threads/prune", json={"strategy": strategy})
    assert response.status_code == 400
    assert response.json()["code"] == "CONFIRMATION_REQUIRED"


def test_an_empty_thread_id_where_one_is_required_is_a_parameter_error(client):
    for path in ("/dag/submit", "/drafts", "/datasets/ensure", "/graph-docs"):
        r = client.request("PUT" if path == "/graph-docs" else "POST", path, json={"thread_id": ""})
        assert r.status_code == 400 and r.json()["code"] == "INVALID_THREAD_ID", path
    r = client.post("/dag/submit", json={"thread_id": None})
    assert r.status_code == 400
    # a route where the id is optional keeps working without one
    r = client.post("/dag/preflight", json={"thread_id": ""})
    assert "INVALID_THREAD_ID" not in r.text


# ── B3: the gate must not cut streams (review of 848e5ad8) ───────────────────

import subprocess
import sys
from pathlib import Path

PROBE = Path(__file__).parent / "_stream_probe.py"


def _probe(mode: str, path: str) -> str:
    pytest.importorskip("langgraph_api.sse")
    import os
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    env.pop("STUDIO_STATE_DIR", None)
    r = subprocess.run([sys.executable, str(PROBE), mode, path], capture_output=True, text=True, env=env, timeout=60)
    return r.stdout.strip().splitlines()[-1] if r.stdout.strip() else f"NO OUTPUT: {r.stderr[-200:]}"


@pytest.mark.parametrize("path", ["runs/stream", "runs/wait"])
def test_a_normal_conversations_stream_passes_the_gate_whole(path):
    assert _probe("gated", path) == "5"


@pytest.mark.parametrize("path", ["runs/stream", "runs/wait"])
def test_control_the_same_stream_without_the_gate_is_whole(path):
    assert _probe("plain", path) == "5"


def test_mutation_a_gate_that_replays_a_fake_disconnect_cuts_the_stream():
    """Rule 17: the 848e5ad8 replay (a made-up disconnect once the body is spent) cuts the stream;
    the check above is red for it."""
    assert _probe("oldreplay", "runs/stream").startswith("CUT")


# ── every gated write route really answers 409 (the guard only checks classification) ─────


def _request_for(key: str, kind: str, tid: str, node_id: str):
    method, _, pat = key.partition(" ")
    path = pat.replace("{thread_id}", tid).replace("{node_id}", node_id).replace("{parent_node_id}", node_id)
    path = __import__("re").sub(r"\{[^/]+\}", "x1", path)
    kw: dict = {}
    if kind in ("any", "strict"):
        kw["json"] = {"thread_id": tid}
        path += ("&" if "?" in path else "?") + f"thread_id={tid}" if method == "DELETE" or "tools/" in path else ""
    return method, path, kw


@pytest.fixture
def seeded_node(tmp_path, monkeypatch):
    """A real job store whose node belongs to the conversation under test (for the node routes)."""
    import asyncio
    from topdown_agent.api import deps
    from topdown_agent.runtime.models import NodeFact
    from topdown_agent.runtime.state_db import get_job_store
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    deps.get_job_store.cache_clear() if hasattr(deps.get_job_store, "cache_clear") else None
    get_job_store.cache_clear()
    store = get_job_store()

    async def _seed() -> None:
        await seed_thread(store, A)
        await store.ensure_lineage_root("r1", str(tmp_path / "x"), thread_id=A)
        await store.insert_node(NodeFact(node_id="node-1", root_id="r1", parent_node_id=None,
                                         job_group_id=None, tool="toppic", status="COMPLETED"))
        await store.close()
    asyncio.run(_seed())
    get_job_store.cache_clear()
    yield "node-1"
    asyncio.run(_close_stores())


def _gated_routes():
    return [(k, v) for k, v in thread_gate.ROUTES.items() if not v.startswith("none")]


@pytest.mark.parametrize("key,kind", _gated_routes())
def test_every_gated_write_route_answers_409_for_a_deleted_conversation(client, seeded_node, key, kind):
    deletion_gate.mark_deleted(A)
    method, path, kw = _request_for(key, kind, A, seeded_node)
    r = client.request(method, path, **kw)
    assert r.status_code == 409 and r.json()["code"] == "THREAD_DELETED", (key, kind, r.status_code, r.text[:120])


def test_mutation_a_route_whose_thread_id_the_gate_cannot_see_is_caught(client, seeded_node, monkeypatch):
    """Rule 17: if the gate misses where a route carries its conversation (here: the JSON body is no
    longer read), the behaviour test goes red for the routes that depend on it."""
    async def blind(self, scope, receive, path):
        return None, receive, False
    monkeypatch.setattr(thread_gate.ThreadWriteGate, "_thread_in_request", blind)
    deletion_gate.mark_deleted(A)
    method, path, kw = _request_for("PUT /graph-docs", "strict", A, seeded_node)
    assert client.request(method, path, **kw).status_code != 409


def test_get_thread_of_a_deleted_conversation_is_410_not_an_empty_shell(client):
    deletion_gate.mark_deleted(A)
    r = client.get(f"/threads/{A}")
    assert r.status_code == 410 and r.json()["code"] == "THREAD_DELETED"
    deletion_gate.clear()
    assert client.get(f"/threads/{A}").status_code != 410            # a conversation that was never deleted


def test_gate_409_carries_cross_origin_headers(client):
    # The desktop front end talks to the backend cross-origin; a 409 without
    # Access-Control-Allow-Origin is invisible to its fetch interceptor (S6-5).
    deletion_gate.mark_deleted(A)
    r = client.post(f"/threads/{A}/data-roots", json={"paths": ["/x"]}, headers={"Origin": "http://localhost:3000"})
    assert r.status_code == 409
    assert r.headers.get("access-control-allow-origin") == "*"


def test_post_memory_is_classified_as_any_and_gated_for_deleted_thread(client):
    assert thread_gate.ROUTES.get("POST /api/memory/{scope}/{name}") == "any"
    deletion_gate.mark(A)
    r = client.post(
        f"/api/memory/workspace/note.md?thread_id={A}",
        json={"description": "d", "body": "b"},
    )
    assert r.status_code == 409 and r.json()["code"] == "THREAD_DELETING"
    deletion_gate.unmark(A)
    deletion_gate.mark_deleted(A)
    r = client.post(
        f"/api/memory/workspace/note.md?thread_id={A}",
        json={"description": "d", "body": "b"},
    )
    assert r.status_code == 409 and r.json()["code"] == "THREAD_DELETED"


def test_preset_and_template_writes_are_registered_and_the_old_save_route_is_not():
    from topdown_agent.api import thread_gate
    assert "POST /dag/save" not in thread_gate.ROUTES
    for key in ("POST /api/presets", "PATCH /api/presets/{scope}/{preset_id}",
                "DELETE /api/presets/{scope}/{preset_id}", "POST /api/templates/{template_id}",
                "DELETE /api/templates/{template_id}"):
        assert thread_gate.ROUTES[key] == "any", key
    for method, path in (("POST", "/api/presets"), ("PATCH", "/api/presets/global/x"),
                         ("DELETE", "/api/presets/global/x")):
        assert thread_gate._global_settings_write(method, path), (method, path)
