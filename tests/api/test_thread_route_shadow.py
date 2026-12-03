"""Our /threads/{id} routes shadow LangGraph's (custom routes come first).

The SDK's ``client.threads.update(id, {"metadata": ...})`` and
``client.threads.get(id)`` reach our handlers; the model picker stores and
reads ``metadata.model_id`` through them. Before the fix a metadata PATCH was
answered 400 and GET carried no metadata (seen on a real ``langgraph dev``).
"""
from __future__ import annotations

import json
import sys
import types

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request
from starlette.responses import JSONResponse

# Outside a LangGraph server its handlers cannot be imported (they read the
# server's config at import), so the tests stand in for them.
core = types.SimpleNamespace()


@pytest.fixture(autouse=True)
def _langgraph_modules(monkeypatch):
    threads_mod = types.ModuleType("langgraph_api.api.threads")
    route_mod = types.ModuleType("langgraph_api.route")
    route_mod.ApiRequest = Request

    def __getattr__(name):
        return getattr(core, name)
    threads_mod.__getattr__ = __getattr__
    monkeypatch.setitem(sys.modules, "langgraph_api.api.threads", threads_mod)
    monkeypatch.setitem(sys.modules, "langgraph_api.route", route_mod)
    for name in ("patch_thread", "get_thread", "search_threads"):
        if hasattr(core, name):
            delattr(core, name)

TID = "01a0e793-90f6-70a1-a99c-9ca747e30b60"


def test_a_metadata_patch_goes_to_langgraphs_own_handler(api_client: TestClient, monkeypatch) -> None:
    seen = {}

    async def fake_patch(request):
        seen["body"] = json.loads(await request.body())
        seen["thread_id"] = request.path_params["thread_id"]
        return JSONResponse({"thread_id": seen["thread_id"], "metadata": seen["body"]["metadata"]})

    monkeypatch.setattr(core, "patch_thread", fake_patch, raising=False)
    r = api_client.patch(f"/threads/{TID}", json={"metadata": {"model_id": "m-1"}})
    assert r.status_code == 200, r.text
    assert seen == {"body": {"metadata": {"model_id": "m-1"}}, "thread_id": TID}
    assert r.json()["metadata"] == {"model_id": "m-1"}


def test_a_panel_type_patch_stays_ours(api_client: TestClient, monkeypatch, tmp_path) -> None:
    async def fail(request):  # pragma: no cover - must not be called
        raise AssertionError("panel_type must not reach LangGraph's handler")

    monkeypatch.setattr(core, "patch_thread", fail, raising=False)
    assert api_client.put(f"/threads/{TID}/workspace", json={"path": str(tmp_path)}).status_code == 200
    r = api_client.patch(f"/threads/{TID}", json={"panel_type": "bottom-up"})
    assert r.status_code == 200
    assert r.json()["panel_type"] == "bottom-up"


def _search_returning(rows, seen=None):
    async def fake_search(request):
        body = json.loads(await request.body())
        if seen is not None:
            seen.update(body)
        return JSONResponse(rows)
    return fake_search


def test_get_carries_langgraphs_fields_and_ours(api_client: TestClient, monkeypatch) -> None:
    rows = [{"thread_id": TID, "metadata": {"model_id": "m-2"}, "status": "idle"}]
    monkeypatch.setattr(core, "search_threads", _search_returning(rows), raising=False)
    body = api_client.get(f"/threads/{TID}").json()
    assert body["metadata"] == {"model_id": "m-2"}
    assert body["status"] == "idle"
    assert body["panel_type"] == "top-down" and body["data_roots"] == [] and body["workspace"] is None


def test_get_without_a_langgraph_thread_still_answers(api_client: TestClient, monkeypatch) -> None:
    monkeypatch.setattr(core, "search_threads", _search_returning([]), raising=False)
    body = api_client.get(f"/threads/{TID}").json()
    assert "metadata" not in body and body["panel_type"] == "top-down"


def test_get_never_reads_the_conversation_state(api_client: TestClient, monkeypatch) -> None:
    # Every config/panel lookup carried the whole state (14 MB on the cai2019
    # BU thread, three times per page load) and LangGraph's own GET loads it
    # before we can drop it (~0.5 s of the one event loop). So the lookup asks
    # for the light columns only, by id, and never touches the full GET.
    seen: dict = {}
    rows = [{"thread_id": TID, "metadata": {"model_id": "m-3"}, "status": "idle"}]
    monkeypatch.setattr(core, "search_threads", _search_returning(rows, seen), raising=False)

    async def forbidden(request):  # pragma: no cover - must not be called
        raise AssertionError("the full GET loads the whole state")

    monkeypatch.setattr(core, "get_thread", forbidden, raising=False)
    body = api_client.get(f"/threads/{TID}").json()
    assert seen["ids"] == [TID] and seen["limit"] == 1
    assert "values" not in seen["select"] and "interrupts" not in seen["select"]
    assert "metadata" in seen["select"] and "status" in seen["select"]
    assert body["metadata"] == {"model_id": "m-3"} and body["status"] == "idle"
