"""Backend POST /threads/search isolation tests for demo mode."""
from __future__ import annotations

import json
import sys
import types
from uuid import UUID

import pytest
from starlette.requests import Request
from starlette.responses import JSONResponse

from topdown_agent.runtime import deletion_gate

A = "11111111-1111-4111-8111-111111111111"
B = "22222222-2222-4222-8222-222222222222"
E = "33333333-3333-4333-8333-333333333333"
C = "44444444-4444-4444-8444-444444444444"


def _matches_filter(row: dict, needle: object) -> bool:
    if not isinstance(needle, dict):
        return True
    return all(row.get(k) == v for k, v in needle.items())


def _install_fake_search(monkeypatch, rows: list[dict], *, ignore_ids: bool = False, server_loaded: bool = False):
    seen: list[dict] = []

    async def fake_search(request):
        raw = await request.body()
        body = json.loads(raw) if raw else {}
        seen.append(body)
        result = list(rows)
        if body.get("status") is not None:
            result = [row for row in result if row.get("status") == body["status"]]
        if body.get("metadata") is not None:
            result = [row for row in result if _matches_filter(row.get("metadata") or {}, body["metadata"])]
        if body.get("values") is not None:
            result = [row for row in result if _matches_filter(row.get("values") or {}, body["values"])]
        if not ignore_ids and body.get("ids") is not None:
            wanted = set()
            for item in body["ids"]:
                try:
                    wanted.add(str(UUID(item)))
                except (ValueError, TypeError) as exc:
                    return JSONResponse({"detail": f"Invalid thread ID {item}"}, status_code=400)
                    raise AssertionError("unreachable") from exc
            result = [row for row in result if str(UUID(row["thread_id"])) in wanted]
        offset = int(body.get("offset") or 0)
        limit = int(body.get("limit") or 10)
        page = result[offset : offset + limit]
        headers = {"x-pagination-next": str(offset + limit)} if offset + limit < len(result) else {}
        return JSONResponse(page, headers=headers)

    class ApiRequest:
        def __init__(self, scope, receive):
            self._req = Request(scope, receive)

        async def body(self):
            return await self._req.body()

    modules = {
        "langgraph_api": types.ModuleType("langgraph_api"),
        "langgraph_api.api": types.ModuleType("langgraph_api.api"),
        "langgraph_api.api.threads": types.ModuleType("langgraph_api.api.threads"),
        "langgraph_api.route": types.ModuleType("langgraph_api.route"),
    }
    modules["langgraph_api.api.threads"].search_threads = fake_search
    modules["langgraph_api.route"].ApiRequest = ApiRequest
    if server_loaded:
        modules["langgraph_api.server"] = types.ModuleType("langgraph_api.server")
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return seen


def _write_demo_config(tmp_path, *, example_id: str = E) -> str:
    cfg = tmp_path / "demo-presets.json"
    cfg.write_text(
        json.dumps(
            {
                "workspace_root": str(tmp_path / "copies"),
                "presets": [
                    {
                        "id": "ex-1",
                        "kind": "example",
                        "thread_id": example_id,
                        "title": {"zh": "示例", "en": "Example"},
                        "description": {"zh": "说明", "en": "Description"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return str(cfg)


@pytest.fixture
def demo_search_env(api_client, tmp_path, monkeypatch):
    deletion_gate.clear()
    rows = [
        {"thread_id": A, "metadata": {"title": "Mine"}, "values": {"messages": []}},
        {"thread_id": B, "metadata": {"title": "Other"}, "values": {"messages": []}},
        {"thread_id": E, "metadata": {"title": "Readonly Example"}, "values": {"messages": []}},
    ]
    cfg_path = _write_demo_config(tmp_path)
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", cfg_path)
    seen = _install_fake_search(monkeypatch, rows)
    yield api_client, rows, seen, cfg_path
    deletion_gate.clear()


def test_demo_search_returns_only_owned_non_example_threads(demo_search_env):
    client, _, seen, _ = demo_search_env
    res = client.post(
        "/threads/search",
        json={"limit": 10},
        headers={"x-owned-threads": json.dumps([A.upper(), E])},
    )
    assert res.status_code == 200, res.text
    assert [row["thread_id"] for row in res.json()] == [A]
    assert seen and set(seen[0]["ids"]) == {A}


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"x-owned-threads": "[]"},
        {"x-owned-threads": "{bad-json"},
        {"x-owned-threads": json.dumps({"id": A})},
        {"x-owned-threads": json.dumps(["", "   ", 123])},
        {"x-owned-threads": json.dumps([E])},
    ],
)
def test_demo_search_without_valid_owned_threads_returns_empty(demo_search_env, headers):
    client, _, seen, _ = demo_search_env
    res = client.post("/threads/search", json={"limit": 10}, headers=headers)
    assert res.status_code == 200, res.text
    assert res.json() == []
    assert seen == []


def test_demo_search_intersects_body_ids_and_skips_non_uuid_upstream(api_client, tmp_path, monkeypatch):
    deletion_gate.clear()
    rows = [
        {"thread_id": A, "metadata": {"title": "A"}},
        {"thread_id": B, "metadata": {"title": "B"}},
        {"thread_id": E, "metadata": {"title": "E"}},
    ]
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", _write_demo_config(tmp_path))
    seen = _install_fake_search(monkeypatch, rows, server_loaded=True)

    r_inter = api_client.post(
        "/threads/search",
        json={"ids": [A, B, E], "limit": 10},
        headers={"x-owned-threads": json.dumps([A, E])},
    )
    assert r_inter.status_code == 200
    assert [row["thread_id"] for row in r_inter.json()] == [A]
    assert seen[-1]["ids"] == [A]

    r_disjoint = api_client.post(
        "/threads/search",
        json={"ids": [B], "limit": 10},
        headers={"x-owned-threads": json.dumps([A])},
    )
    assert r_disjoint.status_code == 200
    assert r_disjoint.json() == []

    r_mixed = api_client.post(
        "/threads/search",
        json={"limit": 10},
        headers={"x-owned-threads": json.dumps(["not-a-uuid", A])},
    )
    assert r_mixed.status_code == 200
    assert [row["thread_id"] for row in r_mixed.json()] == [A]
    assert seen[-1]["ids"] == [A]

    r_only_bad = api_client.post(
        "/threads/search",
        json={"limit": 10},
        headers={"x-owned-threads": json.dumps(["not-a-uuid"])},
    )
    assert r_only_bad.status_code == 200
    assert r_only_bad.json() == []


def test_demo_search_preserves_pagination_and_gzip_responses(api_client, tmp_path, monkeypatch):
    deletion_gate.clear()
    pad = "x" * 2048
    rows = [
        {"thread_id": B, "metadata": {"pad": pad}},
        {"thread_id": A, "metadata": {"pad": pad}},
        {"thread_id": C, "metadata": {"pad": pad}},
        {"thread_id": E, "metadata": {"pad": pad}},
    ]
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", _write_demo_config(tmp_path))
    _install_fake_search(monkeypatch, rows)

    res = api_client.post(
        "/threads/search",
        json={"limit": 1, "offset": 0},
        headers={"x-owned-threads": json.dumps([A, C]), "accept-encoding": "gzip"},
    )
    assert res.status_code == 200
    assert [row["thread_id"] for row in res.json()] == [A]
    assert res.headers.get("x-pagination-next") == "1"


def test_demo_search_response_filter_defends_when_upstream_ignores_ids(api_client, tmp_path, monkeypatch):
    deletion_gate.clear()
    rows = [{"thread_id": A}, {"thread_id": B}, {"thread_id": E}]
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", _write_demo_config(tmp_path))
    _install_fake_search(monkeypatch, rows, ignore_ids=True)

    res = api_client.post(
        "/threads/search",
        json={"limit": 10},
        headers={"x-owned-threads": json.dumps([A, E])},
    )
    assert res.status_code == 200
    assert [row["thread_id"] for row in res.json()] == [A]


def test_demo_search_fails_closed_when_demo_config_unavailable(api_client, tmp_path, monkeypatch):
    deletion_gate.clear()
    rows = [{"thread_id": A}, {"thread_id": E}]
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(tmp_path / "missing-presets.json"))
    _install_fake_search(monkeypatch, rows)

    no_hdr = api_client.post("/threads/search", json={"limit": 10})
    assert no_hdr.status_code == 200
    assert no_hdr.json() == []

    with_hdr = api_client.post(
        "/threads/search",
        json={"limit": 10},
        headers={"x-owned-threads": json.dumps([A])},
    )
    assert with_hdr.status_code == 503
    assert with_hdr.json()["code"] == "DEMO_CONFIG_UNAVAILABLE"


def test_demo_search_still_hides_deleting_threads(demo_search_env):
    client, _, _, _ = demo_search_env
    deletion_gate.mark(A)
    res = client.post(
        "/threads/search",
        json={"limit": 10},
        headers={"x-owned-threads": json.dumps([A])},
    )
    assert res.status_code == 200
    assert res.json() == []


def test_non_demo_search_keeps_all_threads_unchanged(api_client, monkeypatch):
    deletion_gate.clear()
    rows = [{"thread_id": A}, {"thread_id": B}, {"thread_id": E}]
    monkeypatch.delenv("STUDIO_DEMO_PRESETS", raising=False)
    seen = _install_fake_search(monkeypatch, rows)

    res_plain = api_client.post("/threads/search", json={"limit": 10})
    assert res_plain.status_code == 200
    assert [row["thread_id"] for row in res_plain.json()] == [A, B, E]
    assert "ids" not in seen[-1]

    res_hdr = api_client.post(
        "/threads/search",
        json={"limit": 10},
        headers={"x-owned-threads": json.dumps([A])},
    )
    assert res_hdr.status_code == 200
    assert [row["thread_id"] for row in res_hdr.json()] == [A, B, E]


@pytest.mark.asyncio
async def test_demo_search_allows_internal_noauth_loopback(tmp_path, monkeypatch):
    import httpx

    from topdown_agent.api.app import app

    deletion_gate.clear()
    rows = [{"thread_id": A}, {"thread_id": B}, {"thread_id": E}]
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", _write_demo_config(tmp_path))
    _install_fake_search(monkeypatch, rows)

    transport = httpx.ASGITransport(app=app, root_path="/noauth")
    async with httpx.AsyncClient(transport=transport, base_url="http://api") as client:
        res = await client.post("/threads/search", json={"limit": 10})
    assert res.status_code == 200
    assert [row["thread_id"] for row in res.json()] == [A, B, E]


def _seed_workspaces(api_client, tmp_path, monkeypatch, ids_and_names: tuple[tuple[str, str], ...]) -> dict[str, str]:
    monkeypatch.delenv("STUDIO_DEMO_PRESETS", raising=False)
    mapping: dict[str, str] = {}
    for tid, name in ids_and_names:
        ws = tmp_path / name
        ws.mkdir(exist_ok=True)
        res = api_client.put(f"/threads/{tid}/workspace", json={"path": str(ws)})
        assert res.status_code == 200, res.text
        mapping[tid] = str(ws.resolve())
    return mapping


def test_demo_count_returns_only_owned_non_example_count(api_client, tmp_path, monkeypatch):
    deletion_gate.clear()
    rows = [
        {"thread_id": A, "status": "busy", "metadata": {"kind": "x"}},
        {"thread_id": B, "status": "busy", "metadata": {"kind": "x"}},
        {"thread_id": E, "status": "busy", "metadata": {"kind": "x"}},
        {"thread_id": C, "status": "idle", "metadata": {"kind": "y"}},
    ]
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", _write_demo_config(tmp_path))
    seen = _install_fake_search(monkeypatch, rows)

    res = api_client.post("/threads/count", json={}, headers={"x-owned-threads": json.dumps([A.upper(), E])})
    assert res.status_code == 200, res.text
    assert res.json() == 1
    assert seen and set(seen[0]["ids"]) == {A}

    res_filtered = api_client.post(
        "/threads/count",
        json={"status": "busy", "metadata": {"kind": "x"}},
        headers={"x-owned-threads": json.dumps([A, C])},
    )
    assert res_filtered.status_code == 200
    assert res_filtered.json() == 1


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"x-owned-threads": "[]"},
        {"x-owned-threads": "{bad-json"},
        {"x-owned-threads": json.dumps({"id": A})},
        {"x-owned-threads": json.dumps(["", "   ", 123])},
        {"x-owned-threads": json.dumps([E])},
    ],
)
def test_demo_count_without_valid_owned_threads_returns_zero(demo_search_env, headers):
    client, _, seen, _ = demo_search_env
    res = client.post("/threads/count", json={}, headers=headers)
    assert res.status_code == 200, res.text
    assert res.json() == 0
    assert seen == []


def test_demo_count_handles_non_uuid_ignore_ids_and_pagination(api_client, tmp_path, monkeypatch):
    deletion_gate.clear()
    filler = [{"thread_id": f"00000000-0000-4000-8000-{i:012d}"} for i in range(1005)]
    rows = filler + [{"thread_id": B}, {"thread_id": A}, {"thread_id": E}]
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", _write_demo_config(tmp_path))
    _install_fake_search(monkeypatch, rows, ignore_ids=True, server_loaded=True)

    r_only_bad = api_client.post(
        "/threads/count",
        json={},
        headers={"x-owned-threads": json.dumps(["not-a-uuid"])},
    )
    assert r_only_bad.status_code == 200
    assert r_only_bad.json() == 0

    r_mixed = api_client.post(
        "/threads/count",
        json={},
        headers={"x-owned-threads": json.dumps(["not-a-uuid", A, E])},
    )
    assert r_mixed.status_code == 200
    assert r_mixed.json() == 1


def test_demo_count_fails_closed_deleting_and_empty_body(api_client, tmp_path, monkeypatch):
    deletion_gate.clear()
    rows = [{"thread_id": A}, {"thread_id": E}]
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(tmp_path / "missing-presets.json"))
    _install_fake_search(monkeypatch, rows)

    no_hdr = api_client.post("/threads/count", json={})
    assert no_hdr.status_code == 200
    assert no_hdr.json() == 0

    with_hdr = api_client.post("/threads/count", json={}, headers={"x-owned-threads": json.dumps([A])})
    assert with_hdr.status_code == 503
    assert with_hdr.json()["code"] == "DEMO_CONFIG_UNAVAILABLE"

    monkeypatch.setenv("STUDIO_DEMO_PRESETS", _write_demo_config(tmp_path))
    r_empty_body = api_client.post("/threads/count", content=b"", headers={"x-owned-threads": json.dumps([A])})
    assert r_empty_body.status_code == 200
    assert r_empty_body.json() == 1

    deletion_gate.mark(A)
    try:
        r_del = api_client.post("/threads/count", json={}, headers={"x-owned-threads": json.dumps([A])})
        assert r_del.status_code == 200
        assert r_del.json() == 0
    finally:
        deletion_gate.clear()


@pytest.mark.asyncio
async def test_non_demo_and_noauth_count_keep_upstream_unchanged(tmp_path, monkeypatch):
    import httpx
    from fastapi import FastAPI

    from topdown_agent.api.app import app

    gate_cls = next((m.cls for m in app.user_middleware if m.cls.__name__ == "DemoCountGate"), None)
    assert gate_cls is not None, "DemoCountGate middleware missing from app"

    upstream = FastAPI()

    @upstream.post("/threads/count")
    async def upstream_count():
        return 7

    upstream.add_middleware(gate_cls)

    monkeypatch.delenv("STUDIO_DEMO_PRESETS", raising=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=upstream), base_url="http://api") as client:
        assert (await client.post("/threads/count", json={})).json() == 7
        assert (await client.post("/threads/count", json={}, headers={"x-owned-threads": json.dumps([A])})).json() == 7

    monkeypatch.setenv("STUDIO_DEMO_PRESETS", _write_demo_config(tmp_path))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=upstream, root_path="/noauth"),
        base_url="http://api",
    ) as noauth_client:
        assert (await noauth_client.post("/threads/count", json={})).json() == 7


def test_demo_thread_workspaces_returns_only_owned_non_example_mappings(api_client, tmp_path, monkeypatch):
    mapping = _seed_workspaces(api_client, tmp_path, monkeypatch, ((A, "ws-a"), (B, "ws-b"), (E, "ws-e")))
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", _write_demo_config(tmp_path))

    res = api_client.get("/thread-workspaces", headers={"x-owned-threads": json.dumps([A.upper(), E])})
    assert res.status_code == 200, res.text
    assert res.json() == {A: mapping[A]}

    for hdrs in (
        {},
        {"x-owned-threads": "[]"},
        {"x-owned-threads": "{bad-json"},
        {"x-owned-threads": json.dumps([E])},
    ):
        empty = api_client.get("/thread-workspaces", headers=hdrs)
        assert empty.status_code == 200
        assert empty.json() == {}


def test_demo_thread_workspaces_fail_closed_and_non_demo_unchanged(api_client, tmp_path, monkeypatch):
    mapping = _seed_workspaces(api_client, tmp_path, monkeypatch, ((A, "ws-a"), (B, "ws-b"), (E, "ws-e")))

    res_non_demo = api_client.get("/thread-workspaces")
    assert res_non_demo.status_code == 200
    assert res_non_demo.json() == mapping

    res_non_demo_hdr = api_client.get("/thread-workspaces", headers={"x-owned-threads": json.dumps([A])})
    assert res_non_demo_hdr.status_code == 200
    assert res_non_demo_hdr.json() == mapping

    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(tmp_path / "missing-presets.json"))
    assert api_client.get("/thread-workspaces").json() == {}
    fail_closed = api_client.get("/thread-workspaces", headers={"x-owned-threads": json.dumps([A])})
    assert fail_closed.status_code == 503
    assert fail_closed.json()["code"] == "DEMO_CONFIG_UNAVAILABLE"


@pytest.mark.asyncio
async def test_demo_thread_workspaces_allows_internal_noauth_loopback(api_client, tmp_path, monkeypatch):
    import httpx

    from topdown_agent.api.app import app

    mapping = _seed_workspaces(api_client, tmp_path, monkeypatch, ((A, "ws-a"), (B, "ws-b"), (E, "ws-e")))
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", _write_demo_config(tmp_path))

    transport = httpx.ASGITransport(app=app, root_path="/noauth")
    async with httpx.AsyncClient(transport=transport, base_url="http://api") as client:
        res = await client.get("/thread-workspaces")
    assert res.status_code == 200
    assert res.json() == mapping
