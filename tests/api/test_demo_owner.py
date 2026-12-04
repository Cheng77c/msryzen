"""Demo owner cookie: ownership record and the listing endpoints filtered by it (X-SIDE4)."""
from __future__ import annotations

import json
import re

import httpx
import pytest

A = "11111111-1111-4111-8111-111111111111"
B = "22222222-2222-4222-8222-222222222222"
E = "33333333-3333-4333-8333-333333333333"
C = "44444444-4444-4444-8444-444444444444"


def _config(tmp_path, source) -> str:
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("hello", encoding="utf-8")
    cfg = tmp_path / "demo-presets.json"
    cfg.write_text(json.dumps({
        "workspace_root": str(tmp_path / "copies"),
        "presets": [
            {"id": "ex-1", "kind": "example", "thread_id": E, "title": {"zh": "示例", "en": "Example"},
             "description": {"zh": "说明", "en": "Description"}},
            {"id": "synthetic", "title": {"zh": "合成", "en": "Synthetic"},
             "description": {"zh": "数据", "en": "Data"}, "duration_minutes": 3,
             "prompt_file": str(prompt), "workspace": str(source)},
        ],
    }), encoding="utf-8")
    return str(cfg)


@pytest.fixture
def demo_env(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state"))
    source = tmp_path / "source"
    source.mkdir()
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", _config(tmp_path, source))
    return tmp_path


def _gate(inner):
    from topdown_agent.api.demo_owner import DemoOwnerGate

    return DemoOwnerGate(inner)


def _json_app(payload, *, status=200, record=None):
    async def app(scope, receive, send):
        if record is not None:
            record.append(scope)
        body = json.dumps(payload).encode()
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})
    return app


def _client(app, cookies=None):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", cookies=cookies)


async def _owned(token: str) -> set[str]:
    from topdown_agent.api import demo_owner

    return await demo_owner.owned_threads(token)


async def test_first_request_gets_owner_cookie_and_reuses_it(demo_env):
    async with _client(_gate(_json_app({}))) as c:
        first = await c.get("/thread-activity")
        header = first.headers["set-cookie"]
        token = re.match(r"demo_owner=([^;]+)", header).group(1)
        assert len(token) >= 22  # 128 bits in url-safe base64
        for attr in ("HttpOnly", "SameSite=Lax", "Path=/", "Max-Age=2592000"):
            assert attr in header
        again = await c.get("/thread-activity")
        assert "set-cookie" not in again.headers


async def test_no_cookie_outside_demo_mode_or_for_noauth(tmp_path, monkeypatch):
    monkeypatch.delenv("STUDIO_DEMO_PRESETS", raising=False)
    async with _client(_gate(_json_app({}))) as c:
        assert "set-cookie" not in (await c.get("/thread-activity")).headers
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(tmp_path / "x.json"))

    async def noauth(scope, receive, send):
        await _gate(_json_app({}))({**scope, "root_path": "/noauth"}, receive, send)

    async with _client(noauth) as c:
        assert "set-cookie" not in (await c.get("/thread-activity")).headers


async def test_thread_created_with_cookie_is_recorded_for_that_owner_only(demo_env):
    async with _client(_gate(_json_app({"thread_id": A}))) as c1:
        r1 = await c1.post("/threads", json={})
        t1 = c1.cookies["demo_owner"]
        assert r1.status_code == 200
    async with _client(_gate(_json_app({"thread_id": B}))) as c2:
        await c2.post("/threads", json={})
        t2 = c2.cookies["demo_owner"]
    async with _client(_gate(_json_app({"thread_id": C}, status=500))) as c3:
        await c3.post("/threads", json={})
        t3 = c3.cookies["demo_owner"]
    async with _client(_gate(_json_app({"thread_id": C}))) as c4:
        await c4.get("/threads")  # not a creation
    assert await _owned(t1) == {A} and await _owned(t2) == {B} and await _owned(t3) == set()
    assert await _owned("someone-else") == set()


async def test_cookie_owned_threads_merge_into_allowed_set_minus_examples(demo_env):
    from topdown_agent.api import demo_owner

    await demo_owner.record_thread(A, "tok10123456789abcdef")
    await demo_owner.record_thread(E, "tok10123456789abcdef")
    seen: list[dict] = []
    async with _client(_gate(_json_app({}, record=seen)), cookies={"demo_owner": "tok10123456789abcdef"}) as c:
        await c.get("/thread-workspaces", headers={"x-owned-threads": json.dumps([B])})
    from topdown_agent.api.thread_gate import DemoSearchGate

    assert await DemoSearchGate.allowed_threads(seen[0]) == {A, B}


async def test_thread_activity_rows_are_filtered_by_owner(demo_env):
    from topdown_agent.api import demo_owner

    await demo_owner.record_thread(A, "toka0123456789abcdef")
    payload = {"version": 3, "now": "n", "threads": {A: {"status": "busy"}, B: {"status": "busy"}, E: {}},
               "focus": None}
    async with _client(_gate(_json_app(payload)), cookies={"demo_owner": "toka0123456789abcdef"}) as c:
        body = (await c.get("/thread-activity")).json()
        assert set(body["threads"]) == {A} and body["version"] == 3
    async with _client(_gate(_json_app(payload)), cookies={"demo_owner": "tokb0123456789abcdef"}) as c:
        assert (await c.get("/thread-activity")).json()["threads"] == {}
        seen = await c.get("/thread-activity", headers={"x-owned-threads": json.dumps([B])})
        assert seen.json()["threads"].keys() == {B}


async def test_thread_activity_focus_of_foreign_thread_is_hidden(demo_env):
    payload = {"version": 1, "now": "n", "threads": {B: {}}, "focus": {"thread_id": B, "title": "Other"}}
    async with _client(_gate(_json_app(payload))) as c:
        body = (await c.get("/thread-activity", params={"thread_id": A})).json()
        assert body["focus"] is None and body["threads"] == {}
    async with _client(_gate(_json_app(payload))) as c:
        body = (await c.get("/thread-activity", headers={"x-owned-threads": json.dumps([B])})).json()
        assert body["focus"]["thread_id"] == B


async def test_deletions_run_summary_and_autosearch_are_filtered(demo_env):
    hdr = {"x-owned-threads": json.dumps([A])}
    deletions = {"deletions": [{"thread_id": A, "state": "x"}, {"thread_id": B, "state": "x"}]}
    summary = {"requests": [{"request_id": "r1", "thread_id": A}, {"request_id": "r2", "thread_id": B}],
               "next_before": None}
    sweeps = {"runs": [{"run_id": "s1", "thread_id": A}, {"run_id": "s2", "thread_id": B},
                       {"run_id": "s3", "thread_id": None}]}
    cases = [("/threads/deletions", deletions, "deletions", "thread_id"),
             ("/run-summary?since=2026-01-01T00:00:00Z", summary, "requests", "thread_id"),
             ("/autosearch", sweeps, "runs", "thread_id")]
    for url, payload, key, _ in cases:
        async with _client(_gate(_json_app(payload))) as c:
            assert (await c.get(url, headers=hdr)).json()[key][0]["thread_id"] == A
            assert len((await c.get(url, headers=hdr)).json()[key]) == 1
            assert (await c.get(url)).json()[key] == []


async def test_single_thread_routes_and_non_demo_stay_untouched(demo_env, monkeypatch):
    payload = {"runs": [{"run_id": "s2", "thread_id": B}]}
    async with _client(_gate(_json_app(payload))) as c:
        assert (await c.get("/autosearch/s2")).json() == payload
        assert (await c.get("/activity-version")).json() == payload
    monkeypatch.delenv("STUDIO_DEMO_PRESETS")
    async with _client(_gate(_json_app(payload))) as c:
        assert (await c.get("/autosearch")).json() == payload


def _sse_app(chunks):
    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"text/event-stream")]})
        for i, ch in enumerate(chunks):
            await send({"type": "http.response.body", "body": ch, "more_body": i < len(chunks) - 1})
    return app


def _ev(tid, version=1, **extra):
    return f'data: {json.dumps({"version": version, "thread_id": tid, "topic": "request", **extra})}\n\n'


async def test_sse_drops_events_of_foreign_threads_across_chunk_boundaries(demo_env):
    stream = ('data: {"version": 1}\n\n' + _ev(A, 2) + _ev(B, 3) + "event: heartbeat\ndata: {}\n\n"
              + _ev(E, 4) + _ev(B, 5, gap=True) + _ev(A, 6)).encode()
    chunks = [stream[i:i + 7] for i in range(0, len(stream), 7)]
    async with _client(_gate(_sse_app(chunks))) as c:
        res = await c.get("/thread-events", headers={"x-owned-threads": json.dumps([A])})
    text = res.text
    assert A in text and B not in text and E not in text
    assert 'data: {"version": 1}' in text and "event: heartbeat" in text
    assert [json.loads(m.group(1))["version"] for m in re.finditer(r"data: (\{.*\})\n\n", text)
            if m.group(1) != "{}"] == [1, 2, 6]


async def test_sse_without_owner_keeps_only_global_events(demo_env):
    stream = ('data: {"version": 1}\n\n' + _ev(A, 2)).encode()
    async with _client(_gate(_sse_app([stream]))) as c:
        res = await c.get("/thread-events")
    assert A not in res.text and '"version": 1' in res.text


async def test_sse_not_filtered_outside_demo_mode(demo_env, monkeypatch):
    monkeypatch.delenv("STUDIO_DEMO_PRESETS")
    stream = (_ev(A, 2) + _ev(B, 3)).encode()
    async with _client(_gate(_sse_app([stream]))) as c:
        assert (await c.get("/thread-events")).text == stream.decode()


def test_projects_only_list_workspaces_of_allowed_threads(api_client, demo_env, tmp_path, monkeypatch):
    monkeypatch.delenv("STUDIO_DEMO_PRESETS")
    spaces = {}
    for tid, name in ((A, "ws-a"), (B, "ws-b"), (E, "ws-e")):
        ws = tmp_path / name
        ws.mkdir()
        assert api_client.put(f"/threads/{tid}/workspace", json={"path": str(ws)}).status_code == 200
        assert api_client.post("/projects", json={"path": str(ws)}).status_code == 201
        spaces[tid] = str(ws.resolve())
    everything = {p["path"] for p in api_client.get("/projects").json()}
    assert set(spaces.values()) <= everything
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", _config(tmp_path, tmp_path / "source"))
    mine = api_client.get("/projects", headers={"x-owned-threads": json.dumps([A, E])})
    assert [p["path"] for p in mine.json()] == [spaces[A]]
    assert api_client.get("/projects", headers={"x-owned-threads": "[]"}).json() == []


def test_start_preset_records_the_ticket_thread_for_the_cookie_owner(api_client, demo_env, monkeypatch):
    from topdown_agent.api.demo_presets import DemoScheduler

    async def fake_submit(self, config, preset, language, address):
        return {"ticket_id": A, "thread_id": A, "status": "queued"}

    monkeypatch.setattr(DemoScheduler, "submit", fake_submit)
    res = api_client.post("/demo-presets/synthetic/start", json={"language": "en"})
    assert res.status_code == 202
    token = api_client.cookies["demo_owner"]
    assert api_client.portal.call(_owned, token) == {A}
    assert api_client.portal.call(_owned, "other") == set()


def test_real_app_sets_cookie_and_search_uses_cookie_owned_threads(api_client, demo_env, monkeypatch):
    import sys
    import types

    from starlette.responses import JSONResponse

    rows = [{"thread_id": A}, {"thread_id": B}]

    async def fake_search(request):
        body = await request.body()
        ids = json.loads(body or b"{}").get("ids")
        return JSONResponse([r for r in rows if ids is None or r["thread_id"] in ids])

    mods = {n: types.ModuleType(n) for n in ("langgraph_api", "langgraph_api.api", "langgraph_api.api.threads",
                                             "langgraph_api.route")}
    mods["langgraph_api.api.threads"].search_threads = fake_search
    mods["langgraph_api.route"].ApiRequest = lambda scope, receive: __import__(
        "starlette.requests", fromlist=["Request"]).Request(scope, receive)
    for n, m in mods.items():
        monkeypatch.setitem(sys.modules, n, m)
    first = api_client.get("/thread-workspaces")
    token = api_client.cookies["demo_owner"]
    assert first.json() == {}
    api_client.portal.call(__import__("topdown_agent.api.demo_owner", fromlist=["x"]).record_thread, A, token)
    res = api_client.post("/threads/search", json={})
    assert [r["thread_id"] for r in res.json()] == [A]


def _break_database(monkeypatch, exc: Exception | None = None):
    import aiosqlite

    from topdown_agent.api import demo_owner

    calls = []
    error = exc if exc is not None else aiosqlite.OperationalError("database is locked")

    def broken():
        calls.append(1)
        raise error

    monkeypatch.setattr(demo_owner, "_database", broken)
    return calls


@pytest.mark.parametrize("exc", [None, ValueError("state dir unavailable")], ids=["sqlite", "other"])
async def test_failed_ownership_write_keeps_the_response_and_stays_invisible(demo_env, monkeypatch, caplog, exc):
    import logging

    from topdown_agent.api import demo_owner

    calls = _break_database(monkeypatch, exc)
    with caplog.at_level(logging.WARNING):
        async with _client(_gate(_json_app({"thread_id": A}))) as c:
            res = await c.post("/threads", json={})
            token = c.cookies["demo_owner"]
    assert res.status_code == 200 and res.json() == {"thread_id": A}
    assert len(calls) == 2  # one retry
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(A in m for m in warnings) and not any(token in m for m in warnings)
    monkeypatch.undo()
    assert await demo_owner.owned_threads(token) == set()


def test_start_preset_survives_failed_ownership_write(api_client, demo_env, monkeypatch):
    from topdown_agent.api.demo_presets import DemoScheduler

    async def fake_submit(self, config, preset, language, address):
        return {"ticket_id": A, "thread_id": A, "status": "queued"}

    monkeypatch.setattr(DemoScheduler, "submit", fake_submit)
    _break_database(monkeypatch)
    res = api_client.post("/demo-presets/synthetic/start", json={"language": "en"})
    assert res.status_code == 202 and res.json()["thread_id"] == A


async def _cookie_header(monkeypatch, *, headers=None, scheme="http", secure_env=None) -> str:
    if secure_env is None:
        monkeypatch.delenv("STUDIO_DEMO_COOKIE_SECURE", raising=False)
    else:
        monkeypatch.setenv("STUDIO_DEMO_COOKIE_SECURE", secure_env)
    gate = _gate(_json_app({}))
    sent = []

    async def send(msg):
        sent.append(msg)

    async def receive():
        return {"type": "http.request", "body": b""}

    scope = {"type": "http", "method": "GET", "path": "/thread-activity", "scheme": scheme,
             "headers": [(k.encode(), v.encode()) for k, v in (headers or {}).items()], "query_string": b""}
    await gate(scope, receive, send)
    return next(v.decode() for k, v in sent[0]["headers"] if k == b"set-cookie")


async def test_cookie_secure_follows_scheme_forwarded_proto_and_env(demo_env, monkeypatch):
    assert "Secure" not in await _cookie_header(monkeypatch)
    assert "; Secure" in await _cookie_header(monkeypatch, scheme="https")
    assert "; Secure" in await _cookie_header(monkeypatch, headers={"X-Forwarded-Proto": "https"})
    assert "Secure" not in await _cookie_header(monkeypatch, headers={"X-Forwarded-Proto": "http"})
    assert "; Secure" in await _cookie_header(monkeypatch, secure_env="1")
    assert "Secure" not in await _cookie_header(monkeypatch, scheme="https", secure_env="0")
    assert "Secure" not in await _cookie_header(monkeypatch, headers={"X-Forwarded-Proto": "https"}, secure_env="0")


def test_plain_env_reader_is_uncached_and_not_the_secret_reader(monkeypatch):
    from topdown_agent.api import demo_owner
    from topdown_agent.config import settings

    monkeypatch.delenv("X_SB2_PLAIN", raising=False)
    assert settings.env_var("X_SB2_PLAIN") is None
    monkeypatch.setenv("X_SB2_PLAIN", "v")
    assert settings.env_var("X_SB2_PLAIN") == "v"
    monkeypatch.setattr(demo_owner, "secret_env", lambda *_: (_ for _ in ()).throw(AssertionError("secret reader"))
                        , raising=False)
    monkeypatch.setenv("STUDIO_DEMO_COOKIE_SECURE", "1")
    assert demo_owner._cookie_secure({}) is True


@pytest.mark.parametrize("named", [B, E, B.upper()])
async def test_thread_link_shows_that_threads_runs_and_activity_only(demo_env, named):
    sweeps = {"runs": [{"run_id": "s1", "thread_id": A}, {"run_id": "s2", "thread_id": B},
                       {"run_id": "s3", "thread_id": E}]}
    activity = {"version": 1, "now": "n", "threads": {A: {}, B: {}, E: {}},
                "focus": {"thread_id": named, "title": "Linked"}}
    want = named.lower()
    async with _client(_gate(_json_app(sweeps))) as c:
        rows = (await c.get("/autosearch", params={"thread_id": named})).json()["runs"]
        assert [r["thread_id"] for r in rows] == [want]
        assert (await c.get("/autosearch")).json()["runs"] == []
    async with _client(_gate(_json_app(activity))) as c:
        body = (await c.get("/thread-activity", params={"thread_id": named})).json()
        assert set(body["threads"]) == {want} and body["focus"]["thread_id"] == named


async def test_thread_link_does_not_widen_other_listings_or_repeated_ids(demo_env):
    deletions = {"deletions": [{"thread_id": B, "state": "x"}]}
    sweeps = {"runs": [{"run_id": "s2", "thread_id": B}, {"run_id": "s1", "thread_id": A}]}
    async with _client(_gate(_json_app(deletions))) as c:
        assert (await c.get("/threads/deletions", params={"thread_id": B})).json()["deletions"] == []
    async with _client(_gate(_json_app(sweeps))) as c:
        two = (await c.get("/autosearch", params=[("thread_id", B), ("thread_id", A)])).json()["runs"]
        assert two == []
