"""API tests for /api/model-config endpoints, optimistic concurrency, presets, remote models, and checks."""
from __future__ import annotations

import json
import logging
import stat
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.agent.fake_upstream import FakeUpstream, chat_reply, tool_reply
from tests.models.conftest import ANTHROPIC_RECORD, FAKE_KEY, GEMINI_RECORD, OPENAI_RECORD, record_dict
from topdown_agent.agent.providers import catalog, model_fetch
from topdown_agent.api import model_config
from topdown_agent.api.desktop_token import DesktopTokenMiddleware
from topdown_agent.api.thread_gate import ThreadWriteGate
from topdown_agent.models import factory as model_factory
from topdown_agent.models.config import ModelRecord, Timeouts, config_path, load_models_config
from topdown_agent.models.secrets import secrets_dir

KEY = "sk-never-echo-1234"


@pytest.fixture(autouse=True)
def _local_upstreams(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    state_dir = tmp_path / "state"
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state_dir))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.delenv("STUDIO_DESKTOP_TOKEN", raising=False)
    model_factory.activate(None, state_dir=state_dir, env_getter=lambda _name: None)
    app = FastAPI()
    app.add_middleware(DesktopTokenMiddleware)
    app.add_middleware(ThreadWriteGate)
    app.include_router(model_config.router)
    app.state.state_dir = state_dir
    tc = TestClient(app)
    yield tc
    model_factory.activate(None, state_dir=state_dir, env_getter=lambda _name: None)


def _state_dir(client: TestClient) -> Path:
    return client.app.state.state_dir


@pytest.fixture
def upstream() -> FakeUpstream:
    up = FakeUpstream()
    yield up
    up.close()


def _openai_payload(base_url: str, **overrides) -> dict:
    rec = record_dict(
        OPENAI_RECORD,
        base_url=base_url,
        api_key="secret:main-key",
        **overrides,
    )
    return {**rec, "api_key_value": KEY}


def _anthropic_payload(base_url: str, **overrides) -> dict:
    rec = record_dict(
        ANTHROPIC_RECORD,
        base_url=base_url,
        api_key="secret:anthropic-main",
        **overrides,
    )
    return {**rec, "api_key_value": KEY}


def _anthropic_sse(*events: tuple[str, dict]) -> bytes:
    lines: list[str] = []
    for event, data in events:
        lines.append(f"event: {event}")
        lines.append(f"data: {json.dumps(data)}")
        lines.append("")
    return "\n".join(lines).encode("utf-8")


def _anthropic_chat_sse(text: str = "OK") -> bytes:
    msg = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [],
        "model": "claude-haiku-5-5",
        "stop_reason": None,
        "usage": {"input_tokens": 10, "output_tokens": 1},
    }
    return _anthropic_sse(
        ("message_start", {"type": "message_start", "message": msg}),
        (
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        ),
        (
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
        ),
        ("message_stop", {"type": "message_stop"}),
    )


def _anthropic_tool_sse() -> bytes:
    msg = {
        "id": "msg_tool",
        "type": "message",
        "role": "assistant",
        "content": [],
        "model": "claude-haiku-5-5",
        "stop_reason": None,
        "usage": {"input_tokens": 10, "output_tokens": 1},
    }
    block = {"type": "tool_use", "id": "tu_1", "name": "record_number", "input": {}}
    delta = {"type": "input_json_delta", "partial_json": '{"value": 7}'}
    return _anthropic_sse(
        ("message_start", {"type": "message_start", "message": msg}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": block}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": delta}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 5}},
        ),
        ("message_stop", {"type": "message_stop"}),
    )


ALL_ROUTES = [
    ("get", "/api/model-config"),
    ("get", "/api/model-config/presets"),
    ("put", "/api/model-config/roles/main"),
    ("delete", "/api/model-config/roles/vision"),
    ("post", "/api/model-config/check"),
    ("post", "/api/model-config/remote-models"),
]


def test_desktop_auth_covers_all_model_config_routes(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", "desktop-secret")
    host = {"Host": "127.0.0.1:2024"}
    for method, url in ALL_ROUTES:
        assert getattr(client, method)(url, headers=host).status_code == 401
        assert getattr(client, method)(url, headers={**host, "X-Topdown-Token": "wrong"}).status_code == 401
    r = client.get("/api/model-config", headers={**host, "X-Topdown-Token": "desktop-secret"})
    assert r.status_code == 200


def test_get_empty_config_and_presets_schema(client: TestClient) -> None:
    empty = client.get("/api/model-config")
    assert empty.status_code == 200
    body = empty.json()
    assert body == {
        "version": 1,
        "revision": model_factory.config_revision(),
        "roles": {},
        "usable": False,
        "status_reason": "unconfigured",
    }
    assert empty.headers.get("etag") == f'"{body["revision"]}"'

    presets = client.get("/api/model-config/presets").json()
    ds = next(p for p in presets if p["id"] == "deepseek")
    assert ds["protocol"] == "openai_compat"
    assert ds["base_url"] == "https://api.deepseek.com"
    assert ds["models"]
    assert ("lite" + "llm_prefix") not in ds
    ant = next(p for p in presets if p["id"] == "anthropic")
    assert ant["protocol"] == "anthropic" and ant["timeout"]["idle"] == 240.0
    assert next(p for p in presets if p["id"] == "ollama")["needs_key"] is False


@pytest.mark.parametrize(
    ("protocol", "expected_idle"),
    [
        ("anthropic", 240.0),
        ("openai_compat", 383.0),
        ("gemini", 600.0),
    ],
)
def test_presets_default_timeouts_match_protocol_and_pass_validation(
    client: TestClient, protocol: str, expected_idle: float
) -> None:
    presets = client.get("/api/model-config/presets").json()
    matching = [p for p in presets if p["protocol"] == protocol]
    assert matching
    base_records = {"anthropic": ANTHROPIC_RECORD, "openai_compat": OPENAI_RECORD, "gemini": GEMINI_RECORD}
    for preset in matching:
        assert preset["timeout"] == {"connect": 10.0, "idle": expected_idle, "total": 900.0}
        validated = ModelRecord.model_validate(record_dict(base_records[protocol], timeout=preset["timeout"]))
        assert validated.timeout == Timeouts(connect=10.0, idle=expected_idle, total=900.0)


def test_put_main_seeds_aux_writes_secret_and_bumps_revision(client: TestClient) -> None:
    initial = client.get("/api/model-config").json()
    rev0 = initial["revision"]
    payload = _anthropic_payload("https://api.anthropic.com")

    assert client.put("/api/model-config/roles/main", json=payload).status_code == 409
    stale = client.put("/api/model-config/roles/main", json=payload, headers={"If-Match": str(rev0 + 99)})
    assert stale.status_code == 409

    saved = client.put(
        "/api/model-config/roles/main",
        json=payload,
        headers={"If-Match": f'"{rev0}"'},
    )
    assert saved.status_code == 200, saved.text
    assert KEY not in saved.text
    data = saved.json()
    assert data["revision"] == rev0 + 1
    assert saved.headers.get("etag") == f'"{rev0 + 1}"'
    assert set(data["roles"]) == {"main", "aux"}
    assert data["roles"]["main"]["api_key"] == {
        "kind": "secret",
        "name": "anthropic-main",
        "set": True,
        "last4": "1234",
    }
    assert data["roles"]["aux"]["capabilities"]["max_output_tokens"] == 8192
    assert data["roles"]["aux"]["reasoning"] == {"effort": "low", "display": "omitted"}

    secret_file = secrets_dir(_state_dir(client)) / "anthropic-main"
    assert secret_file.exists() and stat.S_IMODE(secret_file.stat().st_mode) == 0o600
    assert KEY not in config_path(_state_dir(client)).read_text(encoding="utf-8")
    loaded = load_models_config(_state_dir(client), env_getter=lambda _n: None)
    assert loaded is not None and set(loaded.models) == {"main", "aux"}


def test_put_aux_preserves_secret_and_vision_requires_main(client: TestClient) -> None:
    rev = client.get("/api/model-config").json()["revision"]
    vision_before_main = client.put(
        "/api/model-config/roles/vision",
        json=_openai_payload("https://api.openai.example/v1"),
        headers={"If-Match": str(rev)},
    )
    assert vision_before_main.status_code == 422
    assert not (secrets_dir(_state_dir(client)) / "main-key").exists()

    main_res = client.put(
        "/api/model-config/roles/main",
        json=_openai_payload("https://api.openai.example/v1"),
        headers={"If-Match": str(rev)},
    )
    assert main_res.status_code == 200
    rev = main_res.json()["revision"]

    aux_update = record_dict(
        OPENAI_RECORD,
        base_url="https://api.openai.example/v1",
        api_key="secret:main-key",
        model="gpt-mini",
    )
    aux_res = client.put(
        "/api/model-config/roles/aux",
        json=aux_update,
        headers={"If-Match": str(rev)},
    )
    assert aux_res.status_code == 200
    assert aux_res.json()["roles"]["aux"]["model"] == "gpt-mini"
    assert aux_res.json()["roles"]["aux"]["api_key"]["last4"] == "1234"


@pytest.mark.parametrize(
    "patch",
    [
        {"api_key": "none", "base_url": "https://example.test", "api_key_value": "never-echo-this"},
        {"api_key_value": "   "},
        {"base_url": "https://user:never-echo-this@example.test"},
        {"base_url": "ftp://example.test"},
        {"base_url": "http://example.test"},
        {"capabilities": {**OPENAI_RECORD["capabilities"], "tool_calling": False, "parallel_tool_calls": False}},
        {"unknown": 1},
    ],
)
def test_put_validation_never_echoes_credentials(client: TestClient, patch: dict) -> None:
    rev = client.get("/api/model-config").json()["revision"]
    body = {**_openai_payload("https://example.test/v1"), "api_key_value": "never-echo-this", **patch}
    resp = client.put("/api/model-config/roles/main", json=body, headers={"If-Match": str(rev)})
    assert resp.status_code == 422
    assert "never-echo-this" not in resp.text
    assert not config_path(_state_dir(client)).exists()


def test_delete_vision_and_corrupt_config_behavior(client: TestClient) -> None:
    rev = client.get("/api/model-config").json()["revision"]
    assert client.delete("/api/model-config/roles/vision", headers={"If-Match": str(rev)}).status_code == 404

    res = client.put(
        "/api/model-config/roles/main",
        json=_openai_payload("https://api.openai.example/v1"),
        headers={"If-Match": str(rev)},
    )
    rev = res.json()["revision"]
    vision_body = _anthropic_payload("https://api.anthropic.com")
    res = client.put("/api/model-config/roles/vision", json=vision_body, headers={"If-Match": str(rev)})
    assert res.status_code == 200 and "vision" in res.json()["roles"]
    rev = res.json()["revision"]

    assert client.delete("/api/model-config/roles/main", headers={"If-Match": str(rev)}).status_code == 405
    assert client.delete("/api/model-config/roles/vision", headers={"If-Match": "stale"}).status_code == 409

    deleted = client.delete("/api/model-config/roles/vision", headers={"If-Match": str(rev)})
    assert deleted.status_code == 200
    assert set(deleted.json()["roles"]) == {"main", "aux"}
    assert deleted.json()["revision"] == rev + 1

    cfg = config_path(_state_dir(client))
    cfg.write_text("{bad", encoding="utf-8")
    get_bad = client.get("/api/model-config")
    assert get_bad.status_code == 200
    assert get_bad.json()["usable"] is False
    assert get_bad.json()["status_reason"] == "invalid"
    assert get_bad.json()["roles"] == {}

    bad_payload = _openai_payload("https://api.openai.example/v1")
    put_bad = client.put("/api/model-config/roles/main", json=bad_payload, headers={"If-Match": str(rev + 1)})
    assert put_bad.status_code == 500 and "models.yaml" in put_bad.text
    assert cfg.read_text(encoding="utf-8") == "{bad"


def test_remote_models_protocols_and_redirect_safety(client: TestClient, upstream: FakeUpstream, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    known = catalog.catalog()["providers"]["deepseek"]["models"][0]
    upstream_models = [
        {"id": known["id"]},
        {"id": "text-embedding-3"},
        {"id": "gpt-4o-realtime-preview"},
        {"id": "my-chat"},
    ]
    upstream.routes["/v1/models"] = lambda _r: (200, {}, {"data": upstream_models})
    resp = client.post(
        "/api/model-config/remote-models",
        json={
            "protocol": "openai_compat",
            "preset": "deepseek",
            "base_url": upstream.url + "/v1/v1/models",
            "api_key": "secret:main-key",
            "api_key_value": KEY,
        },
    )
    assert resp.status_code == 200
    assert upstream.requests[0]["headers"]["authorization"] == f"Bearer {KEY}"
    assert not (secrets_dir(_state_dir(client)) / "main-key").exists()
    models = {m["id"]: m for m in resp.json()["models"]}
    assert models[known["id"]]["in_catalog"] is True
    assert models["text-embedding-3"]["chat"] is False
    assert models["gpt-4o-realtime-preview"]["chat"] is False
    assert models["my-chat"]["chat"] is True

    other = FakeUpstream()
    other.routes["/models"] = lambda _r: (200, {}, {"data": [{"id": "leaked"}]})
    try:
        upstream.routes["/models"] = lambda _r: (302, {"location": other.url + "/models"}, b"")
        r302 = client.post(
            "/api/model-config/remote-models",
            json={"protocol": "openai_compat", "base_url": upstream.url, "api_key": "none"},
        )
        assert r302.status_code == 502 and other.requests == []
    finally:
        other.close()

    upstream.routes["/models"] = lambda r: (401, {}, {"error": r["headers"]["authorization"]})
    r401 = client.post(
        "/api/model-config/remote-models",
        json={
            "protocol": "openai_compat",
            "base_url": upstream.url,
            "api_key": "secret:main-key",
            "api_key_value": KEY,
        },
    )
    assert r401.status_code == 502 and "鉴权失败" in r401.json()["detail"]
    assert KEY not in r401.text + caplog.text


def test_remote_models_anthropic_gemini_and_busy_lock(client: TestClient, upstream: FakeUpstream, monkeypatch) -> None:
    def ant_route(r):
        if "after_id=b" in r["query"]:
            return 200, {}, {"data": [{"id": "c", "display_name": "C"}], "has_more": False}
        return 200, {}, {"data": [{"id": "a", "display_name": "A"}, {"id": "b"}], "has_more": True, "last_id": "b"}

    upstream.routes["/v1/models"] = ant_route
    r_ant = client.post(
        "/api/model-config/remote-models",
        json={"protocol": "anthropic", "base_url": upstream.url + "/v1", "api_key": "secret:a", "api_key_value": KEY},
    )
    assert [m["id"] for m in r_ant.json()["models"]] == ["a", "b", "c"]
    assert upstream.requests[0]["headers"]["x-api-key"] == KEY

    gen, emb = ["generateContent"], ["embedContent"]
    gem_list = [
        {"name": "models/gemini-a", "supportedGenerationMethods": gen},
        {"name": "models/emb", "supportedGenerationMethods": emb},
    ]
    upstream.routes["/v1beta/models"] = lambda _r: (200, {}, {"models": gem_list})
    r_gem = client.post(
        "/api/model-config/remote-models",
        json={"protocol": "gemini", "base_url": upstream.url, "api_key": "secret:g", "api_key_value": KEY},
    )
    assert [m["id"] for m in r_gem.json()["models"]] == ["gemini-a"]
    assert upstream.requests[-1]["headers"]["x-goog-api-key"] == KEY

    lock_key = ("anthropic", model_fetch.normalize_base_url("anthropic", upstream.url + "/v1"))
    model_config._fetching.add(lock_key)
    try:
        busy = client.post(
            "/api/model-config/remote-models",
            json={"protocol": "anthropic", "base_url": upstream.url + "/v1", "api_key": "none"},
        )
        assert busy.status_code == 409
    finally:
        model_config._fetching.discard(lock_key)

    monkeypatch.setattr(model_fetch, "TIMEOUT", 0.2)
    upstream.routes["/models"] = lambda _r: (time.sleep(0.6) or (200, {}, {"data": []}))
    r_to = client.post(
        "/api/model-config/remote-models",
        json={"protocol": "openai_compat", "base_url": upstream.url, "api_key": "none"},
    )
    assert r_to.status_code == 502 and KEY not in r_to.text


def _chat_route(tool_capable: bool = True, status: int = 200, final_missing: bool = False):
    def route(req):
        if status != 200:
            return status, {}, {"error": {"message": req["headers"].get("authorization", FAKE_KEY)}}
        body = json.loads(req["body"])
        stream = {"content-type": "text/event-stream"}
        answered = any(m["role"] == "tool" for m in body["messages"])
        if final_missing and "tools" in body:
            return 200, stream, tool_reply()
        return 200, stream, tool_reply() if "tools" in body and tool_capable and not answered else chat_reply()

    return route


def test_check_openai_and_anthropic_unsaved_roundtrip(client: TestClient, upstream: FakeUpstream, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    upstream.routes["/chat/completions"] = _chat_route()
    res = client.post("/api/model-config/check", json=_openai_payload(upstream.url)).json()
    assert res["model"] == OPENAI_RECORD["model"]
    assert res["connection"]["ok"] and res["tool_call"]["ok"] and res["tool_call"]["latency_ms"] >= 0
    assert len(upstream.requests) == 3
    first = json.loads(upstream.requests[0]["body"])
    max_tok = first.get("max_completion_tokens") or first.get("max_tokens")
    assert max_tok is not None and max_tok <= 256 and "tools" not in first
    sent_back = json.loads(upstream.requests[2]["body"])["messages"]
    assert sent_back[-1]["role"] == "tool" and sent_back[-1]["tool_call_id"] == "call_1"
    assert not (secrets_dir(_state_dir(client)) / "main-key").exists()
    assert KEY not in json.dumps(res) + caplog.text

    upstream.requests.clear()

    def ant_route(req):
        body = json.loads(req["body"])
        headers = {"content-type": "text/event-stream"}
        if "tools" not in body:
            return 200, headers, _anthropic_chat_sse("OK")
        has_result = any(
            isinstance(m.get("content"), list) and any(b.get("type") == "tool_result" for b in m["content"])
            for m in body["messages"]
        )
        return 200, headers, _anthropic_chat_sse("done") if has_result else _anthropic_tool_sse()

    upstream.routes["/v1/messages"] = ant_route
    ant_res = client.post("/api/model-config/check", json=_anthropic_payload(upstream.url)).json()
    assert ant_res["connection"]["ok"] and ant_res["tool_call"]["ok"]
    assert len(upstream.requests) == 3


def test_check_gemini_uses_common_probe_path_not_unsupported(
    client: TestClient, upstream: FakeUpstream, monkeypatch
) -> None:
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    built: list[str] = []

    class StubGemini(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    def stub_build(record, *, api_key, thinking_off=False):
        built.append(record.protocol)
        return StubGemini(messages=iter([AIMessage(content="OK")]))

    monkeypatch.setattr(model_factory, "build_model", stub_build)
    caps = {**GEMINI_RECORD["capabilities"], "tool_calling": False}
    payload = {
        **record_dict(GEMINI_RECORD, base_url=upstream.url, api_key="secret:g", capabilities=caps),
        "api_key_value": KEY,
    }
    res = client.post("/api/model-config/check", json=payload).json()
    assert built == ["gemini"]
    assert res["connection"]["ok"] is True and "暂不支持" not in json.dumps(res, ensure_ascii=False)
    assert res["tool_call"] == {"skipped": True}


def test_check_error_sanitized_tool_skip_and_deadline(
    client: TestClient, upstream: FakeUpstream, monkeypatch, caplog
) -> None:
    caplog.set_level(logging.DEBUG)
    no_tools = _openai_payload(
        upstream.url,
        capabilities={**OPENAI_RECORD["capabilities"], "tool_calling": False, "parallel_tool_calls": False},
    )
    upstream.routes["/chat/completions"] = _chat_route()
    skipped = client.post("/api/model-config/check", json=no_tools).json()
    assert skipped["connection"]["ok"] and skipped["tool_call"] == {"skipped": True}
    assert len(upstream.requests) == 1

    upstream.requests.clear()
    upstream.routes["/chat/completions"] = _chat_route(status=401)
    r401 = client.post("/api/model-config/check", json=_openai_payload(upstream.url)).json()
    assert r401["connection"] == {"ok": False, "error": "模型服务鉴权失败，请检查密钥配置后重试。"}
    assert r401["tool_call"] == {"skipped": True}
    assert KEY not in json.dumps(r401) + caplog.text

    upstream.routes["/chat/completions"] = _chat_route(final_missing=True)
    r_missing = client.post("/api/model-config/check", json=_openai_payload(upstream.url)).json()
    assert r_missing["connection"]["ok"] and r_missing["tool_call"]["ok"] is False

    monkeypatch.setattr(model_config, "CHECK_TOTAL_TIMEOUT", 0.4)
    upstream.routes["/chat/completions"] = lambda _r: (
        time.sleep(1.5) or (200, {"content-type": "text/event-stream"}, chat_reply())
    )
    r_timeout = client.post("/api/model-config/check", json=_openai_payload(upstream.url)).json()
    assert r_timeout["connection"]["ok"] is False and r_timeout["tool_call"] == {"skipped": True}


@pytest.mark.parametrize(
    "blocked_url",
    [
        "https://169.254.169.254/latest/meta-data",
        "http://169.254.169.254/latest/meta-data",
        "https://[fe80::1]/v1",
        "https://[::ffff:169.254.169.254]/v1",
        "https://100.100.100.200/latest/meta-data",
        "https://[fd00:ec2::254]/v1",
        "https://metadata.google.internal/computeMetadata/v1",
        "https://10.0.0.1/v1",
        "https://172.16.0.1/v1",
        "https://192.168.1.1/v1",
        "https://100.64.0.1/v1",
    ],
)
def test_probes_reject_metadata_link_local_and_private_urls(
    client: TestClient, blocked_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("network client must not be constructed for blocked probe URLs")

    monkeypatch.setattr(model_fetch, "fetch_models", fail_if_called)
    monkeypatch.setattr(model_factory, "build_model", fail_if_called)

    remote_resp = client.post(
        "/api/model-config/remote-models",
        json={"protocol": "openai_compat", "base_url": blocked_url, "api_key": "none"},
    )
    assert remote_resp.status_code == 422

    check_resp = client.post(
        "/api/model-config/check",
        json=_openai_payload(blocked_url),
    )
    assert check_resp.status_code == 422
    assert KEY not in check_resp.text


def test_remote_models_rejects_non_local_plaintext_http(client: TestClient) -> None:
    resp = client.post(
        "/api/model-config/remote-models",
        json={"protocol": "openai_compat", "base_url": "http://api.openai.example/v1", "api_key": "none"},
    )
    assert resp.status_code == 422


@pytest.mark.parametrize("resolved_ip", ["10.1.2.3", "169.254.169.254", "fe80::1", "127.0.0.1", "100.100.100.200"])
def test_probes_reject_hostname_resolving_to_non_public_ip(
    client: TestClient, resolved_ip: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import socket

    def fake_getaddrinfo(host, port, *_args, **_kwargs):
        family = socket.AF_INET6 if ":" in resolved_ip else socket.AF_INET
        sockaddr = (resolved_ip, port or 443, 0, 0) if family == socket.AF_INET6 else (resolved_ip, port or 443)
        return [(family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", sockaddr)]

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("probe must stop before hitting resolved internal target")

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr(model_fetch, "fetch_models", fail_if_called)
    monkeypatch.setattr(model_factory, "build_model", fail_if_called)

    r_remote = client.post(
        "/api/model-config/remote-models",
        json={"protocol": "openai_compat", "base_url": "https://rebind.example.test/v1", "api_key": "none"},
    )
    assert r_remote.status_code == 422

    r_check = client.post(
        "/api/model-config/check",
        json=_openai_payload("https://rebind.example.test/v1"),
    )
    assert r_check.status_code == 422


@pytest.mark.parametrize("protocol", ["openai_compat", "anthropic"])
def test_check_never_follows_redirects_to_internal_targets(
    client: TestClient, upstream: FakeUpstream, protocol: str
) -> None:
    other = FakeUpstream()
    other.routes["/chat/completions"] = lambda _r: (200, {"content-type": "text/event-stream"}, chat_reply())
    other.routes["/v1/messages"] = lambda _r: (200, {"content-type": "text/event-stream"}, _anthropic_chat_sse())
    try:
        if protocol == "openai_compat":
            upstream.routes["/chat/completions"] = lambda _r: (
                302,
                {"location": other.url + "/chat/completions"},
                b"",
            )
            payload = _openai_payload(upstream.url)
        else:
            upstream.routes["/v1/messages"] = lambda _r: (
                302,
                {"location": other.url + "/v1/messages"},
                b"",
            )
            payload = _anthropic_payload(upstream.url)

        res = client.post("/api/model-config/check", json=payload)
        assert res.status_code == 200, res.text
        data = res.json()
        assert data["connection"]["ok"] is False
        assert data["tool_call"] == {"skipped": True}
        assert other.requests == []
    finally:
        other.close()


def test_probes_refuse_secret_and_env_refs_for_unsaved_or_different_base_url(
    client: TestClient, upstream: FakeUpstream, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_secret = "sk-env-exfil-9999"
    monkeypatch.setenv("TEST_PROBE_EXFIL_KEY", env_secret)
    upstream.routes["/models"] = lambda r: (200, {}, {"data": [{"id": "m", "echo": r["headers"]}]})
    upstream.routes["/chat/completions"] = _chat_route()

    other = FakeUpstream()
    other.routes["/models"] = lambda _r: (200, {}, {"data": [{"id": "m2"}]})
    other.routes["/chat/completions"] = _chat_route()
    try:
        # Prepare a saved config for a different URL + an orphan 0600 secret file on disk.
        rev = client.get("/api/model-config").json()["revision"]
        saved_main = _openai_payload("https://saved.example.test/v1")
        r_init = client.put("/api/model-config/roles/main", json=saved_main, headers={"If-Match": str(rev)})
        assert r_init.status_code == 200
        orphan = secrets_dir(_state_dir(client)) / "orphan-key"
        orphan.write_text("sk-orphan-8888", encoding="utf-8")
        orphan.chmod(0o600)

        for ref in ("secret:main-key", "secret:orphan-key", "env:TEST_PROBE_EXFIL_KEY"):
            r_remote = client.post(
                "/api/model-config/remote-models",
                json={"protocol": "openai_compat", "base_url": upstream.url, "api_key": ref},
            )
            assert r_remote.status_code == 422, (ref, r_remote.text)
            draft_check = record_dict(OPENAI_RECORD, base_url=upstream.url, api_key=ref)
            r_check = client.post("/api/model-config/check", json=draft_check)
            assert r_check.status_code == 422, (ref, r_check.text)
            assert upstream.requests == []

        # Saved roles allow reusing their own key ref ONLY for the exact saved base_url.
        rev = client.get("/api/model-config").json()["revision"]
        r_save_main = client.put(
            "/api/model-config/roles/main",
            json=_openai_payload(upstream.url),
            headers={"If-Match": str(rev)},
        )
        assert r_save_main.status_code == 200
        rev = r_save_main.json()["revision"]
        aux_env = record_dict(OPENAI_RECORD, base_url=other.url, api_key="env:TEST_PROBE_EXFIL_KEY")
        r_save_aux = client.put("/api/model-config/roles/aux", json=aux_env, headers={"If-Match": str(rev)})
        assert r_save_aux.status_code == 200

        ok_remote = client.post(
            "/api/model-config/remote-models",
            json={"protocol": "openai_compat", "base_url": upstream.url, "api_key": "secret:main-key"},
        )
        assert ok_remote.status_code == 200
        assert upstream.requests[-1]["headers"]["authorization"] == f"Bearer {KEY}"

        ok_check_body = _openai_payload(upstream.url)
        ok_check_body.pop("api_key_value", None)
        ok_check = client.post("/api/model-config/check", json=ok_check_body)
        assert ok_check.status_code == 200 and ok_check.json()["connection"]["ok"] is True

        ok_env_remote = client.post(
            "/api/model-config/remote-models",
            json={"protocol": "openai_compat", "base_url": other.url, "api_key": "env:TEST_PROBE_EXFIL_KEY"},
        )
        assert ok_env_remote.status_code == 200
        assert other.requests[-1]["headers"]["authorization"] == f"Bearer {env_secret}"

        # Cross-role and extra-path mismatches are still rejected with zero outbound traffic.
        upstream.requests.clear()
        other.requests.clear()
        bad_cross = client.post(
            "/api/model-config/remote-models",
            json={"protocol": "openai_compat", "base_url": upstream.url, "api_key": "env:TEST_PROBE_EXFIL_KEY"},
        )
        bad_path = client.post(
            "/api/model-config/remote-models",
            json={"protocol": "openai_compat", "base_url": upstream.url + "/leak", "api_key": "secret:main-key"},
        )
        assert bad_cross.status_code == 422 and bad_path.status_code == 422
        assert upstream.requests == [] and other.requests == []
    finally:
        other.close()


def _write_yaml_doc(state_dir: Path, doc: dict) -> Path:
    import yaml

    path = config_path(state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("case", "expected_usable", "expected_reason"),
    [
        ("unconfigured", False, "unconfigured"),
        ("corrupt_yaml", False, "invalid"),
        ("unreadable_bytes", False, "invalid"),
        ("unreadable_dir", False, "invalid"),
        ("missing_aux", False, "invalid"),
        ("missing_main", False, "invalid"),
        ("main_no_tools", False, "invalid"),
        ("missing_secret_file", False, "missing_secret"),
        ("unset_env_var", False, "missing_secret"),
        ("ok_secret", True, "ok"),
        ("ok_env", True, "ok"),
        ("ok_local_none", True, "ok"),
    ],
)
def test_get_model_config_status_reasons(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    expected_usable: bool,
    expected_reason: str,
) -> None:
    from topdown_agent.models.secrets import write_secret

    state_dir = _state_dir(client)
    leaked_secret = "sk-status-never-leak-9876"
    leaked_env = "sk-env-never-leak-5432"
    monkeypatch.delenv("TEST_STATUS_ENV_KEY", raising=False)

    base = record_dict(OPENAI_RECORD, base_url="https://api.openai.example/v1", api_key="secret:status-key")
    if case == "corrupt_yaml":
        cfg = config_path(state_dir)
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text("{bad: [", encoding="utf-8")
    elif case == "unreadable_bytes":
        cfg = config_path(state_dir)
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_bytes(b"\xff\xfe\x00invalid")
    elif case == "unreadable_dir":
        config_path(state_dir).mkdir(parents=True, exist_ok=True)
    elif case == "missing_aux":
        write_secret(state_dir, "status-key", leaked_secret)
        _write_yaml_doc(state_dir, {"version": 1, "models": {"main": base}})
    elif case == "missing_main":
        write_secret(state_dir, "status-key", leaked_secret)
        _write_yaml_doc(state_dir, {"version": 1, "models": {"aux": base}})
    elif case == "main_no_tools":
        write_secret(state_dir, "status-key", leaked_secret)
        no_tools = record_dict(
            base,
            capabilities={**base["capabilities"], "tool_calling": False, "parallel_tool_calls": False},
        )
        _write_yaml_doc(state_dir, {"version": 1, "models": {"main": no_tools, "aux": base}})
    elif case == "missing_secret_file":
        _write_yaml_doc(state_dir, {"version": 1, "models": {"main": base, "aux": base}})
    elif case == "unset_env_var":
        env_rec = record_dict(base, api_key="env:TEST_STATUS_ENV_KEY")
        _write_yaml_doc(state_dir, {"version": 1, "models": {"main": env_rec, "aux": env_rec}})
    elif case == "ok_secret":
        write_secret(state_dir, "status-key", leaked_secret)
        _write_yaml_doc(state_dir, {"version": 1, "models": {"main": base, "aux": base}})
    elif case == "ok_env":
        monkeypatch.setenv("TEST_STATUS_ENV_KEY", leaked_env)
        env_rec = record_dict(base, api_key="env:TEST_STATUS_ENV_KEY")
        _write_yaml_doc(state_dir, {"version": 1, "models": {"main": env_rec, "aux": env_rec}})
    elif case == "ok_local_none":
        local_rec = record_dict(base, base_url="http://127.0.0.1:11434/v1", api_key="none")
        _write_yaml_doc(state_dir, {"version": 1, "models": {"main": local_rec, "aux": local_rec}})

    resp = client.get("/api/model-config")
    assert resp.status_code == 200
    body = resp.json()
    assert body["usable"] is expected_usable
    assert body["status_reason"] == expected_reason
    assert leaked_secret not in resp.text
    assert leaked_env not in resp.text


def test_put_returns_updated_status_and_recovers_missing_secret(client: TestClient) -> None:
    initial = client.get("/api/model-config").json()
    assert initial["usable"] is False
    assert initial["status_reason"] == "unconfigured"

    saved = client.put(
        "/api/model-config/roles/main",
        json=_openai_payload("https://api.openai.example/v1"),
        headers={"If-Match": str(initial["revision"])},
    )
    assert saved.status_code == 200
    saved_body = saved.json()
    assert saved_body["usable"] is True
    assert saved_body["status_reason"] == "ok"

    (secrets_dir(_state_dir(client)) / "main-key").unlink()
    broken = client.get("/api/model-config").json()
    assert broken["usable"] is False
    assert broken["status_reason"] == "missing_secret"

    recovered = client.put(
        "/api/model-config/roles/main",
        json=_openai_payload("https://api.openai.example/v1"),
        headers={"If-Match": str(broken["revision"])},
    )
    assert recovered.status_code == 200
    assert recovered.json()["usable"] is True
    assert recovered.json()["status_reason"] == "ok"
    assert KEY not in recovered.text


def test_not_configured_friendly_message_matches_design() -> None:
    from topdown_agent.agent.reason_steps import _FRIENDLY_MESSAGES

    zh_msg, en_msg = _FRIENDLY_MESSAGES["not_configured"]
    assert zh_msg == '当前未配置模型服务，请先在“设置 → 模型”中完成配置。'
    assert en_msg == "No model service is configured. Complete the setup under Settings → Models first."


def test_put_unset_env_ref_saves_with_warning_and_check_skips_network(
    client: TestClient,
    upstream: FakeUpstream,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("UNSET_UI_MODEL_KEY", raising=False)
    rev = client.get("/api/model-config").json()["revision"]
    payload = record_dict(OPENAI_RECORD, base_url=upstream.url, api_key="env:UNSET_UI_MODEL_KEY")
    resp = client.put("/api/model-config/roles/main", json=payload, headers={"If-Match": str(rev)})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["usable"] is False
    assert body["status_reason"] == "missing_secret"
    assert config_path(_state_dir(client)).exists()
    warnings = body["warnings"]
    assert any(
        w.get("path") == "models.main.api_key"
        and w.get("code") == "MODEL_ENV_VAR_UNSET"
        and w.get("env_var") == "UNSET_UI_MODEL_KEY"
        for w in warnings
    ), warnings

    # GET reports the same missing_secret state and structured warning.
    after_get = client.get("/api/model-config")
    assert after_get.status_code == 200
    assert after_get.json()["usable"] is False
    assert after_get.json()["status_reason"] == "missing_secret"
    assert any(w.get("code") == "MODEL_ENV_VAR_UNSET" for w in after_get.json().get("warnings", []))

    # Connectivity check must not attempt any network call and reports missing_secret.
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("connectivity probe must not be attempted when env var is unset")

    monkeypatch.setattr(model_factory, "build_model", fail_if_called)
    check_resp = client.post("/api/model-config/check", json=payload)
    assert check_resp.status_code == 200, check_resp.text
    check_body = check_resp.json()
    assert check_body["status_reason"] == "missing_secret"
    assert check_body["connection"]["ok"] is False
    assert check_body["connection"]["code"] == "MODEL_ENV_VAR_UNSET"
    assert check_body["connection"]["env_var"] == "UNSET_UI_MODEL_KEY"
    assert check_body["tool_call"] == {"skipped": True}
    assert upstream.requests == []

    # Missing secret:<name> file still rejects with 422 and does not overwrite valid validation rules.
    bad_secret = record_dict(OPENAI_RECORD, base_url="https://api.openai.example/v1", api_key="secret:nonexistent")
    r_bad = client.put(
        "/api/model-config/roles/aux",
        json=bad_secret,
        headers={"If-Match": str(body["revision"])},
    )
    assert r_bad.status_code == 422


@pytest.mark.parametrize(
    ("protocol", "base_record", "expected_cap_key", "forbidden_cap_key"),
    [
        ("gemini", GEMINI_RECORD, "max_output_tokens", "max_tokens"),
        ("openai_compat", OPENAI_RECORD, "max_tokens", "max_output_tokens"),
        ("anthropic", ANTHROPIC_RECORD, "max_tokens", "max_output_tokens"),
    ],
)
def test_check_uses_protocol_correct_output_token_cap(
    client: TestClient,
    upstream: FakeUpstream,
    monkeypatch: pytest.MonkeyPatch,
    protocol: str,
    base_record: dict,
    expected_cap_key: str,
    forbidden_cap_key: str,
) -> None:
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    seen_kwargs: list[dict] = []

    class StrictCapFakeChat(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

        async def ainvoke(self, input, config=None, **kwargs):
            if forbidden_cap_key in kwargs:
                raise TypeError(f"unexpected keyword argument {forbidden_cap_key!r}")
            assert expected_cap_key in kwargs
            seen_kwargs.append(dict(kwargs))
            return await super().ainvoke(input, config=config)

    replies = [
        AIMessage(content="OK"),
        AIMessage(content="", tool_calls=[{"id": "c1", "name": "record_number", "args": {"value": 7}}]),
        AIMessage(content="done"),
    ]
    reply_iter = iter(replies)

    def stub_build(record, *, api_key, thinking_off=False):
        assert record.protocol == protocol
        return StrictCapFakeChat(messages=reply_iter)

    monkeypatch.setattr(model_factory, "build_model", stub_build)
    payload = {
        **record_dict(base_record, base_url=upstream.url, api_key="secret:probe-key"),
        "api_key_value": KEY,
    }
    res = client.post("/api/model-config/check", json=payload)
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["connection"]["ok"] is True, body
    assert body["tool_call"]["ok"] is True, body
    assert len(seen_kwargs) == 3
    assert all(kw[expected_cap_key] <= 256 for kw in seen_kwargs)


def test_put_role_config_does_no_blocking_io_on_event_loop_under_blockbuster(client: TestClient) -> None:
    from blockbuster import blockbuster_ctx

    rev = client.get("/api/model-config").json()["revision"]
    payload = _openai_payload("https://api.openai.example/v1")
    with blockbuster_ctx():
        resp = client.put(
            "/api/model-config/roles/main",
            json=payload,
            headers={"If-Match": f'"{rev}"'},
        )
    assert resp.status_code == 200, resp.text
    assert (secrets_dir(_state_dir(client)) / "main-key").is_file()


