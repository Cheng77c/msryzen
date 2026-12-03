"""POST /threads/{id}/title, /title/regenerate and the stored name in /thread-digest
(design tab-session-naming-a §4.2-4.3)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from tests._thread_title_fake import install
from tests.api.test_thread_messages import _seed
from topdown_agent.api import threads as threads_api


@pytest.fixture
def meta(monkeypatch):
    return install(monkeypatch, {"t-1": {}})


def _post(c: TestClient, body, tid="t-1"):
    return c.post(f"/threads/{tid}/title", json=body)


def test_set_a_name(api_client, meta):
    r = _post(api_client, {"title": "  My   comparison\n"})
    assert r.status_code == 200 and r.json() == {"title": "My comparison", "title_by": "user"}
    m = meta.threads.store["t-1"]
    assert (m["title"], m["title_by"]) == ("My comparison", "user") and m["title_at"]


@pytest.mark.parametrize("raw,expected", [
    ("ab\x00c\x07d", "abcd"), ("a\nb\tc", "a b c"), ("x" * 81, "x" * 80), ("字" * 100, "字" * 80),
    ("z​-z", "z-z")])
def test_control_characters_out_and_long_names_cut(api_client, meta, raw, expected):
    assert _post(api_client, {"title": raw}).json()["title"] == expected


@pytest.mark.parametrize("body", [{"title": "   "}, {"title": "\n\t "}, {"title": "\x00\x01"},
                                  {"title": 5}, {"title": None}, {}, [], "text"])
def test_blank_or_malformed_names_are_refused_and_nothing_is_written(api_client, meta, body):
    r = _post(api_client, body)
    assert r.status_code == 400
    assert meta.threads.updates == []


def test_empty_string_withdraws_the_name(api_client, meta):
    _post(api_client, {"title": "Mine"})
    r = _post(api_client, {"title": ""})
    assert r.status_code == 200 and r.json() == {"title": "", "title_by": ""}
    m = meta.threads.store["t-1"]
    assert (m["title"], m["title_by"], m["title_tries"]) == ("", "", 0)


def test_a_thread_the_server_does_not_have_is_an_error_not_a_silent_success(api_client, meta):
    assert _post(api_client, {"title": "x" * 3}, tid="t-nope").status_code == 502


def test_digest_returns_the_stored_name_and_its_origin(api_client, meta):
    _seed(api_client, "t-1", 1)
    body = api_client.get("/thread-digest?thread_id=t-1").json()
    assert body["title"] == "ask 0" and body["title_by"] == ""           # first-line cut as before
    _post(api_client, {"title": "Named by user"})
    body = api_client.get("/thread-digest?thread_id=t-1").json()
    assert (body["title"], body["title_by"]) == ("Named by user", "user")
    meta.threads.store["t-1"].update(title="Model name", title_by="model")
    body = api_client.get("/thread-digest?thread_id=t-1").json()
    assert (body["title"], body["title_by"]) == ("Model name", "model")
    _post(api_client, {"title": ""})                                      # withdrawn: back to the first line
    body = api_client.get("/thread-digest?thread_id=t-1").json()
    assert (body["title"], body["title_by"]) == ("ask 0", "")


def test_digest_without_a_thread_server_keeps_the_first_line(api_client):
    _seed(api_client, "t-9", 1)                                           # no fake client installed
    body = api_client.get("/thread-digest?thread_id=t-9").json()
    assert body["title"] == "ask 0" and body["title_by"] == ""


class _Model:
    def __init__(self, answer):
        self.answer, self.calls = answer, 0

    async def ainvoke(self, messages):
        self.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return AIMessage(content=self.answer)


def test_regenerate_replaces_even_a_users_name(api_client, meta, monkeypatch):
    _seed(api_client, "t-1", 1)
    _post(api_client, {"title": "Mine"})
    model = _Model("Fresh generated title")
    monkeypatch.setattr(threads_api, "_title_model", lambda: model)
    r = api_client.post("/threads/t-1/title/regenerate")
    assert r.status_code == 200 and r.json() == {"title": "Fresh generated title", "title_by": "model"}
    assert model.calls == 1
    assert meta.threads.store["t-1"]["title_by"] == "model"
    assert api_client.get("/thread-digest?thread_id=t-1").json()["title"] == "Fresh generated title"


def test_regenerate_failure_leaves_the_name_as_it_was(api_client, meta, monkeypatch):
    _seed(api_client, "t-1", 1)
    _post(api_client, {"title": "Mine"})
    monkeypatch.setattr(threads_api, "_title_model", lambda: _Model(RuntimeError("503")))
    assert api_client.post("/threads/t-1/title/regenerate").status_code == 502
    monkeypatch.setattr(threads_api, "_title_model", lambda: _Model(""))
    assert api_client.post("/threads/t-1/title/regenerate").status_code == 502
    assert meta.threads.store["t-1"]["title"] == "Mine"


def test_regenerate_needs_something_to_name(api_client, meta, monkeypatch):
    _seed(api_client, "seeded", 1)
    monkeypatch.setattr(threads_api, "_title_model", lambda: _Model("x"))
    assert api_client.post("/threads/t-never/title/regenerate").status_code == 409


def test_regenerate_without_checkpoints_is_501(api_client, meta):
    assert api_client.post("/threads/t-1/title/regenerate").status_code == 501


def test_digest_reports_a_persisted_fallback_title(api_client, meta):
    _seed(api_client, "t-1", 1)
    meta.threads.store["t-1"].update(title="First visible line", title_by="fallback", title_tries=2)
    body = api_client.get("/thread-digest?thread_id=t-1").json()
    assert (body["title"], body["title_by"]) == ("First visible line", "fallback")
    _post(api_client, {"title": "My title"})
    body = api_client.get("/thread-digest?thread_id=t-1").json()
    assert (body["title"], body["title_by"]) == ("My title", "user")
