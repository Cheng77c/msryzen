"""G26 M1: the confirm route wakes the agent for the latest version, once, never for the agent itself."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.api.test_p07_submit_refusals import _thread
from topdown_agent.agent import run_wake


@pytest.fixture
def woken(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    calls: list[dict] = []

    async def fake(**kw):
        calls.append(kw)
        return True

    monkeypatch.setattr(run_wake, "available", lambda: True)
    monkeypatch.setattr(run_wake, "arm_samples_confirmed", fake)
    return calls


ROWS = [{"file": "S1.mzML"}, {"file": "S2.mzML"}]


def _propose(c: TestClient, ws, tid: str, name="m") -> dict:
    return c.post("/sample-manifests", json={"project": str(ws), "name": name, "rows": ROWS,
                                             "origin": "agent", "thread_id": tid}).json()


def _confirm(c: TestClient, mid: str, v: int, tid: str, **kw):
    return c.post(f"/sample-manifests/{mid}/versions/{v}/confirm", json={"thread_id": tid, **kw})


def test_confirming_the_latest_version_wakes_the_thread_once(api_client: TestClient, woken) -> None:
    ws = _thread(api_client, "t-m1a")
    m = _propose(api_client, ws, "t-m1a")
    assert _confirm(api_client, m["manifest_id"], 1, "t-m1a", actor="ui:li").status_code == 200
    [call] = woken
    assert (call["thread_id"], call["manifest_id"], call["version"], call["n_samples"]) == (
        "t-m1a", m["manifest_id"], 1, 2)
    again = _confirm(api_client, m["manifest_id"], 1, "t-m1a", actor="ui:li")
    assert again.status_code == 409
    assert len(woken) == 1


def test_an_agent_confirmation_is_refused_and_wakes_nothing(api_client: TestClient, woken) -> None:
    ws = _thread(api_client, "t-m1b")
    m = _propose(api_client, ws, "t-m1b")
    r = _confirm(api_client, m["manifest_id"], 1, "t-m1b", actor="agent")
    assert r.status_code == 409 and r.json()["code"] == "MANIFEST_STATE_ILLEGAL"
    assert woken == []


def test_confirming_an_older_version_wakes_nothing(api_client: TestClient, woken) -> None:
    ws = _thread(api_client, "t-m1c")
    m = _propose(api_client, ws, "t-m1c")
    v2 = api_client.post(f"/sample-manifests/{m['manifest_id']}/versions",
                         json={"base_version": 1, "rows": ROWS + [{"file": "S3.mzML"}], "origin": "agent", "thread_id": "t-m1c"})
    assert v2.status_code == 200 and v2.json()["version"] == 2, v2.text
    assert _confirm(api_client, m["manifest_id"], 1, "t-m1c", actor="ui:li").status_code == 200
    assert woken == []
    assert _confirm(api_client, m["manifest_id"], 2, "t-m1c", actor="ui:li").status_code == 200
    assert [c["version"] for c in woken] == [2]


def test_without_a_thread_or_outside_the_server_nothing_is_armed(api_client: TestClient, woken,
                                                                monkeypatch) -> None:
    ws = _thread(api_client, "t-m1d")
    m = _propose(api_client, ws, "t-m1d")
    assert api_client.post(f"/sample-manifests/{m['manifest_id']}/versions/1/confirm",
                           json={"actor": "ui:li"}).status_code == 200
    assert woken == []
    m2 = _propose(api_client, ws, "t-m1d", name="m2")
    monkeypatch.setattr(run_wake, "available", lambda: False)
    assert _confirm(api_client, m2["manifest_id"], 1, "t-m1d", actor="ui:li").status_code == 200
    assert woken == []


def test_confirming_with_another_conversations_id_is_refused_and_wakes_nothing(api_client: TestClient, woken) -> None:
    ws = _thread(api_client, "t-m1own")
    _thread(api_client, "t-m1other")                      # another conversation, another workspace
    m = _propose(api_client, ws, "t-m1own")
    r = _confirm(api_client, m["manifest_id"], 1, "t-m1other", actor="ui:li")
    assert r.status_code == 403 and r.json()["code"] == "MANIFEST_THREAD_MISMATCH"
    assert woken == []
    # nothing was decided either: the owner can still confirm, and only the owner is woken
    assert _confirm(api_client, m["manifest_id"], 1, "t-m1own", actor="ui:li").status_code == 200
    assert [c["thread_id"] for c in woken] == ["t-m1own"]
