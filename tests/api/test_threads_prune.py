"""POST /threads/{id}/prune — the entry point `aprune` never had.

m9-a built a delta-aware `aprune` but nothing could call it: the platform's
own `POST /threads/prune` is rejected by `langgraph dev`'s in-memory runtime
before it reaches any checkpointer (m9-a report §5.3). These tests assert the
endpoint trims *and* that the conversation survives the trim.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.api.test_thread_messages import _seed
from topdown_agent.agent.checkpointer import generate_checkpointer


@pytest.fixture
def running_saver(api_client: TestClient):
    lifespan = generate_checkpointer()
    api_client.portal.call(lifespan.__aenter__)
    try:
        yield
    finally:
        api_client.portal.call(lifespan.__aexit__, None, None, None)


def test_no_checkpoints_db_is_501(api_client: TestClient) -> None:
    r = api_client.post("/threads/t-1/prune")
    assert r.status_code == 501
    assert r.json() == {"error": "unsupported"}


@pytest.mark.usefixtures("running_saver")
def test_keep_latest_trims_and_the_conversation_survives(
    api_client: TestClient,
) -> None:
    _seed(api_client, "t-prune", 12)
    before = api_client.get("/thread-messages?thread_id=t-prune&limit=100").json()

    r = api_client.post("/threads/t-prune/prune", json={"strategy": "keep_latest"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True and body["strategy"] == "keep_latest"
    assert body["after"]["checkpoints"] < body["before"]["checkpoints"]
    assert body["after"]["writes"] < body["before"]["writes"]

    after = api_client.get("/thread-messages?thread_id=t-prune&limit=100").json()
    assert [m["id"] for m in after["messages"]] == [
        m["id"] for m in before["messages"]
    ]
    assert after["total"] == before["total"] == 24


@pytest.mark.usefixtures("running_saver")
def test_delete_all_drops_the_thread(api_client: TestClient) -> None:
    _seed(api_client, "t-doomed", 3)
    r = api_client.post("/threads/t-doomed/prune", json={"strategy": "delete_all", "confirmed": True})
    assert r.status_code == 200
    assert r.json()["after"] == {"checkpoints": 0, "writes": 0}
    assert api_client.get(
        "/thread-messages?thread_id=t-doomed&limit=40",
    ).json()["total"] == 0


@pytest.mark.usefixtures("running_saver")
def test_other_threads_are_left_alone(api_client: TestClient) -> None:
    _seed(api_client, "t-keep", 3)
    _seed(api_client, "t-go", 3)
    api_client.post("/threads/t-go/prune", json={"strategy": "delete_all", "confirmed": True})
    assert api_client.get(
        "/thread-messages?thread_id=t-keep&limit=40",
    ).json()["total"] == 6


@pytest.mark.usefixtures("running_saver")
@pytest.mark.parametrize("confirmation", [{}, {"confirmed": False}, {"confirmed": "true"}, {"confirmed": 1}])
def test_delete_all_requires_boolean_confirmation(api_client: TestClient, confirmation: dict) -> None:
    _seed(api_client, "t-stay", 3)
    response = api_client.post("/threads/t-stay/prune", json={"strategy": "delete_all", **confirmation})

    assert response.status_code == 400
    assert response.json()["code"] == "CONFIRMATION_REQUIRED"
    assert api_client.get("/thread-messages?thread_id=t-stay&limit=40").json()["total"] == 6


def test_unknown_strategy_is_400(api_client: TestClient) -> None:
    _seed(api_client, "t-bad", 1)
    r = api_client.post("/threads/t-bad/prune", json={"strategy": "burn_it_down"})
    assert r.status_code == 400
