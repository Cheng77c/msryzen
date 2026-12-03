"""PF-54: the goal API's new budget fields and the way back out of a token stop."""
from __future__ import annotations

import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.helpers.state import state_env
from topdown_agent.agent import goal as goal_mode
from topdown_agent.api.goal import router
from topdown_agent.common.timeutil import utcnow
from topdown_agent.repos import agent_requests, wake_outbox
from topdown_agent.runtime import state_db

T = "t-budget"


@pytest.fixture
def client(tmp_path, monkeypatch):
    asyncio.run(state_db.aclose_stores())
    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(goal_mode, "available", lambda: False)
    app = FastAPI()
    app.include_router(router)
    try:
        yield TestClient(app)
    finally:
        asyncio.run(state_db.aclose_stores())


def _stop_by_tokens(**extra):
    goal_mode.update(T, lambda g: g.update(
        {"status": "budget_paused", "limit": "tokens", "tokens": 1200, **extra}))


def test_defaults_and_new_fields_round_trip(client):
    r = client.put(f"/threads/{T}/goal", json={"objective": "o"})
    b = r.json()["goal"]["budget"]
    assert r.status_code == 201 and b["max_turn_calls"] == 60 and b["max_tokens"] == 8_000_000
    assert r.json()["goal"]["tokens"] == 0
    client.post(f"/threads/{T}/goal/end", json={"cancel_runs": False})
    r = client.put(f"/threads/{T}/goal", json={"objective": "o", "max_turn_calls": 6, "max_tokens": 150000})
    assert r.json()["goal"]["budget"]["max_turn_calls"] == 6
    assert client.get(f"/threads/{T}/goal").json()["goal"]["budget"]["max_tokens"] == 150000


@pytest.mark.parametrize("body", [{"max_tokens": 0}, {"max_tokens": -5}, {"max_tokens": "x"},
                                  {"max_turn_calls": 0}, {"max_turn_calls": None, "max_tokens": -1}])
def test_bad_budget_values_are_rejected(client, body):
    r = client.put(f"/threads/{T}/goal", json={"objective": "o", **body})
    assert r.status_code == 400 and goal_mode.load(T) is None


def _seed_budget_paused(**fields) -> None:
    goal_mode.update(T, lambda g: g.update({"status": "budget_paused", "limit": "turns", **fields}))


def test_put_never_resumes_budget_paused_goal(client):
    client.put(f"/threads/{T}/goal", json={"objective": "o", "max_tokens": 1000})
    _stop_by_tokens()
    goal_id = goal_mode.load(T)["goal_id"]
    r = client.put(f"/threads/{T}/goal", json={"objective": "o", "max_tokens": 5000})
    assert r.status_code == 409 and goal_mode.load(T)["goal_id"] == goal_id


def test_patch_extend_turns_adds_delta_and_resumes_active(client):
    client.put(f"/threads/{T}/goal", json={"objective": "o", "max_turns": 60})
    _seed_budget_paused(turns=60)
    # Plain PATCH active without extend cannot reopen a budget_paused goal.
    assert client.patch(f"/threads/{T}/goal", json={"status": "active"}).status_code == 409

    # Delta +10 raises limit 60 -> 70 (L7 §10 Step 2 Acceptance 3).
    r = client.patch(f"/threads/{T}/goal", json={"status": "active", "extend": {"turns": 10}})
    assert r.status_code == 200, r.text
    g = r.json()["goal"]
    assert g["status"] == "active"
    assert g["budget"]["max_turns"] == 70
    assert g["turns"] == 60
    assert g["usage_final"] is None


def test_patch_extend_tokens_hours_and_rejects_insufficient_or_partial(client):
    client.put(f"/threads/{T}/goal", json={"objective": "o", "max_turns": 60, "max_hours": 2.0, "max_tokens": 1000})
    _stop_by_tokens()  # max_tokens=1000, used tokens=1200
    # 1000 + 200 == 1200 <= used (1200) -> 409
    assert client.patch(f"/threads/{T}/goal", json={"status": "active", "extend": {"tokens": 200}}).status_code == 409
    # 1000 + 201 == 1201 > used -> 200
    r = client.patch(f"/threads/{T}/goal", json={"status": "active", "extend": {"tokens": 201}})
    assert r.status_code == 200 and r.json()["goal"]["budget"]["max_tokens"] == 1201

    # Both turns and tokens exhausted: extending only turns still leaves tokens <= used -> 409.
    _seed_budget_paused(turns=65, limit="turns", tokens=2000)
    assert client.patch(f"/threads/{T}/goal", json={"status": "active", "extend": {"turns": 10}}).status_code == 409
    r2 = client.patch(
        f"/threads/{T}/goal",
        json={"status": "active", "extend": {"turns": 10, "tokens": 1000, "hours": 1.5}},
    )
    assert r2.status_code == 200, r2.text
    assert r2.json()["goal"]["budget"]["max_turns"] == 70
    assert r2.json()["goal"]["budget"]["max_tokens"] == 2201
    assert r2.json()["goal"]["budget"]["max_hours"] == pytest.approx(3.5)

    # Cannot use extend on an active or user-paused goal.
    assert client.patch(f"/threads/{T}/goal", json={"status": "active", "extend": {"turns": 5}}).status_code == 409


@pytest.mark.parametrize("body", [
    {"status": "paused", "extend": {"turns": 5}},
    {"status": "active", "extend": {}},
    {"status": "active", "extend": "invalid"},
    {"status": "active", "extend": {"turns": 0}},
    {"status": "active", "extend": {"turns": -2}},
    {"status": "active", "extend": {"turns": True}},
    {"status": "active", "extend": {"hours": -1.0}},
    {"status": "active", "extend": {"unknown": 10}},
])
def test_patch_extend_rejects_invalid_payloads_with_400(client, body):
    client.put(f"/threads/{T}/goal", json={"objective": "o", "max_turns": 60})
    _seed_budget_paused(turns=60)
    assert client.patch(f"/threads/{T}/goal", json=body).status_code == 400


@pytest.mark.parametrize("blocker", ["in_flight_closing", "outbox_closing"])
def test_patch_extend_returns_409_while_closing_turn_pending_or_in_flight(client, blocker):
    client.put(f"/threads/{T}/goal", json={"objective": "o", "max_turns": 60})
    _seed_budget_paused(turns=60)
    from topdown_agent.db.bootstrap import ensure_open

    db = state_db.get_job_store().database

    async def _seed_closing() -> None:
        await ensure_open(db)
        try:
            async with db.write() as tx:
                if blocker == "in_flight_closing":
                    await agent_requests.insert(tx, {
                        "request_id": "req-close",
                        "thread_id": T,
                        "opened_by": "goal",
                        "state": "working",
                        "current_run_id": "run-close",
                        "current_segment_kind": "goal_closing",
                        "current_segment_started_at": utcnow(),
                    })
                else:
                    await wake_outbox.enqueue(
                        tx, notice_id="close-1", thread_id=T, event="goal_closing",
                    )
        finally:
            await db.close()

    import asyncio
    asyncio.run(_seed_closing())

    r = client.patch(f"/threads/{T}/goal", json={"status": "active", "extend": {"turns": 10}})
    assert r.status_code == 409
