"""API tests for L7-3 goal requirements ledger GET and PATCH endpoints."""
from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.api.conftest import _close_stores
from tests.helpers.state import state_db_file, state_env
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import wake_delivery
from topdown_agent.api.app import app
from topdown_agent.runtime import thread_events

TID = "cccccccc-cccc-cccc-cccc-cccccccccccc"


@pytest.fixture(autouse=True)
def _env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "state").mkdir(exist_ok=True)
    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(goal_mode, "available", lambda: False)
    yield tmp_path
    asyncio.run(goal_mode.shutdown())
    asyncio.run(_close_stores())


def _seed_frozen_goal(tmp_path: Path, *, ambiguous: bool = False) -> dict:
    created = goal_mode.create(TID, "Run pipeline and summarize findings")
    wait_params = (
        '{"ambiguous":["R1"],"items":[{"id":"R1","excerpt":"summarize findings",'
        '"interpretations":["Short note","Full report"]}]}'
    )
    conn = sqlite3.connect(state_db_file(tmp_path))
    if ambiguous:
        conn.execute(
            "UPDATE goal SET ledger_state = 'frozen', ledger_version = 1, "
            "status = 'waiting_user', wait_kind = 'confirm_ledger', wait_params_json = ?, "
            "active_since = NULL WHERE goal_id = ?",
            (wait_params, created["goal_id"]),
        )
    else:
        conn.execute(
            "UPDATE goal SET ledger_state = 'frozen', ledger_version = 1 WHERE goal_id = ?",
            (created["goal_id"],),
        )
    conn.execute(
        "INSERT INTO goal_requirement (goal_id, req_id, ordinal, excerpt, source, check_kind, "
        "acceptance, ambiguous, interpretations_json, added_by, added_at, updated_at) "
        "VALUES (?, 'R1', 1, 'summarize findings', 'objective', 'artifact', 'summary.md written', "
        "?, ?, 'agent', '2027-01-01T00:00:00Z', '2027-01-01T00:00:00Z')",
        (
            created["goal_id"],
            1 if ambiguous else 0,
            '["Short note","Full report"]' if ambiguous else None,
        ),
    )
    if not ambiguous:
        conn.execute(
            "INSERT INTO goal_claim (claim_id, goal_id, segment_run_id, ledger_version, evidence_json, "
            "signatures_json, claimed_at) VALUES ('claim-1', ?, 'seg-1', 1, '{}', '{}', '2027-01-01T00:00:00Z')",
            (created["goal_id"],),
        )
    conn.commit()
    conn.close()
    return goal_mode.load(TID)


def test_get_goal_ledger_includes_requirement_metadata_fields(_env: Path) -> None:
    _seed_frozen_goal(_env, ambiguous=True)
    with TestClient(app) as client:
        r = client.get(f"/threads/{TID}/goal")
    assert r.status_code == 200, r.text
    items = r.json()["goal"]["ledger"]["items"]
    assert items == [{
        "id": "R1",
        "excerpt": "summarize findings",
        "source": "objective",
        "check": "artifact",
        "acceptance": "summary.md written",
        "added_by": "agent",
        "ambiguous": True,
        "interpretations": ["Short note", "Full report"],
        "status": "open",
        "last_failures": [],
    }]


def test_patch_ledger_alone_preserves_status_bumps_version_and_voids_pending_claim(_env: Path) -> None:
    g = _seed_frozen_goal(_env, ambiguous=False)
    goal_mode.set_status(TID, "paused", "")
    published: list[tuple[str, str]] = []

    with TestClient(app) as client:
        orig_pub = thread_events.publish
        thread_events.publish = lambda tid, topic: (published.append((tid, topic)), orig_pub(tid, topic))[1]
        try:
            r = client.patch(
                f"/threads/{TID}/goal",
                json={
                    "ledger": {
                        "items": [
                            {
                                "id": "R1",
                                "excerpt": "summarize findings",
                                "check": "judgment",
                                "acceptance": "Key claims explained",
                            },
                            {
                                "excerpt": "verify counts",
                                "check": "replay",
                                "acceptance": "Script confirms numbers",
                            },
                        ],
                    },
                },
            )
        finally:
            thread_events.publish = orig_pub
    assert r.status_code == 200, r.text
    body = r.json()["goal"]
    assert body["status"] == "paused"
    assert body["ledger"]["confirmed_by_user"] is True
    assert [(it["id"], it["check"], it["added_by"]) for it in body["ledger"]["items"]] == [
        ("R1", "judgment", "agent"),
        ("R2", "replay", "user"),
    ]
    assert (TID, "goal") in published

    conn = sqlite3.connect(state_db_file(_env))
    row = conn.execute("SELECT ledger_version FROM goal WHERE goal_id = ?", (g["goal_id"],)).fetchone()
    claim = conn.execute(
        "SELECT state, failures_json, verified_at FROM goal_claim WHERE claim_id = 'claim-1'",
    ).fetchone()
    conn.close()
    assert row[0] == 2
    assert claim[0] == "void" and claim[1] == '["ledger_changed"]' and claim[2] is not None


def _pending_outbox_events(tmp_path: Path, thread_id: str) -> list[str]:
    conn = sqlite3.connect(state_db_file(tmp_path))
    rows = conn.execute(
        "SELECT event FROM wake_outbox WHERE thread_id = ? AND delivered_at IS NULL",
        (thread_id,),
    ).fetchall()
    conn.close()
    return [row[0] for row in rows]


def test_patch_confirm_ledger_resumes_waiting_goal_in_one_transaction(
    _env: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_frozen_goal(_env, ambiguous=True)
    kicked: list[str] = []
    monkeypatch.setattr(goal_mode, "available", lambda: True)
    monkeypatch.setattr(wake_delivery, "kick", lambda tid: kicked.append(tid))

    with TestClient(app) as client:
        r = client.patch(
            f"/threads/{TID}/goal",
            json={
                "ledger": {
                    "confirmed": True,
                    "items": [
                        {
                            "id": "R1",
                            "excerpt": "summarize findings",
                            "check": "artifact",
                            "acceptance": "Full report in summary.md",
                        },
                    ],
                },
            },
        )
    assert r.status_code == 200, r.text
    body = r.json()["goal"]
    assert body["status"] == "active"
    assert body["wait"] is None
    assert body["ledger"]["confirmed_by_user"] is True
    assert body["ledger"]["items"][0]["ambiguous"] is False
    assert body["ledger"]["items"][0]["acceptance"] == "Full report in summary.md"
    assert kicked and set(kicked) == {TID}
    assert _pending_outbox_events(_env, TID) == ["goal_continue"]


def test_patch_items_without_confirmed_resumes_waiting_goal_in_one_transaction(
    _env: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    g = _seed_frozen_goal(_env, ambiguous=True)
    kicked: list[str] = []
    monkeypatch.setattr(goal_mode, "available", lambda: True)
    monkeypatch.setattr(wake_delivery, "kick", lambda tid: kicked.append(tid))

    with TestClient(app) as client:
        r = client.patch(
            f"/threads/{TID}/goal",
            json={
                "ledger": {
                    "items": [
                        {
                            "id": "R1",
                            "excerpt": "summarize findings",
                            "check": "artifact",
                            "acceptance": "Short note",
                        },
                    ],
                },
            },
        )
    assert r.status_code == 200, r.text
    body = r.json()["goal"]
    assert body["status"] == "active"
    assert body["wait"] is None
    assert body["ledger"]["confirmed_by_user"] is True
    assert body["ledger"]["items"][0]["ambiguous"] is False
    assert body["ledger"]["items"][0]["acceptance"] == "Short note"
    assert kicked and set(kicked) == {TID}
    assert _pending_outbox_events(_env, TID) == ["goal_continue"]

    conn = sqlite3.connect(state_db_file(_env))
    row = conn.execute(
        "SELECT status, wait_kind, ledger_confirmed_by_user, ledger_version FROM goal WHERE goal_id = ?",
        (g["goal_id"],),
    ).fetchone()
    conn.close()
    assert row == ("active", None, 1, 2)


def test_patch_confirm_only_keeps_ledger_version_and_status(_env: Path) -> None:
    g = _seed_frozen_goal(_env, ambiguous=False)
    with TestClient(app) as client:
        r = client.patch(f"/threads/{TID}/goal", json={"ledger": {"confirmed": True}})
    assert r.status_code == 200, r.text
    assert r.json()["goal"]["status"] == "active"
    assert r.json()["goal"]["ledger"]["confirmed_by_user"] is True
    conn = sqlite3.connect(state_db_file(_env))
    row = conn.execute("SELECT ledger_version FROM goal WHERE goal_id = ?", (g["goal_id"],)).fetchone()
    conn.close()
    assert row[0] == 1


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"ledger": "bad"},
        {"ledger": {}},
        {"ledger": {"unknown": 1}},
        {"ledger": {"items": []}},
        {"ledger": {"items": [{"excerpt": "x", "check": "bad", "acceptance": "y"}]}},
        {"ledger": {"confirmed": "yes"}},
    ],
)
def test_patch_ledger_rejects_invalid_payloads_with_400(_env: Path, payload: dict) -> None:
    _seed_frozen_goal(_env, ambiguous=False)
    with TestClient(app) as client:
        r = client.patch(f"/threads/{TID}/goal", json=payload)
    assert r.status_code == 400, r.text


@pytest.mark.parametrize("proposed_label", ["complete", "complete_with_gaps", "impossible"])
def test_patch_accept_closure_closes_confirm_closure_goal(_env: Path, proposed_label: str) -> None:
    created = goal_mode.create(TID, "Analyze samples and verify results")
    conn = sqlite3.connect(state_db_file(_env))
    conn.execute(
        "UPDATE goal SET status = 'waiting_user', wait_kind = 'confirm_closure', "
        "wait_params_json = ?, active_since = NULL WHERE goal_id = ?",
        (f'{{"proposed_label": "{proposed_label}"}}', created["goal_id"]),
    )
    conn.commit()
    conn.close()
    published: list[tuple[str, str]] = []
    orig_pub = thread_events.publish
    thread_events.publish = lambda tid, topic: (published.append((tid, topic)), orig_pub(tid, topic))[1]
    try:
        with TestClient(app) as client:
            r = client.patch(f"/threads/{TID}/goal", json={"accept_closure": True})
    finally:
        thread_events.publish = orig_pub
    assert r.status_code == 200, r.text
    g = r.json()["goal"]
    assert g["status"] == proposed_label
    assert g["wait"] is None
    assert g["usage_final"] is not None
    assert (TID, "goal") in published


@pytest.mark.parametrize(
    "payload",
    [
        {"accept_closure": False},
        {"accept_closure": "yes"},
        {"accept_closure": True, "status": "active"},
        {"accept_closure": True, "ledger": {"confirmed": True}},
    ],
)
def test_patch_accept_closure_rejects_invalid_body_with_400(_env: Path, payload: dict) -> None:
    _seed_frozen_goal(_env, ambiguous=False)
    with TestClient(app) as client:
        r = client.patch(f"/threads/{TID}/goal", json=payload)
    assert r.status_code == 400, r.text


def test_patch_accept_closure_returns_409_when_not_confirm_closure(_env: Path) -> None:
    _seed_frozen_goal(_env, ambiguous=False)
    with TestClient(app) as client:
        assert client.patch(f"/threads/{TID}/goal", json={"accept_closure": True}).status_code == 409
        goal_mode.update(TID, lambda g: g.update({"status": "waiting_user", "wait_kind": "needs_user"}))
        assert client.patch(f"/threads/{TID}/goal", json={"accept_closure": True}).status_code == 409


def test_get_goal_last_verification_ignores_pending_claim_and_shows_verified_fields(_env: Path) -> None:
    g = _seed_frozen_goal(_env, ambiguous=False)
    conn = sqlite3.connect(state_db_file(_env))
    conn.execute(
        "UPDATE goal_requirement SET status = 'failed', "
        "last_failures_json = '[{\"code\":\"missing_path\",\"detail\":\"summary.md missing\"}]' "
        "WHERE goal_id = ? AND req_id = 'R1'",
        (g["goal_id"],),
    )
    conn.execute(
        "INSERT INTO goal_claim (claim_id, goal_id, segment_run_id, ledger_version, evidence_json, "
        "signatures_json, state, failures_json, claimed_at, verified_at) "
        "VALUES ('claim-prev', ?, 'seg-0', 1, '[]', '{}', 'failed', "
        "'[{\"req_id\":\"R1\",\"code\":\"missing_path\",\"detail\":\"summary.md missing\"}]', "
        "'2026-12-31T00:00:00Z', '2026-12-31T00:05:00Z')",
        (g["goal_id"],),
    )
    conn.commit()
    conn.close()
    with TestClient(app) as client:
        r = client.get(f"/threads/{TID}/goal")
    assert r.status_code == 200, r.text
    goal_json = r.json()["goal"]
    assert goal_json["last_verification"]["result"] == "failed"
    assert isinstance(goal_json["last_verification"]["at"], float)
    assert goal_json["last_verification"]["failures"] == [
        {"req_id": "R1", "code": "missing_path", "detail": "summary.md missing"},
    ]
    assert goal_json["ledger"]["items"][0]["check"] == "artifact"
    assert goal_json["ledger"]["items"][0]["status"] == "failed"
    assert goal_json["ledger"]["items"][0]["last_failures"] == [
        {"code": "missing_path", "detail": "summary.md missing"},
    ]
