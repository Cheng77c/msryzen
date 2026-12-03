"""REST endpoint tests for POST /nodes/{id}/suggest-params.

The LLM call is monkeypatched to a stub so these tests are deterministic
and fast. Real subagent behaviour is exercised in
``tests/runtime/test_param_suggester/`` against the same stub.
"""
from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from topdown_agent.api.deps import get_job_store
from topdown_agent.runtime.models import NodeFact, _utcnow
from topdown_agent.runtime.param_suggester import (
    SubagentFailed,
    Suggestion,
    reset_inflight_for_tests,
)
from topdown_agent.runtime.param_suggester.schema import FieldSuggestion
from topdown_agent.service.models import ToolResult
from tests.helpers.state import seed_thread


# ---------------------------------------------------------------------------
# Subagent stub helpers
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _reset_dedupe():
    reset_inflight_for_tests()
    yield
    reset_inflight_for_tests()


def _stub_subagent(monkeypatch: pytest.MonkeyPatch, payload: Suggestion) -> list:
    """Replace the LangChain call with a stub returning *payload*. Returns a
    call-log so tests can assert how many times the subagent was invoked."""
    calls: list = []

    async def _fake_run(ctx):
        calls.append(ctx)
        return payload

    monkeypatch.setattr(
        "topdown_agent.runtime.param_suggester._run_subagent", _fake_run,
    )
    return calls


def _stub_subagent_raising(monkeypatch: pytest.MonkeyPatch, exc: Exception) -> None:
    async def _fake_run(ctx):
        raise exc

    monkeypatch.setattr(
        "topdown_agent.runtime.param_suggester._run_subagent", _fake_run,
    )


# ---------------------------------------------------------------------------
# Seed helpers
# ---------------------------------------------------------------------------

def _seed_completed_parent(api_client: TestClient) -> str:
    store = get_job_store()

    async def _go() -> str:
        await seed_thread(store, "t1")
        await store.ensure_lineage_root("r", "/data/r.raw", thread_id="t1")
        parent = NodeFact(
            node_id="parent", root_id="r", parent_node_id=None,
            job_group_id=None, tool="msconvert", params={}, status="PENDING",
        )
        await store.insert_node(parent)
        await store.update_node_running("parent", "run-parent")
        await store.finalize_node(
            "parent",
            ToolResult(
                tool="msconvert", run_id="run-parent", status="completed",
                output_dir="/out/parent",
                output_files=("/out/parent/f.mzML",),
                params_used={}, exit_code=0,
                started_at=_utcnow(), finished_at=_utcnow(), duration_seconds=0.1,
            ),
        )
        return "parent"

    return api_client.portal.call(_go)


def _create_topfd_draft(api_client: TestClient, parent: str) -> str:
    r = api_client.post("/drafts", json={
        "parent_node_id": parent, "tool": "topfd", "params": {}, "thread_id": "t1",
    })
    assert r.status_code in (200, 201), r.text
    return r.json()["node_id"]


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------

def test_scope_all_returns_field_list(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = _seed_completed_parent(api_client)
    draft = _create_topfd_draft(api_client, parent)
    payload = Suggestion(fields=[
        FieldSuggestion(name="max_charge", value=42, reason="prior run used 42"),
    ], overall_note=None)
    calls = _stub_subagent(monkeypatch, payload)

    r = api_client.post(
        f"/nodes/{draft}/suggest-params",
        json={"scope": "all", "thread_id": "t1"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["fields"] == [
        {"name": "max_charge", "value": 42, "reason": "prior run used 42"},
    ]
    assert body["overall_note"] is None
    assert len(calls) == 1


def test_scope_field_returns_single_entry(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = _seed_completed_parent(api_client)
    draft = _create_topfd_draft(api_client, parent)
    payload = Suggestion(fields=[
        FieldSuggestion(name="max_charge", value=20, reason="conservative for first run"),
    ], overall_note=None)
    _stub_subagent(monkeypatch, payload)

    r = api_client.post(
        f"/nodes/{draft}/suggest-params",
        json={
            "scope": "field", "field": "max_charge",
            "current_params": {"activation": "FILE"},
            "thread_id": "t1",
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["fields"]) == 1
    assert body["fields"][0]["name"] == "max_charge"


# ---------------------------------------------------------------------------
# Validation errors (400)
# ---------------------------------------------------------------------------

def test_missing_scope_is_400(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = _seed_completed_parent(api_client)
    draft = _create_topfd_draft(api_client, parent)
    _stub_subagent(monkeypatch, Suggestion(fields=[]))
    r = api_client.post(f"/nodes/{draft}/suggest-params", json={"thread_id": "t1"})
    assert r.status_code == 400


def test_scope_field_without_field_is_400(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = _seed_completed_parent(api_client)
    draft = _create_topfd_draft(api_client, parent)
    _stub_subagent(monkeypatch, Suggestion(fields=[]))
    r = api_client.post(
        f"/nodes/{draft}/suggest-params",
        json={"scope": "field", "thread_id": "t1"},
    )
    assert r.status_code == 400


def test_invalid_current_params_type_is_400(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = _seed_completed_parent(api_client)
    draft = _create_topfd_draft(api_client, parent)
    _stub_subagent(monkeypatch, Suggestion(fields=[]))
    r = api_client.post(
        f"/nodes/{draft}/suggest-params",
        json={"scope": "all", "current_params": "not-an-object"},
    )
    assert r.status_code == 400


# ---------------------------------------------------------------------------
# Eligibility (409 / 404)
# ---------------------------------------------------------------------------

def test_dataset_node_returns_409(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = get_job_store()

    async def _ensure_ds() -> str:
        await seed_thread(store, "t1")
        return await store.ensure_dataset_node("/data/set.raw", thread_id="t1")
    ds_id = api_client.portal.call(_ensure_ds)

    _stub_subagent(monkeypatch, Suggestion(fields=[]))
    r = api_client.post(f"/nodes/{ds_id}/suggest-params", json={"scope": "all"})
    assert r.status_code == 409


def test_completed_node_is_eligible_for_rerun_suggestion(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """COMPLETED nodes accept suggestions — the user is iterating on
    the previous run via the Rerun dialog."""
    parent = _seed_completed_parent(api_client)  # parent is COMPLETED
    calls = _stub_subagent(monkeypatch, Suggestion(fields=[
        FieldSuggestion(name="max_charge", value=50, reason="bump from prior run"),
    ]))
    r = api_client.post(f"/nodes/{parent}/suggest-params", json={"scope": "all"})
    assert r.status_code == 200, r.text
    # Subagent received the previous-run bundle so it can react to it.
    assert calls[0].previous_run is not None
    assert calls[0].previous_run.status == "COMPLETED"
    assert calls[0].previous_run.output_files == ["/out/parent/f.mzML"]


def test_running_node_returns_409(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-flight nodes (RUNNING/PENDING) still refuse — outputs not stable."""
    store = get_job_store()

    async def _seed_running() -> str:
        await seed_thread(store, "t1")
        await store.ensure_lineage_root("rR2", "/data/r.raw", thread_id="t1")
        n = NodeFact(
            node_id="running_n", root_id="rR2", parent_node_id=None,
            job_group_id=None, tool="msconvert", params={}, status="PENDING",
        )
        await store.insert_node(n)
        await store.update_node_running("running_n", "run-x")
        return "running_n"
    pid = api_client.portal.call(_seed_running)

    _stub_subagent(monkeypatch, Suggestion(fields=[]))
    r = api_client.post(f"/nodes/{pid}/suggest-params", json={"scope": "all"})
    assert r.status_code == 409


def test_unknown_node_returns_404(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_subagent(monkeypatch, Suggestion(fields=[]))
    r = api_client.post("/nodes/does-not-exist/suggest-params", json={"scope": "all"})
    assert r.status_code == 404


# ---------------------------------------------------------------------------
# Subagent failure (502)
# ---------------------------------------------------------------------------

def test_subagent_failure_returns_502(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = _seed_completed_parent(api_client)
    draft = _create_topfd_draft(api_client, parent)
    _stub_subagent_raising(monkeypatch, SubagentFailed("anthropic timeout"))

    r = api_client.post(
        f"/nodes/{draft}/suggest-params", json={"scope": "all"},
    )
    assert r.status_code == 502
    body = r.json()
    assert body["error"] == "subagent_failed"
    assert "anthropic timeout" in body["reason"]


# ---------------------------------------------------------------------------
# Dedupe: two identical requests within TTL → one subagent call
# ---------------------------------------------------------------------------

def test_dedupe_replays_recent_result(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = _seed_completed_parent(api_client)
    draft = _create_topfd_draft(api_client, parent)
    payload = Suggestion(fields=[
        FieldSuggestion(name="max_charge", value=30, reason="x"),
    ])
    calls = _stub_subagent(monkeypatch, payload)

    body = {"scope": "all"}
    r1 = api_client.post(f"/nodes/{draft}/suggest-params", json=body)
    r2 = api_client.post(f"/nodes/{draft}/suggest-params", json=body)
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json() == r2.json()
    # Second request should be replayed from cache → exactly one underlying call.
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# Preflight endpoint (create-dialog flow, no draft yet)
# ---------------------------------------------------------------------------

def test_preflight_returns_suggestion_for_unborn_child(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = _seed_completed_parent(api_client)  # COMPLETED msconvert
    payload = Suggestion(fields=[
        FieldSuggestion(name="max_charge", value=30, reason="from prior topfd"),
    ])
    calls = _stub_subagent(monkeypatch, payload)

    r = api_client.post(
        f"/nodes/{parent}/preflight-suggest-params",
        json={"scope": "all", "tool": "topfd", "thread_id": "t1"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["fields"][0]["name"] == "max_charge"
    assert len(calls) == 1
    # Verify the subagent saw `topfd` as the target tool and the parent's
    # outputs as the parent_outputs context.
    ctx = calls[0]
    assert ctx.target_tool == "topfd"
    assert ctx.parent_outputs == ["/out/parent/f.mzML"]


def test_preflight_missing_tool_is_400(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = _seed_completed_parent(api_client)
    _stub_subagent(monkeypatch, Suggestion(fields=[]))
    r = api_client.post(
        f"/nodes/{parent}/preflight-suggest-params",
        json={"scope": "all"},
    )
    assert r.status_code == 400


def test_preflight_unknown_parent_is_404(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_subagent(monkeypatch, Suggestion(fields=[]))
    r = api_client.post(
        "/nodes/does-not-exist/preflight-suggest-params",
        json={"scope": "all", "tool": "topfd"},
    )
    assert r.status_code == 404


def test_preflight_running_parent_is_409(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A parent that's currently running can't have preflight children
    proposed off it — its outputs aren't stable yet."""
    store = get_job_store()

    async def _seed_running() -> str:
        await seed_thread(store, "t1")
        await store.ensure_lineage_root("rR", "/data/r.raw", thread_id="t1")
        n = NodeFact(
            node_id="running_parent", root_id="rR", parent_node_id=None,
            job_group_id=None, tool="msconvert", params={}, status="PENDING",
        )
        await store.insert_node(n)
        await store.update_node_running("running_parent", "run-x")
        return "running_parent"
    pid = api_client.portal.call(_seed_running)

    _stub_subagent(monkeypatch, Suggestion(fields=[]))
    r = api_client.post(
        f"/nodes/{pid}/preflight-suggest-params",
        json={"scope": "all", "tool": "topfd"},
    )
    assert r.status_code == 409
