"""Tests for read-only GET /run-summary and GET /run-summary/{run_id} endpoints."""
from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import aiosqlite
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.channels.delta import DeltaChannel
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from tests.agent.test_chat_no_review import ScriptedModel
from tests.api.conftest import _close_stores
from tests.helpers.state import state_env
from topdown_agent.agent import checkpointer as ckpt
from topdown_agent.agent import hooks, request_scope, run_wake, wake
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.state import MESSAGES_SNAPSHOT_FREQUENCY, _delta_reducer
from topdown_agent.agent.tools import StableStructuredTool
from topdown_agent.agent.tools._shared import tool_error
from topdown_agent.api import deps, thread_messages
from topdown_agent.api.app import app
from topdown_agent.common.timeutil import isoformat_z
from topdown_agent.db.bootstrap import ensure_open
from topdown_agent.repos import agent_requests, agent_segments

SUMMARY_KEYS = {
    "run_id",
    "request_id",
    "seq",
    "kind",
    "mode",
    "started_at",
    "ended_at",
    "exit",
    "exit_code",
    "cause",
    "request_model",
    "llm_calls",
    "tool_calls",
    "tool_errors",
    "tokens",
    "cache_supported",
    "error_kinds",
    "waiting_run_ids",
    "submitted_run_ids",
    "subagent_task_ids",
}
CHILD_KEYS = {"kind", "name", "started_at", "duration_ms", "status", "error_type"}


@pytest.fixture
def summary_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """TestClient backed by isolated state_dir containing both jobs.db and checkpoints.db."""
    state_dir = state_env(monkeypatch, tmp_path)
    state_dir.mkdir(parents=True, exist_ok=True)
    for getter in (deps.get_job_store, deps.get_artifact_store, deps.get_thread_store, deps.get_user_ops_log):
        getter.cache_clear()
    with TestClient(app) as client:
        try:
            yield client, tmp_path
        finally:
            deps.clear_job_manager()
            deps.get_user_ops_log.cache_clear()
    asyncio.run(_close_stores())


def _stub_adapter(workspace: Path) -> AgentAdapter:
    adapter = AgentAdapter(Mock(), Mock(), workspace)
    for name in (
        "build_tree_context_cached",
        "build_recent_user_ops_block",
        "build_canvas_summary",
        "build_unresolved_failures_block",
        "build_active_sweeps_block",
    ):
        setattr(adapter, name, AsyncMock(return_value=""))
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    adapter.prune_terminal_refs = lambda refs: refs
    return adapter


def _seed_segment_rows(
    client: TestClient,
    *,
    requests: list[dict[str, Any]] = (),
    segments: list[dict[str, Any]] = (),
) -> None:
    async def go() -> None:
        db = deps.get_job_store().database
        await ensure_open(db)
        async with db.write() as tx:
            for req in requests:
                await agent_requests.insert(tx, req)
            for seg in segments:
                await agent_segments.insert(tx, seg)

    assert client.portal is not None
    client.portal.call(go)


class _SeedState(TypedDict, total=False):
    messages: Annotated[list, DeltaChannel(_delta_reducer, snapshot_frequency=MESSAGES_SNAPSHOT_FREQUENCY)]


def _seed_checkpoint_messages(client: TestClient, thread_id: str, messages: list[Any]) -> None:
    db_path = Path(ckpt._checkpoints_db_path())
    db_path.parent.mkdir(parents=True, exist_ok=True)

    async def go() -> None:
        async with aiosqlite.connect(str(db_path)) as conn:
            saver = ckpt.TopdownSqliteSaver(conn)
            await saver.setup()
            builder = StateGraph(_SeedState)
            builder.add_node("echo", lambda state: {})
            builder.add_edge(START, "echo")
            builder.add_edge("echo", END)
            graph = builder.compile(checkpointer=saver)
            await graph.ainvoke({"messages": messages}, {"configurable": {"thread_id": thread_id}})

    assert client.portal is not None
    client.portal.call(go)


def _run_scripted_turns(
    client: TestClient,
    workspace: Path,
    thread_id: str,
    replies: list[AIMessage],
    tools: list[Any],
    turns: list[tuple[str, dict[str, Any]]],
) -> None:
    async def go() -> None:
        db = deps.get_job_store().database
        await ensure_open(db)
        db_path = Path(ckpt._checkpoints_db_path())
        db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(str(db_path)) as cp_conn:
            saver = ckpt.TopdownSqliteSaver(cp_conn)
            await saver.setup()
            graph = request_scope.compile_agent_graph(
                build_agent_graph(ScriptedModel(replies), tools, _stub_adapter(workspace)),
                checkpointer=saver,
                database=db,
            )
            for run_id, payload in turns:
                await graph.ainvoke(
                    payload,
                    {"configurable": {"thread_id": thread_id, "ui_lang": "en"}, "run_id": run_id},
                )

    assert client.portal is not None
    client.portal.call(go)


def _sample_tools() -> list[Any]:
    async def ping_ok(value: str) -> str:
        """Return a simple ok envelope."""
        return json.dumps({"ok": True, "value": value})

    async def fail_path(path: str) -> str:
        """Return a structured tool error."""
        return tool_error("FILE_NOT_FOUND", f"Missing {path}", "Check path.")

    return [
        StableStructuredTool.from_function(coroutine=ping_ok),
        StableStructuredTool.from_function(coroutine=fail_path),
    ]


def _wake_turn_message(request_id: str, job_id: str = "w1") -> HumanMessage:
    rendered = wake.render_wake_message(
        wake.WakePlan(deliver="run", mode="continue"),
        {
            "event": "final",
            "job_id": job_id,
            "job_kind": "workflow",
            "request_id": request_id,
            "status": "COMPLETED",
            "is_last": True,
        },
        lang="en",
        objective=None,
    )
    return HumanMessage(
        content=rendered["content"],
        id=rendered["id"],
        additional_kwargs=rendered["additional_kwargs"],
    )


def test_run_summary_attack_user_and_wake_segment_counts_match_children(
    summary_client: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """User + wake segments in one request have disjoint derived children matching segment totals."""
    client, tmp_path = summary_client
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_wake, "pending_for", lambda thread_id: False)
    thread_id = "thread-u-wake"
    replies = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "ping_ok", "args": {"value": "1"}, "id": "call-u1"},
                {"name": "fail_path", "args": {"path": "x"}, "id": "call-u2"},
                {"name": "missing_tool", "args": {}, "id": "call-u3"},
            ],
            response_metadata={"model_name": "claude-haiku-4-5", "model_provider": "anthropic"},
        ),
        AIMessage(content="User turn done.", response_metadata={"model_name": "claude-haiku-4-5"}),
        AIMessage(
            content="",
            tool_calls=[{"name": "fail_path", "args": {"path": "y"}, "id": "call-w1"}],
            response_metadata={"model_name": "claude-haiku-4-5", "model_provider": "anthropic"},
        ),
        AIMessage(content="Wake turn done.", response_metadata={"model_name": "claude-haiku-4-5"}),
    ]
    run1, run2 = str(uuid4()), str(uuid4())
    approved = ["tool:ping_ok", "tool:fail_path", "tool:missing_tool"]
    turns = [
        (
            run1,
            {
                "messages": [HumanMessage(content="Run checks", id="user-1")],
                "approval_mode": "auto",
                "approved_categories": approved,
            },
        ),
        (
            run2,
            {
                "messages": [_wake_turn_message("req-user-1")],
                "approval_mode": "auto",
                "approved_categories": approved,
            },
        ),
    ]
    _run_scripted_turns(client, tmp_path, thread_id, replies, _sample_tools(), turns)

    list_resp = client.get(f"/run-summary?thread_id={thread_id}")
    assert list_resp.status_code == 200, list_resp.text
    reqs = list_resp.json()["requests"]
    assert len(reqs) == 1
    seg1, seg2 = reqs[0]["segments"]
    assert (seg1["kind"], seg1["seq"]) == ("user", 1)
    assert (seg2["kind"], seg2["seq"]) == ("wake", 2)

    c1 = client.get(f"/run-summary/{run1}").json()["children"]
    c2 = client.get(f"/run-summary/{run2}").json()["children"]
    m1 = [c for c in c1 if c["kind"] == "model_call"]
    m2 = [c for c in c2 if c["kind"] == "model_call"]
    t1 = [c for c in c1 if c["kind"] == "tool_call"]
    t2 = [c for c in c2 if c["kind"] == "tool_call"]
    e1 = [c for c in t1 if c["status"] == "error"]
    e2 = [c for c in t2 if c["status"] == "error"]

    assert seg1["llm_calls"] == len(m1) == 2 and seg2["llm_calls"] == len(m2) == 2
    assert seg1["llm_calls"] + seg2["llm_calls"] == len(m1) + len(m2)
    assert seg1["tool_calls"] == len(t1) == 3 and seg2["tool_calls"] == len(t2) == 1
    assert seg1["tool_calls"] + seg2["tool_calls"] == len(t1) + len(t2)
    assert seg1["tool_errors"] == len(e1) == 2 and seg2["tool_errors"] == len(e2) == 1
    assert seg1["tool_errors"] + seg2["tool_errors"] == len(e1) + len(e2) == 3
    assert len(c1) == len(m1) + len(t1) and len(c2) == len(m2) + len(t2)
    assert any(c["name"] == "missing_tool" and c["error_type"] == "TOOL_NOT_FOUND" for c in t1)
    assert all(set(c) == CHILD_KEYS for c in c1 + c2)


def test_run_summary_adjacent_boundary_does_not_double_assign_children(
    summary_client: tuple[TestClient, Path],
) -> None:
    """When segment 1 ended_at equals segment 2 started_at, a call at the boundary belongs to segment 2 only."""
    client, _ = summary_client
    t0 = datetime(2026, 2, 1, 10, 0, 0, tzinfo=UTC)
    t1 = t0 + timedelta(seconds=10)
    t2 = t1 + timedelta(seconds=10)
    _seed_segment_rows(
        client,
        requests=[{
            "request_id": "req-bound", "thread_id": "t-bound", "state": "done",
            "opened_by": "user", "user_message_id": "u-bound", "created_at": isoformat_z(t0),
        }],
        segments=[
            {
                "run_id": "run-b1", "request_id": "req-bound", "thread_id": "t-bound",
                "segment_kind": "user", "started_at": isoformat_z(t0), "ended_at": isoformat_z(t1),
                "duration_ms": 10000, "exit": "waiting_background", "llm_calls": 1, "app_version": "test",
            },
            {
                "run_id": "run-b2", "request_id": "req-bound", "thread_id": "t-bound",
                "segment_kind": "wake", "started_at": isoformat_z(t1), "ended_at": isoformat_z(t2),
                "duration_ms": 10000, "exit": "reply_done", "llm_calls": 1, "app_version": "test",
            },
        ],
    )
    _seed_checkpoint_messages(
        client,
        "t-bound",
        [
            HumanMessage(content="hi", id="u-bound"),
            AIMessage(
                content="wait", id="ai-1",
                response_metadata={"model_name": "m", "timing": {"started_at": t0.timestamp() + 1, "duration_s": 1.0}},
            ),
            AIMessage(
                content="done", id="ai-2",
                response_metadata={"model_name": "m", "timing": {"started_at": t1.timestamp(), "duration_s": 1.0}},
            ),
        ],
    )
    c1 = client.get("/run-summary/run-b1").json()["children"]
    c2 = client.get("/run-summary/run-b2").json()["children"]
    assert len(c1) == 1 and len(c2) == 1
    assert c1[0]["started_at"] != c2[0]["started_at"]


def test_run_summary_attack_no_absolute_paths_or_raw_text_in_responses(
    summary_client: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Responses must omit message content, tool arguments, error prose, and server paths."""
    client, tmp_path = summary_client
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_wake, "pending_for", lambda thread_id: False)
    marker = "RUN_SUMMARY_SECRET_MARKER_DIR"
    secret_path = str(tmp_path / marker / "raw.mzML")
    thread_id = "thread-secret"
    run_id = str(uuid4())

    async def inspect_file(path: str) -> str:
        """Fail with a path-bearing message."""
        return tool_error("FILE_NOT_FOUND", f"No such file: {secret_path}", f"Check {secret_path}")

    tool = StableStructuredTool.from_function(coroutine=inspect_file)
    replies = [
        AIMessage(
            content="",
            tool_calls=[{"name": "inspect_file", "args": {"path": secret_path}, "id": "call-sec"}],
            response_metadata={"model_name": "claude-haiku-4-5", "model_provider": "anthropic"},
        ),
        AIMessage(
            content=f"Failed reading {secret_path}",
            response_metadata={"model_name": "claude-haiku-4-5", "model_provider": "anthropic"},
        ),
    ]

    _run_scripted_turns(
        client,
        tmp_path,
        thread_id,
        replies,
        [tool],
        [(
            run_id,
            {
                "messages": [HumanMessage(content=f"Read {secret_path}", id="u-sec")],
                "approval_mode": "auto",
                "approved_categories": ["tool:inspect_file"],
            },
        )],
    )

    for url in (
        f"/run-summary?thread_id={thread_id}",
        "/run-summary?since=2020-01-01T00:00:00Z",
        f"/run-summary/{run_id}",
    ):
        resp = client.get(url)
        assert resp.status_code == 200, resp.text
        assert marker not in resp.text
        assert str(tmp_path) not in resp.text

    detail = client.get(f"/run-summary/{run_id}").json()
    tool_children = [c for c in detail["children"] if c["kind"] == "tool_call"]
    assert len(tool_children) == 1
    assert tool_children[0]["status"] == "error"
    assert tool_children[0]["error_type"] == "FILE_NOT_FOUND"


@pytest.mark.parametrize(
    "bad_ident",
    ["../evil", "a/b", "a\\b", "con", "x" * 65, ""],
)
def test_run_summary_attack_i11_rejects_bad_identifiers(
    summary_client: tuple[TestClient, Path], bad_ident: str,
) -> None:
    """Malformed thread_id and run_id values return 4xx, never 5xx."""
    client, _ = summary_client
    r_list = client.get("/run-summary", params={"thread_id": bad_ident})
    assert r_list.status_code == 400
    from urllib.parse import quote

    r_detail = client.get(f"/run-summary/{quote(bad_ident, safe='')}")
    assert r_detail.status_code in (400, 404)


@pytest.mark.parametrize(
    ("exit_value", "exit_code", "expected_cause"),
    [
        ("reply_done", None, "model"),
        ("reply_done", "USER_HOOK_BLOCKED", "platform"),
        ("waiting_background", None, "model"),
        ("waiting_approval", None, "platform"),
        ("waiting_user", "ESCALATED", "platform"),
        ("limit", "STEP_BUDGET", "platform"),
        ("limit", "RECURSION_LIMIT", "platform"),
        ("stopped", "USER_STOP", "user"),
        ("stopped", "GOAL_END", "user"),
        ("error", "LLM_RATE_LIMIT", "platform"),
        ("error", "EXCEPTION:ValueError", "platform"),
        ("noop", "HISTORY_ONLY", "platform"),
    ],
)
def test_run_summary_cause_derivation_table(
    summary_client: tuple[TestClient, Path],
    exit_value: str,
    exit_code: str | None,
    expected_cause: str,
) -> None:
    """Cause is derived on read according to L1 exit/exit_code rules."""
    client, _ = summary_client
    now = isoformat_z(datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC))
    _seed_segment_rows(
        client,
        requests=[{
            "request_id": "req-cause", "thread_id": "t-cause", "state": "done",
            "opened_by": "user", "user_message_id": "u-cause", "created_at": now,
        }],
        segments=[{
            "run_id": "run-cause", "request_id": "req-cause", "thread_id": "t-cause",
            "segment_kind": "user", "started_at": now, "ended_at": now, "duration_ms": 5,
            "exit": exit_value, "exit_code": exit_code, "app_version": "test",
        }],
    )
    resp = client.get("/run-summary/run-cause")
    assert resp.status_code == 200
    assert resp.json()["cause"] == expected_cause


def test_run_summary_unknown_exit_defaults_cause_to_platform() -> None:
    from topdown_agent.api.run_summary import derive_cause

    assert derive_cause("unknown_future_exit", None) == "platform"
    assert derive_cause(None, None) == "platform"


def test_run_summary_thread_pagination_and_empty_request(summary_client: tuple[TestClient, Path]) -> None:
    """Thread mode pages newest-first with before cursor and includes requests without segments."""
    client, _ = summary_client
    base = datetime(2026, 4, 1, 8, 0, 0, tzinfo=UTC)
    reqs = [
        {
            "request_id": "req-1", "thread_id": "t-page", "state": "done",
            "opened_by": "user", "user_message_id": "m1", "created_at": isoformat_z(base),
        },
        {
            "request_id": "req-2", "thread_id": "t-page", "state": "done",
            "opened_by": "user", "user_message_id": "m2", "created_at": isoformat_z(base + timedelta(seconds=10)),
        },
        {
            "request_id": "req-3", "thread_id": "t-page", "state": "working",
            "opened_by": "user", "user_message_id": "m3", "created_at": isoformat_z(base + timedelta(seconds=20)),
        },
        {
            "request_id": "req-other", "thread_id": "t-other", "state": "done",
            "opened_by": "wake", "created_at": isoformat_z(base + timedelta(seconds=30)),
        },
    ]
    segs = [{
        "run_id": "run-1", "request_id": "req-1", "thread_id": "t-page",
        "segment_kind": "user", "started_at": isoformat_z(base), "ended_at": isoformat_z(base + timedelta(seconds=1)),
        "duration_ms": 1000, "exit": "reply_done", "app_version": "test",
    }]
    _seed_segment_rows(client, requests=reqs, segments=segs)

    p1 = client.get("/run-summary?thread_id=t-page&limit=2")
    assert p1.status_code == 200
    body1 = p1.json()
    assert [r["request_id"] for r in body1["requests"]] == ["req-3", "req-2"]
    assert body1["requests"][0]["segments"] == []
    assert body1["next_before"] == "req-2"

    p2 = client.get(f"/run-summary?thread_id=t-page&limit=2&before={body1['next_before']}")
    assert p2.status_code == 200
    body2 = p2.json()
    assert [r["request_id"] for r in body2["requests"]] == ["req-1"]
    assert [s["run_id"] for s in body2["requests"][0]["segments"]] == ["run-1"]
    assert body2["next_before"] is None

    assert client.get("/run-summary?thread_id=t-page&before=missing").status_code == 400


def test_run_summary_since_pagination_and_validation(summary_client: tuple[TestClient, Path]) -> None:
    """Since mode orders segments by (ended_at, run_id), counts limit by segments, and sets next_before to null."""
    client, _ = summary_client
    t0 = datetime(2026, 5, 1, 9, 0, 0, tzinfo=UTC)
    t1 = t0 + timedelta(seconds=5)
    t2 = t0 + timedelta(seconds=10)
    t3 = t0 + timedelta(seconds=15)
    _seed_segment_rows(
        client,
        requests=[
            {
                "request_id": "req-a", "thread_id": "ta", "state": "done",
                "opened_by": "user", "user_message_id": "ma", "created_at": isoformat_z(t0),
            },
            {
                "request_id": "req-b", "thread_id": "tb", "state": "done",
                "opened_by": "user", "user_message_id": "mb", "created_at": isoformat_z(t0),
            },
        ],
        segments=[
            {
                "run_id": "r-early", "request_id": "req-a", "thread_id": "ta", "segment_kind": "user",
                "started_at": isoformat_z(t0), "ended_at": isoformat_z(t0), "duration_ms": 1,
                "exit": "reply_done", "app_version": "test",
            },
            {
                "run_id": "r-1", "request_id": "req-a", "thread_id": "ta", "segment_kind": "wake",
                "started_at": isoformat_z(t1), "ended_at": isoformat_z(t1), "duration_ms": 2,
                "exit": "reply_done", "app_version": "test",
            },
            {
                "run_id": "r-2b", "request_id": "req-b", "thread_id": "tb", "segment_kind": "user",
                "started_at": isoformat_z(t2), "ended_at": isoformat_z(t2), "duration_ms": 3,
                "exit": "reply_done", "app_version": "test",
            },
            {
                "run_id": "r-2a", "request_id": "req-a", "thread_id": "ta", "segment_kind": "wake",
                "started_at": isoformat_z(t2), "ended_at": isoformat_z(t2), "duration_ms": 4,
                "exit": "reply_done", "app_version": "test",
            },
            {
                "run_id": "r-3", "request_id": "req-b", "thread_id": "tb", "segment_kind": "wake",
                "started_at": isoformat_z(t3), "ended_at": isoformat_z(t3), "duration_ms": 5,
                "exit": "reply_done", "app_version": "test",
            },
        ],
    )

    page1 = client.get("/run-summary", params={"since": isoformat_z(t1), "limit": 2})
    assert page1.status_code == 200
    body1 = page1.json()
    assert body1["next_before"] is None
    segs1 = [s for r in body1["requests"] for s in r["segments"]]
    assert [s["run_id"] for s in segs1] == ["r-1", "r-2a"]

    resume_since = max(s["ended_at"] for s in segs1)
    page2 = client.get("/run-summary", params={"since": resume_since, "limit": 10})
    assert page2.status_code == 200
    segs2 = [s for r in page2.json()["requests"] for s in r["segments"]]
    assert [s["run_id"] for s in segs2] == ["r-2a", "r-2b", "r-3"]
    combined = list(dict.fromkeys([*(s["run_id"] for s in segs1), *(s["run_id"] for s in segs2)]))
    assert combined == ["r-1", "r-2a", "r-2b", "r-3"]

    assert client.get("/run-summary").status_code == 400
    assert client.get("/run-summary", params={"since": "not-a-timestamp"}).status_code == 400
    assert client.get("/run-summary", params={"since": isoformat_z(t1), "before": "req-a"}).status_code == 400
    assert client.get("/run-summary", params={"thread_id": "ta", "limit": 0}).status_code == 400


def _seed_interleaved_since_case(
    client: TestClient, base: datetime, specs: Sequence[tuple[str, str, str, str, datetime]],
) -> None:
    _seed_segment_rows(
        client,
        requests=[
            {
                "request_id": "req-a", "thread_id": "ta", "state": "done",
                "opened_by": "user", "user_message_id": "ma", "created_at": isoformat_z(base),
            },
            {
                "request_id": "req-b", "thread_id": "tb", "state": "done",
                "opened_by": "user", "user_message_id": "mb", "created_at": isoformat_z(base),
            },
        ],
        segments=[
            {
                "run_id": rid, "request_id": req, "thread_id": tid, "segment_kind": kind,
                "started_at": isoformat_z(ts), "ended_at": isoformat_z(ts), "duration_ms": 1,
                "exit": "reply_done", "app_version": "test",
            }
            for rid, req, tid, kind, ts in specs
        ],
    )


def _collect_since_pages(
    client: TestClient, since: str, limit: int,
) -> tuple[list[list[str]], dict[str, dict[str, Any]]]:
    seen: dict[str, dict[str, Any]] = {}
    pages: list[list[str]] = []
    cursor = since
    while len(pages) < 5:
        resp = client.get("/run-summary", params={"since": cursor, "limit": limit})
        assert resp.status_code == 200
        page_segs = [s for req in resp.json()["requests"] for s in req["segments"]]
        pages.append([s["run_id"] for s in page_segs])
        for seg in page_segs:
            seen.setdefault(seg["run_id"], seg)
        if len(page_segs) < limit:
            break
        cursor = max(s["ended_at"] for s in page_segs)
    return pages, seen


def test_run_summary_since_interleaved_pagination(summary_client: tuple[TestClient, Path]) -> None:
    """Interleaved segments across requests resume via max(ended_at) across the page without stalling."""
    client, _ = summary_client
    t0 = datetime(2026, 5, 2, 9, 0, 0, tzinfo=UTC)
    t1 = t0 + timedelta(seconds=1)
    t5 = t0 + timedelta(seconds=5)
    _seed_interleaved_since_case(
        client,
        t0,
        (("r1", "req-a", "ta", "user", t1), ("r2", "req-b", "tb", "user", t1), ("r3", "req-a", "ta", "wake", t5)),
    )
    first_page = client.get("/run-summary", params={"since": isoformat_z(t1), "limit": 3}).json()
    assert [req["request_id"] for req in first_page["requests"]] == ["req-a", "req-b"]
    assert first_page["requests"][-1]["segments"][-1]["ended_at"] == isoformat_z(t1)

    pages, seen = _collect_since_pages(client, isoformat_z(t1), limit=3)
    assert pages == [["r1", "r3", "r2"], ["r3"]]
    assert set(seen) == {"r1", "r2", "r3"}


def test_run_summary_since_interleaved_advances_to_later_segment(summary_client: tuple[TestClient, Path]) -> None:
    """Following max(ended_at) across interleaved pages reaches segments beyond limit."""
    client, _ = summary_client
    t0 = datetime(2026, 5, 3, 9, 0, 0, tzinfo=UTC)
    t1 = t0 + timedelta(seconds=1)
    t5 = t0 + timedelta(seconds=5)
    t6 = t0 + timedelta(seconds=6)
    _seed_interleaved_since_case(
        client,
        t0,
        (
            ("r1", "req-a", "ta", "user", t1),
            ("r2", "req-b", "tb", "user", t1),
            ("r3", "req-a", "ta", "wake", t5),
            ("r4", "req-b", "tb", "wake", t6),
        ),
    )

    pages, seen = _collect_since_pages(client, isoformat_z(t1), limit=3)
    assert pages == [["r1", "r3", "r2"], ["r3", "r4"]]
    assert set(seen) == {"r1", "r2", "r3", "r4"}


@pytest.mark.parametrize(
    "bad_since",
    ["0001-01-01T00:00:00+14:00", "9999-12-31T23:59:59-14:00"],
)
def test_run_summary_since_rejects_out_of_bounds_timestamps(
    summary_client: tuple[TestClient, Path], bad_since: str,
) -> None:
    """UTC conversion overflow in since returns 400 rather than 500."""
    client, _ = summary_client
    resp = client.get("/run-summary", params={"since": bad_since})
    assert resp.status_code == 400


def test_run_summary_detail_contract_model_error_and_reused_checkpoint_reader(
    summary_client: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Detail view uses SUMMARY_KEYS, derives model errors, skips non-timing messages, and reuses thread_messages."""
    client, _ = summary_client
    t0 = datetime(2026, 6, 1, 10, 0, 0, tzinfo=UTC)
    t1 = t0 + timedelta(seconds=10)
    _seed_segment_rows(
        client,
        requests=[{
            "request_id": "req-c", "thread_id": "t-c", "state": "error",
            "opened_by": "user", "user_message_id": "u-c", "created_at": isoformat_z(t0),
        }],
        segments=[{
            "run_id": "run-c", "request_id": "req-c", "thread_id": "t-c",
            "segment_kind": "user", "segment_mode": "report",
            "started_at": isoformat_z(t0), "ended_at": isoformat_z(t1), "duration_ms": 10000,
            "exit": "error", "exit_code": "LLM_RATE_LIMIT", "request_model": "claude-haiku-4-5",
            "llm_calls": 1, "input_tokens": 10, "output_tokens": 2, "cache_read_tokens": 3,
            "cache_write_tokens": 4, "cache_supported": 1, "error_kinds_json": '{"RATE": 1}',
            "waiting_run_ids_json": '["w1"]', "submitted_run_ids_json": '["s1"]',
            "subagent_task_ids_json": '["sub1"]', "app_version": "test",
        }],
    )
    # Without checkpoints.db, detail returns the segment with empty children.
    missing_ckpt = client.get("/run-summary/run-c")
    assert missing_ckpt.status_code == 200
    assert missing_ckpt.json()["children"] == []

    _seed_checkpoint_messages(
        client,
        "t-c",
        [
            HumanMessage(content="go", id="u-c"),
            AIMessage(content="synthetic", id="sys-1", response_metadata={"system_generated": True}),
            AIMessage(
                content="rate limit prose must not appear",
                id="err-1",
                response_metadata={
                    "model_name": "claude-haiku-4-5",
                    "llm_error": "RateLimitError",
                    "llm_failure": {"kind": "rate_limit", "retryable": True, "status_code": 429},
                    "timing": {"started_at": t0.timestamp() + 1, "duration_s": 0.25},
                },
            ),
            ToolMessage(content="orphan tool", tool_call_id="missing", name="ignored"),
        ],
    )

    calls: list[str] = []
    orig = thread_messages.thread_messages_with_tip

    async def tracked(tid: str, timing: dict | None = None):
        calls.append(tid)
        return await orig(tid, timing)

    monkeypatch.setattr(thread_messages, "thread_messages_with_tip", tracked)

    resp = client.get("/run-summary/run-c")
    assert resp.status_code == 200
    assert calls == ["t-c"]
    body = resp.json()
    assert set(body) == SUMMARY_KEYS | {"children"}
    assert body["tokens"] == {"input": 10, "output": 2, "cache_read": 3, "cache_write": 4}
    assert body["cache_supported"] == 1 and body["cause"] == "platform"
    assert (body["waiting_run_ids"], body["submitted_run_ids"], body["subagent_task_ids"]) == (["w1"], ["s1"], ["sub1"])
    assert body["children"] == [{
        "kind": "model_call",
        "name": "claude-haiku-4-5",
        "started_at": isoformat_z(datetime.fromtimestamp(t0.timestamp() + 1, tz=UTC)),
        "duration_ms": 250,
        "status": "error",
        "error_type": "LLM_RATE_LIMIT",
    }]
    assert client.get("/run-summary/does-not-exist").status_code == 404
