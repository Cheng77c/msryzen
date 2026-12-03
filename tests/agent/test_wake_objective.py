"""Stage 2 rework tests for conversion objective, origin fallback, and wake helpers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.helpers.state import make_job_store, state_env
from topdown_agent.agent import request_state, run_wake, turn_block, wake, wake_delivery
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import _make_compact_node
from topdown_agent.obs.segment_row import SegmentOutcome
from topdown_agent.repos import agent_requests, wake_outbox


class _ConvClient:
    """Async LangGraph client double tracking created runs and history updates."""

    def __init__(self, messages: list[dict[str, Any]]) -> None:
        self.messages = messages
        self.created_msgs: list[dict[str, Any]] = []
        self.state_updates: list[dict[str, Any]] = []
        outer = self

        class _Runs:
            @staticmethod
            async def list(_t: str, limit: int = 20) -> list[dict[str, Any]]:
                del limit
                return []

            @staticmethod
            async def create(_t: str, _a: str, **kw: Any) -> dict[str, Any]:
                outer.created_msgs.extend((kw.get("input") or {}).get("messages") or [])
                return {"run_id": f"lg-{len(outer.created_msgs)}", "status": "success"}

        class _Threads:
            @staticmethod
            async def get(_t: str) -> dict[str, Any]:
                return {"metadata": {}}

            @staticmethod
            async def get_state(_t: str) -> dict[str, Any]:
                return {"values": {"messages": list(outer.messages)}, "tasks": []}

            @staticmethod
            async def update_state(_t: str, values: dict[str, Any]) -> None:
                outer.state_updates.extend((values or {}).get("messages") or [])

        self.runs = _Runs()
        self.threads = _Threads()


async def test_conversion_wake_continue_renders_objective_once_and_history_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    monkeypatch.setattr(wake_delivery, "MAX_POLL_SECONDS", 0.02)
    tid = "66666666-6666-6666-6666-666666666666"
    base_msgs = [
        {"type": "human", "id": "u-old", "content": "Unrelated older task"},
        {"type": "human", "id": "u-conv-1", "content": "Convert raw1 & analyze <TMT>"},
    ]
    client = _ConvClient(base_msgs)
    facts_payload = {
        "event": "final", "job_id": "conv-1", "job_kind": "conversion", "source": "conversion",
        "request_id": "req-conv-1", "status": "COMPLETED", "is_last": True,
        "data": {
            "task_id": "conv-1", "submitted_at": "2026-11-20T10:00:00Z",
            "completed_at": "2026-11-20T10:00:05Z", "status": "converted", "output_path": "out.mzML",
        },
        "conversion_result": {"task_id": "conv-1", "status": "converted", "output_path": "out.mzML"},
    }
    try:
        async with store.database.write() as tx:
            seg = request_state.OpenSegment("r0", request_state.SegmentKind.USER, "2026-11-20T10:00:00Z")
            await agent_requests.transition(
                tx, "req-conv-1", request_state.OpenRequest(seg, tid, "user", "u-conv-1"), expect_rev=None,
            )
            row = await agent_requests.get(tx, "req-conv-1")
            await agent_requests.transition(
                tx, "req-conv-1", SegmentEnded := request_state.SegmentEnded(
                    SegmentOutcome("waiting_background"), "2026-11-20T10:00:05Z",
                ),
                expect_rev=row["rev"],
            )
            del SegmentEnded
            await wake_outbox.enqueue(
                tx, notice_id="n-conv-run", thread_id=tid, request_id="req-conv-1", event="final",
                facts_json=json.dumps(facts_payload),
            )
        await wake_delivery.deliver_pending(store.database, client=client)
        assert len(client.created_msgs) == 1
        run_content = client.created_msgs[0]["content"]
        assert run_content.count("<objective>") == 1 and run_content.count("</objective>") == 1
        assert "<objective>\nConvert raw1 &amp; analyze &lt;TMT&gt;\n</objective>" in run_content
        assert "Unrelated older task" not in run_content

        # History-only delivery (newer conversion already reported in AI reply) must carry 0 <objective>.
        client.messages = [
            *base_msgs,
            {"type": "tool", "name": "convert_library", "content": json.dumps({
                "ok": True, "data": {
                    "task_id": "conv-2", "submitted_at": "2026-11-20T10:01:00Z",
                    "completed_at": "2026-11-20T10:01:05Z", "status": "converted", "output_path": "out.mzML",
                },
            })},
            {"type": "ai", "content": "Conversion conv-2 already reported."},
        ]
        async with store.database.write() as tx:
            await wake_outbox.enqueue(
                tx, notice_id="n-conv-hist", thread_id=tid, request_id="req-conv-1", event="final",
                facts_json=json.dumps(facts_payload),
            )
        await wake_delivery.deliver_pending(store.database, client=client)
        assert len(client.state_updates) == 1
        assert client.state_updates[0]["content"].count("<objective>") == 0
    finally:
        await store.close()


def test_resolve_objective_for_wake_falls_back_to_continuation_origin() -> None:
    plan = wake.WakePlan(deliver="run", mode="continue", objective=True)
    ctx_msg = turn_block.build_platform_context_message([("workspace", "## Workspace\n/ws")])
    sel_prefix = "[context: user selected node abcd1234 (topfd, COMPLETED)]"
    msgs = [
        {"type": "human", "id": "u-first", "content": f"{sel_prefix}\nRun QC"},
        {"type": "human", "id": run_wake.notice_id("w-old"), "content": "wake noise",
         "additional_kwargs": {"system_event": {"v": 1, "kind": "run_wake"}}},
        {"type": "human", "id": ctx_msg.id, "content": ctx_msg.content, "additional_kwargs": ctx_msg.additional_kwargs},
    ]
    assert wake.resolve_objective_for_wake(plan, None, None, msgs) == "Run QC"
    assert wake.resolve_objective_for_wake(plan, None, {"user_message_id": ""}, msgs) == "Run QC"
    assert wake.resolve_objective_for_wake(plan, None, {"user_message_id": "missing"}, msgs) == "Run QC"
    assert wake.resolve_objective_for_wake(
        plan, None, {"user_message_id": "u-obj"}, [HumanMessage(content="Direct", id="u-obj")],
    ) == "Direct"


async def test_compact_node_preserves_post_compaction_ai_thinking(tmp_path: Path) -> None:
    thk = [
        {"type": "thinking", "thinking": "chain", "signature": "sig-post"},
        {"type": "text", "text": "calling tool"},
    ]
    adapter = AgentAdapter(Mock(), Mock(), tmp_path)
    adapter.build_tree_context_cached = AsyncMock(return_value="")
    compact = _make_compact_node(summary_model=None, adapter=adapter)
    ctx0 = turn_block.build_platform_context_message([("workspace", "## Workspace\n/ws")]).model_copy(
        update={"id": "ctx0"},
    )
    pre_ai = AIMessage(
        content=list(thk), id="a-pre", tool_calls=[{"name": "export_job_context", "args": {}, "id": "c1"}],
    )
    pre_tool = ToolMessage(content="Z" * 3000, tool_call_id="c1", name="export_job_context", id="t-pre")
    post_ai = AIMessage(content=list(thk), id="a-post", tool_calls=[{"name": "read_file", "args": {}, "id": "c2"}])
    post_tool = ToolMessage(content="ok", tool_call_id="c2", name="read_file", id="t-post")
    ctx_after_l1 = {"compaction": {"masked_until": "t-pre", "scale_after": "t-pre"}}
    out = await compact(
        {"messages": [HumanMessage(content="go", id="u0"), ctx0, pre_ai, pre_tool, post_ai, post_tool],
         "context": ctx_after_l1},
        {"configurable": {"thread_id": "t-thk"}},
    )
    view = out["llm_input_messages"]
    kept_pre = next(m for m in view if getattr(m, "id", None) == "a-pre")
    kept_post = next(m for m in view if getattr(m, "id", None) == "a-post")
    assert not any(isinstance(b, dict) and b.get("type") == "thinking" for b in kept_pre.content)
    assert any(isinstance(b, dict) and b.get("type") == "thinking" for b in kept_post.content)
