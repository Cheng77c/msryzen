"""Regression tests for L1-F3: in-segment completed and visible background jobs deliver to history only."""
from __future__ import annotations

import asyncio
import json
import sys
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
import pytest_asyncio
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError

from tests.helpers.state import seed_thread, state_env
from topdown_agent.agent import graph as agent_graph
from topdown_agent.agent import hooks, permissions, reason_steps, run_wake, turn_block, wake, wake_delivery
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.request_scope import compile_agent_graph
from topdown_agent.db.bootstrap import ensure_open
from topdown_agent.repos import agent_requests, agent_segments, wake_outbox
from topdown_agent.runtime import background as bg
from topdown_agent.runtime import run_table, state_db
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore

TID = "55555555-5555-5555-5555-555555555555"
CFG: dict[str, Any] = {"configurable": {"thread_id": TID, "ui_lang": "en"}}


def _iso_utc(epoch_s: float) -> str:
    return datetime.fromtimestamp(epoch_s, tz=UTC).isoformat().replace("+00:00", "Z")


def _serialize_msg(m: Any) -> dict[str, Any]:
    if isinstance(m, dict):
        return dict(m)
    return {
        "id": getattr(m, "id", None),
        "type": getattr(m, "type", None),
        "name": getattr(m, "name", None),
        "content": getattr(m, "content", ""),
        "additional_kwargs": dict(getattr(m, "additional_kwargs", None) or {}),
        "response_metadata": dict(getattr(m, "response_metadata", None) or {}),
        "tool_calls": list(getattr(m, "tool_calls", None) or []),
    }


class _GraphClient:
    """Fake LangGraph SDK client preserving real checkpoint message metadata."""

    def __init__(self, graph: Any) -> None:
        self.graph = graph
        self.created: list[dict[str, Any]] = []
        self.updates: list[dict[str, Any]] = []
        self.busy = False
        self.manual_messages: list[dict[str, Any]] | None = None
        parent = self

        class _Runs:
            async def list(self, _thread_id: str, limit: int = 20) -> list[dict[str, Any]]:
                del limit
                return [{"run_id": "busy-run", "status": "running"}] if parent.busy else []

            async def create(self, thread_id: str, assistant_id: str, **kw: Any) -> dict[str, Any]:
                parent.created.append({"thread_id": thread_id, "assistant_id": assistant_id, **kw})
                return {"run_id": f"wake-{len(parent.created)}", "status": "success"}

        class _Threads:
            async def get(self, thread_id: str) -> dict[str, Any]:
                del thread_id
                return {"metadata": {"ui_lang": "en", "assistant_id": "topdown_agent"}}

            async def get_state(self, _thread_id: str) -> dict[str, Any]:
                if parent.manual_messages is not None:
                    return {"values": {"messages": list(parent.manual_messages)}, "tasks": []}
                snap = await parent.graph.aget_state(CFG)
                raw = (snap.values or {}).get("messages") or []
                return {"values": {"messages": [_serialize_msg(m) for m in raw]}, "tasks": []}

            async def update_state(self, thread_id: str, values: dict[str, Any]) -> None:
                parent.updates.append({"thread_id": thread_id, **values})
                if parent.manual_messages is not None:
                    parent.manual_messages.extend(values.get("messages") or [])
                    return
                msgs = [
                    HumanMessage(
                        content=m["content"], id=m["id"],
                        additional_kwargs=m.get("additional_kwargs") or {},
                    )
                    if isinstance(m, dict)
                    else m
                    for m in values.get("messages") or []
                ]
                await parent.graph.aupdate_state(CFG, {"messages": msgs})

        self.runs, self.threads = _Runs(), _Threads()


class _ScriptedModel:
    """Async chat model returning scripted steps while recording prompt views."""

    def __init__(self, handler: Callable[[int, list[Any]], Awaitable[AIMessage]]) -> None:
        self._handler = handler
        self.calls: list[list[Any]] = []

    def bind_tools(self, *_args: Any, **_kwargs: Any) -> _ScriptedModel:
        return self

    def bind(self, **_kwargs: Any) -> _ScriptedModel:
        return self

    async def ainvoke(self, messages: list[Any], config: Any = None, **kwargs: Any) -> AIMessage:
        del config, kwargs
        idx = len(self.calls)
        self.calls.append(list(messages))
        return await self._handler(idx, messages)


async def _wait_until(pred: Callable[[], Awaitable[bool]], *, timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if await pred():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("timed out waiting for predicate")


def _pc_bg_metas(messages: list[Any]) -> list[dict[str, Any]]:
    return [dict(bg_meta) for msg in messages if (bg_meta := turn_block.background_jobs_meta(msg))]


def _build_test_tools(store: Any, gates: dict[str, asyncio.Event], job_ids: dict[str, str]) -> list[Any]:
    @tool("bg_job")
    async def bg_job(label: str, config: RunnableConfig) -> str:
        """Start a controllable background bash job and return its receipt."""
        cfg = (config or {}).get("configurable") or {}
        ctx = bg.ToolCtx(
            thread_id=str(cfg.get("thread_id") or ""),
            request_id=str(cfg.get("request_id") or ""),
            segment_id=str(cfg.get("segment_id") or ""),
            tool_call_id=str(cfg.get("tool_call_id") or ""),
        )
        gate = gates.setdefault(label, asyncio.Event())

        async def _start() -> bg.StaticResultJob:
            job = bg.StaticResultJob(lambda: gate.wait(), kind="bash")
            job_ids[label] = job.id
            await store.create_job_run(
                run_id=job.id, kind="bash", thread_id=ctx.thread_id,
                request_id=ctx.request_id, options={"metadata": {"name": label}},
            )
            return job

        res = await bg.run_or_background(
            _start, bg.WaitPolicy(mode="background_now", threshold_s=0.0),
            ctx=ctx, store=store, wake_available=run_wake.available,
        )
        return res.to_json() if isinstance(res, bg.BackgroundReceipt) else str(res.value)

    @tool("tool_echo")
    async def tool_echo(payload: str) -> str:
        """Return caller-supplied JSON or text payload."""
        return payload

    @tool("finish_bg")
    async def finish_bg(label: str) -> str:
        """Unblock a started background job and wait until its terminal DB state is committed."""
        gates[label].set()
        row = await _wait_job_terminal(store, job_ids[label])
        return json.dumps({"run_id": row["run_id"], "state": row["state"]})

    return [bg_job, tool_echo, finish_bg]


def _make_adapter(store: Any, ws: Path) -> AgentAdapter:
    jm = JobManager(Mock(), ws, store, LineageStore())
    adapter = AgentAdapter(jm, Mock(), ws)
    for name in (
        "build_tree_context_cached", "build_recent_user_ops_block",
        "build_canvas_summary", "build_unresolved_failures_block", "build_active_sweeps_block",
    ):
        setattr(adapter, name, AsyncMock(return_value=""))
    return adapter


@pytest_asyncio.fixture
async def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    state_env(monkeypatch, tmp_path)
    await state_db.aclose_stores()
    state_db.get_job_store.cache_clear()
    monkeypatch.setitem(sys.modules, "langgraph_api.server", ModuleType("langgraph_api.server"))
    monkeypatch.setattr(wake_delivery, "MAX_POLL_SECONDS", 0.02)
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        agent_graph, "decide",
        lambda *_a, **_kw: permissions.PermissionDecision(behavior="allow", reason="test"),
    )
    store = state_db.get_job_store()
    await ensure_open(store.database)
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    await seed_thread(store, TID, ws)
    gates: dict[str, asyncio.Event] = {}
    job_ids: dict[str, str] = {}
    tools = _build_test_tools(store, gates, job_ids)
    adapter = _make_adapter(store, ws)

    def _compile(
        handler: Callable[[int, list[Any]], Awaitable[AIMessage]], checkpointer: Any = None,
    ) -> tuple[_ScriptedModel, _GraphClient, Any]:
        model = _ScriptedModel(handler)
        graph = compile_agent_graph(
            build_agent_graph(model, tools, adapter),
            checkpointer=checkpointer or MemorySaver(),
            database=store.database,
        )
        client = _GraphClient(graph)
        monkeypatch.setattr(run_wake, "_client", lambda: client)
        return model, client, graph

    try:
        yield store, _compile, gates, job_ids, ws, tmp_path
    finally:
        for ev in gates.values():
            ev.set()
        await run_wake.shutdown()
        await state_db.aclose_stores()
        state_db.get_job_store.cache_clear()


async def _wait_job_terminal(store: Any, run_id: str) -> dict[str, Any]:
    async def _done() -> bool:
        r = await store.get_run(run_id=run_id)
        return r is not None and r["state"] in run_table.FINAL_STATES

    await _wait_until(_done)
    row = await store.get_run(run_id=run_id)
    assert row is not None
    return row


async def _seed_done_segment(
    store: Any, request_id: str, user_msg_id: str, started_at: str, ended_at: str,
    *, seg_run_id: str | None = None, create_request: bool = True,
    exit_status: str = "reply_done", req_state: str = "done",
) -> str:
    run_id = seg_run_id or f"lg-{uuid4().hex}"
    async with store.database.write() as tx:
        if create_request:
            req_row: dict[str, Any] = {
                "request_id": request_id, "thread_id": TID, "state": req_state,
                "opened_by": "user", "user_message_id": user_msg_id,
            }
            if req_state == "stopped":
                req_row["stopped_at"] = ended_at
            await agent_requests.insert(tx, req_row)
        await agent_segments.insert(tx, {
            "run_id": run_id, "request_id": request_id, "thread_id": TID,
            "segment_kind": "user", "segment_mode": "continue",
            "started_at": started_at, "ended_at": ended_at,
            "duration_ms": 1000, "exit": exit_status, "app_version": "test",
        })
    return run_id


async def _seed_completed_run(
    store: Any, run_id: str, request_id: str, fin_epoch: float,
    *, state: str = "COMPLETED", bg_offset_s: float = 20.0, is_last: bool = True,
) -> None:
    await store.create_job_run(
        run_id=run_id, kind="bash", thread_id=TID, request_id=request_id,
        options={"notify": 1, "backgrounded_at": _iso_utc(fin_epoch - bg_offset_s)},
    )
    async with store.database.write() as tx:
        await tx.execute(
            "UPDATE runs SET state = ?, finished_at = ? WHERE run_id = ?",
            (state, _iso_utc(fin_epoch), run_id),
        )
        await wake_outbox.enqueue(
            tx, notice_id=f"{run_id}-a1-final", thread_id=TID, event="final",
            request_id=request_id, run_id=run_id,
            facts_json=json.dumps({"event": "final", "job_id": run_id, "status": state, "is_last": is_last}),
        )


def _pc_msg(
    msg_id: str, ts_epoch: float, *, active: list[str] | None = None, ended: dict[str, str] | None = None,
    segment_id: str | None = None, items: list[dict[str, Any]] | None = None, text: str = "cleared",
) -> dict[str, Any]:
    bg_meta: dict[str, Any] = {"active": list(active or ()), "ended": dict(ended or {})}
    if segment_id is not None:
        bg_meta["segment_id"] = segment_id
    return {
        "id": msg_id, "type": "human", "content": [{"type": "text", "text": text}],
        "additional_kwargs": {
            "platform_context": {
                "v": 1, "ts": _iso_utc(ts_epoch),
                "items": items or [{"kind": "background_jobs", "sha256": "", "cleared": True}],
            },
            "background_jobs": bg_meta,
        },
    }


@pytest.mark.asyncio
async def test_in_segment_completed_job_seen_in_cleared_turn_block_delivers_history_only(env: Any) -> None:
    """Attack 1: active job finishes in segment, structured cleared turn block + timed AI -> history only."""
    store, compile_fn, gates, job_ids, _ws, _tmp = env
    seen_metas: list[list[dict[str, Any]]] = []

    async def _model_step(idx: int, messages: list[Any]) -> AIMessage:
        seen_metas.append(_pc_bg_metas(messages))
        if idx == 0:
            return AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "bg_job", "args": {"label": "alpha"}}])
        if idx == 1:
            gates["alpha"].set()
            await _wait_job_terminal(store, job_ids["alpha"])
            return AIMessage(
                content="", tool_calls=[{"id": "tc-2", "name": "tool_echo", "args": {"payload": "checked"}}],
            )
        return AIMessage(content="Finished processing after checking workspace.")

    _model, client, graph = compile_fn(_model_step)
    await graph.ainvoke({"messages": [HumanMessage(content="Run alpha and summarize.", id="u-atk1")]}, CFG)

    assert seen_metas[1][-1]["active"] == [job_ids["alpha"]] and seen_metas[1][-1]["ended"] == {}
    assert seen_metas[2][-1]["active"] == [] and seen_metas[2][-1]["ended"] == {job_ids["alpha"]: "COMPLETED"}

    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"history": 1} and client.created == [] and len(client.updates) == 1
    sys_ev = client.updates[0]["messages"][0]["additional_kwargs"]["system_event"]
    assert (sys_ev["event"], sys_ev["job_id"]) == ("final", job_ids["alpha"])


@pytest.mark.asyncio
async def test_tool_result_terminal_json_without_structured_turn_block_opens_report(env: Any) -> None:
    """Only structured background_jobs turn-block metadata counts; terminal ToolMessage JSON alone opens report."""
    store, compile_fn, gates, job_ids, _ws, _tmp = env

    async def _model_step(idx: int, _messages: list[Any]) -> AIMessage:
        if idx == 0:
            gates["fast"] = asyncio.Event()
            return AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "bg_job", "args": {"label": "fast"}}])
        if idx == 1:
            gates["fast"].set()
            row = await _wait_job_terminal(store, job_ids["fast"])
            payload = json.dumps({"run_id": row["run_id"], "status": "COMPLETED"})
            return AIMessage(content="", tool_calls=[{"id": "tc-2", "name": "tool_echo", "args": {"payload": payload}}])
        return AIMessage(content="All tasks are complete.")

    _model, client, graph = compile_fn(_model_step)
    await graph.ainvoke({"messages": [HumanMessage(content="Run fast job.", id="u-tool")]}, CFG)

    raw_state = await client.threads.get_state(TID)
    client.manual_messages = [
        m for m in raw_state["values"]["messages"]
        if not (m.get("additional_kwargs") or {}).get("platform_context")
    ]
    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"run": 1} and len(client.created) == 1
    assert client.created[0]["input"]["messages"][0]["additional_kwargs"]["system_event"]["mode"] == "report"


@pytest.mark.asyncio
async def test_post_segment_completed_job_opens_continue_when_waiting_background(env: Any) -> None:
    """Attack 2 (WAITING_BACKGROUND): job completes after segment ends -> opens continue segment."""
    store, compile_fn, gates, job_ids, _ws, _tmp = env

    async def _model_step(idx: int, _messages: list[Any]) -> AIMessage:
        if idx == 0:
            return AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "bg_job", "args": {"label": "later"}}])
        return AIMessage(content="Waiting for background run to finish.")

    _model, client, graph = compile_fn(_model_step)
    await graph.ainvoke({"messages": [HumanMessage(content="Start later job.", id="u-atk2a")]}, CFG)

    await asyncio.sleep(0.01)
    gates["later"].set()
    await _wait_job_terminal(store, job_ids["later"])

    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"run": 1} and len(client.created) == 1
    sys_ev = client.created[0]["input"]["messages"][0]["additional_kwargs"]["system_event"]
    assert (sys_ev["mode"], sys_ev["job_id"]) == ("continue", job_ids["later"])


@pytest.mark.asyncio
async def test_post_segment_completed_job_opens_report_when_request_done(env: Any) -> None:
    """Attack 2 (done): job completes after segment ended in done state -> still opens report segment."""
    store, compile_fn, _gates, _job_ids, _ws, _tmp = env
    _model, client, _graph = compile_fn(lambda _i, _m: asyncio.sleep(0, result=AIMessage(content="ok")))
    now = time.time()
    await _seed_done_segment(store, "req-post-done", "u-post-done", _iso_utc(now - 10), _iso_utc(now - 5))
    await store.create_job_run(
        run_id="bash-post-done", kind="bash", thread_id=TID, request_id="req-post-done",
        options={"notify": 1, "backgrounded_at": _iso_utc(now - 8)},
    )
    await store.finish_run("bash-post-done", aggregate_status="COMPLETED")
    client.manual_messages = [{"id": "u-post-done", "type": "human", "content": "hi"}]

    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"run": 1}
    sys_ev = client.created[0]["input"]["messages"][0]["additional_kwargs"]["system_event"]
    assert (sys_ev["mode"], sys_ev["job_id"]) == ("report", "bash-post-done")


@pytest.mark.asyncio
async def test_in_segment_completed_after_last_model_call_still_opens_continue(env: Any) -> None:
    """Attack 3: earlier cleared turn block exists, then second job finishes during/after final AI call."""
    store, compile_fn, gates, job_ids, _ws, _tmp = env

    async def _model_step(idx: int, _messages: list[Any]) -> AIMessage:
        if idx == 0:
            return AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "bg_job", "args": {"label": "early"}}])
        if idx == 1:
            gates["early"].set()
            await _wait_job_terminal(store, job_ids["early"])
            return AIMessage(content="", tool_calls=[{"id": "tc-2", "name": "bg_job", "args": {"label": "late"}}])
        await asyncio.sleep(0.015)
        gates["late"].set()
        await _wait_job_terminal(store, job_ids["late"])
        return AIMessage(content="Wrapped up my turn before seeing late finish.")

    _model, client, graph = compile_fn(_model_step)
    await graph.ainvoke({"messages": [HumanMessage(content="Run early then late.", id="u-atk3")]}, CFG)

    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"history": 1, "run": 1} and len(client.created) == 1
    sys_ev = client.created[0]["input"]["messages"][0]["additional_kwargs"]["system_event"]
    # L1-F4 / D-984: unseen in-segment completion keeps waiting_background -> mode="continue".
    assert (sys_ev["mode"], sys_ev["job_id"]) == ("continue", job_ids["late"])


@pytest.mark.asyncio
async def test_in_segment_completed_strictly_after_final_ai_ended_at_opens_report(env: Any) -> None:
    """Attack 3 (post-AI boundary): finished_at after last AIMessage opens report."""
    store, compile_fn, _gates, _job_ids, _ws, _tmp = env
    _model, client, _graph = compile_fn(lambda _i, _m: asyncio.sleep(0, result=AIMessage(content="ok")))
    now = time.time()
    seg_id = await _seed_done_segment(store, "req-post-ai", "u-post-ai", _iso_utc(now - 20), _iso_utc(now - 1))
    await _seed_completed_run(store, "bash-post-ai", "req-post-ai", now - 5)
    client.manual_messages = [
        {"id": "u-post-ai", "type": "human", "content": "go"},
        _pc_msg("do-not-render-turn-ctx-1", now - 15, active=["bash-post-ai"], segment_id=seg_id,
                items=[{"kind": "background_jobs", "sha256": "abc", "updated": True}], text="running"),
        {"id": "ai-last", "type": "ai", "content": "Done without waiting.", "tool_calls": [],
         "response_metadata": {"timing": {"started_at": now - 12, "ended_at": now - 10}}},
    ]

    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"run": 1}
    sys_ev = client.created[0]["input"]["messages"][0]["additional_kwargs"]["system_event"]
    assert (sys_ev["mode"], sys_ev["job_id"]) == ("report", "bash-post-ai")


@pytest.mark.asyncio
async def test_multi_job_same_segment_partial_visibility_downgrades_only_seen(env: Any) -> None:
    """Attack 4: two jobs in same segment with is_last=1; only the seen one becomes history."""
    store, compile_fn, gates, job_ids, _ws, _tmp = env

    async def _model_step(idx: int, _messages: list[Any]) -> AIMessage:
        if idx == 0:
            return AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "bg_job", "args": {"label": "seen_job"}}])
        if idx == 1:
            gates["seen_job"].set()
            await _wait_job_terminal(store, job_ids["seen_job"])
            return AIMessage(content="", tool_calls=[{"id": "tc-2", "name": "bg_job", "args": {"label": "unseen_job"}}])
        await asyncio.sleep(0.015)
        gates["unseen_job"].set()
        await _wait_job_terminal(store, job_ids["unseen_job"])
        return AIMessage(content="Finished turn with unseen_job finishing after prompt build.")

    _model, client, graph = compile_fn(_model_step)
    await graph.ainvoke({"messages": [HumanMessage(content="Run sequential bg jobs.", id="u-atk4")]}, CFG)

    async with store.database.read() as conn, conn.execute(
        "SELECT run_id, is_last FROM wake_outbox WHERE request_id = 'req-u-atk4'",
    ) as cur:
        flags = {r["run_id"]: r["is_last"] for r in await cur.fetchall()}
    assert flags == {job_ids["seen_job"]: 1, job_ids["unseen_job"]: 1}

    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"history": 1, "run": 1} and len(client.created) == 1
    sys_ev = client.created[0]["input"]["messages"][0]["additional_kwargs"]["system_event"]
    # L1-F4 / D-984: unseen sibling keeps waiting_background -> mode="continue"; seen stays history.
    assert (sys_ev["mode"], sys_ev["job_id"]) == ("continue", job_ids["unseen_job"])


@pytest.mark.asyncio
async def test_multi_job_same_segment_updated_block_downgrades_only_seen_when_is_last(env: Any) -> None:
    """Attack 4 (updated block with is_last=1): only job listed in structured ended map is history."""
    store, compile_fn, _gates, _job_ids, _ws, _tmp = env
    _model, client, _graph = compile_fn(lambda _i, _m: asyncio.sleep(0, result=AIMessage(content="ok")))
    now = time.time()
    seg_id = await _seed_done_segment(store, "req-multi-upd", "u-multi-upd", _iso_utc(now - 30), _iso_utc(now - 1))
    await _seed_completed_run(store, "bash-seen-a", "req-multi-upd", now - 15)
    await _seed_completed_run(store, "bash-unseen-b", "req-multi-upd", now - 4)

    client.manual_messages = [
        {"id": "u-multi-upd", "type": "human", "content": "run both"},
        _pc_msg("do-not-render-turn-ctx-0", now - 22, active=["bash-seen-a", "bash-unseen-b"], segment_id=seg_id,
                items=[{"kind": "background_jobs", "sha256": "h-both", "updated": True}], text="both"),
        {"id": "ai-0", "type": "ai", "content": "working", "tool_calls": [],
         "response_metadata": {"timing": {"started_at": now - 20, "ended_at": now - 19}}},
        _pc_msg("do-not-render-turn-ctx-1", now - 12, active=["bash-unseen-b"],
                ended={"bash-seen-a": "COMPLETED"}, segment_id=seg_id,
                items=[{"kind": "background_jobs", "sha256": "h-b", "updated": True}], text="only b"),
        {"id": "ai-1", "type": "ai", "content": "seen_a ended.", "tool_calls": [],
         "response_metadata": {"timing": {"started_at": now - 10, "ended_at": now - 8}}},
    ]

    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"history": 1, "run": 1} and len(client.created) == 1
    sys_ev = client.created[0]["input"]["messages"][0]["additional_kwargs"]["system_event"]
    assert (sys_ev["mode"], sys_ev["job_id"]) == ("report", "bash-unseen-b")


@pytest.mark.asyncio
async def test_earlier_cleared_turn_block_does_not_swallow_later_unseen_job(env: Any) -> None:
    """Earlier job cleared in segment does not swallow a later job that finished before entering any turn block."""
    store, compile_fn, gates, job_ids, _ws, _tmp = env

    async def _model(idx: int, _messages: list[Any]) -> AIMessage:
        if idx == 0:
            return AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "bg_job", "args": {"label": "early"}}])
        if idx == 1:
            gates["early"].set()
            await _wait_job_terminal(store, job_ids["early"])
            return AIMessage(content="", tool_calls=[
                {"id": "tc-2", "name": "bg_job", "args": {"label": "late"}},
                {"id": "tc-3", "name": "finish_bg", "args": {"label": "late"}},
            ])
        return AIMessage(content="Done after early cleared and late finished unseen.")

    _m, client, graph = compile_fn(_model)
    await graph.ainvoke({"messages": [HumanMessage(content="Early then unseen late.", id="u-p0-clr")]}, CFG)

    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"history": 1, "run": 1} and len(client.created) == 1
    sys_ev = client.created[0]["input"]["messages"][0]["additional_kwargs"]["system_event"]
    # L1-F4 / D-984: unseen later job keeps waiting_background -> mode="continue"; early stays history.
    assert (sys_ev["mode"], sys_ev["job_id"]) == ("continue", job_ids["late"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ai_msg",
    [
        {"id": "ai-part", "type": "ai", "content": "partial", "response_metadata": {"stopped_partial": True}},
        {"id": "ai-notime", "type": "ai", "content": "untimed", "response_metadata": {}},
        {"id": "ai-err", "type": "ai", "content": "err", "response_metadata": {"llm_error": "APIError", "timing": {}}},
    ],
)
async def test_untimed_or_stopped_partial_ai_after_ended_turn_block_opens_report(
    env: Any, ai_msg: dict[str, Any],
) -> None:
    """Only a real timed AIMessage counts; stopped_partial, untimed, or error AIMessages open report."""
    store, compile_fn, _gates, _job_ids, _ws, _tmp = env
    _model, client, _graph = compile_fn(lambda _i, _m: asyncio.sleep(0, result=AIMessage(content="ok")))
    now = time.time()
    seg_id = await _seed_done_segment(store, "req-untimed", "u-untimed", _iso_utc(now - 20), _iso_utc(now - 1))
    await _seed_completed_run(store, "bash-untimed", "req-untimed", now - 15)
    msg = dict(ai_msg)
    if "timing" in msg.get("response_metadata", {}):
        msg = {
            **msg,
            "response_metadata": {**msg["response_metadata"], "timing": {"started_at": now - 8, "ended_at": now - 7}},
        }

    client.manual_messages = [
        {"id": "u-untimed", "type": "human", "content": "go"},
        _pc_msg("do-not-render-turn-ctx-0", now - 18, active=["bash-untimed"], segment_id=seg_id,
                items=[{"kind": "background_jobs", "sha256": "a"}], text="- [bash] bash-untimed RUNNING"),
        _pc_msg("do-not-render-turn-ctx-u", now - 10, ended={"bash-untimed": "COMPLETED"}, segment_id=seg_id),
        msg,
    ]
    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"run": 1} and len(client.created) == 1
    assert client.created[0]["input"]["messages"][0]["additional_kwargs"]["system_event"]["mode"] == "report"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["pc_and_ai_in_next_seg", "ai_only_in_next_seg", "pc_in_prev_seg_fin_and_ai_in_next_seg", "pc_wrong_segment_id"],
)
async def test_cross_segment_turn_block_or_ai_never_swallows_wake(env: Any, case: str) -> None:
    """Turn block and timed AI must both belong to the finishing segment; cross-segment messages open report."""
    store, compile_fn, _gates, _job_ids, _ws, _tmp = env
    _model, client, _graph = compile_fn(lambda _i, _m: asyncio.sleep(0, result=AIMessage(content="ok")))
    now = time.time()
    seg1 = await _seed_done_segment(store, "req-cross", "u-cross", _iso_utc(now - 40), _iso_utc(now - 25))
    seg2 = await _seed_done_segment(
        store, "req-cross", "u-cross", _iso_utc(now - 20), _iso_utc(now - 2), create_request=False,
    )
    fin_ts = now - 15 if case == "pc_in_prev_seg_fin_and_ai_in_next_seg" else now - 35
    await _seed_completed_run(store, "bash-cross", "req-cross", fin_ts)

    if case == "pc_and_ai_in_next_seg":
        pc, ai_t = _pc_msg("pc-s2", now - 15, ended={"bash-cross": "COMPLETED"}, segment_id=seg2), now - 10
    elif case in ("ai_only_in_next_seg", "pc_in_prev_seg_fin_and_ai_in_next_seg"):
        pc, ai_t = _pc_msg("pc-s1", now - 30, ended={"bash-cross": "COMPLETED"}, segment_id=seg1), now - 10
    else:
        pc, ai_t = _pc_msg("pc-wrong", now - 30, ended={"bash-cross": "COMPLETED"}, segment_id=seg2), now - 28

    client.manual_messages = [
        {"id": "u-cross", "type": "human", "content": "go"},
        _pc_msg("pc-active", now - 38, active=["bash-cross"], segment_id=seg1,
                items=[{"kind": "background_jobs", "sha256": "a"}], text="- [bash] bash-cross RUNNING"),
        pc,
        {"id": "ai-cross", "type": "ai", "content": "done", "tool_calls": [],
         "response_metadata": {"timing": {"started_at": ai_t, "ended_at": ai_t + 1}}},
    ]
    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"run": 1} and len(client.created) == 1
    assert client.created[0]["input"]["messages"][0]["additional_kwargs"]["system_event"]["mode"] == "report"


@pytest.mark.asyncio
async def test_legacy_platform_context_without_structured_fields_opens_report(env: Any) -> None:
    """Legacy platform_context messages missing structured background_jobs/ts fields open report."""
    store, compile_fn, _gates, _job_ids, _ws, _tmp = env
    _model, client, _graph = compile_fn(lambda _i, _m: asyncio.sleep(0, result=AIMessage(content="ok")))
    now = time.time()
    await _seed_done_segment(store, "req-legacy", "u-legacy", _iso_utc(now - 20), _iso_utc(now - 1))
    await _seed_completed_run(store, "bash-legacy", "req-legacy", now - 15)

    client.manual_messages = [
        {"id": "u-legacy", "type": "human", "content": "go"},
        {
            "id": "do-not-render-turn-ctx-old", "type": "human",
            "content": [{"type": "text", "text": "## [更新] 后台作业\n- bash-legacy COMPLETED"}],
            "additional_kwargs": {"platform_context": {
                "v": 1, "items": [{"kind": "background_jobs", "sha256": "", "cleared": True}],
            }},
        },
        {"id": "ai-legacy", "type": "ai", "content": "done", "tool_calls": [],
         "response_metadata": {"timing": {"started_at": now - 5, "ended_at": now - 4}}},
    ]
    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"run": 1} and len(client.created) == 1
    assert client.created[0]["input"]["messages"][0]["additional_kwargs"]["system_event"]["mode"] == "report"


@pytest.mark.asyncio
async def test_backend_restart_redelivery_preserves_structured_seen_visibility(env: Any) -> None:
    """After backend restart, persisted checkpoint metadata and SQLite segments still deliver history only."""
    store, compile_fn, gates, job_ids, ws, tmp_path = env
    cp_path = str(tmp_path / "checkpoints.sqlite")

    async def _model_step(idx: int, _messages: list[Any]) -> AIMessage:
        if idx == 0:
            return AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "bg_job", "args": {"label": "alpha"}}])
        if idx == 1:
            gates["alpha"].set()
            await _wait_job_terminal(store, job_ids["alpha"])
            return AIMessage(content="", tool_calls=[{"id": "tc-2", "name": "tool_echo", "args": {"payload": "ok"}}])
        return AIMessage(content="Handled before restart.")

    async with AsyncSqliteSaver.from_conn_string(cp_path) as saver1:
        _m, _c, graph1 = compile_fn(_model_step, checkpointer=saver1)
        await graph1.ainvoke({"messages": [HumanMessage(content="Run alpha.", id="u-rst")]}, CFG)

    # Simulate full backend restart: tear down in-memory stores and turn_block snapshot.
    await run_wake.shutdown()
    await state_db.aclose_stores()
    state_db.get_job_store.cache_clear()
    turn_block.set_background_jobs_snapshot(None, None)

    reopened_store = state_db.get_job_store()
    await ensure_open(reopened_store.database)
    async with AsyncSqliteSaver.from_conn_string(cp_path) as saver2:
        reopened_graph = compile_agent_graph(
            build_agent_graph(
                _ScriptedModel(lambda _i, _m: asyncio.sleep(0, result=AIMessage(content="unused"))),
                _build_test_tools(reopened_store, gates, job_ids),
                _make_adapter(reopened_store, ws),
            ),
            checkpointer=saver2,
            database=reopened_store.database,
        )
        reopened_client = _GraphClient(reopened_graph)
        res = await wake_delivery.deliver_pending(
            reopened_store.database, client=reopened_client, get_store=lambda: reopened_store, thread_id=TID,
        )
    assert res == {"history": 1} and reopened_client.created == [] and len(reopened_client.updates) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("event_name", ["needs_decision", "interrupted"])
async def test_non_final_events_remain_run_even_when_segment_cleared_bg_jobs(env: Any, event_name: str) -> None:
    """Invariant: needs_decision, interrupted, and goal_* events are never downgraded by seen_in_segment."""
    store, compile_fn, _gates, _job_ids, _ws, _tmp = env
    _model, client, _graph = compile_fn(lambda _i, _m: asyncio.sleep(0, result=AIMessage(content="ok")))
    now = time.time()
    seg_id = await _seed_done_segment(
        store, f"req-{event_name}", f"u-{event_name}", _iso_utc(now - 20), _iso_utc(now - 1),
    )
    run_id = f"wf-{event_name}"
    await store.create_job_run(
        run_id=run_id, kind="workflow", thread_id=TID, request_id=f"req-{event_name}",
        options={"notify": 1, "panel": "bottom-up", "job_group_id": f"grp-{run_id}"},
    )
    async with store.database.write() as tx:
        target_state = "NEEDS_DECISION" if event_name == "needs_decision" else "INTERRUPTED"
        await tx.execute(
            "UPDATE runs SET state = ?, finished_at = ? WHERE run_id = ?",
            (target_state, _iso_utc(now - 10), run_id),
        )
        await wake_outbox.enqueue(
            tx, notice_id=f"{run_id}-a1-{event_name}", thread_id=TID, event=event_name,
            request_id=f"req-{event_name}", run_id=run_id,
            facts_json=json.dumps({"event": event_name, "job_id": run_id, "status": target_state}),
        )

    client.manual_messages = [
        _pc_msg("do-not-render-turn-ctx-1", now - 8, ended={run_id: target_state}, segment_id=seg_id),
        {"id": "ai-after", "type": "ai", "content": "Done.", "tool_calls": [],
         "response_metadata": {"timing": {"started_at": now - 5, "ended_at": now - 3}}},
    ]
    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"run": 1} and len(client.created) == 1


@pytest.mark.parametrize(
    ("event_name", "goal_status", "req_state", "seen", "expected"),
    [
        ("final", None, "done", True, ("history", "report", False)),
        ("final", "active", "done", True, ("history", "report", False)),
        ("final", None, "done", False, ("run", "report", False)),
        ("needs_decision", None, "done", True, ("run", "report", False)),
        ("interrupted", None, "done", True, ("run", "report", False)),
        ("goal_continue", "active", "done", True, ("run", "continue", False)),
        ("goal_closing", "complete", "done", True, ("run", "report", False)),
    ],
)
def test_plan_wake_seen_in_segment_only_downgrades_final(
    event_name: str, goal_status: str | None, req_state: str, seen: bool, expected: tuple[str, str, bool],
) -> None:
    """Direct plan_wake check: seen_in_segment only downgrades final events."""
    goal = {"status": goal_status} if goal_status is not None else None
    plan = wake.plan_wake(
        {"event": event_name, "is_last": True},
        {"request_id": "req-1", "state": req_state},
        "req-1", goal, attempt_advanced=False, seen_in_segment=seen,
    )
    assert plan == wake.WakePlan(deliver=expected[0], mode=expected[1], objective=expected[2])


def test_job_seen_in_segment_guards_waiting_terminal_state_and_manifest_rejected() -> None:
    """Verify waiting_run_ids_json, terminal-state equality, kind exclusion, and ToolMessage rejection."""
    now = time.time()
    seg = {"run_id": "seg-1", "request_id": "req-u", "started_at": _iso_utc(now - 30),
           "ended_at": _iso_utc(now - 1), "waiting_run_ids_json": "[]"}
    req = {"request_id": "req-u"}
    run_row = {"run_id": "wf-1", "job_group_id": "grp-1", "request_id": "req-u", "kind": "workflow",
               "state": "COMPLETED", "finished_at": _iso_utc(now - 15)}
    ai_timed = {"id": "ai-1", "type": "ai", "content": "ok",
                "response_metadata": {"timing": {"started_at": now - 5, "ended_at": now - 4}}}
    pc_ok = _pc_msg("pc-ok", now - 10, ended={"wf-1": "COMPLETED"}, segment_id="seg-1")

    assert wake.job_seen_in_segment("final", run_row, req, [seg], [pc_ok, ai_timed]) is True
    assert wake.job_seen_in_segment("final", run_row, req, [{**seg, "waiting_run_ids_json": '["wf-1"]'}],
                                    [pc_ok, ai_timed]) is False
    assert wake.job_seen_in_segment("final", {**run_row, "state": "FAILED"}, req, [seg], [pc_ok, ai_timed]) is False
    assert wake.job_seen_in_segment("final", {**run_row, "kind": "autosearch"}, req, [seg], [pc_ok, ai_timed]) is False

    manifest = json.dumps({"job_group_id": "grp-1", "finished_at": _iso_utc(now - 15),
                           "steps": [{"step_id": "s1", "status": "COMPLETED"}]})
    assert wake.job_seen_in_segment(
        "final", run_row, req, [seg], [{"id": "t-1", "type": "tool", "name": "bash", "content": manifest}, ai_timed],
    ) is False


@pytest.mark.asyncio
async def test_system_event_stops_timed_ai_scan_even_within_rounding_slack(env: Any) -> None:
    """A system_event wake boundary stops _timed_ai_after even within the 0.5ms timing slack."""
    store, compile_fn, _gates, _job_ids, _ws, _tmp = env
    _model, client, _graph = compile_fn(lambda _i, _m: asyncio.sleep(0, result=AIMessage(content="ok")))
    now = time.time()
    seg1 = await _seed_done_segment(store, "req-sysev", "u-sysev", _iso_utc(now - 20), _iso_utc(now - 1))
    await _seed_done_segment(
        store, "req-sysev", "u-sysev", _iso_utc(now - 1), _iso_utc(now - 0.5), create_request=False,
    )
    await _seed_completed_run(store, "bash-sysev", "req-sysev", now - 10)
    client.manual_messages = [
        {"id": "u-sysev", "type": "human", "content": "go"},
        _pc_msg("pc-sysev", now - 1 - 0.0002, ended={"bash-sysev": "COMPLETED"}, segment_id=seg1),
        {
            "id": "do-not-render-run-wake-other", "type": "human", "content": "other notice",
            "additional_kwargs": {"system_event": {
                "v": 1, "kind": "run_wake", "request_id": "req-sysev", "mode": "report", "job_id": "other",
            }},
        },
        {"id": "ai-seg2", "type": "ai", "content": "next seg", "tool_calls": [],
         "response_metadata": {"timing": {"started_at": now - 1 + 0.0001, "ended_at": now - 1 + 0.0002}}},
    ]

    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"run": 1} and len(client.created) == 1
    assert client.created[0]["input"]["messages"][0]["additional_kwargs"]["system_event"]["mode"] == "report"


@pytest.mark.asyncio
@pytest.mark.parametrize("ended_extra", [{}, {"ended_at": None}, {"ended_at": "123.4"}, {"ended_at": True}])
async def test_missing_or_non_numeric_timing_ended_at_opens_report(env: Any, ended_extra: dict[str, Any]) -> None:
    """An AIMessage without numeric timing.ended_at does not count as a post-block model call."""
    store, compile_fn, _gates, _job_ids, _ws, _tmp = env
    _model, client, _graph = compile_fn(lambda _i, _m: asyncio.sleep(0, result=AIMessage(content="ok")))
    now = time.time()
    seg_id = await _seed_done_segment(store, "req-bad-end", "u-bad-end", _iso_utc(now - 20), _iso_utc(now - 1))
    await _seed_completed_run(store, "bash-bad-end", "req-bad-end", now - 15)
    client.manual_messages = [
        {"id": "u-bad-end", "type": "human", "content": "go"},
        _pc_msg("pc-bad-end", now - 10, ended={"bash-bad-end": "COMPLETED"}, segment_id=seg_id),
        {"id": "ai-bad-end", "type": "ai", "content": "ok", "tool_calls": [],
         "response_metadata": {"timing": {"started_at": now - 8, **ended_extra}}},
    ]

    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"run": 1} and len(client.created) == 1
    assert client.created[0]["input"]["messages"][0]["additional_kwargs"]["system_event"]["mode"] == "report"


@pytest.mark.asyncio
@pytest.mark.parametrize("msg_seg_id", [None, ""])
async def test_missing_segment_id_in_background_jobs_meta_opens_report(env: Any, msg_seg_id: str | None) -> None:
    """Turn blocks missing background_jobs.segment_id cannot satisfy same-segment visibility."""
    store, compile_fn, _gates, _job_ids, _ws, _tmp = env
    _model, client, _graph = compile_fn(lambda _i, _m: asyncio.sleep(0, result=AIMessage(content="ok")))
    now = time.time()
    await _seed_done_segment(store, "req-noseg", "u-noseg", _iso_utc(now - 20), _iso_utc(now - 1))
    await _seed_completed_run(store, "bash-noseg", "req-noseg", now - 15)
    pc = _pc_msg("pc-noseg", now - 10, ended={"bash-noseg": "COMPLETED"}, segment_id=msg_seg_id)
    ai = {"id": "ai-noseg", "type": "ai", "content": "ok", "tool_calls": [],
          "response_metadata": {"timing": {"started_at": now - 8, "ended_at": now - 7}}}
    client.manual_messages = [{"id": "u-noseg", "type": "human", "content": "go"}, pc, ai]

    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"run": 1} and len(client.created) == 1
    assert client.created[0]["input"]["messages"][0]["additional_kwargs"]["system_event"]["mode"] == "report"
    assert wake.job_seen_in_segment(
        "final",
        {"run_id": "bash-noseg", "request_id": "req-noseg", "kind": "bash",
         "state": "COMPLETED", "finished_at": _iso_utc(now - 15)},
        {"request_id": "req-noseg"},
        [{"run_id": "", "request_id": "req-noseg", "started_at": _iso_utc(now - 20),
          "ended_at": _iso_utc(now - 1), "waiting_run_ids_json": "[]"}],
        [_pc_msg("pc-with-seg", now - 10, ended={"bash-noseg": "COMPLETED"}, segment_id="seg-x"), ai],
    ) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("seg_exit", ["error", "stopped"])
async def test_segment_aborted_after_tool_calls_opens_report(env: Any, seg_exit: str) -> None:
    """Segments ending in error or stopped after a tool call do not count as seen."""
    store, compile_fn, _gates, _job_ids, _ws, _tmp = env
    _model, client, _graph = compile_fn(lambda _i, _m: asyncio.sleep(0, result=AIMessage(content="ok")))
    now = time.time()
    seg_id = await _seed_done_segment(
        store, "req-abort", "u-abort", _iso_utc(now - 30), _iso_utc(now - 1),
        exit_status=seg_exit, req_state=seg_exit,
    )
    await _seed_completed_run(store, "bash-abort", "req-abort", now - 25)
    end_meta = {"stopped_partial": True} if seg_exit == "stopped" else {"llm_error": "APIError"}
    client.manual_messages = [
        {"id": "u-abort", "type": "human", "content": "go"},
        _pc_msg("pc-abort", now - 20, ended={"bash-abort": "COMPLETED"}, segment_id=seg_id),
        {"id": "ai-tool", "type": "ai", "content": "",
         "tool_calls": [{"id": "tc-1", "name": "tool_echo", "args": {"payload": "x"}}],
         "response_metadata": {"timing": {"started_at": now - 18, "ended_at": now - 17}}},
        {"id": "t-1", "type": "tool", "name": "tool_echo", "tool_call_id": "tc-1", "content": "x"},
        {"id": "ai-end", "type": "ai", "content": "aborted", "response_metadata": end_meta},
    ]

    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"run": 1} and len(client.created) == 1
    assert client.created[0]["input"]["messages"][0]["additional_kwargs"]["system_event"]["mode"] == "report"


@pytest.mark.asyncio
async def test_graph_segment_error_after_tool_call_opens_report(env: Any) -> None:
    """End-to-end: segment sees completed job, executes a tool call, then crashes -> wake opens report."""
    store, compile_fn, gates, job_ids, _ws, _tmp = env
    seen_metas: list[list[dict[str, Any]]] = []

    async def _model_step(idx: int, messages: list[Any]) -> AIMessage:
        seen_metas.append(_pc_bg_metas(messages))
        if idx == 0:
            return AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "bg_job", "args": {"label": "alpha"}}])
        if idx == 1:
            gates["alpha"].set()
            await _wait_job_terminal(store, job_ids["alpha"])
            return AIMessage(
                content="", tool_calls=[{"id": "tc-2", "name": "tool_echo", "args": {"payload": "before-pc"}}],
            )
        if idx == 2:
            return AIMessage(
                content="", tool_calls=[{"id": "tc-3", "name": "tool_echo", "args": {"payload": "after-seen"}}],
            )
        raise RuntimeError("boom after tool call")

    _model, client, graph = compile_fn(_model_step)
    with pytest.raises(RuntimeError, match="boom after tool call"):
        await graph.ainvoke({"messages": [HumanMessage(content="Run alpha and crash.", id="u-err-e2e")]}, CFG)

    assert seen_metas[2][-1]["ended"] == {job_ids["alpha"]: "COMPLETED"}
    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"run": 1} and len(client.created) == 1
    sys_ev = client.created[0]["input"]["messages"][0]["additional_kwargs"]["system_event"]
    assert (sys_ev["mode"], sys_ev["job_id"]) == ("report", job_ids["alpha"])


@pytest.mark.parametrize("exit_code", ["RECURSION_LIMIT", "STEP_BUDGET"])
def test_limit_exit_segment_never_marks_job_seen(exit_code: str) -> None:
    """Segments aborted by recursion or limit exits never count as having seen the job."""
    now = time.time()
    seg = {
        "run_id": "seg-limit", "request_id": "req-limit", "started_at": _iso_utc(now - 30),
        "ended_at": _iso_utc(now - 1), "exit": "limit", "exit_code": exit_code, "waiting_run_ids_json": "[]",
    }
    run_row = {"run_id": "bash-limit", "request_id": "req-limit", "kind": "bash",
               "state": "COMPLETED", "finished_at": _iso_utc(now - 15)}
    pc = _pc_msg("pc-limit", now - 10, ended={"bash-limit": "COMPLETED"}, segment_id="seg-limit")
    ai = {"id": "ai-limit", "type": "ai", "content": "", "tool_calls": [{"id": "tc-1", "name": "tool_echo"}],
          "response_metadata": {"timing": {"started_at": now - 8, "ended_at": now - 7}}}
    assert wake.job_seen_in_segment("final", run_row, {"request_id": "req-limit"}, [seg], [pc, ai]) is False


@pytest.mark.asyncio
async def test_graph_segment_recursion_limit_after_tool_call_opens_report(
    env: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end: segment sees completed job, executes a tool call, hits GraphRecursionError -> wake opens report."""
    store, compile_fn, gates, job_ids, _ws, _tmp = env
    monkeypatch.setenv("STUDIO_RECURSION_LIMIT", "13")
    monkeypatch.setattr(reason_steps, "_step_budget_brake", lambda _cfg: None)
    seen_metas: list[list[dict[str, Any]]] = []

    async def _model_step(idx: int, messages: list[Any]) -> AIMessage:
        seen_metas.append(_pc_bg_metas(messages))
        if idx == 0:
            return AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "bg_job", "args": {"label": "alpha"}}])
        if idx == 1:
            gates["alpha"].set()
            await _wait_job_terminal(store, job_ids["alpha"])
            return AIMessage(
                content="", tool_calls=[{"id": "tc-2", "name": "tool_echo", "args": {"payload": "before-pc"}}],
            )
        if idx == 2:
            return AIMessage(
                content="", tool_calls=[{"id": "tc-3", "name": "tool_echo", "args": {"payload": "after-seen"}}],
            )
        raise AssertionError(f"Expected GraphRecursionError before model step {idx}")

    _model, client, graph = compile_fn(_model_step)
    with pytest.raises(GraphRecursionError):
        await graph.ainvoke({"messages": [HumanMessage(content="Run alpha and hit limit.", id="u-lim-e2e")]}, CFG)

    assert seen_metas[2][-1]["ended"] == {job_ids["alpha"]: "COMPLETED"}
    async with store.database.read() as conn:
        segs = await agent_segments.for_request(conn, "req-u-lim-e2e")
    assert len(segs) == 1 and (segs[0]["exit"], segs[0]["exit_code"]) == ("limit", "RECURSION_LIMIT")
    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"run": 1} and len(client.created) == 1
    sys_ev = client.created[0]["input"]["messages"][0]["additional_kwargs"]["system_event"]
    assert (sys_ev["mode"], sys_ev["job_id"]) == ("report", job_ids["alpha"])
