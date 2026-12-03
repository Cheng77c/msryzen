"""Regression tests for L1-F4: unseen terminal background jobs keep waiting_background at finalize."""
from __future__ import annotations

import asyncio
import json
import sys
import time
from collections.abc import Awaitable, Callable, Sequence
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

from tests.helpers.state import seed_thread, state_env
from topdown_agent.agent import graph as agent_graph
from topdown_agent.agent import hooks, permissions, run_wake, turn_block, wake, wake_delivery
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.request_scope import compile_agent_graph
from topdown_agent.db.bootstrap import ensure_open
from topdown_agent.repos import agent_requests, agent_segments, wake_outbox
from topdown_agent.runtime import background as bg
from topdown_agent.runtime import run_table, state_db
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore

TID = "66666666-6666-6666-6666-666666666666"
CFG: dict[str, Any] = {"configurable": {"thread_id": TID, "ui_lang": "en"}}


def _iso_utc(epoch_s: float) -> str:
    return datetime.fromtimestamp(epoch_s, tz=UTC).isoformat().replace("+00:00", "Z")


def _serialize_msg(msg: Any) -> dict[str, Any]:
    if isinstance(msg, dict):
        return dict(msg)
    return {
        "id": getattr(msg, "id", None),
        "type": getattr(msg, "type", None),
        "name": getattr(msg, "name", None),
        "content": getattr(msg, "content", ""),
        "additional_kwargs": dict(getattr(msg, "additional_kwargs", None) or {}),
        "response_metadata": dict(getattr(msg, "response_metadata", None) or {}),
        "tool_calls": list(getattr(msg, "tool_calls", None) or []),
    }


class _GraphClient:
    """Fake LangGraph SDK client backed by checkpoint state or manual messages."""

    def __init__(self, graph: Any) -> None:
        self.graph = graph
        self.created: list[dict[str, Any]] = []
        self.updates: list[dict[str, Any]] = []
        self.manual_messages: list[dict[str, Any]] | None = None
        parent = self

        class _Runs:
            async def list(self, _thread_id: str, limit: int = 20) -> list[dict[str, Any]]:
                del limit
                return []

            async def create(self, thread_id: str, assistant_id: str, **kw: Any) -> dict[str, Any]:
                parent.created.append({"thread_id": thread_id, "assistant_id": assistant_id, **kw})
                return {"run_id": f"wake-{len(parent.created)}", "status": "success"}

        class _Threads:
            async def get(self, _thread_id: str) -> dict[str, Any]:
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
    """Async chat model running scripted steps and capturing prompt snapshots."""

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


async def _wait_job_terminal(store: Any, run_id: str) -> dict[str, Any]:
    async def _done() -> bool:
        row = await store.get_run(run_id=run_id)
        return row is not None and row["state"] in run_table.FINAL_STATES

    await _wait_until(_done)
    row = await store.get_run(run_id=run_id)
    assert row is not None
    return row


def _build_test_tools(store: Any, gates: dict[str, asyncio.Event], job_ids: dict[str, str]) -> list[Any]:
    @tool("bg_job")
    async def bg_job(label: str, config: RunnableConfig) -> str:
        """Start a gate-controlled background bash job."""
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

    @tool("finish_bg")
    async def finish_bg(label: str) -> str:
        """Release a background job gate and wait for its terminal DB state."""
        gates[label].set()
        row = await _wait_job_terminal(store, job_ids[label])
        return json.dumps({"run_id": row["run_id"], "state": row["state"]})

    @tool("tool_echo")
    async def tool_echo(payload: str) -> str:
        """Return caller-supplied payload text."""
        return payload

    return [bg_job, finish_bg, tool_echo]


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
    """Set up an isolated DB, workspace, graph compiler, and fake SDK client."""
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
        handler: Callable[[int, list[Any]], Awaitable[AIMessage]],
        checkpointer: Any = None,
        *,
        extra_tools: Sequence[Any] = (),
    ) -> tuple[_ScriptedModel, _GraphClient, Any]:
        model = _ScriptedModel(handler)
        graph = compile_agent_graph(
            build_agent_graph(model, [*tools, *extra_tools], adapter),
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


async def _load_req_and_segs(store: Any, request_id: str) -> tuple[Any, list[Any]]:
    async with store.database.read() as conn:
        req = await agent_requests.get(conn, request_id)
        segs = await agent_segments.for_request(conn, request_id)
    return req, segs


def _assert_wake_continue(client: _GraphClient, expected_job_id: str) -> None:
    assert len(client.created) == 1
    msg = client.created[0]["input"]["messages"][0]
    sys_ev = msg["additional_kwargs"]["system_event"]
    assert (sys_ev["mode"], sys_ev["job_id"]) == ("continue", expected_job_id)
    assert "<objective>" in msg["content"]


@pytest.mark.asyncio
async def test_l2_r3_race_job_finishes_during_final_reply_waits_and_wakes_continue(env: Any) -> None:
    """Attack 1: job completes while final reply is generated -> WAITING_BACKGROUND and mode=continue."""
    store, compile_fn, gates, job_ids, _ws, _tmp = env

    async def _model_step(idx: int, _messages: list[Any]) -> AIMessage:
        if idx == 0:
            return AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "bg_job", "args": {"label": "r3"}}])
        await asyncio.sleep(0.02)
        gates["r3"].set()
        await _wait_job_terminal(store, job_ids["r3"])
        return AIMessage(content="The background job is running; report will follow once complete.")

    model, client, graph = compile_fn(_model_step)
    await graph.ainvoke({"messages": [HumanMessage(content="Run joint experiment and write report.", id="u-r3")]}, CFG)

    assert len(model.calls) == 2
    req, segs = await _load_req_and_segs(store, "req-u-r3")
    assert req is not None and req["state"] == "waiting_background"
    assert len(segs) == 1 and segs[0]["exit"] == "waiting_background"
    assert json.loads(segs[0]["waiting_run_ids_json"]) == [job_ids["r3"]]

    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"run": 1}
    _assert_wake_continue(client, job_ids["r3"])


@pytest.mark.asyncio
async def test_same_batch_finish_before_final_model_without_ended_block_waits_continue(env: Any) -> None:
    """Attack 1 (missing structured ended record): finish inside final tool batch -> mode=continue."""
    store, compile_fn, _gates, job_ids, _ws, _tmp = env

    async def _model_step(idx: int, _messages: list[Any]) -> AIMessage:
        if idx == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "tc-1", "name": "bg_job", "args": {"label": "fast"}},
                    {"id": "tc-2", "name": "finish_bg", "args": {"label": "fast"}},
                ],
            )
        return AIMessage(content="Launched the fast task.")

    _model, client, graph = compile_fn(_model_step)
    await graph.ainvoke({"messages": [HumanMessage(content="Run fast job and continue.", id="u-batch")]}, CFG)

    req, segs = await _load_req_and_segs(store, "req-u-batch")
    assert req is not None and req["state"] == "waiting_background"
    assert len(segs) == 1 and segs[0]["exit"] == "waiting_background"
    assert json.loads(segs[0]["waiting_run_ids_json"]) == [job_ids["fast"]]

    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"run": 1}
    _assert_wake_continue(client, job_ids["fast"])


@pytest.mark.asyncio
async def test_seen_in_segment_completed_job_keeps_reply_done_and_delivers_history(env: Any) -> None:
    """Attack 2: L1-F3 seen terminal job exits REPLY_DONE and delivers history only."""
    store, compile_fn, gates, job_ids, _ws, _tmp = env

    async def _model_step(idx: int, _messages: list[Any]) -> AIMessage:
        if idx == 0:
            return AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "bg_job", "args": {"label": "seen"}}])
        if idx == 1:
            gates["seen"].set()
            await _wait_job_terminal(store, job_ids["seen"])
            return AIMessage(content="", tool_calls=[{"id": "tc-2", "name": "tool_echo", "args": {"payload": "ok"}}])
        return AIMessage(content="Observed completion cleanly.")

    _model, client, graph = compile_fn(_model_step)
    await graph.ainvoke({"messages": [HumanMessage(content="Run seen job.", id="u-seen")]}, CFG)

    req, segs = await _load_req_and_segs(store, "req-u-seen")
    assert req is not None and req["state"] == "done"
    assert len(segs) == 1 and segs[0]["exit"] == "reply_done"
    assert json.loads(segs[0]["waiting_run_ids_json"]) == []

    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"history": 1} and client.created == [] and len(client.updates) == 1


@pytest.mark.asyncio
async def test_post_segment_completion_preserves_waiting_and_done_rules(env: Any) -> None:
    """Attack 3: job still in flight at finalize opens continue; post-done completion keeps report."""
    store, compile_fn, gates, job_ids, _ws, _tmp = env

    async def _model_step(idx: int, _messages: list[Any]) -> AIMessage:
        if idx == 0:
            return AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "bg_job", "args": {"label": "live"}}])
        return AIMessage(content="Waiting for live job.")

    _model, client, graph = compile_fn(_model_step)
    await graph.ainvoke({"messages": [HumanMessage(content="Start live job.", id="u-live")]}, CFG)

    req, segs = await _load_req_and_segs(store, "req-u-live")
    assert req is not None and req["state"] == "waiting_background"
    assert segs[0]["exit"] == "waiting_background"
    assert json.loads(segs[0]["waiting_run_ids_json"]) == [job_ids["live"]]

    gates["live"].set()
    await _wait_job_terminal(store, job_ids["live"])
    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"run": 1}
    _assert_wake_continue(client, job_ids["live"])

    now = time.time()
    async with store.database.write() as tx:
        await agent_requests.insert(tx, {
            "request_id": "req-post-done", "thread_id": TID, "state": "done",
            "opened_by": "user", "user_message_id": "u-post-done",
        })
        await agent_segments.insert(tx, {
            "run_id": f"lg-{uuid4().hex}", "request_id": "req-post-done", "thread_id": TID,
            "segment_kind": "user", "segment_mode": "continue",
            "started_at": _iso_utc(now - 10), "ended_at": _iso_utc(now - 5),
            "duration_ms": 1000, "exit": "reply_done", "app_version": "test",
        })
    await store.create_job_run(
        run_id="bash-post-done", kind="bash", thread_id=TID, request_id="req-post-done",
        options={"notify": 1, "backgrounded_at": _iso_utc(now - 8)},
    )
    await store.finish_run("bash-post-done", aggregate_status="COMPLETED")
    client.manual_messages = [{"id": "u-post-done", "type": "human", "content": "hi"}]
    res2 = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res2 == {"run": 1}
    assert client.created[1]["input"]["messages"][0]["additional_kwargs"]["system_event"]["mode"] == "report"


@pytest.mark.asyncio
async def test_partial_visibility_two_jobs_only_unseen_holds_waiting_background(env: Any) -> None:
    """Attack 4: one seen and one unseen job -> only unseen enters waiting_run_ids and opens continue."""
    store, compile_fn, gates, job_ids, _ws, _tmp = env

    async def _model_step(idx: int, _messages: list[Any]) -> AIMessage:
        if idx == 0:
            return AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "bg_job", "args": {"label": "seen_j"}}])
        if idx == 1:
            gates["seen_j"].set()
            await _wait_job_terminal(store, job_ids["seen_j"])
            return AIMessage(content="", tool_calls=[{"id": "tc-2", "name": "bg_job", "args": {"label": "unseen_j"}}])
        await asyncio.sleep(0.02)
        gates["unseen_j"].set()
        await _wait_job_terminal(store, job_ids["unseen_j"])
        return AIMessage(content="Waiting on unseen_j.")

    _model, client, graph = compile_fn(_model_step)
    await graph.ainvoke({"messages": [HumanMessage(content="Run both and finish remaining.", id="u-two")]}, CFG)

    req, segs = await _load_req_and_segs(store, "req-u-two")
    assert req is not None and req["state"] == "waiting_background"
    assert len(segs) == 1 and segs[0]["exit"] == "waiting_background"
    assert json.loads(segs[0]["waiting_run_ids_json"]) == [job_ids["unseen_j"]]

    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"history": 1, "run": 1}
    _assert_wake_continue(client, job_ids["unseen_j"])


@pytest.mark.asyncio
async def test_no_jobs_and_other_request_unseen_job_exit_reply_done(env: Any) -> None:
    """Attack 5: other request's unseen completed job never forces current request into WAITING_BACKGROUND."""
    store, compile_fn, _gates, _job_ids, _ws, _tmp = env
    now = time.time()
    async with store.database.write() as tx:
        await agent_requests.insert(tx, {
            "request_id": "req-other", "thread_id": TID, "state": "done",
            "opened_by": "user", "user_message_id": "u-other",
        })
    await store.create_job_run(
        run_id="bash-other", kind="bash", thread_id=TID, request_id="req-other",
        options={"notify": 1, "backgrounded_at": _iso_utc(now - 5)},
    )
    async with store.database.write() as tx:
        await tx.execute(
            "UPDATE runs SET state = 'COMPLETED', finished_at = ? WHERE run_id = ?",
            (_iso_utc(now), "bash-other"),
        )
        await wake_outbox.enqueue(
            tx, notice_id="bash-other-a1-final", thread_id=TID, event="final",
            request_id="req-other", run_id="bash-other",
            facts_json=json.dumps({"event": "final", "job_id": "bash-other", "status": "COMPLETED"}),
        )

    _model, _client, graph = compile_fn(lambda _i, _m: asyncio.sleep(0, result=AIMessage(content="Plain reply.")))
    await graph.ainvoke({"messages": [HumanMessage(content="Simple question.", id="u-plain")]}, CFG)

    req, segs = await _load_req_and_segs(store, "req-u-plain")
    assert req is not None and req["state"] == "done"
    assert len(segs) == 1 and segs[0]["exit"] == "reply_done"
    assert json.loads(segs[0]["waiting_run_ids_json"]) == []


@pytest.mark.asyncio
async def test_backend_restart_after_unseen_finish_redelivers_continue(env: Any) -> None:
    """Attack 6: backend restart preserves WAITING_BACKGROUND + waiting_run_ids and delivers continue."""
    store, compile_fn, gates, job_ids, ws, tmp_path = env
    cp_path = str(tmp_path / "checkpoints.sqlite")

    async def _model_step(idx: int, _messages: list[Any]) -> AIMessage:
        if idx == 0:
            return AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "bg_job", "args": {"label": "rst"}}])
        await asyncio.sleep(0.02)
        gates["rst"].set()
        await _wait_job_terminal(store, job_ids["rst"])
        return AIMessage(content="Reply finished right as job ended.")

    async with AsyncSqliteSaver.from_conn_string(cp_path) as saver1:
        _m, _c, graph1 = compile_fn(_model_step, checkpointer=saver1)
        await graph1.ainvoke({"messages": [HumanMessage(content="Run job across restart.", id="u-rst")]}, CFG)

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
    assert res == {"run": 1}
    _assert_wake_continue(reopened_client, job_ids["rst"])


@pytest.mark.asyncio
async def test_concurrent_unseen_pair_holds_only_is_last_and_avoids_deadlock(env: Any) -> None:
    """Only is_last=1 unseen jobs keep WAITING_BACKGROUND so is_last=0 history notices never deadlock."""
    store, compile_fn, gates, job_ids, _ws, _tmp = env

    async def _model_step(idx: int, _messages: list[Any]) -> AIMessage:
        if idx == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "tc-1", "name": "bg_job", "args": {"label": "first"}},
                    {"id": "tc-2", "name": "bg_job", "args": {"label": "second"}},
                ],
            )
        await asyncio.sleep(0.02)
        gates["first"].set()
        await _wait_job_terminal(store, job_ids["first"])
        gates["second"].set()
        await _wait_job_terminal(store, job_ids["second"])
        return AIMessage(content="Both jobs are running in background.")

    _model, client, graph = compile_fn(_model_step)
    await graph.ainvoke({"messages": [HumanMessage(content="Run two jobs concurrently.", id="u-conc")]}, CFG)

    req, segs = await _load_req_and_segs(store, "req-u-conc")
    assert req is not None and req["state"] == "waiting_background"
    assert json.loads(segs[0]["waiting_run_ids_json"]) == [job_ids["second"]]

    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"history": 1, "run": 1}
    _assert_wake_continue(client, job_ids["second"])


@pytest.mark.asyncio
async def test_prior_segment_seen_job_with_undelivered_wake_does_not_retrigger_wait(env: Any) -> None:
    """Prior-segment seen job whose notice is still pending does not lock a follow-up wake segment."""
    store, compile_fn, gates, job_ids, _ws, _tmp = env
    cp_path_saver = MemorySaver()

    async def _seg1_step(idx: int, _messages: list[Any]) -> AIMessage:
        if idx == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "tc-1", "name": "bg_job", "args": {"label": "early_seen"}},
                    {"id": "tc-2", "name": "bg_job", "args": {"label": "later_live"}},
                ],
            )
        if idx == 1:
            gates["early_seen"].set()
            await _wait_job_terminal(store, job_ids["early_seen"])
            return AIMessage(content="", tool_calls=[{"id": "tc-3", "name": "tool_echo", "args": {"payload": "ok"}}])
        return AIMessage(content="early_seen completed; waiting for later_live.")

    _m1, client1, graph1 = compile_fn(_seg1_step, checkpointer=cp_path_saver)
    await graph1.ainvoke({"messages": [HumanMessage(content="Two stage task.", id="u-two-seg")]}, CFG)

    gates["later_live"].set()
    await _wait_job_terminal(store, job_ids["later_live"])
    # Mark early_seen as still undelivered (next_try_at far in future) while later_live opens wake segment.
    async with store.database.write() as tx:
        await tx.execute(
            "UPDATE wake_outbox SET next_try_at = ? WHERE run_id = ?",
            ("2099-01-01T00:00:00.000000Z", job_ids["early_seen"]),
        )
    res1 = await wake_delivery.deliver_pending(store.database, client=client1, get_store=lambda: store, thread_id=TID)
    assert res1 == {"run": 1} and len(client1.created) == 1

    wake_input = client1.created[0]["input"]["messages"][0]
    _m2, _c2, graph2 = compile_fn(
        lambda _i, _m: asyncio.sleep(0, result=AIMessage(content="Finished after later_live.")),
        checkpointer=cp_path_saver,
    )
    wake_cfg = {"configurable": {"thread_id": TID, "ui_lang": "en", "request_id": "req-u-two-seg"}}
    await graph2.ainvoke({"messages": [HumanMessage(**wake_input)]}, wake_cfg)

    req, segs = await _load_req_and_segs(store, "req-u-two-seg")
    assert req is not None and req["state"] == "done"
    assert len(segs) == 2 and segs[1]["exit"] == "reply_done"

    async with store.database.write() as tx:
        await tx.execute("UPDATE wake_outbox SET next_try_at = NULL WHERE run_id = ?", (job_ids["early_seen"],))
    res2 = await wake_delivery.deliver_pending(store.database, client=client1, get_store=lambda: store, thread_id=TID)
    assert res2 == {"history": 1} and len(client1.created) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", ["FAILED", "CANCELLED"])
async def test_failed_and_cancelled_unseen_jobs_also_wait_for_continue(env: Any, terminal: str) -> None:
    """Attack 1 (FAILED and CANCELLED): unseen FAILED/CANCELLED final jobs also trigger WAITING_BACKGROUND."""
    store, compile_fn, _gates, _job_ids, _ws, _tmp = env
    uid = f"u-{terminal.lower()}"
    rid = f"req-{uid}"
    run_id = f"bash-{terminal.lower()}"

    async def _model_step(idx: int, _msgs: list[Any]) -> AIMessage:
        if idx == 0:
            await store.create_job_run(run_id=run_id, kind="bash", thread_id=TID, request_id=rid)
            return AIMessage(
                content="",
                tool_calls=[{"id": f"tc-{run_id}", "name": "tool_echo", "args": {"payload": "go"}}],
            )
        await asyncio.sleep(0.02)
        async with store.database.write() as tx:
            await tx.execute(
                "UPDATE runs SET state = ?, finished_at = ? WHERE run_id = ?",
                (terminal, _iso_utc(time.time()), run_id),
            )
            await wake_outbox.enqueue(
                tx, notice_id=f"{run_id}-a1-final", thread_id=TID, event="final",
                request_id=rid, run_id=run_id,
                facts_json=json.dumps({"event": "final", "job_id": run_id, "status": terminal}),
            )
        return AIMessage(content="Finishing before notice delivered.")

    _model, client, graph = compile_fn(_model_step)
    await graph.ainvoke({"messages": [HumanMessage(content=f"Test {terminal}", id=uid)]}, CFG)

    req, segs = await _load_req_and_segs(store, rid)
    assert req is not None and req["state"] == "waiting_background"
    assert segs[0]["exit"] == "waiting_background"
    assert json.loads(segs[0]["waiting_run_ids_json"]) == [run_id]

    res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    assert res == {"run": 1}
    _assert_wake_continue(client, run_id)


@pytest.mark.asyncio
async def test_is_last_zero_alone_and_non_final_events_do_not_trigger_wait(env: Any) -> None:
    """Undelivered is_last=0 notice or non-final event alone does not hold WAITING_BACKGROUND."""
    store, compile_fn, _gates, _job_ids, _ws, _tmp = env

    async def _model_step(idx: int, _msgs: list[Any]) -> AIMessage:
        if idx == 0:
            return AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "tool_echo", "args": {"payload": "ok"}}])
        await store.create_job_run(run_id="bash-islast0", kind="bash", thread_id=TID, request_id="req-u-nonfinal")
        await store.create_job_run(
            run_id="wf-dec", kind="workflow", thread_id=TID, request_id="req-u-nonfinal",
            options={"panel": "bottom-up", "job_group_id": "grp-wf-dec"},
        )
        async with store.database.write() as tx:
            now_s = _iso_utc(time.time())
            await tx.execute(
                "UPDATE runs SET state = 'COMPLETED', finished_at = ? WHERE run_id = 'bash-islast0'", (now_s,),
            )
            await wake_outbox.enqueue(
                tx, notice_id="bash-islast0-a1-final", thread_id=TID, event="final",
                request_id="req-u-nonfinal", run_id="bash-islast0",
                facts_json=json.dumps({
                    "event": "final", "job_id": "bash-islast0", "status": "COMPLETED", "is_last": False,
                }),
            )
            await tx.execute("UPDATE runs SET state = 'INTERRUPTED', finished_at = ? WHERE run_id = 'wf-dec'", (now_s,))
            await wake_outbox.enqueue(
                tx, notice_id="wf-dec-a1-int", thread_id=TID, event="interrupted",
                request_id="req-u-nonfinal", run_id="wf-dec",
                facts_json=json.dumps({"event": "interrupted", "job_id": "wf-dec", "status": "INTERRUPTED"}),
            )
        return AIMessage(content="Finished checks.")

    _model, _client, graph = compile_fn(_model_step)
    await graph.ainvoke({"messages": [HumanMessage(content="Edge checks.", id="u-nonfinal")]}, CFG)

    req, segs = await _load_req_and_segs(store, "req-u-nonfinal")
    assert req is not None and req["state"] == "done"
    assert len(segs) == 1 and segs[0]["exit"] == "reply_done"
    assert json.loads(segs[0]["waiting_run_ids_json"]) == []


async def _deliver(store: Any, client: _GraphClient) -> dict[str, int]:
    return await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)


async def _drive_wake_run_to_end(client: _GraphClient, graph: Any, *, expected_mode: str) -> None:
    assert len(client.created) == 1
    wake_msg = client.created[0]["input"]["messages"][0]
    assert wake_msg["additional_kwargs"]["system_event"]["mode"] == expected_mode
    await graph.ainvoke({"messages": [HumanMessage(**wake_msg)]}, CFG)


async def _complete_wake_row(
    store: Any, *, run_id: str, request_id: str, facts: dict[str, Any], fin_s: str | None = None,
) -> None:
    fin = fin_s or _iso_utc(time.time())
    async with store.database.write() as tx:
        await tx.execute("UPDATE runs SET state = 'COMPLETED', finished_at = ? WHERE run_id = ?", (fin, run_id))
        await wake_outbox.enqueue(
            tx, notice_id=f"{run_id}-a1-final", thread_id=TID, event="final",
            request_id=request_id, run_id=run_id, facts_json=json.dumps(facts),
        )


async def _seed_terminal_wake(
    store: Any, *, run_id: str, kind: str, request_id: str,
    options: dict[str, Any] | None = None, facts_extra: dict[str, Any] | None = None,
) -> None:
    await store.create_job_run(
        run_id=run_id, kind=kind, thread_id=TID, request_id=request_id, options={"notify": 1, **(options or {})},
    )
    facts = {"event": "final", "job_id": run_id, "job_kind": kind, "status": "COMPLETED", **(facts_extra or {})}
    await _complete_wake_row(store, run_id=run_id, request_id=request_id, facts=facts)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["bash", "subagent"])
async def test_liveness_kept_kinds_deliver_continue_and_finish_done(env: Any, kind: str) -> None:
    """Kept kinds (bash, subagent) hold WAITING_BACKGROUND, wake as continue, and finish done."""
    store, compile_fn, _gates, _job_ids, ws, _tmp = env
    uid, run_id = f"u-live-{kind}", f"{kind}-live-1"
    rid = f"req-{uid}"
    meta = {"tool_name": "demo-tool", "workspace_root": str(ws)} if kind == "subagent" else {}

    async def _step(idx: int, _msgs: list[Any]) -> AIMessage:
        if idx == 0:
            return AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "tool_echo", "args": {"payload": "go"}}])
        if idx == 1:
            await asyncio.sleep(0.02)
            await _seed_terminal_wake(store, run_id=run_id, kind=kind, request_id=rid, options={"metadata": meta})
            return AIMessage(content="Waiting for background result.")
        return AIMessage(content="Completed follow-up after wake.")

    _model, client, graph = compile_fn(_step)
    await graph.ainvoke({"messages": [HumanMessage(content=f"Start {kind} job.", id=uid)]}, CFG)
    req, segs = await _load_req_and_segs(store, rid)
    assert req is not None and req["state"] == "waiting_background"
    assert json.loads(segs[0]["waiting_run_ids_json"]) == [run_id]
    assert await _deliver(store, client) == {"run": 1}
    await _drive_wake_run_to_end(client, graph, expected_mode="continue")
    req_after, segs_after = await _load_req_and_segs(store, rid)
    assert req_after is not None and req_after["state"] == "done" and segs_after[1]["exit"] == "reply_done"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["workflow", "conversion", "autosearch"])
async def test_liveness_excluded_kinds_report_path_ends_done(env: Any, kind: str) -> None:
    """Excluded kinds (workflow, conversion, autosearch) exit REPLY_DONE and complete report wakes as done."""
    store, compile_fn, _gates, _job_ids, _ws, _tmp = env
    uid, run_id = f"u-excl-{kind}", f"{kind}-excl-1"
    rid = f"req-{uid}"
    opts = {"panel": "bottom-up", "job_group_id": f"grp-{kind}"} if kind == "workflow" else {}

    async def _step(idx: int, _msgs: list[Any]) -> AIMessage:
        if idx == 0:
            return AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "tool_echo", "args": {"payload": "go"}}])
        if idx == 1:
            await asyncio.sleep(0.02)
            await _seed_terminal_wake(store, run_id=run_id, kind=kind, request_id=rid, options=opts)
            return AIMessage(content="Done with main reply.")
        return AIMessage(content="Report wake complete.")

    _model, client, graph = compile_fn(_step)
    await graph.ainvoke({"messages": [HumanMessage(content=f"Run {kind}.", id=uid)]}, CFG)
    req, segs = await _load_req_and_segs(store, rid)
    assert req is not None and req["state"] == "done" and segs[0]["exit"] == "reply_done"
    assert await _deliver(store, client) == {"run": 1}
    await _drive_wake_run_to_end(client, graph, expected_mode="report")
    req_after, segs_after = await _load_req_and_segs(store, rid)
    assert req_after is not None and req_after["state"] == "done" and segs_after[1]["exit"] == "reply_done"


@pytest.mark.asyncio
async def test_liveness_workflow_already_reported_does_not_hang_waiting_background(env: Any) -> None:
    """Excluded workflow hitting _already_reported exits REPLY_DONE and finishes done via history."""
    store, compile_fn, _gates, _job_ids, _ws, _tmp = env
    uid, run_id, group_id = "u-wf-rep", "wf-rep-1", "grp-wf-rep-1"
    rid = f"req-{uid}"

    @tool("run_workflow")
    async def run_workflow_stub(tab_id: str) -> str:
        """Start a workflow run and return its submission receipt."""
        await store.create_job_run(
            run_id=run_id, kind="workflow", thread_id=TID, request_id=rid,
            options={"notify": 1, "panel": "bottom-up", "tab_id": tab_id, "job_group_id": group_id},
        )
        return json.dumps({"kind": "submission", "status": "RUNNING", "data": {"job_group_id": group_id}})

    @tool("read_wf_status")
    async def read_wf_status() -> str:
        """Complete the workflow run and return its terminal manifest status JSON."""
        await _complete_wake_row(store, run_id=run_id, request_id=rid, facts={
            "event": "final", "job_id": run_id, "job_group_id": group_id,
            "job_kind": "workflow", "status": "COMPLETED",
        })
        return json.dumps({
            "job_group_id": group_id, "status": "COMPLETED", "steps": [{"step_id": "s", "status": "COMPLETED"}],
        })

    async def _step(idx: int, _msgs: list[Any]) -> AIMessage:
        if idx == 0:
            return AIMessage(content="", tool_calls=[
                {"id": "tc-1", "name": "run_workflow", "args": {"tab_id": "tab-1"}},
                {"id": "tc-2", "name": "read_wf_status", "args": {}},
            ])
        return AIMessage(content=f"Workflow {group_id} completed successfully.")

    _model, client, graph = compile_fn(_step, extra_tools=[run_workflow_stub, read_wf_status])
    await graph.ainvoke({"messages": [HumanMessage(content="Run workflow and summarize.", id=uid)]}, CFG)
    assert (await _load_req_and_segs(store, rid))[0]["state"] == "done"
    assert await _deliver(store, client) == {"history": 1} and client.created == []
    assert (await _load_req_and_segs(store, rid))[0]["state"] == "done"


@pytest.mark.asyncio
async def test_liveness_conversion_history_downgrade_ends_done(env: Any) -> None:
    """Excluded conversion kind does not hold WAITING_BACKGROUND when downgraded to history."""
    store, compile_fn, _gates, _job_ids, _ws, _tmp = env
    uid, conv_id = "u-conv-hist", "conversion_hist_1"
    rid = f"req-{uid}"
    sub_s, comp_s = _iso_utc(time.time() - 5), _iso_utc(time.time())
    conv_payload = {
        "task_id": conv_id, "output_path": "out/lib.tsv",
        "submitted_at": sub_s, "completed_at": comp_s, "status": "converted",
    }

    @tool("convert_library")
    async def convert_library_stub(output_path: str) -> str:
        """Complete a library conversion run and return its terminal result JSON."""
        del output_path
        await store.create_job_run(
            run_id=conv_id, kind="conversion", thread_id=TID, request_id=rid,
            options={"notify": 1, "metadata": conv_payload},
        )
        await _complete_wake_row(store, run_id=conv_id, request_id=rid, fin_s=comp_s, facts={
            "event": "final", "job_id": conv_id, "job_kind": "conversion", "source": "conversion",
            "status": "COMPLETED", "terminal": "converted", "data": conv_payload,
            "conversion_result": {"ok": True, **conv_payload},
        })
        return json.dumps(conv_payload)

    async def _step(idx: int, _msgs: list[Any]) -> AIMessage:
        if idx == 0:
            tc = {"id": "tc-1", "name": "convert_library", "args": {"output_path": "out/lib.tsv"}}
            return AIMessage(content="", tool_calls=[tc])
        return AIMessage(content=f"Conversion {conv_id} to out/lib.tsv is converted.")

    _model, client, graph = compile_fn(_step, extra_tools=[convert_library_stub])
    await graph.ainvoke({"messages": [HumanMessage(content="Convert library.", id=uid)]}, CFG)
    assert (await _load_req_and_segs(store, rid))[0]["state"] == "done"
    assert await _deliver(store, client) == {"history": 1} and client.created == []
    assert (await _load_req_and_segs(store, rid))[0]["state"] == "done"


@pytest.mark.asyncio
async def test_liveness_autosearch_superseded_ends_done(env: Any) -> None:
    """Excluded autosearch kind does not hold WAITING_BACKGROUND when superseded to history."""
    store, compile_fn, _gates, _job_ids, _ws, _tmp = env
    uid, as_id = "u-as-sup", "as-sup-1"
    rid = f"req-{uid}"

    async def _step(idx: int, _msgs: list[Any]) -> AIMessage:
        if idx == 0:
            return AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "tool_echo", "args": {"payload": "go"}}])
        await asyncio.sleep(0.02)
        await _seed_terminal_wake(store, run_id=as_id, kind="autosearch", request_id=rid)
        async with store.database.write() as tx:
            await tx.execute(
                "INSERT INTO sweep_runs (run_id, thread_id, config_json, state, created_at) "
                "VALUES (?, ?, '{}', 'RUNNING', ?)", (as_id, TID, _iso_utc(time.time())),
            )
        return AIMessage(content="AutoSearch status checked.")

    _model, client, graph = compile_fn(_step)
    await graph.ainvoke({"messages": [HumanMessage(content="Run autosearch.", id=uid)]}, CFG)
    assert (await _load_req_and_segs(store, rid))[0]["state"] == "done"
    assert await _deliver(store, client) == {"history": 1} and client.created == []
    assert (await _load_req_and_segs(store, rid))[0]["state"] == "done"


async def _deliver_running_wake_before_mark_crash(
    store: Any, client: _GraphClient, graph: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig_create, orig_mark, should_fail = client.runs.create, wake_outbox.mark_delivered, True

    async def _create_and_run(thread_id: str, assistant_id: str, **kw: Any) -> dict[str, Any]:
        out = await orig_create(thread_id, assistant_id, **kw)
        await graph.ainvoke({"messages": [HumanMessage(**kw["input"]["messages"][0])]}, CFG)
        return out

    async def _crash_mark(tx: Any, nid: str, delivered_as: str, **kw: Any) -> bool:
        if should_fail:
            raise RuntimeError("simulated crash before mark_delivered")
        return await orig_mark(tx, nid, delivered_as, **kw)

    monkeypatch.setattr(client.runs, "create", _create_and_run)
    monkeypatch.setattr(wake_outbox, "mark_delivered", _crash_mark)
    assert await _deliver(store, client) == {"retry": 1}
    should_fail = False


@pytest.mark.asyncio
async def test_delivered_wake_without_delivered_at_does_not_rehold_waiting_background(
    env: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Delivered wake message in checkpoint messages clears WAITING_BACKGROUND even if delivered_at is NULL."""
    store, compile_fn, gates, job_ids, _ws, _tmp = env

    async def _step(idx: int, _msgs: list[Any]) -> AIMessage:
        if idx == 0:
            return AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "bg_job", "args": {"label": "race"}}])
        if idx == 1:
            await asyncio.sleep(0.02)
            gates["race"].set()
            await _wait_job_terminal(store, job_ids["race"])
            return AIMessage(content="Waiting for race job.")
        return AIMessage(content="Wake segment finished cleanly.")

    _model, client, graph = compile_fn(_step)
    await graph.ainvoke({"messages": [HumanMessage(content="Run race test.", id="u-nodeliv")]}, CFG)
    await _deliver_running_wake_before_mark_crash(store, client, graph, monkeypatch)

    req_mid, segs_mid = await _load_req_and_segs(store, "req-u-nodeliv")
    assert req_mid is not None and req_mid["state"] == "done" and segs_mid[1]["exit"] == "reply_done"
    async with store.database.write() as tx:
        await tx.execute("UPDATE wake_outbox SET next_try_at = NULL WHERE run_id = ?", (job_ids["race"],))
    assert await _deliver(store, client) == {"already_delivered": 1}
    assert (await _load_req_and_segs(store, "req-u-nodeliv"))[0]["state"] == "done"


@pytest.mark.asyncio
async def test_crash_between_runs_create_and_mark_delivered_recovers_to_done_on_restart(
    env: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Backend crash between runs.create and mark_delivered recovers via already_delivered to done on restart."""
    store, compile_fn, gates, job_ids, ws, tmp_path = env
    cp_path = str(tmp_path / "crash-cp.sqlite")

    async def _step(idx: int, _msgs: list[Any]) -> AIMessage:
        if idx == 0:
            return AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "bg_job", "args": {"label": "crash"}}])
        if idx == 1:
            await asyncio.sleep(0.02)
            gates["crash"].set()
            await _wait_job_terminal(store, job_ids["crash"])
            return AIMessage(content="Waiting for crash job.")
        return AIMessage(content="Handled wake before mark_delivered crashed.")

    async with AsyncSqliteSaver.from_conn_string(cp_path) as saver1:
        _m1, client1, graph1 = compile_fn(_step, checkpointer=saver1)
        await graph1.ainvoke({"messages": [HumanMessage(content="Run crash recovery.", id="u-crash")]}, CFG)
        await _deliver_running_wake_before_mark_crash(store, client1, graph1, monkeypatch)

    await run_wake.shutdown()
    await state_db.aclose_stores()
    state_db.get_job_store.cache_clear()
    turn_block.set_background_jobs_snapshot(None, None)

    reopened_store = state_db.get_job_store()
    await ensure_open(reopened_store.database)
    async with reopened_store.database.write() as tx:
        await tx.execute("UPDATE wake_outbox SET next_try_at = NULL WHERE run_id = ?", (job_ids["crash"],))
    async with AsyncSqliteSaver.from_conn_string(cp_path) as saver2:
        reopened_graph = compile_agent_graph(
            build_agent_graph(
                _ScriptedModel(lambda _i, _m: asyncio.sleep(0, result=AIMessage(content="unused"))),
                _build_test_tools(reopened_store, gates, job_ids), _make_adapter(reopened_store, ws),
            ),
            checkpointer=saver2, database=reopened_store.database,
        )
        reopened_client = _GraphClient(reopened_graph)
        assert await _deliver(reopened_store, reopened_client) == {"already_delivered": 1}
        assert reopened_client.created == []
    assert (await _load_req_and_segs(reopened_store, "req-u-crash"))[0]["state"] == "done"


def test_wake_exposes_public_parse_utc_ts() -> None:
    """wake exposes public parse_utc_ts so finalize avoids private cross-module calls."""
    assert wake.parse_utc_ts("2026-11-28T00:00:00Z") == datetime(2026, 11, 28, 0, 0, 0, tzinfo=UTC)
    assert wake.parse_utc_ts("not-a-timestamp") is None
