"""Real-path tests for D-342 / s4-stop-keeps-job: stopped and error requests still wake in report mode."""
from __future__ import annotations

import asyncio
import contextvars
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from tests.agent.test_run_workflow import TID, _FakeService, _tab
from tests.helpers.state import seed_thread, state_env
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import hooks, run_wake, thread_stop, wake, wake_delivery
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.request_scope import compile_agent_graph
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.db.bootstrap import ensure_open
from topdown_agent.repos import agent_requests, agent_segments
from topdown_agent.runtime import dag_runner, state_db
from topdown_agent.runtime.dag_runner import StepRun, WorkflowRef
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.service import submit_guard

CFG = {"configurable": {"thread_id": TID, "ui_lang": "en"}}


def _ref(job_group_id: str, status: str, output_dir: str, *, failed_at: str | None = None) -> WorkflowRef:
    error = "synthetic failure" if status != "COMPLETED" else None
    return WorkflowRef(
        job_group_id=job_group_id,
        template_id="tpl-test",
        output_dir=output_dir,
        head_node_id=None,
        tail_node_id=None,
        failed_at=failed_at,
        steps=[StepRun(
            step_id="convert", tool="msconvert", node_id="nd-1",
            status=status, output_dir=output_dir, error=error,
        )],
    )


class _ScriptedModel:
    """Drives model turns synchronously/asynchronously without hitting an external LLM."""

    def __init__(self, script: list[Any]) -> None:
        self._script = list(script)
        self.calls: list[dict[str, Any]] = []

    def bind_tools(self, *args: Any, **kwargs: Any) -> _ScriptedModel:
        return self

    def bind(self, **kwargs: Any) -> _ScriptedModel:
        return self

    async def ainvoke(self, messages: list[Any], config: dict[str, Any] | None = None, **kwargs: Any) -> AIMessage:
        if any("Ordinary task completion review" in str(getattr(m, "content", "")) for m in messages):
            return AIMessage(content=json.dumps({
                "status": "complete", "remaining": [], "next_step": "", "blocker": "",
                "deliverables": [], "attempted": [], "candidate_consistent": True,
                "latest_only": False, "claimed_completed": [], "missing_from_evidence": [],
            }))
        wake_msg = next(
            (m for m in reversed(messages) if isinstance(getattr(m, "additional_kwargs", None), dict)
             and m.additional_kwargs.get("system_event")),
            None,
        )
        from topdown_agent.agent.turn_block import is_platform_context

        last_human = next(
            (m for m in reversed(messages) if getattr(m, "type", None) == "human" and not is_platform_context(m)),
            None,
        )
        self.calls.append({
            "last_human": getattr(wake_msg or last_human, "content", ""),
            "system_event": (getattr(wake_msg or last_human, "additional_kwargs", None) or {}).get("system_event"),
        })
        if self._script:
            action = self._script.pop(0)
            if isinstance(action, BaseException):
                raise action
            if callable(action):
                res = action()
                if asyncio.iscoroutine(res):
                    return await res
                return res
            return action
        return AIMessage(content="Reported background run status.")


class _RealGraphClient:
    """Async LangGraph client whose runs.create launches the compiled graph in a fresh Context."""

    def __init__(self, graph: Any) -> None:
        self.graph = graph
        self.created: list[dict[str, Any]] = []
        self.state_updates: list[dict[str, Any]] = []
        self.run_tasks: list[asyncio.Task[Any]] = []
        client = self

        class _Runs:
            async def list(self, thread_id: str, limit: int = 10, **kw: Any) -> list[dict[str, Any]]:
                if any(not t.done() for t in client.run_tasks):
                    return [{"run_id": "wake-running", "status": "running", "kwargs": {}}]
                return []

            async def create(self, thread_id: str, assistant_id: str, **kw: Any) -> dict[str, Any]:
                msg = kw["input"]["messages"][0]
                merged_cfg = {
                    "configurable": {
                        **CFG["configurable"],
                        **((kw.get("config") or {}).get("configurable") or {}),
                        "thread_id": thread_id,
                    },
                }
                client.created.append({"thread_id": thread_id, "message": msg, "config": merged_cfg})
                # Run in a clean Context so LangChain callbacks open a fresh root segment (matching HTTP runs.create).
                task = asyncio.create_task(
                    client.graph.ainvoke(
                        {"messages": [HumanMessage(
                            content=msg["content"],
                            id=msg["id"],
                            additional_kwargs=msg.get("additional_kwargs") or {},
                        )]},
                        merged_cfg,
                    ),
                    context=contextvars.Context(),
                )
                client.run_tasks.append(task)
                return {"run_id": f"wake-run-{len(client.created)}", "status": "running"}

        class _Threads:
            async def get(self, thread_id: str) -> dict[str, Any]:
                return {"metadata": {"ui_lang": "en", "assistant_id": "topdown_agent"}}

            async def get_state(self, thread_id: str) -> dict[str, Any]:
                st = await client.graph.aget_state(CFG)
                msgs = [
                    {
                        "id": getattr(m, "id", None),
                        "type": getattr(m, "type", None),
                        "name": getattr(m, "name", None),
                        "content": getattr(m, "content", ""),
                    }
                    for m in (st.values.get("messages") or [])
                ]
                return {"values": {"messages": msgs}, "tasks": []}

            async def update_state(self, thread_id: str, values: dict[str, Any]) -> None:
                client.state_updates.append({"thread_id": thread_id, "values": values})
                await client.graph.aupdate_state(
                    CFG,
                    {"messages": [
                        HumanMessage(
                            content=m["content"],
                            id=m["id"],
                            additional_kwargs=m.get("additional_kwargs") or {},
                        )
                        if isinstance(m, dict) else m
                        for m in values.get("messages", [])
                    ]},
                )

        self.runs = _Runs()
        self.threads = _Threads()

    async def drain(self) -> None:
        while pending := [t for t in self.run_tasks if not t.done()]:
            await asyncio.gather(*pending)
        for t in self.run_tasks:
            t.result()


async def _cancel_task(task: asyncio.Task[Any] | None) -> None:
    if task is None:
        return
    if not task.done():
        task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def _setup_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model: _ScriptedModel,
    *,
    grace_seconds: float = 10.0,
) -> tuple[Any, AgentAdapter, Any, _RealGraphClient, str, Path]:
    state_env(monkeypatch, tmp_path)
    await state_db.aclose_stores()
    monkeypatch.setenv("STUDIO_CHAT_MODEL_MAX_ATTEMPTS", "1")
    monkeypatch.setitem(sys.modules, "langgraph_api.server", ModuleType("langgraph_api.server"))
    monkeypatch.setattr(submit_guard, "DEFAULT_MIN_FREE_BYTES", 0)
    monkeypatch.setattr(wake_delivery, "MAX_POLL_SECONDS", 0.02)
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", str(grace_seconds))
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *a, **k: None)
    monkeypatch.setattr(hooks, "dispatch_title", lambda *a, **k: None)

    store = state_db.get_job_store()
    await ensure_open(store.database)
    try:
        ws = tmp_path / "ws"
        ws.mkdir(parents=True, exist_ok=True)
        await seed_thread(store, TID, ws)
        raw = ws / "sample.raw"
        raw.write_text("raw-data", encoding="utf-8")

        svc = _FakeService()
        jm = JobManager(svc, ws, store, LineageStore())
        adapter = AgentAdapter(jm, svc, ws)
        for name in (
            "build_tree_context_cached", "build_recent_user_ops_block",
            "build_canvas_summary", "build_unresolved_failures_block", "build_active_sweeps_block",
        ):
            setattr(adapter, name, AsyncMock(return_value=""))

        tools = build_agent_tools(adapter)
        graph = compile_agent_graph(
            build_agent_graph(model, tools, adapter),
            checkpointer=MemorySaver(),
            database=store.database,
        )
        client = _RealGraphClient(graph)
        monkeypatch.setattr(run_wake, "_client", lambda: client)
        tab_id = await _tab(adapter)
        return store, adapter, graph, client, tab_id, raw
    except Exception:
        await state_db.aclose_stores()
        raise


async def _wait_tasks_done(adapter: AgentAdapter) -> None:
    tasks = list(adapter._tables.tasks.values())
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


async def _fetch_outbox(store: Any, thread_id: str) -> list[dict[str, Any]]:
    async with store.database.read() as conn, conn.execute(
        "SELECT * FROM wake_outbox WHERE thread_id = ? ORDER BY created_at, notice_id",
        (thread_id,),
    ) as cur:
        return [dict(r) for r in await cur.fetchall()]


async def _assert_outbox_plan_and_deliver(
    store: Any,
    client: _RealGraphClient,
    model: _ScriptedModel,
    *,
    request_id: str,
    expected_req_state_before: str,
    expected_job_status: str,
    expect_req_done_after: bool = True,
) -> list[dict[str, Any]]:
    async with store.database.read() as conn:
        req = await agent_requests.get(conn, request_id)
        latest = await agent_requests.latest(conn, TID)
        assert req is not None and req["state"] == expected_req_state_before, req
        latest_req_id = latest["request_id"] if latest is not None else None

    rows = await _fetch_outbox(store, TID)
    assert len(rows) == 1, f"expected 1 wake_outbox row for {expected_req_state_before}, got {rows!r}"
    assert rows[0]["request_id"] == request_id
    assert rows[0]["event"] == "final"
    assert rows[0]["is_last"] == 1

    # Layer 1: plan_wake must produce a report-mode run wake.
    plan = wake.plan_wake(rows[0], req, latest_req_id, goal_mode.load(TID), attempt_advanced=False)
    assert plan == wake.WakePlan(deliver="run", mode="report", objective=False), plan

    # Layer 3 -> 4: deliver_pending + async graph wake opens a mode=report wake segment.
    await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    await asyncio.wait_for(client.drain(), timeout=5.0)

    rows_after = await _fetch_outbox(store, TID)
    assert rows_after[0]["delivered_at"] is not None
    assert rows_after[0]["delivered_as"] == "run"
    assert len(client.created) == 1
    assert client.created[0]["message"]["additional_kwargs"]["system_event"]["mode"] == "report"
    assert expected_job_status in model.calls[-1]["last_human"]

    async with store.database.read() as conn:
        segs = [dict(s) for s in await agent_segments.for_request(conn, request_id)]
        req_after = await agent_requests.get(conn, request_id)
    if expect_req_done_after:
        assert any(s["segment_kind"] == "wake" and s["segment_mode"] == "report" for s in segs), segs
        assert req_after is not None and req_after["state"] == "done", req_after
    return rows_after


async def _create_frozen_goal(tid: str, config: dict[str, Any], *, origin: str | None = None) -> None:
    from topdown_agent.agent import goal_ledger

    await asyncio.to_thread(goal_mode.create, tid, "Finish workflow and analyze", origin=origin, config=config)
    await asyncio.to_thread(goal_ledger._freeze_sync, tid, [{
        "excerpt": "Finish workflow", "source": "objective", "check_kind": "run", "acceptance": "done",
    }])


@pytest.mark.parametrize("wait_flag,stop_after_arm", [
    (False, False),
    (True, False),
    (False, True),
])
@pytest.mark.asyncio
async def test_stop_while_job_running_writes_outbox_and_wakes_in_report_mode_on_completed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, wait_flag: bool, stop_after_arm: bool,
) -> None:
    job_started = asyncio.Event()
    job_finish = asyncio.Event()
    submitted_group: list[str] = []

    def _turn1_tool_call() -> AIMessage:
        return AIMessage(content="", tool_calls=[{
            "name": "run_workflow",
            "args": {"action": "start", "tab_id": tab_id, "datasets": [str(raw)], "scope": "all", "wait": wait_flag},
            "id": "tc-run-1",
        }])

    turn1_after_tool_started = asyncio.Event()
    turn1_allow_finish = asyncio.Event()

    async def _turn1_after_tool() -> AIMessage:
        turn1_after_tool_started.set()
        await turn1_allow_finish.wait()
        return AIMessage(content="Started the workflow in background.")

    script = [_turn1_tool_call, _turn1_after_tool] if stop_after_arm else [_turn1_tool_call]
    model = _ScriptedModel(script)
    grace = 0.02 if stop_after_arm else 10.0
    store, adapter, graph, client, tab_id, raw = await _setup_env(monkeypatch, tmp_path, model, grace_seconds=grace)

    async def fake_submit_workflow(*args: Any, job_group_id: str, **kwargs: Any) -> WorkflowRef:
        submitted_group.append(job_group_id)
        job_started.set()
        await job_finish.wait()
        return _ref(job_group_id, "COMPLETED", str(kwargs.get("output_dir") or tmp_path / "out"))

    monkeypatch.setattr(dag_runner, "submit_workflow", fake_submit_workflow)

    turn1: asyncio.Task[Any] | None = None
    try:
        await _create_frozen_goal(TID, CFG, origin="u-1")
        turn1 = asyncio.create_task(
            graph.ainvoke({"messages": [HumanMessage(content="Run workflow", id="u-1")]}, CFG),
        )
        await asyncio.wait_for(job_started.wait(), timeout=5.0)
        if stop_after_arm:
            await asyncio.wait_for(turn1_after_tool_started.wait(), timeout=5.0)
            turn1_allow_finish.set()
            await turn1
        await thread_stop.stop_by_user(TID)
        if not stop_after_arm:
            turn1_allow_finish.set()
            await turn1

        g = goal_mode.load(TID)
        assert g is not None and g["status"] == "paused", g

        job_finish.set()
        await asyncio.wait_for(_wait_tasks_done(adapter), timeout=5.0)

        run_row = await store.get_run(job_group_id=submitted_group[0])
        assert run_row is not None and run_row["state"] == "COMPLETED", run_row

        await _assert_outbox_plan_and_deliver(
            store, client, model,
            request_id="req-u-1",
            expected_req_state_before="stopped",
            expected_job_status="COMPLETED",
        )

        # Paused goal must NOT auto-continue after wake report.
        assert goal_mode.load(TID)["status"] == "paused"
        assert await goal_mode.resume(client) == 0
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
        assert len(client.created) == 1
        assert len(await _fetch_outbox(store, TID)) == 1
    finally:
        job_finish.set()
        turn1_allow_finish.set()
        await _cancel_task(turn1)
        await run_wake.shutdown()
        await client.drain()
        await state_db.aclose_stores()


@pytest.mark.parametrize("wait_flag", [False, True])
@pytest.mark.asyncio
async def test_stop_while_job_running_wakes_and_reports_on_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, wait_flag: bool,
) -> None:
    job_started = asyncio.Event()
    job_finish = asyncio.Event()
    submitted_group: list[str] = []

    def _turn1_tool_call() -> AIMessage:
        return AIMessage(content="", tool_calls=[{
            "name": "run_workflow",
            "args": {"action": "start", "tab_id": tab_id, "datasets": [str(raw)], "scope": "all", "wait": wait_flag},
            "id": "tc-fail-1",
        }])

    model = _ScriptedModel([_turn1_tool_call])
    store, adapter, graph, client, tab_id, raw = await _setup_env(monkeypatch, tmp_path, model, grace_seconds=10.0)

    async def fake_submit_workflow(*args: Any, job_group_id: str, **kwargs: Any) -> WorkflowRef:
        submitted_group.append(job_group_id)
        job_started.set()
        await job_finish.wait()
        return _ref(job_group_id, "FAILED", str(kwargs.get("output_dir") or tmp_path / "out"), failed_at="convert")

    monkeypatch.setattr(dag_runner, "submit_workflow", fake_submit_workflow)

    turn1: asyncio.Task[Any] | None = None
    try:
        await _create_frozen_goal(TID, CFG, origin="u-1")
        turn1 = asyncio.create_task(
            graph.ainvoke({"messages": [HumanMessage(content="Run workflow", id="u-fail-1")]}, CFG),
        )
        await asyncio.wait_for(job_started.wait(), timeout=5.0)
        await thread_stop.stop_by_user(TID)
        await turn1

        job_finish.set()
        await asyncio.wait_for(_wait_tasks_done(adapter), timeout=5.0)

        run_row = await store.get_run(job_group_id=submitted_group[0])
        assert run_row is not None and run_row["state"] == "FAILED", run_row

        await _assert_outbox_plan_and_deliver(
            store, client, model,
            request_id="req-u-fail-1",
            expected_req_state_before="stopped",
            expected_job_status="FAILED",
        )
        assert goal_mode.load(TID)["status"] == "paused"
    finally:
        job_finish.set()
        await _cancel_task(turn1)
        await run_wake.shutdown()
        await client.drain()
        await state_db.aclose_stores()


@pytest.mark.parametrize("job_status", ["COMPLETED", "FAILED"])
@pytest.mark.asyncio
async def test_error_request_while_job_running_opens_report_wake_segment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, job_status: str,
) -> None:
    job_started = asyncio.Event()
    job_finish = asyncio.Event()
    submitted_group: list[str] = []

    def _turn1_tool_call() -> AIMessage:
        return AIMessage(content="", tool_calls=[{
            "name": "run_workflow",
            "args": {"action": "start", "tab_id": tab_id, "datasets": [str(raw)], "scope": "all", "wait": False},
            "id": "tc-err-1",
        }])

    model = _ScriptedModel([_turn1_tool_call, ValueError("post-tool llm crash")])
    store, adapter, graph, client, tab_id, raw = await _setup_env(monkeypatch, tmp_path, model, grace_seconds=0.02)

    async def fake_submit_workflow(*args: Any, job_group_id: str, **kwargs: Any) -> WorkflowRef:
        submitted_group.append(job_group_id)
        job_started.set()
        await job_finish.wait()
        return _ref(
            job_group_id, job_status, str(kwargs.get("output_dir") or tmp_path / "out"),
            failed_at="convert" if job_status == "FAILED" else None,
        )

    monkeypatch.setattr(dag_runner, "submit_workflow", fake_submit_workflow)

    try:
        with pytest.raises(ValueError, match="post-tool llm crash"):
            await graph.ainvoke({"messages": [HumanMessage(content="Run workflow", id="u-err-1")]}, CFG)
        assert job_started.is_set()

        job_finish.set()
        await asyncio.wait_for(_wait_tasks_done(adapter), timeout=5.0)

        run_row = await store.get_run(job_group_id=submitted_group[0])
        assert run_row is not None and run_row["state"] == job_status, run_row

        await _assert_outbox_plan_and_deliver(
            store, client, model,
            request_id="req-u-err-1",
            expected_req_state_before="error",
            expected_job_status=job_status,
        )
    finally:
        job_finish.set()
        await run_wake.shutdown()
        await client.drain()
        await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_stop_then_new_user_message_supersedes_old_request_wakes_once_report_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    job_started = asyncio.Event()
    job_finish = asyncio.Event()

    def _turn1_tool_call() -> AIMessage:
        return AIMessage(content="", tool_calls=[{
            "name": "run_workflow",
            "args": {"action": "start", "tab_id": tab_id, "datasets": [str(raw)], "scope": "all", "wait": False},
            "id": "tc-sup-1",
        }])

    model = _ScriptedModel([
        _turn1_tool_call,
        AIMessage(content="New question answered."),
    ])
    store, adapter, graph, client, tab_id, raw = await _setup_env(monkeypatch, tmp_path, model, grace_seconds=10.0)

    async def fake_submit_workflow(*args: Any, job_group_id: str, **kwargs: Any) -> WorkflowRef:
        job_started.set()
        await job_finish.wait()
        return _ref(job_group_id, "COMPLETED", str(kwargs.get("output_dir") or tmp_path / "out"))

    monkeypatch.setattr(dag_runner, "submit_workflow", fake_submit_workflow)

    turn1: asyncio.Task[Any] | None = None
    try:
        turn1 = asyncio.create_task(
            graph.ainvoke({"messages": [HumanMessage(content="Run workflow", id="u-old-1")]}, CFG),
        )
        await asyncio.wait_for(job_started.wait(), timeout=5.0)
        await thread_stop.stop_by_user(TID)
        await turn1

        # User sends a new message; RequestScope supersedes req-u-old-1.
        await graph.ainvoke({"messages": [HumanMessage(content="Do something else", id="u-new-2")]}, CFG)
        async with store.database.read() as conn:
            new_req = await agent_requests.get(conn, "req-u-new-2")
            assert new_req is not None and new_req["state"] == "done", new_req

        job_finish.set()
        await asyncio.wait_for(_wait_tasks_done(adapter), timeout=5.0)

        await _assert_outbox_plan_and_deliver(
            store, client, model,
            request_id="req-u-old-1",
            expected_req_state_before="superseded",
            expected_job_status="COMPLETED",
            expect_req_done_after=False,
        )
        # Re-running delivery must not duplicate wake segments or outbox rows.
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
        await asyncio.wait_for(client.drain(), timeout=5.0)
        assert len(client.created) == 1

        async with store.database.read() as conn, conn.execute(
            "SELECT * FROM agent_segment WHERE thread_id = ? AND segment_kind = 'wake'", (TID,),
        ) as cur:
            wake_segs = [dict(s) for s in await cur.fetchall()]
        assert len(wake_segs) == 1
        assert wake_segs[0]["segment_mode"] == "report"
        assert len(await _fetch_outbox(store, TID)) == 1
    finally:
        job_finish.set()
        await _cancel_task(turn1)
        await run_wake.shutdown()
        await client.drain()
        await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_stop_during_start_batch_wait_keeps_all_jobs_armed_for_wake(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    jobs_started = 0
    both_started = asyncio.Event()
    job_finish = asyncio.Event()

    model = _ScriptedModel([])
    store, adapter, graph, client, tab_a, raw = await _setup_env(monkeypatch, tmp_path, model, grace_seconds=10.0)

    turn1: asyncio.Task[Any] | None = None
    try:
        edit_tool = next(t for t in build_agent_tools(adapter) if t.name == "edit_workflow")
        clone_out = json.loads(await edit_tool.ainvoke(
            {"ops": [{"op": "clone_tab", "source_tab_id": tab_a},
                     {"op": "set_params", "step_id": "deconv", "params": {"max_charge": 35}}]},
            CFG,
        ))
        assert clone_out["ok"] is True, clone_out
        tab_b = clone_out["data"]["tab_id"]

        model._script = [AIMessage(content="", tool_calls=[{
            "name": "run_workflow",
            "args": {
                "action": "start", "tab_ids": [tab_a, tab_b], "datasets": [str(raw)],
                "scope": "all", "wait": False,
            },
            "id": "tc-batch-1",
        }])]

        async def fake_submit_workflow(*args: Any, job_group_id: str, **kwargs: Any) -> WorkflowRef:
            nonlocal jobs_started
            jobs_started += 1
            if jobs_started == 2:
                both_started.set()
            await job_finish.wait()
            return _ref(job_group_id, "COMPLETED", str(kwargs.get("output_dir") or tmp_path / "out"))

        monkeypatch.setattr(dag_runner, "submit_workflow", fake_submit_workflow)

        turn1 = asyncio.create_task(
            graph.ainvoke({"messages": [HumanMessage(content="Run batch", id="u-batch-1")]}, CFG),
        )
        await asyncio.wait_for(both_started.wait(), timeout=5.0)
        await thread_stop.stop_by_user(TID)
        await turn1

        job_finish.set()
        await asyncio.wait_for(_wait_tasks_done(adapter), timeout=5.0)

        rows = await _fetch_outbox(store, TID)
        assert len(rows) == 2, f"expected 2 wake_outbox rows for stopped batch, got {rows!r}"
        assert [r["is_last"] for r in rows] == [0, 1]

        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
        await asyncio.wait_for(client.drain(), timeout=5.0)

        assert len(client.created) == 1
        assert client.created[0]["message"]["additional_kwargs"]["system_event"]["mode"] == "report"
        async with store.database.read() as conn:
            segs = [dict(s) for s in await agent_segments.for_request(conn, "req-u-batch-1")]
        assert any(s["segment_kind"] == "wake" and s["segment_mode"] == "report" for s in segs), segs
    finally:
        job_finish.set()
        await _cancel_task(turn1)
        await run_wake.shutdown()
        await client.drain()
        await state_db.aclose_stores()
