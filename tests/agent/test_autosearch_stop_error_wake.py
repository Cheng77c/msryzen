"""Real-path tests for AutoSearch completion wake after stopped or error requests."""
from __future__ import annotations

import asyncio
import contextvars
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from tests.agent.test_run_workflow import TID, _FakeService
from tests.helpers.state import seed_thread, state_env
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import hooks, run_wake, thread_stop, wake, wake_delivery
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.request_scope import compile_agent_graph
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.db.bootstrap import ensure_open
from topdown_agent.repos import agent_requests, agent_segments
from topdown_agent.runtime import state_db
from topdown_agent.runtime.experimentalist import agent_bridge as bridge
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.service import submit_guard

CFG = {"configurable": {"thread_id": TID, "ui_lang": "en"}}


class _ScriptedModel:
    """Drives graph model calls without invoking an external LLM."""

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
                return await res if asyncio.iscoroutine(res) else res
            return action
        return AIMessage(content="Reported AutoSearch result.")


class _RealGraphClient:
    """Async LangGraph client whose runs.create launches the compiled graph in a fresh Context."""

    def __init__(self, graph: Any) -> None:
        self.graph = graph
        self.created: list[dict[str, Any]] = []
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
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model: _ScriptedModel,
    *, patch_start_run: bool = True,
) -> tuple[Any, ExperimentalistStore, Any, _RealGraphClient, dict[str, Any]]:
    state_env(monkeypatch, tmp_path)
    await state_db.aclose_stores()
    monkeypatch.setenv("STUDIO_CHAT_MODEL_MAX_ATTEMPTS", "1")
    monkeypatch.setitem(sys.modules, "langgraph_api.server", ModuleType("langgraph_api.server"))
    monkeypatch.setattr(submit_guard, "DEFAULT_MIN_FREE_BYTES", 0)
    monkeypatch.setattr(run_wake, "AUTOSEARCH_POLL_SECONDS", 0.01)
    monkeypatch.setattr(wake_delivery, "MAX_POLL_SECONDS", 0.02)
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *a, **k: None)
    monkeypatch.setattr(hooks, "dispatch_title", lambda *a, **k: None)

    store = state_db.get_job_store()
    await ensure_open(store.database)
    try:
        ws = tmp_path / "ws"
        ws.mkdir(parents=True, exist_ok=True)
        await seed_thread(store, TID, ws)
        (ws / "sample.fasta").write_text(">P1\nMAAA\n", encoding="utf-8")
        (ws / "sample.mzML").write_text("<mzML/>", encoding="utf-8")

        svc = _FakeService()
        jm = JobManager(svc, ws, store, LineageStore())
        adapter = AgentAdapter(jm, svc, ws)
        for name in (
            "build_tree_context_cached", "build_recent_user_ops_block",
            "build_canvas_summary", "build_unresolved_failures_block",
        ):
            setattr(adapter, name, AsyncMock(return_value=""))

        exp_store = ExperimentalistStore(store)
        run_state: dict[str, Any] = {
            "started": asyncio.Event(),
            "allow_start_return": asyncio.Event(),
            "run_id": None,
            "outputs_dir": None,
        }
        run_state["allow_start_return"].set()
        monkeypatch.setattr(
            bridge,
            "_runner_pid_state",
            lambda d: "dead" if (Path(d) / "runner.done").exists() else "alive",
        )

        async def fake_start_run(self: Any, **kw: Any) -> SimpleNamespace:
            rid = kw.get("run_id") or "autosearch-test-1"
            out_dir = ws / "autosearch_runs" / rid
            out_dir.mkdir(parents=True, exist_ok=True)
            await exp_store.insert_run(
                rid, "{}", state="RUNNING", thread_id=kw["thread_id"], outputs_dir=str(out_dir),
            )
            run_state["run_id"] = rid
            run_state["outputs_dir"] = out_dir
            run_state["started"].set()
            await run_state["allow_start_return"].wait()
            return SimpleNamespace(
                run_id=rid, pid=4242, outputs_dir=out_dir,
                log_path=out_dir / "runner.log", config_path=out_dir / "config.yaml",
            )

        if patch_start_run:
            monkeypatch.setattr(bridge.SweepManager, "start_run", fake_start_run)

        tools = build_agent_tools(adapter)
        graph = compile_agent_graph(
            build_agent_graph(model, tools, adapter),
            checkpointer=MemorySaver(),
            database=store.database,
        )
        client = _RealGraphClient(graph)
        monkeypatch.setattr(run_wake, "_client", lambda: client)
        return store, exp_store, graph, client, run_state
    except Exception:
        await state_db.aclose_stores()
        raise


def _start_autosearch_call(call_id: str = "tc-as-1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{
        "name": "start_autosearch",
        "args": {"fasta_path": "sample.fasta", "mzml_path": "sample.mzML", "goal_value": 10},
        "id": call_id,
    }])


async def _fetch_outbox(store: Any, thread_id: str) -> list[dict[str, Any]]:
    async with store.database.read() as conn, conn.execute(
        "SELECT * FROM wake_outbox WHERE thread_id = ? ORDER BY created_at, notice_id",
        (thread_id,),
    ) as cur:
        return [dict(r) for r in await cur.fetchall()]


async def _wait_outbox(store: Any, thread_id: str, timeout: float = 3.0) -> list[dict[str, Any]]:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        rows = await _fetch_outbox(store, thread_id)
        if rows:
            return rows
        await asyncio.sleep(0.02)
    return await _fetch_outbox(store, thread_id)


async def _complete_autosearch(exp_store: ExperimentalistStore, run_state: dict[str, Any]) -> None:
    out_dir = Path(run_state["outputs_dir"])
    (out_dir / "results.json").write_text(json.dumps({
        "stop_reason": "cycle_cap_hit",
        "verification": {"decision": "default"},
    }), encoding="utf-8")
    await exp_store.update_run_state(
        run_state["run_id"], "COMPLETED", finished_at=True, expected_state="RUNNING",
    )
    (out_dir / "runner.done").touch()


async def _assert_outbox_plan_and_deliver(
    store: Any, client: _RealGraphClient, model: _ScriptedModel,
    *, request_id: str, expected_req_state_before: str, expect_req_done_after: bool = True,
) -> None:
    async with store.database.read() as conn:
        req = await agent_requests.get(conn, request_id)
        latest = await agent_requests.latest(conn, TID)
        assert req is not None and req["state"] == expected_req_state_before, req
        latest_req_id = latest["request_id"] if latest is not None else None

    rows = await _wait_outbox(store, TID)
    assert len(rows) == 1, f"expected 1 wake_outbox row for {expected_req_state_before}, got {rows!r}"
    assert rows[0]["request_id"] == request_id
    assert rows[0]["event"] == "final"
    assert rows[0]["is_last"] == 1

    plan = wake.plan_wake(rows[0], req, latest_req_id, goal_mode.load(TID), attempt_advanced=False)
    assert plan == wake.WakePlan(deliver="run", mode="report", objective=False), plan

    await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
    await asyncio.wait_for(client.drain(), timeout=5.0)

    rows_after = await _fetch_outbox(store, TID)
    assert rows_after[0]["delivered_at"] is not None
    assert rows_after[0]["delivered_as"] == "run"
    assert len(client.created) == 1
    assert client.created[0]["message"]["additional_kwargs"]["system_event"]["mode"] == "report"
    assert "COMPLETED" in model.calls[-1]["last_human"]

    async with store.database.read() as conn:
        segs = [dict(s) for s in await agent_segments.for_request(conn, request_id)]
        req_after = await agent_requests.get(conn, request_id)
        async with conn.execute(
            "SELECT * FROM agent_segment WHERE thread_id = ? AND segment_kind = 'wake'", (TID,),
        ) as cur:
            wake_segs = [dict(s) for s in await cur.fetchall()]
    assert len(wake_segs) == 1 and wake_segs[0]["segment_mode"] == "report", wake_segs
    if expect_req_done_after:
        assert any(s["segment_kind"] == "wake" and s["segment_mode"] == "report" for s in segs), segs
        assert req_after is not None and req_after["state"] == "done", req_after


@pytest.mark.parametrize("restart_mode", ["none", "while_running", "during_downtime"])
@pytest.mark.asyncio
async def test_stopped_request_after_autosearch_start_wakes_on_completed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, restart_mode: str,
) -> None:
    after_tool_started = asyncio.Event()
    allow_after_tool = asyncio.Event()

    async def _turn1_after_tool() -> AIMessage:
        after_tool_started.set()
        await allow_after_tool.wait()
        return AIMessage(content="AutoSearch started.")

    model = _ScriptedModel([lambda: _start_autosearch_call("tc-stop-1"), _turn1_after_tool])
    store, exp_store, graph, client, run_state = await _setup_env(monkeypatch, tmp_path, model)

    turn1: asyncio.Task[Any] | None = None
    try:
        turn1 = asyncio.create_task(
            graph.ainvoke({"messages": [HumanMessage(content="Optimize search", id="u-as-stop-1")]}, CFG),
        )
        await asyncio.wait_for(after_tool_started.wait(), timeout=5.0)
        await thread_stop.stop_by_user(TID)
        allow_after_tool.set()
        await turn1

        if restart_mode == "while_running":
            row_before = await store.get_run(run_id=run_state["run_id"])
            assert row_before is not None and row_before["state"] == "RUNNING" and row_before["notify"] == 1
            await run_wake.shutdown()
            await run_wake.resume(lambda: store, client=client)
            row_after = await store.get_run(run_id=run_state["run_id"])
            assert row_after is not None and row_after["state"] == "RUNNING"
            assert row_after["request_id"] == "req-u-as-stop-1"
            await _complete_autosearch(exp_store, run_state)
        elif restart_mode == "during_downtime":
            await run_wake.shutdown()
            await _complete_autosearch(exp_store, run_state)
            await run_wake.resume(lambda: store, client=client)
        else:
            await _complete_autosearch(exp_store, run_state)

        await _assert_outbox_plan_and_deliver(
            store, client, model, request_id="req-u-as-stop-1", expected_req_state_before="stopped",
        )
    finally:
        allow_after_tool.set()
        await _cancel_task(turn1)
        await run_wake.shutdown()
        await client.drain()
        await state_db.aclose_stores()


@pytest.mark.parametrize("restart_mode", ["none", "while_running", "during_downtime"])
@pytest.mark.asyncio
async def test_error_request_after_autosearch_start_wakes_on_completed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, restart_mode: str,
) -> None:
    model = _ScriptedModel([
        lambda: _start_autosearch_call("tc-err-1"),
        RuntimeError("LLM_STREAM_INTERRUPTED"),
    ])
    store, exp_store, graph, client, run_state = await _setup_env(monkeypatch, tmp_path, model)

    try:
        with pytest.raises(RuntimeError, match="LLM_STREAM_INTERRUPTED"):
            await graph.ainvoke({"messages": [HumanMessage(content="Optimize search", id="u-as-err-1")]}, CFG)
        assert run_state["started"].is_set()

        if restart_mode == "while_running":
            row_before = await store.get_run(run_id=run_state["run_id"])
            assert row_before is not None and row_before["state"] == "RUNNING" and row_before["notify"] == 1
            await run_wake.shutdown()
            await run_wake.resume(lambda: store, client=client)
            row_after = await store.get_run(run_id=run_state["run_id"])
            assert row_after is not None and row_after["state"] == "RUNNING"
            assert row_after["request_id"] == "req-u-as-err-1"
            await _complete_autosearch(exp_store, run_state)
        elif restart_mode == "during_downtime":
            await run_wake.shutdown()
            await _complete_autosearch(exp_store, run_state)
            await run_wake.resume(lambda: store, client=client)
        else:
            await _complete_autosearch(exp_store, run_state)

        await _assert_outbox_plan_and_deliver(
            store, client, model, request_id="req-u-as-err-1", expected_req_state_before="error",
        )
    finally:
        await run_wake.shutdown()
        await client.drain()
        await state_db.aclose_stores()


@pytest.mark.parametrize("stop_phase", ["during_start_run", "after_start_run"])
@pytest.mark.asyncio
async def test_stop_during_start_autosearch_wait_still_arms_wake(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stop_phase: str,
) -> None:
    model = _ScriptedModel([lambda: _start_autosearch_call("tc-cancel-win")])
    store, exp_store, graph, client, run_state = await _setup_env(monkeypatch, tmp_path, model)
    run_state["allow_start_return"].clear()

    turn1: asyncio.Task[Any] | None = None
    try:
        turn1 = asyncio.create_task(
            graph.ainvoke({"messages": [HumanMessage(content="Optimize search", id="u-as-win-1")]}, CFG),
        )
        await asyncio.wait_for(run_state["started"].wait(), timeout=5.0)
        await thread_stop.stop_by_user(TID)
        if stop_phase == "during_start_run":
            await asyncio.sleep(0.05)
        run_state["allow_start_return"].set()
        await turn1

        await _complete_autosearch(exp_store, run_state)
        await _assert_outbox_plan_and_deliver(
            store, client, model, request_id="req-u-as-win-1", expected_req_state_before="stopped",
        )
    finally:
        run_state["allow_start_return"].set()
        await _cancel_task(turn1)
        await run_wake.shutdown()
        await client.drain()
        await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_restart_preserves_autosearch_request_id_after_superseding_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    after_tool_started = asyncio.Event()
    allow_after_tool = asyncio.Event()

    async def _turn1_after_tool() -> AIMessage:
        after_tool_started.set()
        await allow_after_tool.wait()
        return AIMessage(content="AutoSearch started.")

    model = _ScriptedModel([
        lambda: _start_autosearch_call("tc-sup-as-1"),
        _turn1_after_tool,
        AIMessage(content="New user request answered."),
    ])
    store, exp_store, graph, client, run_state = await _setup_env(monkeypatch, tmp_path, model)

    turn1: asyncio.Task[Any] | None = None
    try:
        turn1 = asyncio.create_task(
            graph.ainvoke({"messages": [HumanMessage(content="Optimize search", id="u-as-old-1")]}, CFG),
        )
        await asyncio.wait_for(after_tool_started.wait(), timeout=5.0)
        await thread_stop.stop_by_user(TID)
        allow_after_tool.set()
        await turn1

        await graph.ainvoke({"messages": [HumanMessage(content="Unrelated question", id="u-as-new-2")]}, CFG)
        await run_wake.shutdown()
        await run_wake.resume(lambda: store, client=client)
        kept = await store.get_run(run_id=run_state["run_id"])
        assert kept is not None and kept["state"] == "RUNNING" and kept["request_id"] == "req-u-as-old-1"
        await _complete_autosearch(exp_store, run_state)

        await _assert_outbox_plan_and_deliver(
            store, client, model,
            request_id="req-u-as-old-1",
            expected_req_state_before="superseded",
            expect_req_done_after=False,
        )
    finally:
        allow_after_tool.set()
        await _cancel_task(turn1)
        await run_wake.shutdown()
        await client.drain()
        await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_stop_during_real_sweep_manager_register_wait_still_arms_wake(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:9")
    model = _ScriptedModel([lambda: _start_autosearch_call("tc-mgr-win")])
    store, exp_store, graph, client, run_state = await _setup_env(
        monkeypatch, tmp_path, model, patch_start_run=False,
    )
    spawned = asyncio.Event()

    async def fake_spawn_runner(**kw: Any) -> int:
        kw["outputs_dir"].mkdir(parents=True, exist_ok=True)
        run_state["outputs_dir"] = kw["outputs_dir"]
        run_state["run_id"] = kw["outputs_dir"].name
        spawned.set()
        return 4242

    monkeypatch.setattr(bridge, "_spawn_runner", fake_spawn_runner)
    monkeypatch.setattr(bridge, "_stop_runner", AsyncMock(return_value=True))

    turn1: asyncio.Task[Any] | None = None
    try:
        turn1 = asyncio.create_task(
            graph.ainvoke({"messages": [HumanMessage(content="Optimize search", id="u-as-mgr-1")]}, CFG),
        )
        await asyncio.wait_for(spawned.wait(), timeout=5.0)
        await thread_stop.stop_by_user(TID)
        await turn1

        await exp_store.insert_run(
            run_state["run_id"], "{}", state="RUNNING", thread_id=TID,
            outputs_dir=str(run_state["outputs_dir"]),
        )
        await _complete_autosearch(exp_store, run_state)
        await _assert_outbox_plan_and_deliver(
            store, client, model, request_id="req-u-as-mgr-1", expected_req_state_before="stopped",
        )
    finally:
        await _cancel_task(turn1)
        await run_wake.shutdown()
        await client.drain()
        await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_interrupted_sweep_without_finished_at_wakes_once_and_clears_arm_on_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    after_tool_started = asyncio.Event()
    allow_after_tool = asyncio.Event()

    async def _turn1_after_tool() -> AIMessage:
        after_tool_started.set()
        await allow_after_tool.wait()
        return AIMessage(content="AutoSearch started.")

    model = _ScriptedModel([lambda: _start_autosearch_call("tc-int-1"), _turn1_after_tool])
    store, exp_store, graph, client, run_state = await _setup_env(monkeypatch, tmp_path, model)

    turn1: asyncio.Task[Any] | None = None
    try:
        turn1 = asyncio.create_task(
            graph.ainvoke({"messages": [HumanMessage(content="Optimize search", id="u-as-int-1")]}, CFG),
        )
        await asyncio.wait_for(after_tool_started.wait(), timeout=5.0)
        await thread_stop.stop_by_user(TID)
        allow_after_tool.set()
        await turn1

        out_dir = Path(run_state["outputs_dir"])
        as_row = await store.get_run(run_id=run_state["run_id"])
        assert as_row is not None and as_row["state"] == "RUNNING" and as_row["notify"] == 1
        assert as_row["request_id"] == "req-u-as-int-1"
        await run_wake.shutdown()
        (out_dir / "runner.done").touch()
        assert await exp_store.mark_interrupted(run_state["run_id"], "dead_process")
        row = await exp_store.get_run(run_state["run_id"])
        assert row is not None and row["state"] == "INTERRUPTED" and row["finished_at"] is None

        assert await run_wake.resume(lambda: store, client=client) >= 1
        rows = await _wait_outbox(store, TID)
        assert len(rows) == 1 and rows[0]["event"] == "interrupted", rows
        assert rows[0]["request_id"] == "req-u-as-int-1"
        as_int_row = await store.get_run(run_id=run_state["run_id"])
        assert as_int_row is not None and as_int_row["state"] == "INTERRUPTED"

        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
        await asyncio.wait_for(client.drain(), timeout=5.0)
        assert len(client.created) == 1
        assert client.created[0]["message"]["additional_kwargs"]["system_event"]["mode"] == "report"
        assert "INTERRUPTED" in model.calls[-1]["last_human"]

        await run_wake.shutdown()
        assert await run_wake.resume(lambda: store, client=client) == 0
        assert len(await _fetch_outbox(store, TID)) == 1
    finally:
        allow_after_tool.set()
        await _cancel_task(turn1)
        await run_wake.shutdown()
        await client.drain()
        await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_stop_during_control_autosearch_resume_wait_still_arms_wake(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:9")
    resume_call = AIMessage(content="", tool_calls=[{
        "name": "control_autosearch", "args": {"run_id": "as-resume-1", "action": "resume"}, "id": "tc-res-1",
    }])
    model = _ScriptedModel([resume_call])
    store, exp_store, graph, client, run_state = await _setup_env(
        monkeypatch, tmp_path, model, patch_start_run=False,
    )
    out_dir = tmp_path / "ws" / "autosearch_runs" / "as-resume-1"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text("run_id: as-resume-1\n", encoding="utf-8")
    (out_dir / "runner.done").touch()
    await exp_store.insert_run("as-resume-1", "{}", state="INTERRUPTED", thread_id=TID, outputs_dir=str(out_dir))
    respawned = asyncio.Event()

    async def fake_respawn_runner(**kw: Any) -> int:
        (out_dir / "runner.done").unlink(missing_ok=True)
        run_state["run_id"] = "as-resume-1"
        run_state["outputs_dir"] = out_dir
        respawned.set()
        return 4242

    monkeypatch.setattr(bridge, "_respawn_runner", fake_respawn_runner)
    monkeypatch.setattr(bridge, "_stop_runner", AsyncMock(return_value=True))

    turn1: asyncio.Task[Any] | None = None
    try:
        turn1 = asyncio.create_task(
            graph.ainvoke({"messages": [HumanMessage(content="Resume search", id="u-as-res-1")]}, CFG),
        )
        await asyncio.wait_for(respawned.wait(), timeout=5.0)
        await thread_stop.stop_by_user(TID)
        await asyncio.sleep(0.05)
        await turn1

        await exp_store.mark_started("as-resume-1")
        await _complete_autosearch(exp_store, run_state)
        await _assert_outbox_plan_and_deliver(
            store, client, model, request_id="req-u-as-res-1", expected_req_state_before="stopped",
        )
    finally:
        await _cancel_task(turn1)
        await run_wake.shutdown()
        await client.drain()
        await state_db.aclose_stores()


@pytest.mark.parametrize("crash_mode", ["dead_runner", "timeout"])
@pytest.mark.asyncio
async def test_start_crash_before_db_insert_exits_cleans_arm_and_does_not_block_sibling_is_last(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, crash_mode: str,
) -> None:
    from topdown_agent.runtime import run_table

    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(bridge, "AUTOSEARCH_REGISTER_TIMEOUT_SECONDS", 0.05)
    model = _ScriptedModel([lambda: _start_autosearch_call("tc-crash-win")])
    store, _exp_store, graph, client, run_state = await _setup_env(
        monkeypatch, tmp_path, model, patch_start_run=False,
    )
    spawned = asyncio.Event()

    async def fake_spawn_runner(**kw: Any) -> int:
        kw["outputs_dir"].mkdir(parents=True, exist_ok=True)
        if crash_mode == "dead_runner":
            (kw["outputs_dir"] / "runner.done").touch()
        run_state["outputs_dir"] = kw["outputs_dir"]
        spawned.set()
        return 4242

    monkeypatch.setattr(bridge, "_spawn_runner", fake_spawn_runner)
    monkeypatch.setattr(bridge, "_stop_runner", AsyncMock(return_value=True))

    turn1: asyncio.Task[Any] | None = None
    try:
        turn1 = asyncio.create_task(
            graph.ainvoke({"messages": [HumanMessage(content="Optimize search", id="u-as-crash-1")]}, CFG),
        )
        await asyncio.wait_for(spawned.wait(), timeout=5.0)
        await store.create_run(
            run_id="run-sib-1", thread_id=TID, panel="top-down", tab_id="tab-1",
            job_group_id="grp-sib-1", plan={"steps": []}, request_id="req-u-as-crash-1",
        )
        await store.transition_run(run_id="run-sib-1", to="RUNNING")
        await run_wake.arm(None, job_id="grp-sib-1", thread_id=TID, config=CFG, report=None, get_store=lambda: store)

        await thread_stop.stop_by_user(TID)
        await asyncio.sleep(0.05)
        await turn1

        deadline = asyncio.get_running_loop().time() + 1.0
        while asyncio.get_running_loop().time() < deadline:
            async with store.database.read() as conn:
                inflight = [r.run_id for r in await run_table.jobs_in_flight(conn, "req-u-as-crash-1")]
            if inflight == ["run-sib-1"]:
                break
            await asyncio.sleep(0.02)
        async with store.database.read() as conn:
            assert [r.run_id for r in await run_table.jobs_in_flight(conn, "req-u-as-crash-1")] == ["run-sib-1"]
        assert await _fetch_outbox(store, TID) == []

        await store.finish_run(run_id="run-sib-1", aggregate_status="COMPLETED")
        sib_rows = await _wait_outbox(store, TID)
        assert len(sib_rows) == 1 and sib_rows[0]["is_last"] == 1
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
        await asyncio.wait_for(client.drain(), timeout=5.0)
        after = await _fetch_outbox(store, TID)
        assert after[0]["delivered_as"] == "run" and len(client.created) == 1
    finally:
        await _cancel_task(turn1)
        await run_wake.shutdown()
        await client.drain()
        await state_db.aclose_stores()
