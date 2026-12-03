"""Exercise background wake delivery through the graph after a user stop."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from tests.helpers.state import state_env
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import hooks, request_state, run_wake, thread_stop
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.request_scope import compile_agent_graph
from topdown_agent.agent.tools.file_ops import build_file_tools
from topdown_agent.agent.tools.knowledge import build_knowledge_tools
from topdown_agent.agent.tools.plan import build_plan_tools
from topdown_agent.runtime import state_db

TID = "22222222-2222-2222-2222-222222222222"
CFG = {"configurable": {"thread_id": TID, "ui_lang": "en"}}
WCFG = {"configurable": {"thread_id": TID, "assistant_id": "as-1", "ui_lang": "en"}}

async def _until(cond, timeout: float = 3.0) -> None:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not cond() and loop.time() < end:
        await asyncio.sleep(0.01)



class _Model:
    def __init__(self) -> None:
        self.seen: list[list[Any]] = []
        self.review_calls = 0
        self.on_call = None
        self.review_status = "complete"

    def bind_tools(self, *a, **k):
        return self

    def bind(self, **k):
        return self

    async def ainvoke(self, messages, config=None, **kw):
        if any("Ordinary task completion review" in str(m.content) for m in messages):
            self.review_calls += 1
            return AIMessage(content=json.dumps({
                "status": self.review_status, "remaining": ["more"] if self.review_status != "complete" else [],
                "next_step": "go on" if self.review_status != "complete" else "", "blocker": "",
                "deliverables": [], "attempted": [], "candidate_consistent": True, "latest_only": False,
                "claimed_completed": [], "missing_from_evidence": [],
            }))
        self.seen.append(messages)
        if self.on_call is not None:
            await self.on_call()
        return AIMessage(content=f"Analysis round {len(self.seen)}.")


class _Client:
    """Run client whose ``runs.create`` runs the real graph inline, with a controllable delay before opening."""

    def __init__(self, graph, model) -> None:
        self.graph, self.model = graph, model
        self.created: list[dict] = []
        self.history_updates: list[dict] = []
        self.completed = asyncio.Event()
        self.history_added = asyncio.Event()
        self.before_open = None
        self.running = False          # a run is still winding down on the thread
        client = self

        class _Runs:
            async def list(self, thread_id, limit=10, **k):
                return [{"run_id": "r-old", "status": "running"}] if client.running else []

            async def create(self, thread_id, assistant_id, **kw):
                msg = kw["input"]["messages"][0]
                if client.before_open is not None:
                    await client.before_open(thread_id)
                client.created.append({"id": msg["id"], "thread_id": thread_id})
                await client.graph.ainvoke({"messages": [HumanMessage(content=msg["content"], id=msg["id"],
                                  additional_kwargs=msg.get("additional_kwargs") or {})]}, CFG)
                client.completed.set()
                return {"run_id": f"r{len(client.created)}", "status": "success"}

        class _Threads:
            async def get(self, thread_id):
                return {"metadata": {}}

            async def get_state(self, thread_id):
                st = await client.graph.aget_state(CFG)
                msgs = [{"id": m.id, "type": m.type, "content": m.content}
                        for m in (st.values.get("messages") or [])]
                return {"values": {"messages": msgs}, "tasks": []}

            async def update_state(self, thread_id, values):
                client.history_updates.append({"thread_id": thread_id, **values})
                client.history_added.set()

        self.runs, self.threads = _Runs(), _Threads()


def _make(tmp_path: Path):
    adapter = AgentAdapter(Mock(), Mock(), tmp_path)
    for name in ("build_tree_context_cached", "build_recent_user_ops_block", "build_canvas_summary",
                 "build_unresolved_failures_block", "build_active_sweeps_block"):
        setattr(adapter, name, AsyncMock(return_value=""))
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    model = _Model()
    tools = build_file_tools(adapter) + build_plan_tools(adapter) + build_knowledge_tools(adapter)
    graph = compile_agent_graph(build_agent_graph(model, tools, adapter), checkpointer=MemorySaver(),
                                database=state_db.get_job_store().database)
    return _Client(graph, model), model


@pytest_asyncio.fixture(autouse=True)
async def _isolated(monkeypatch, tmp_path: Path):
    from topdown_agent.agent import wake_delivery

    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(wake_delivery, "MAX_POLL_SECONDS", 0.02)
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *a, **k: None)
    monkeypatch.setattr(hooks, "dispatch_title", lambda *a, **k: None)
    yield tmp_path
    await run_wake.shutdown()
    await state_db.aclose_stores()


async def _until(cond, timeout: float = 3.0) -> None:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not cond() and loop.time() < end:
        await asyncio.sleep(0.01)


async def _arm(client, gate: asyncio.Event, jid: str, status="COMPLETED", message="Job done."):
    from tests.helpers.state import seed_thread
    from topdown_agent.db.bootstrap import ensure_open

    store = state_db.get_job_store()
    await ensure_open(store.database)
    await seed_thread(store, TID)
    await store.create_run(
        run_id=jid, thread_id=TID, panel="bottom-up", tab_id=f"tab-{jid}", job_group_id=jid, plan={},
    )
    await store.transition_run(run_id=jid, to="RUNNING")
    task = asyncio.ensure_future(gate.wait())
    assert await run_wake.arm(task, job_id=jid, thread_id=TID, config=WCFG,
                              report=None, data={"output_dir": "/w/" + jid}, submitted="Submitted",
                              client=client, get_store=state_db.get_job_store)

    async def _settle() -> None:
        await task
        await store.finish_run(jid, aggregate_status=status)

    asyncio.get_running_loop().create_task(_settle())


@pytest.mark.asyncio
async def test_task_finishing_after_user_stop_wakes_the_agent_for_one_analysis_round(_isolated, persist_request_stop):
    tmp_path = _isolated
    client, model = _make(tmp_path)
    gate = asyncio.Event()
    await _arm(client, gate, "grp-a", message="Search finished with 42 hits.")
    await persist_request_stop(TID, user_message_id="u1")
    gate.set()
    await _until(lambda: len(model.seen) == 1 and not run_wake.pending_for(TID))

    assert [c["id"] for c in client.created] == ["do-not-render-run-wake-grp-a-a1-final"]
    seen_text = "\n".join(str(m.content) for m in model.seen[0])
    assert "grp-a" in seen_text and "COMPLETED" in seen_text
    assert not await thread_stop.is_stopped(TID)
    assert not run_wake.pending_for(TID)
    await asyncio.sleep(0.1)
    assert len(client.created) == 1 and len(model.seen) == 1


@pytest.mark.asyncio
async def test_notice_that_arrived_but_was_undelivered_at_the_moment_of_stop_is_delivered(
    _isolated, persist_request_stop,
):
    tmp_path = _isolated
    client, model = _make(tmp_path)
    client.running = True                           # the run being stopped is still winding down
    gate = asyncio.Event()
    await _arm(client, gate, "grp-b")
    gate.set()
    await _until(lambda: run_wake.pending_for(TID))
    await persist_request_stop(TID)   # stop lands while the notice waits
    await asyncio.sleep(0.1)
    assert client.created == []                     # still busy: nothing delivered yet
    client.running = False
    await _until(lambda: len(model.seen) == 1)
    assert [c["id"] for c in client.created] == ["do-not-render-run-wake-grp-b-a1-final"]
    assert not await thread_stop.is_stopped(TID)


@pytest.mark.asyncio
async def test_notice_held_by_the_previous_release_is_delivered_after_upgrade_restart(_isolated, persist_request_stop):
    from topdown_agent.db.bootstrap import ensure_open
    from topdown_agent.repos import wake_outbox

    tmp_path = _isolated
    client, model = _make(tmp_path)
    database = state_db.get_job_store().database
    await ensure_open(database)
    async with database.write() as tx:
        await wake_outbox.enqueue(
            tx, notice_id="grp-old", thread_id=TID, event="final",
            facts_json=json.dumps({
                "event": "final", "job_id": "grp-old", "job_kind": "workflow", "status": "COMPLETED",
                "report": "[Automatic notice, not written by the user] Old held report.",
                "assistant_id": "as-1", "config": WCFG, "is_last": True, "data": {},
            }),
        )
    await persist_request_stop(TID)
    assert await run_wake.resume(lambda: None, client=client) == 1
    await _until(lambda: len(model.seen) == 1 and not run_wake.pending_for(TID))
    assert [c["id"] for c in client.created] == ["do-not-render-run-wake-grp-old"]
    assert "Old held report." in "\n".join(str(m.content) for m in model.seen[0])
    assert not await thread_stop.is_stopped(TID)


@pytest.mark.asyncio
async def test_restart_while_stopped_still_takes_up_unfinished_obligations(
    _isolated, monkeypatch, persist_request_stop,
):
    from topdown_agent.agent import wake_delivery
    from topdown_agent.db.bootstrap import ensure_open
    from topdown_agent.repos import wake_outbox

    client, _ = _make(_isolated)
    database = state_db.get_job_store().database
    await ensure_open(database)
    async with database.write() as tx:
        await wake_outbox.enqueue(
            tx, notice_id="grp-r", thread_id=TID, event="final",
            facts_json=json.dumps({
                "event": "final", "job_id": "grp-r", "job_kind": "workflow", "status": "COMPLETED",
                "assistant_id": "as-1", "config": WCFG, "is_last": True, "data": {},
            }),
        )
    delivered: list[str] = []

    from topdown_agent.repos import wake_outbox

    async def _fake_deliver(db, row, **k):
        delivered.append(row["notice_id"])
        async with db.write() as tx:
            await wake_outbox.mark_delivered(tx, row["notice_id"], "run")
        return "run"

    monkeypatch.setattr(wake_delivery, "deliver_row", _fake_deliver)
    await persist_request_stop(TID)
    assert await run_wake.resume(lambda: None, client=client) == 1
    await _until(lambda: not run_wake.pending_for(TID))
    assert delivered == ["grp-r"]
    assert await thread_stop.is_stopped(TID)              # resume itself never restarts the stopped turn
    assert client.created == []


@pytest.mark.asyncio
async def test_user_stops_again_during_the_woken_round_only_interrupts_that_round(
    _isolated, monkeypatch, persist_request_stop,
):
    tmp_path = _isolated
    client, model = _make(tmp_path)
    monkeypatch.setattr(run_wake, "_client", lambda: client)
    monkeypatch.setattr(goal_mode, "load", lambda tid: None)

    stopped_again = asyncio.Event()

    async def stop_now():
        await thread_stop.stop_by_user(TID)
        stopped_again.set()
        await asyncio.sleep(30)

    gate = asyncio.Event()
    await _arm(client, gate, "grp-c")
    await persist_request_stop(TID)
    model.on_call = stop_now
    gate.set()
    await asyncio.wait_for(stopped_again.wait(), 3)
    await asyncio.sleep(0.2)
    assert await thread_stop.is_stopped(TID)              # the second stop stands
    assert len(client.created) == 1 and len(model.seen) == 1
    assert model.review_calls == 0                  # no completion review restarts the round


@pytest.mark.asyncio
async def test_several_tasks_finishing_one_after_another_are_each_delivered_once(_isolated, persist_request_stop):
    tmp_path = _isolated
    client, model = _make(tmp_path)
    g1, g2 = asyncio.Event(), asyncio.Event()
    await _arm(client, g1, "grp-1", message="First done.")
    await _arm(client, g2, "grp-2", message="Second done.")
    await persist_request_stop(TID)
    g1.set()
    await _until(lambda: len(client.created) == 1)
    g2.set()
    await _until(lambda: len(client.created) == 2 and not run_wake.pending_for(TID))
    await asyncio.sleep(0.1)
    assert [c["id"] for c in client.created] == [
        "do-not-render-run-wake-grp-1-a1-final", "do-not-render-run-wake-grp-2-a1-final"]
    assert not run_wake.pending_for(TID)


@pytest.mark.asyncio
async def test_goal_paused_by_stop_stays_paused_when_a_task_finishes_and_wakes_the_agent(_isolated, monkeypatch):
    tmp_path = _isolated
    client, model = _make(tmp_path)
    monkeypatch.setattr(run_wake, "_client", lambda: client)
    await asyncio.to_thread(goal_mode.create, TID, "objective")
    await thread_stop.stop_by_user(TID)
    assert goal_mode.load(TID)["status"] == "paused"
    gate = asyncio.Event()
    await _arm(client, gate, "grp-g")
    gate.set()
    await _until(lambda: len(model.seen) == 1 and not run_wake.pending_for(TID))
    await asyncio.sleep(0.1)
    assert [c["id"] for c in client.created] == ["do-not-render-run-wake-grp-g-a1-final"]
    assert goal_mode.load(TID)["status"] == "paused"   # resuming a goal stays a user action
    assert not goal_mode.is_active(TID)


@pytest.mark.asyncio
async def test_stopped_turn_still_does_not_continue_by_itself_after_the_wake_is_enabled(
    _isolated, persist_request_stop,
):
    """The interrupted turn's own completion review must not restart anything without a new event."""
    tmp_path = _isolated
    client, model = _make(tmp_path)
    model.review_status = "continue"
    await persist_request_stop(TID, user_message_id="u1")
    with pytest.raises(request_state.IllegalRequestTransition):
        await client.graph.ainvoke({"messages": [HumanMessage(content="Do it", id="u1")]}, CFG)
    assert await thread_stop.is_stopped(TID)
    assert client.created == [] and model.seen == []


@pytest.mark.asyncio
async def test_midrun_progress_wake_is_not_suppressed_by_a_stop(_isolated, monkeypatch, persist_request_stop):
    """Same rule as for completion notices: a stop does not silence a wake that would have come."""
    tmp_path = _isolated
    client, model = _make(tmp_path)
    monkeypatch.setattr(run_wake, "MIDRUN_WAKE_SECONDS", 0.01)
    gate = asyncio.Event()
    await persist_request_stop(TID)
    ob = {"job_id": "mid-1", "thread_id": TID, "assistant_id": "as-1", "config": WCFG}

    async def progress(_waited: float) -> dict:
        return {"step": "search", "percent": 50, "remaining_seconds": 30}

    watcher = asyncio.create_task(run_wake._watch_progress(ob, asyncio.ensure_future(gate.wait()), progress, client))
    await asyncio.wait_for(client.history_added.wait(), 3)
    gate.set()
    await watcher
    assert client.created == []
    assert client.history_updates
    msg = client.history_updates[0]["messages"][0]
    assert msg["id"].startswith("do-not-render-run-wake-mid-1-progress-")
    assert await thread_stop.is_stopped(TID)


def _park_goal_with_wrapup(status: str) -> None:
    from topdown_agent.agent import goal_store
    from topdown_agent.repos import wake_outbox

    created = goal_mode.create(TID, "objective")
    goal_mode.update(TID, lambda g: g.update({"status": status, "reason": "ended before the stop"}))

    async def _enq(db):
        async with db.write() as tx:
            await wake_outbox.enqueue(
                tx, notice_id=f"{created['goal_id']}-1-goal_closing",
                thread_id=TID, request_id=None, event="goal_closing",
            )

    goal_store._run_write(_enq)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["budget_paused", "waiting_user"])
async def test_wrapup_unsent_at_the_stop_is_dropped_so_a_wake_then_a_restart_starts_no_goal_turn(
        _isolated, monkeypatch, status):
    from topdown_agent.repos import wake_outbox

    tmp_path = _isolated
    client, model = _make(tmp_path)
    monkeypatch.setattr(run_wake, "_client", lambda: client)
    await asyncio.to_thread(_park_goal_with_wrapup, status)
    await thread_stop.stop_by_user(TID)
    parked = goal_mode.load(TID)
    assert parked["status"] == status and parked["reason"] == "ended before the stop"   # still shown on the panel
    async with state_db.get_job_store().database.read() as conn:
        assert not [r for r in await wake_outbox.pending(conn, thread_id=TID) if r["event"] == "goal_closing"]
    gate = asyncio.Event()
    await _arm(client, gate, "grp-w")
    gate.set()
    await _until(lambda: len(model.seen) == 1 and not run_wake.pending_for(TID))
    assert not await thread_stop.is_stopped(TID)
    await run_wake.shutdown()
    await goal_mode.shutdown()
    assert await goal_mode.resume(client) == 0       # the restart
    await asyncio.sleep(0.1)
    assert [c["id"] for c in client.created] == ["do-not-render-run-wake-grp-w-a1-final"]
    await goal_mode.shutdown()


@pytest.mark.asyncio
async def test_wrapup_unsent_at_the_stop_is_not_delivered_by_an_undone_session_delete(_isolated, monkeypatch):
    from topdown_agent.runtime import session_delete

    tmp_path = _isolated
    client, model = _make(tmp_path)
    monkeypatch.setattr(run_wake, "_client", lambda: client)
    await asyncio.to_thread(_park_goal_with_wrapup, "budget_paused")
    await thread_stop.stop_by_user(TID)
    gate = asyncio.Event()
    await _arm(client, gate, "grp-d")
    gate.set()
    await _until(lambda: len(model.seen) == 1 and not run_wake.pending_for(TID))
    assert not await thread_stop.is_stopped(TID)
    try:
        sdk = type("SDK", (), {"runs": client.runs, "threads": client.threads})()
        sv = session_delete.Services(state_db.get_job_store(), client=sdk)
        await session_delete._abort(sv, TID)
        await asyncio.sleep(0.1)
    finally:
        await goal_mode.shutdown()
    assert [c["id"] for c in client.created] == ["do-not-render-run-wake-grp-d-a1-final"]


@pytest.mark.asyncio
async def test_stop_landing_before_wake_opens_is_followed_by_one_wake_segment(
        _isolated, persist_request_stop):
    tmp_path = _isolated
    client, model = _make(tmp_path)
    raced = []

    async def stop_before_open(thread_id):
        await persist_request_stop(thread_id)
        raced.append(thread_id)

    client.before_open = stop_before_open
    gate = asyncio.Event()
    await _arm(client, gate, "grp-race", message="Search finished.")
    await persist_request_stop(TID, user_message_id="u1")
    gate.set()
    await _until(lambda: len(model.seen) == 1 and not run_wake.pending_for(TID))
    assert raced == [TID]
    assert [c["id"] for c in client.created] == ["do-not-render-run-wake-grp-race-a1-final"]
    assert len(model.seen) == 1
    assert not run_wake.pending_for(TID)
    assert not await thread_stop.is_stopped(TID)
