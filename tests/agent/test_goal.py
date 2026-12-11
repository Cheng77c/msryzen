"""Goal mode (docs/design/goal-mode.md): the worker continues an active goal on a
free thread and stops on the brakes; its bookkeeping survives races, lost
answers and restarts; approvals during a goal; the agent's tools.

The fake client plays langgraph's in-process one. ``on_turn`` stands in for the
agent: it is called with the continuation message of each run the worker starts
and returns what the agent did — whether it called a tool, how the run ended,
whether it closed the goal. ``before_create`` runs just before a run is created,
so a test can pause or delete the goal in the middle of the worker's step.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import time
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, Callable

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread, state_db_file, state_env
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import (
    goal_controller,
    goal_progress,
    goal_store,
    run_wake,
    wake,
    wake_delivery,
)
from topdown_agent.agent.request_state import ExitCode, SegmentExit, SegmentKind
from topdown_agent.agent.tools.goal import build_goal_tools
from topdown_agent.db.bootstrap import StateBootstrapError, ensure_open
from topdown_agent.repos import agent_requests, agent_segments, goals as goals_repo, wake_outbox
from topdown_agent.runtime import state_db

TID = "thread-1"


class _NotFound(Exception):
    response = SimpleNamespace(status_code=404)


class _ClientRuns:
    def __init__(self, client: _Client) -> None:
        self._c = client

    async def list(self, thread_id: str, limit: int = 10, offset: int = 0) -> list[dict]:
        if self._c.gone:
            raise _NotFound("404")
        extra = []
        if self._c.running_polls and offset == 0:
            self._c.running_polls -= 1
            extra = [{"status": "running", "created_at": "2000-01-01T00:00:00+00:00"}]
        return (extra + list(reversed(self._c.runs)))[offset:offset + limit]

    async def create(self, thread_id: str, assistant_id: str, **kw: Any) -> dict:
        c = self._c
        if c.before_create:
            hook, c.before_create = c.before_create, None
            await (hook() if inspect.iscoroutinefunction(hook) else asyncio.to_thread(hook))
        if c.refuse:
            c.refuse -= 1
            raise RuntimeError("409 Thread is already running a task")
        msg = kw["input"]["messages"][0]
        c.messages.append({"type": "human", "id": msg["id"], "content": msg["content"]})
        outcome = c.on_turn(msg) or {}
        n = len(c.runs) + 1
        if outcome.get("ran"):
            c.messages.append({"type": "ai", "id": f"ai{n}", "tool_calls": [
                {"name": "run_workflow", "id": f"c{n}", "args": {"action": "start"}}]})
            c.messages.append({"type": "tool", "tool_call_id": f"c{n}", "content": json.dumps({"ok": True})})
        elif outcome.get("acted"):
            c.messages.append({"type": "ai", "id": f"ai{n}", "tool_calls": [{"name": "bash", "id": "c"}]})
        elif outcome.get("model_failed"):
            meta = {"llm_error": "ServiceUnavailableError"}
            if outcome.get("retry_after"):
                meta["llm_retry_after"] = outcome["retry_after"]
            c.messages.append({"type": "ai", "id": f"ai{n}", "content": "unavailable", "response_metadata": meta})
        else:
            c.messages.append({"type": "ai", "id": f"ai{n}", "content": "ok"})
        run = {"run_id": f"r{n}", "status": outcome.get("status", "success"),
               "created_at": datetime.now(UTC).isoformat(),
               "kwargs": {"input": kw["input"]},
               "multitask_strategy": kw.get("multitask_strategy")}
        c.outcomes[run["run_id"]] = dict(outcome)
        c.runs.append(run)
        if c.lose_answer:
            c.lose_answer -= 1
            raise RuntimeError("connection reset while reading the answer")
        return {"run_id": run["run_id"]}

    async def join(self, thread_id: str, run_id: str) -> dict:
        if self._c.join_fails:
            self._c.join_fails -= 1
            raise RuntimeError("stream dropped while joining")
        return {}

    async def get(self, thread_id: str, run_id: str) -> dict:
        run = next((r for r in self._c.runs if r["run_id"] == run_id), None)
        if run is None:
            raise _NotFound("404 run not found")
        return run


class _ClientThreads:
    def __init__(self, client: _Client) -> None:
        self._c = client

    async def get(self, thread_id: str) -> dict:
        return {"metadata": self._c.metadata}

    async def get_state(self, thread_id: str) -> dict:
        vals: dict[str, Any] = {"messages": self._c.messages}
        if self._c.card:
            vals["request_id"] = "req-card"
        return {"values": vals, "tasks": [{"interrupts": [{"value": {}}]}] if self._c.card else []}

    async def update_state(self, thread_id: str, values: dict) -> dict:
        self._c.messages.extend(values.get("messages") or [])
        return {}


class _Client:
    def __init__(self, on_turn: Callable[[dict], dict]) -> None:
        self.on_turn = on_turn
        self.metadata: dict = {}
        self.running_polls = 0       # answer "a run is running" this many times
        self.card = False
        self.gone = False
        self.refuse = 0              # create refused as busy this many times
        self.lose_answer = 0         # create succeeds, its answer is lost
        self.join_fails = 0          # join raises this many times
        self.before_create: Callable[[], None] | None = None
        self.messages: list[dict] = []
        self.runs: list[dict] = []   # every run on the thread, oldest first
        self.outcomes: dict[str, dict[str, Any]] = {}
        self.settled: set[str] = set()
        self.runs_api, self.threads = _ClientRuns(self), _ClientThreads(self)


class _SDK:
    """What delivery / wake calls: ``client.runs`` and ``client.threads``."""

    def __init__(self, fake: _Client) -> None:
        self.runs = fake.runs_api
        self.threads = fake.threads


@pytest_asyncio.fixture(autouse=True)
async def _isolated(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    goal_controller.set_adapter_provider(None)
    yield
    goal_controller.set_adapter_provider(None)
    await goal_mode.shutdown()
    await state_db.aclose_stores()


async def _settle_fake_run(
    fake: _Client,
    run: dict[str, Any],
    *,
    tid: str = TID,
    seg_kind: str | None = None,
    extra_obs: dict[str, Any] | None = None,
    skip_backoff: bool = True,
) -> goal_controller.GoalEndEffect | None:
    fake.settled.add(run["run_id"])
    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)
    outcome = fake.outcomes.get(run["run_id"], {})
    sys_ev = (
        ((run.get("kwargs") or {}).get("input") or {}).get("messages", [{}])[0]
        .get("additional_kwargs", {})
        .get("system_event")
        or {}
    )
    seg_kind = seg_kind or sys_ev.get("kind") or SegmentKind.GOAL_CONTINUE
    seg_mode = sys_ev.get("mode") or ("report" if seg_kind == SegmentKind.GOAL_CLOSING else "continue")
    status = run.get("status", "success")
    if status == "interrupted":
        exit_name, exit_code = SegmentExit.WAITING_APPROVAL, None
    elif status == "error":
        exit_name, exit_code = SegmentExit.ERROR, None
    elif outcome.get("model_failed"):
        exit_name, exit_code = SegmentExit.ERROR, "LLM_UPSTREAM"
    else:
        exit_name, exit_code = SegmentExit.REPLY_DONE, outcome.get("exit_code")
    acted = bool(outcome.get("acted") or outcome.get("ran"))
    ts = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    seg_row = {
        "run_id": run["run_id"],
        "request_id": f"req-{tid}",
        "thread_id": tid,
        "segment_kind": seg_kind,
        "segment_mode": seg_mode,
        "started_at": ts,
        "ended_at": ts,
        "duration_ms": 10,
        "exit": exit_name,
        "exit_code": exit_code,
        "waiting_run_ids_json": "[]",
        "tool_calls": 1 if acted else 0,
        "input_tokens": int(outcome.get("input_tokens") or 0),
        "output_tokens": 0,
        "cache_read_tokens": int(outcome.get("cache_read_tokens") or 0),
        "app_version": "0.1.0",
    }
    seg_stub = SimpleNamespace(
        thread_id=tid,
        counters=SimpleNamespace(error_kinds={}, repeat_counts=lambda: {}),
        retry_after=outcome.get("retry_after"),
    )
    prep = await goal_controller.prepare_segment_end(db, seg_stub, seg_row)
    if prep is not None and extra_obs:
        prep = goal_controller.SegmentEndPrep(prep.goal_id, tid, {**prep.observations, **extra_obs})
    async with db.write() as tx:
        await tx.execute("INSERT OR IGNORE INTO threads (thread_id, created_at) VALUES (?, ?)", (tid, ts))
        await tx.execute(
            "INSERT OR IGNORE INTO agent_request (request_id, thread_id, state, opened_by, created_at, updated_at) "
            "VALUES (?, ?, 'done', 'goal', ?, ?)",
            (f"req-{tid}", tid, ts, ts),
        )
        await agent_segments.insert(tx, seg_row)
        eff = await goal_controller.apply_segment_end(tx, seg_row, prep)
        if skip_backoff:
            await tx.execute("UPDATE wake_outbox SET next_try_at = NULL WHERE thread_id = ?", (tid,))
    if outcome.get("close"):
        await asyncio.to_thread(goal_mode.set_status, tid, outcome["close"], "done")
        async with db.write() as tx:
            await wake_outbox.drop_pending_goal_events(tx, tid)
    if eff is not None and eff.verify_goal_id:
        await goal_controller._run_verify_task(db, goal_id=eff.verify_goal_id, thread_id=tid)
    return eff


async def _run_until_stopped(fake: _Client, *, tid: str = TID, max_steps: int = 40) -> dict | None:
    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)
    settled = fake.settled
    for _ in range(max_steps):
        counts = await wake_delivery.deliver_pending(
            db, client=_SDK(fake), get_store=state_db.get_job_store, thread_id=tid,
        )
        if counts.get("retry"):
            async with db.write() as tx:
                await tx.execute("UPDATE wake_outbox SET next_try_at = NULL WHERE thread_id = ?", (tid,))
        new_runs = [r for r in fake.runs if r["run_id"] not in settled]
        for run in new_runs:
            settled.add(run["run_id"])
            await _settle_fake_run(fake, run, tid=tid)
        if not counts or (not new_runs and not counts.get("retry")):
            break
    return await asyncio.to_thread(goal_mode.load, tid)


def _texts(fake: _Client) -> list[str]:
    return [r["kwargs"]["input"]["messages"][0]["content"] for r in fake.runs
            if r.get("kwargs", {}).get("input")]


# ── storage ──────────────────────────────────────────────────────────────────


def test_create_refuses_a_second_unfinished_goal():
    goal_mode.create(TID, "reproduce the paper")
    with pytest.raises(goal_mode.GoalError):
        goal_mode.create(TID, "something else")
    goal_mode.set_status(TID, "complete", "done")
    assert goal_mode.create(TID, "next")["status"] == "active"


def test_create_rejects_an_empty_objective_and_bad_ids():
    with pytest.raises(goal_mode.GoalError):
        goal_mode.create(TID, "   ")
    with pytest.raises(goal_mode.GoalError):
        goal_mode.load("../etc")


def test_update_does_not_touch_another_goal_or_recreate_a_deleted_one():
    old = goal_mode.create(TID, "g")
    goal_mode.delete(TID)
    assert goal_mode.update(TID, lambda g: g.__setitem__("turns", 9), goal_id=old["goal_id"]) is None
    assert goal_mode.load(TID) is None
    goal_mode.create(TID, "h")
    assert goal_mode.update(TID, lambda g: g.__setitem__("turns", 9), goal_id=old["goal_id"]) is None
    assert goal_mode.load(TID)["turns"] == 0


# ── the worker ───────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_continues_until_the_agent_marks_it_complete():
    await asyncio.to_thread(goal_mode.create, TID, "reproduce figure 3")
    turns = iter([{"acted": True}, {"acted": True}, {"acted": True, "close": "complete"}])
    fake = _Client(lambda msg: next(turns))
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "complete" and goal["turns"] == 3
    first = fake.runs[0]["kwargs"]["input"]["messages"][0]
    assert first["id"].startswith(wake.NOTICE_ID_PREFIX)
    assert "reproduce figure 3" in first["content"]
    assert fake.runs[0]["multitask_strategy"] == "reject"
    assert "inflight" not in goal


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", ["running", "card", "run_wake"])
async def test_waits_while_the_thread_is_busy(busy):
    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)
    await asyncio.to_thread(goal_mode.create, TID, "g")
    fake = _Client(lambda msg: {"acted": True, "close": "complete"})
    if busy == "running":
        fake.running_polls = 10 ** 6
    elif busy == "card":
        fake.card = True
        ts = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        async with db.write() as tx:
            await tx.execute("INSERT OR IGNORE INTO threads (thread_id, created_at) VALUES (?, ?)", (TID, ts))
            await agent_requests.insert(
                tx, {"request_id": "req-card", "thread_id": TID, "state": "waiting_approval",
                     "opened_by": "goal", "created_at": ts, "updated_at": ts},
            )
    else:                                   # higher-priority report waits ahead of goal_continue
        async with db.write() as tx:
            await wake_outbox.enqueue(tx, notice_id="job1", thread_id=TID, event="final", facts_json="{}")
    await wake_delivery.deliver_pending(db, client=_SDK(fake), get_store=state_db.get_job_store, thread_id=TID)
    if busy == "run_wake":
        assert len(fake.runs) == 1
        ev = fake.runs[0]["kwargs"]["input"]["messages"][0]["additional_kwargs"]["system_event"]
        assert ev["kind"] == "run_wake"
    else:
        assert fake.runs == []
    fake.running_polls, fake.card = 0, False
    if busy == "card":
        async with db.write() as tx:
            await tx.execute("UPDATE agent_request SET state = 'done' WHERE request_id = 'req-card'")
    await wake_delivery.deliver_pending(db, client=_SDK(fake), get_store=state_db.get_job_store, thread_id=TID)
    expected = 2 if busy == "run_wake" else 1
    assert len(fake.runs) == expected


@pytest.mark.asyncio
async def test_the_first_turn_is_left_to_the_users_own_message():
    """A goal created with the user's message does not pre-enqueue goal_continue until that segment ends."""
    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)
    await asyncio.to_thread(goal_mode.create, TID, "g", origin="user-msg-1")
    fake = _Client(lambda msg: {"acted": True, "close": "complete"})
    await wake_delivery.deliver_pending(db, client=_SDK(fake), get_store=state_db.get_job_store, thread_id=TID)
    assert fake.runs == []
    await _settle_fake_run(fake, {"run_id": "user-1", "status": "success", "kwargs": {}}, seg_kind=SegmentKind.USER)
    goal = await _run_until_stopped(fake)
    assert len(fake.runs) == 1 and goal["status"] == "complete"


@pytest.mark.asyncio
async def test_a_goal_set_through_the_api_alone_starts_after_the_grace():
    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)
    await asyncio.to_thread(goal_mode.create, TID, "g")
    fake = _Client(lambda msg: {"acted": True, "close": "complete"})
    await wake_delivery.deliver_pending(db, client=_SDK(fake), get_store=state_db.get_job_store, thread_id=TID)
    assert len(fake.runs) == 1


@pytest.mark.asyncio
async def test_a_start_refused_as_busy_is_not_counted_as_a_turn():
    await asyncio.to_thread(goal_mode.create, TID, "g")
    fake = _Client(lambda msg: {"acted": True, "close": "complete"})
    fake.refuse = 2
    goal = await _run_until_stopped(fake)
    assert len(fake.runs) == 1 and goal["turns"] == 1


@pytest.mark.asyncio
async def test_a_lost_answer_is_found_again_and_counted_once():
    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)
    await asyncio.to_thread(goal_mode.create, TID, "g")
    turns = iter([{"acted": True}, {"acted": True, "close": "complete"}])
    fake = _Client(lambda msg: next(turns))
    fake.lose_answer = 1
    res1 = await wake_delivery.deliver_pending(db, client=_SDK(fake), get_store=state_db.get_job_store, thread_id=TID)
    assert res1.get("retry") == 1 and len(fake.runs) == 1
    async with db.write() as tx:
        await tx.execute("UPDATE wake_outbox SET next_try_at = NULL WHERE thread_id = ?", (TID,))
    res2 = await wake_delivery.deliver_pending(db, client=_SDK(fake), get_store=state_db.get_job_store, thread_id=TID)
    assert res2.get("already_delivered") == 1 and len(fake.runs) == 1
    await _settle_fake_run(fake, fake.runs[0])
    goal = await _run_until_stopped(fake)
    assert len(fake.runs) == 2 and goal["turns"] == 2


@pytest.mark.asyncio
async def test_a_failed_join_is_settled_later_exactly_once():
    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)
    await asyncio.to_thread(goal_mode.create, TID, "g")
    turns = iter([{"status": "error"}, {"acted": True, "close": "complete"}])
    fake = _Client(lambda msg: next(turns))
    await wake_delivery.deliver_pending(db, client=_SDK(fake), get_store=state_db.get_job_store, thread_id=TID)
    eff1 = await _settle_fake_run(fake, fake.runs[0])
    assert eff1 is not None
    # Replaying accounting with the same run_id is a no-op.
    replay_goal = goal_controller.account(goal_mode.load(TID), {"run_id": fake.runs[0]["run_id"]})
    assert replay_goal["turns"] == 1 and goal_mode.load(TID)["error_streak"] == 1
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "complete" and goal["turns"] == 2
    assert goal["error_streak"] == 0


@pytest.mark.asyncio
async def test_after_a_restart_the_inflight_turn_is_settled_not_repeated():
    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)
    created = await asyncio.to_thread(goal_mode.create, TID, "g")
    nid = goal_controller.notice_id(created["goal_id"], 0, "goal_continue")
    mid = f"{wake.NOTICE_ID_PREFIX}{nid}"
    fake = _Client(lambda msg: {"acted": True, "close": "complete"})
    # A previous process created this run before crash and outbox remained undelivered.
    fake.runs.append({"run_id": "r0", "status": "success", "created_at": "x",
                      "kwargs": {"input": {"messages": [{"id": mid}]}}})
    fake.messages += [{"type": "human", "id": mid},
                      {"type": "ai", "id": "a", "tool_calls": [{"name": "bash"}]}]
    fake.outcomes["r0"] = {"acted": True}
    res = await wake_delivery.deliver_pending(db, client=_SDK(fake), get_store=state_db.get_job_store, thread_id=TID)
    assert res.get("already_delivered") == 1 and len(fake.runs) == 1
    await _settle_fake_run(fake, fake.runs[0])
    goal = await _run_until_stopped(fake)
    assert goal["turns"] == 2 and len(fake.runs) == 2 and goal["status"] == "complete"


@pytest.mark.asyncio
async def test_pausing_during_a_start_is_not_overwritten():
    await asyncio.to_thread(goal_mode.create, TID, "g")
    fake = _Client(lambda msg: {"acted": False})
    fake.before_create = lambda: goal_mode.set_status(TID, "paused", "by the user")
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "paused"
    assert "inflight" not in goal and goal["empty_streak"] == 0


@pytest.mark.asyncio
async def test_deleting_during_a_start_does_not_bring_the_goal_back():
    await asyncio.to_thread(goal_mode.create, TID, "g")
    fake = _Client(lambda msg: {"acted": True})
    fake.before_create = lambda: goal_mode.delete(TID)
    assert await _run_until_stopped(fake) is None


@pytest.mark.asyncio
async def test_a_turn_stopped_at_an_approval_card_is_not_an_error():
    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)
    created = await asyncio.to_thread(goal_mode.create, TID, "g")
    fake = _Client(lambda msg: {"acted": True, "close": "complete"})
    for i in range(3):
        await _settle_fake_run(
            fake, {"run_id": f"r-int-{i}", "status": "interrupted", "kwargs": {}}, extra_obs={"acted": True},
        )
    mid_goal = await asyncio.to_thread(goal_mode.load, TID)
    assert mid_goal["status"] == "active" and mid_goal["error_streak"] == 0 and mid_goal["turns"] == 3
    async with db.write() as tx:
        await wake_outbox.drop_pending_goal_events(tx, TID)
        await goal_controller.enqueue_goal_event_tx(tx, TID, created["goal_id"], "goal_continue", seq="resume-4")
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "complete" and goal["turns"] == 4


@pytest.mark.asyncio
async def test_three_turns_without_any_action_block_the_goal():
    await asyncio.to_thread(goal_mode.create, TID, "g")
    goal = await _run_until_stopped(_Client(lambda msg: {"acted": False}))
    assert goal["status"] == "waiting_user" and goal["wait_kind"] == "empty_turns"
    assert goal["turns"] == goal_mode.EMPTY_LIMIT and goal["reason"] == ""


@pytest.mark.asyncio
async def test_an_action_resets_the_empty_streak():
    await asyncio.to_thread(goal_mode.create, TID, "g")
    turns = iter([{"acted": False}, {"acted": False}, {"acted": True},
                  {"acted": False}, {"acted": True, "close": "complete"}])
    goal = await _run_until_stopped(_Client(lambda msg: next(turns)))
    assert goal["status"] == "complete" and goal["turns"] == 5


@pytest.mark.asyncio
async def test_three_failed_turns_block_the_goal():
    await asyncio.to_thread(goal_mode.create, TID, "g")
    goal = await _run_until_stopped(_Client(lambda msg: {"status": "error"}))
    assert goal["status"] == "paused" and goal["cause"] == "turn_errors"


@pytest.mark.asyncio
async def test_budget_ends_with_one_wrap_up_turn_even_after_a_busy_refusal():
    await asyncio.to_thread(goal_mode.create, TID, "g", max_turns=2)
    fake = _Client(lambda msg: {"acted": True})
    real_create = fake.runs_api.create
    refused = {"n": 0}

    async def create(thread_id, assistant_id, **kw):
        if "used its budget" in kw["input"]["messages"][0]["content"] and not refused["n"]:
            refused["n"] = 1
            raise RuntimeError("409 Thread is already running a task")
        return await real_create(thread_id, assistant_id, **kw)

    fake.runs_api.create = create
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "budget_paused" and "wrapup" not in goal
    texts = _texts(fake)
    assert len(texts) == 3 and "used its budget" in texts[-1]


@pytest.mark.asyncio
async def test_wrapup_not_delivered_after_resume_before_delivery() -> None:
    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)
    created = await asyncio.to_thread(goal_mode.create, TID, "g", origin="u-wrap")
    await asyncio.to_thread(
        goal_mode.update, TID,
        lambda g: g.update({
            "status": "waiting_user",
            "wait_kind": "sample_manifest",
            "wait_params": {"names": ["b1"]},
            "awaiting_manifest": True,
            "active_since": None,
        }),
    )
    async with db.write() as tx:
        await goal_controller.enqueue_goal_event_tx(tx, TID, created["goal_id"], "goal_closing", seq="w1")
    resumed = await asyncio.to_thread(goal_store.resume_manifest_wait, TID)
    assert resumed is not None and resumed["status"] == "active"

    # Manual resume from waiting_user with pending goal_closing also drops goal_closing before delivery.
    await asyncio.to_thread(
        goal_mode.update, TID,
        lambda g: g.update({"status": "waiting_user", "wait_kind": "no_progress", "active_since": None}),
    )
    async with db.write() as tx:
        await goal_controller.enqueue_goal_event_tx(tx, TID, created["goal_id"], "goal_closing", seq="w-manual")
    manual_resumed = await asyncio.to_thread(goal_mode.set_status, TID, "active")
    assert manual_resumed is not None

    # Even if a stale goal_closing row reaches delivery, active goals never receive goal_closing.
    fake = _Client(lambda _msg: {"acted": True})
    async with db.write() as tx:
        await wake_outbox.drop_pending_goal_events(tx, TID)
        await wake_outbox.enqueue(
            tx, notice_id=goal_controller.notice_id(created["goal_id"], "w2", "goal_closing"),
            thread_id=TID, event="goal_closing",
            facts_json=json.dumps({"goal_id": created["goal_id"]}),
        )
    await wake_delivery.deliver_pending(db, client=_SDK(fake), get_store=state_db.get_job_store, thread_id=TID)
    assert fake.runs == []
    assert "used its budget" not in goal_mode.wrapup_prompt(manual_resumed)


@pytest.mark.asyncio
async def test_deliver_wrapup_keeps_wrapup_until_closing_run_completes_and_blocks_extend() -> None:
    from topdown_agent.agent.goal_state import GoalConflictError

    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)
    created = await asyncio.to_thread(goal_mode.create, TID, "g", max_turns=1, origin="u-ext")
    await asyncio.to_thread(
        goal_mode.update, TID,
        lambda g: g.update({"status": "budget_paused", "limit": "turns", "turns": 1, "active_since": None}),
    )
    async with db.write() as tx:
        await tx.execute(
            "INSERT OR IGNORE INTO threads (thread_id, created_at) VALUES (?, '2026-11-24T00:00:00Z')", (TID,),
        )
        await agent_requests.insert(tx, {
            "request_id": f"req-{TID}", "thread_id": TID, "state": "waiting_user",
            "opened_by": "goal", "last_exit": "reply_done",
        })
        await goal_controller.enqueue_goal_event_tx(tx, TID, created["goal_id"], "goal_closing", seq="c1")

    with pytest.raises(GoalConflictError):
        await asyncio.to_thread(goal_store.extend_goal, TID, {"turns": 5})

    fake = _Client(lambda _msg: {})
    await wake_delivery.deliver_pending(db, client=_SDK(fake), get_store=state_db.get_job_store, thread_id=TID)
    assert len(fake.runs) == 1
    async with db.write() as tx:
        await tx.execute(
            "UPDATE agent_request SET state = 'working', current_run_id = 'r-close', "
            "current_segment_kind = 'goal_closing', current_segment_started_at = '2026-11-24T00:00:00Z' "
            "WHERE request_id = ?",
            (f"req-{TID}",),
        )
    with pytest.raises(GoalConflictError):
        await asyncio.to_thread(goal_store.extend_goal, TID, {"turns": 5})
    async with db.write() as tx:
        await tx.execute(
            "UPDATE agent_request SET state = 'done', current_run_id = NULL, "
            "current_segment_kind = NULL, current_segment_started_at = NULL WHERE request_id = ?",
            (f"req-{TID}",),
        )
    extended = await asyncio.to_thread(goal_store.extend_goal, TID, {"turns": 5})
    assert extended["status"] == "active" and extended["budget"]["max_turns"] == 6


@pytest.mark.asyncio
async def test_a_paused_goal_is_not_continued():
    await asyncio.to_thread(goal_mode.create, TID, "g")
    await asyncio.to_thread(goal_mode.set_status, TID, "paused", "by the user")
    fake = _Client(lambda msg: {"acted": True})
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "paused" and fake.runs == []


@pytest.mark.asyncio
async def test_resuming_while_the_worker_leaves_keeps_a_worker():
    """Pausing drops pending goal_continue; resuming enqueues a fresh continuation and completes."""
    await asyncio.to_thread(goal_mode.create, TID, "g")
    await asyncio.to_thread(goal_mode.set_status, TID, "paused", "user")
    await asyncio.to_thread(goal_mode.set_status, TID, "active", "user")
    fake = _Client(lambda msg: {"acted": True, "close": "complete"})
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "complete" and len(fake.runs) == 1


@pytest.mark.asyncio
async def test_a_deleted_thread_drops_the_worker():
    await asyncio.to_thread(goal_mode.create, TID, "g")
    fake = _Client(lambda msg: {"acted": True})
    fake.gone = True
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "active" and fake.runs == []


@pytest.mark.asyncio
async def test_resume_arms_only_goals_with_work_left():
    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)
    await asyncio.to_thread(goal_mode.create, TID, "g")
    await asyncio.to_thread(goal_mode.create, "thread-2", "h")
    await asyncio.to_thread(goal_mode.set_status, "thread-2", "paused", "")
    fake = _Client(lambda msg: {"acted": True, "close": "complete"})
    await wake_delivery.deliver_pending(db, client=_SDK(fake), get_store=state_db.get_job_store)
    assert len(fake.runs) == 1
    assert "thread-2" not in [r["kwargs"]["input"]["messages"][0]["content"] for r in fake.runs]


@pytest.mark.asyncio
async def test_a_lost_answer_is_found_beyond_the_first_page_of_runs():
    created = await asyncio.to_thread(goal_mode.create, TID, "g")
    nid = goal_controller.notice_id(created["goal_id"], 0, "goal_continue")
    mid = f"{wake.NOTICE_ID_PREFIX}{nid}"
    fake = _Client(lambda msg: {"acted": True, "close": "complete"})
    fake.runs.append({"run_id": "r0", "status": "success", "created_at": "x",
                      "kwargs": {"input": {"messages": [{"id": mid}]}}})
    fake.runs += [{"run_id": f"u{i}", "status": "success", "created_at": "x", "kwargs": {}}
                  for i in range(150)]         # 150 newer runs push it off the first page
    fake.settled.update(f"u{i}" for i in range(150))
    fake.messages.append({"type": "human", "id": mid})
    fake.outcomes["r0"] = {"acted": True}
    await _settle_fake_run(fake, fake.runs[0])
    goal = await _run_until_stopped(fake)
    assert goal["turns"] == 2                  # found in thread state, counted, then one more turn


@pytest.mark.asyncio
async def test_a_run_that_disappeared_is_dropped_not_mistaken_for_a_gone_thread():
    await asyncio.to_thread(goal_mode.create, TID, "g")
    fake = _Client(lambda msg: {"acted": True, "close": "complete"})
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "complete" and "inflight" not in goal and len(fake.runs) == 1


@pytest.mark.asyncio
async def test_legacy_disk_goal_without_id_is_ignored_on_resume(tmp_path):
    legacy_dir = state_db_file(tmp_path).with_name("goals")
    legacy_dir.mkdir(parents=True)
    (legacy_dir / f"{TID}.json").write_text(json.dumps({
        "thread_id": TID, "objective": "g", "status": "active", "created_at": 0,
        "turns": 0, "budget": {"max_turns": 60, "max_hours": 1e9}, "kicked_off": True}))
    fake = _Client(lambda msg: {"acted": True, "close": "complete"})
    assert await goal_mode.resume(_SDK(fake)) == 0
    assert goal_mode.load(TID) is None and fake.runs == []


@pytest.mark.asyncio
async def test_a_wrap_up_is_not_sent_for_a_goal_deleted_meanwhile():
    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)
    await asyncio.to_thread(goal_mode.create, TID, "g", max_turns=0)
    fake = _Client(lambda msg: {"acted": True})
    await asyncio.to_thread(goal_mode.delete, TID)
    res = await wake_delivery.deliver_pending(db, client=_SDK(fake), get_store=state_db.get_job_store, thread_id=TID)
    assert res.get("run", 0) == 0 and "history" in res and fake.runs == [] and fake.messages == []


def test_pause_or_resume_cannot_reopen_a_closed_goal():
    goal_mode.create(TID, "g")
    goal_mode.set_status(TID, "complete", "done")
    with pytest.raises(goal_mode.GoalError):
        goal_mode.set_status(TID, "active", "", allowed_from=("paused", "active"))
    assert goal_mode.load(TID)["status"] == "complete"


def test_a_goal_sent_with_a_run_is_created_once_on_that_thread():
    first = goal_mode.from_run(TID, "reproduce", "msg-1", {"configurable": {"ui_lang": "en", "model_id": "custom"}})
    assert first["origin"] == "msg-1" and first["config"]["configurable"]["ui_lang"] == "en"
    assert first["config"]["configurable"]["model_id"] == "custom"
    assert goal_mode.from_run(TID, "reproduce", "msg-1", None) is None     # same run again
    goal_mode.set_status(TID, "complete", "done")
    assert goal_mode.from_run(TID, "reproduce", "msg-1", None) is None     # closed in that run
    assert goal_mode.from_run(TID, "next", "msg-2", None)["objective"] == "next"


def test_continuations_are_automatic_notices():
    assert goal_mode.is_notice({"id": f"{goal_mode.NOTICE_ID_PREFIX}x"})
    assert not goal_mode.is_notice({"id": "run-1"})
    assert goal_mode.NOTICE_ID_PREFIX.startswith("do-not-render-")


# ── approvals ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("code,unsandboxed,rules,expected", [
    ("high_risk_auto", False, None, True),
    ("needs_approval", False, None, True),
    ("bash_command", False, ["workspace-write"], True),
    ("bash_commands", False, ["interpreter-script", "data-filter"], True),
    ("bash_command", False, ["rm"], False),                  # deleting stays the user's
    ("bash_command", False, ["find-destructive"], False),    # -fprint writes through links
    ("bash_commands", False, ["workspace-write", "rmdir-truncate"], False),
    ("bash_command", False, ["permission-change"], False),   # chmod reaches the original
    ("bash_command", False, None, False),                    # rules unknown: not blind
    ("bash_unparsed", False, None, False),
    ("bash_command", True, ["workspace-write"], False),      # no sandbox on the desktop
    ("outside_workspace", False, None, False),
    ("destructive", False, None, False),
    ("overwrite_file", False, None, False),
    ("bash_overwrite", False, ["workspace-write"], False),
    ("every_call", False, None, False),
    ("unregistered_tool", False, None, False),
    ("unsandboxed_code", True, None, False),
    ("quota_active_jobs", False, None, False),
    (None, False, None, False),
])
def test_what_a_goal_approves(code, unsandboxed, rules, expected):
    goal_mode.create(TID, "g")
    args = {"rules": rules} if rules is not None else None
    assert goal_mode.auto_approves(TID, code, unsandboxed=unsandboxed, code_args=args) is expected


def test_what_is_not_approved_is_declined_not_carded():
    goal_mode.create(TID, "g")
    for code in ("outside_workspace", "overwrite_file", "every_call", "unregistered_tool",
                 "bash_unparsed", "quota_active_jobs"):
        assert goal_mode.review_ask(TID, code, unsandboxed=False) == "decline"
    goal_mode.set_status(TID, "paused", "")
    assert goal_mode.review_ask(TID, "outside_workspace", unsandboxed=False) is None


def test_nothing_is_approved_without_an_active_goal():
    assert not goal_mode.auto_approves(TID, "high_risk_auto", unsandboxed=False)
    goal_mode.create(TID, "g")
    goal_mode.set_status(TID, "paused", "")
    assert not goal_mode.auto_approves(TID, "high_risk_auto", unsandboxed=False)


def test_bash_asks_carry_their_rules(tmp_path, monkeypatch):
    """The gate hands goal mode the rule ids a shell command matched."""
    from topdown_agent.agent import bash_rules
    from topdown_agent.agent.permissions import decide

    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    dec = decide("bash", {"commands": "rm out.txt"}, {"approval_mode": "auto"},
                 workspace_root=str(tmp_path))
    if dec.code != "bash_command":
        pytest.skip(f"bash parser unavailable here ({dec.code})")
    assert dec.code_args["rules"] == ["rm"]
    goal_mode.create(TID, "g")
    assert not goal_mode.auto_approves(TID, dec.code, unsandboxed=False, code_args=dec.code_args)


@pytest.mark.parametrize("commands", ["", "   ", None])
def test_an_empty_shell_command_is_answered_not_carded(tmp_path, commands):
    """An approval card for nothing would stop a goal until someone clicked it."""
    from topdown_agent.agent.permissions import decide

    dec = decide("bash", {"commands": commands}, {"approval_mode": "auto"},
                 workspace_root=str(tmp_path))
    assert dec.behavior == "deny" and "empty" in dec.reason


# ── the agent's tools ────────────────────────────────────────────────────────


def _tools() -> dict:
    return {t.name: t for t in build_goal_tools(adapter=None)}


def _freeze(tid: str = TID, check_kind: str = "artifact") -> None:
    from topdown_agent.agent import goal_ledger

    goal = goal_mode.load(tid)
    goal_ledger._freeze_sync(tid, [{
        "excerpt": str(goal["objective"]),
        "source": "objective",
        "check_kind": check_kind,
        "acceptance": "objective met",
    }])


def _claim_payload(kind: str = "judgment", text: str = "done", path: str = "out.tsv",
                   call_id: str = "c-w1", note: str | None = None, run_id: str | None = None) -> dict:
    if kind == "file":
        ev = [{"kind": "file", "path": path, "produced_by": f"call:{call_id}"}]
    else:
        first = {"kind": "run", "run_id": run_id} if run_id else {"kind": "file", "path": path}
        ev = [first, {"kind": "judgment", "text": text, "refs": ["R1#0"]}]
    out: dict = {"action": "claim", "requirements": [{"id": "R1", "outcome": "met", "evidence": ev}]}
    if note is not None:
        out["note"] = note
    return out


async def _call(name: str, turn: str = "", adapter: Any = None, **args) -> dict:
    """Call a goal tool as a run would; ``turn`` is the automatic segment run_id."""
    configurable = {"thread_id": TID}
    if turn:
        configurable["run_id"] = turn
    tools = _tools() if adapter is None else {t.name: t for t in build_goal_tools(adapter=adapter)}
    out = await tools[name].coroutine(**args, config={"configurable": configurable})
    return json.loads(out)


# ── completion and blocked, through the real tool ────────────────────────────


@pytest.mark.asyncio
async def test_agent_may_not_pause_and_needs_a_reason():
    await asyncio.to_thread(goal_mode.create, TID, "g")
    await asyncio.to_thread(_freeze)
    assert (await _call("update_goal", action="pause", reason="x"))["ok"] is False
    assert (await _call("update_goal", action="claim"))["ok"] is False
    assert (await _call("update_goal", action="needs_user", reason=""))["ok"] is False
    assert goal_mode.load(TID)["status"] == "active"


@pytest.mark.asyncio
async def test_claim_in_turn_is_verified_by_platform_and_closes(tmp_path):
    from topdown_agent.workspace import ledger as ws_ledger

    ws = tmp_path / "ws"
    ws.mkdir()
    await asyncio.to_thread(goal_mode.create, TID, "g", origin="u-claim")
    out = ws / "out.tsv"
    out.write_text("col\n1\n", encoding="utf-8")
    ws_ledger.record_write(ws, TID, out, "write_file")
    await asyncio.to_thread(_freeze, TID, "artifact")
    adp = SimpleNamespace(_workspace_root=ws, _resolver=None)
    goal_controller.set_adapter_provider(lambda: adp)

    env = await _call("update_goal", adapter=adp, **_claim_payload("file", note="deliverable ready"))
    assert env["ok"] and "platform verification" in env["message"]
    dup = await _call("update_goal", adapter=adp, **_claim_payload("file", note="again"))
    assert not dup["ok"] and dup["error_code"] == "GOAL_CLAIM_PENDING"
    assert goal_mode.load(TID)["status"] == "active"

    prompts: list[str] = []

    async def capture_create(thread_id, assistant_id, **kw):
        prompts.append(kw["input"]["messages"][0]["content"])
        return await real_create(thread_id, assistant_id, **kw)

    fake = _Client(lambda msg: {})
    real_create = fake.runs_api.create
    fake.runs_api.create = capture_create
    await _settle_fake_run(fake, {"run_id": "u-claim", "status": "success", "kwargs": {}})
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "complete"
    assert len(prompts) == 1 and "closed as complete" in prompts[0]


@pytest.mark.asyncio
async def test_failed_verification_withdraws_claim_and_injects_feedback_in_continuation(tmp_path):
    from topdown_agent.workspace import ledger as ws_ledger

    ws = tmp_path / "ws"
    ws.mkdir()
    await asyncio.to_thread(goal_mode.create, TID, "g", origin="u-fail")
    out = ws / "out.tsv"
    out.write_text("col\n1\n", encoding="utf-8")
    ws_ledger.record_write(ws, TID, out, "write_file")
    await asyncio.to_thread(_freeze, TID, "artifact")
    adp = SimpleNamespace(_workspace_root=ws, _resolver=None)
    goal_controller.set_adapter_provider(lambda: adp)

    env = await _call("update_goal", adapter=adp, **_claim_payload("file"))
    assert env["ok"]
    # Mutate claimed file after precheck to trigger TOCTOU changed_after_claim failure.
    out.write_text("col\n2\n", encoding="utf-8")
    prompts: list[str] = []

    async def capture_create(thread_id, assistant_id, **kw):
        prompts.append(kw["input"]["messages"][0]["content"])
        return await real_create(thread_id, assistant_id, **kw)

    fake = _Client(lambda msg: {"acted": True, "close": "complete"})
    real_create = fake.runs_api.create
    fake.runs_api.create = capture_create
    await _settle_fake_run(fake, {"run_id": "u-fail", "status": "success", "kwargs": {}})
    await _run_until_stopped(fake)
    assert "Previous completion claim failed platform verification" in prompts[0]
    assert "changed_after_claim" in prompts[0]
    assert "Continue working toward" in prompts[0]


@pytest.mark.asyncio
async def test_blocked_needs_three_automatic_turns_in_a_row():
    await asyncio.to_thread(goal_mode.create, TID, "g")
    await asyncio.to_thread(_freeze)
    # in the user's own turn a block report is not counted at all
    env = await _call("update_goal", action="needs_user", reason="waiting for the runs")
    assert env["error_code"] == "NOT_BLOCKED_YET" and goal_mode.load(TID)["status"] == "active"
    reports = {"n": 0}

    async def create(thread_id, assistant_id, **kw):
        rid = f"r{len(fake.runs) + 1}"
        run = await real_create(thread_id, assistant_id, **kw)
        reports["n"] += 1
        await _call("update_goal", turn=rid, action="needs_user", reason="needs a licence key")
        await _call("update_goal", turn=rid, action="needs_user", reason="same run, counted once")
        return run

    fake = _Client(lambda msg: {"acted": True})
    real_create = fake.runs_api.create
    fake.runs_api.create = create
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "waiting_user" and goal["wait_kind"] == "needs_user" and reports["n"] == 3


@pytest.mark.asyncio
async def test_an_automatic_turn_without_a_block_report_starts_the_count_over():
    await asyncio.to_thread(goal_mode.create, TID, "g")
    await asyncio.to_thread(_freeze)
    n = {"i": 0}

    async def create(thread_id, assistant_id, **kw):
        rid = f"r{len(fake.runs) + 1}"
        run = await real_create(thread_id, assistant_id, **kw)
        n["i"] += 1
        if n["i"] in (1, 2, 4, 5):                    # turn 3 reports nothing
            await _call("update_goal", turn=rid, action="needs_user", reason="x")
        return run

    fake = _Client(lambda msg: {"acted": True, "close": "complete"} if n["i"] == 4 else {"acted": True})
    real_create = fake.runs_api.create
    fake.runs_api.create = create
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "complete"               # never reached three in a row


@pytest.mark.asyncio
async def test_a_turn_of_only_declined_calls_is_no_progress():
    msgs = [{"type": "human", "id": "m"},
            {"type": "ai", "id": "a", "tool_calls": [{"id": "c1", "name": "file_delete"}]},
            {"type": "tool", "tool_call_id": "c1",
             "content": '{"ok": false, "error_code": "GOAL_DECLINED"}'}]
    assert goal_progress.is_acted(msgs, "m") is False
    msgs.append({"type": "ai", "id": "b", "tool_calls": [{"id": "c2", "name": "bash"}]})
    assert goal_progress.is_acted(msgs, "m") is True


@pytest.mark.asyncio
async def test_block_reports_count_only_from_the_worker_run():
    await asyncio.to_thread(goal_mode.create, TID, "g")
    await asyncio.to_thread(_freeze)
    await _call("update_goal", action="needs_user", reason="from the user's run")
    assert not goal_mode.load(TID).get("block_reports")
    await _call("update_goal", turn="seg-t1", action="needs_user", reason="x")
    assert goal_mode.load(TID)["block_reports"] == ["seg-t1"]


def test_a_successful_result_mentioning_goal_declined_is_still_an_action():
    msgs = [{"type": "human", "id": "m"},
            {"type": "ai", "id": "a", "tool_calls": [{"id": "c1", "name": "read_file"}]},
            {"type": "tool", "tool_call_id": "c1",
             "content": '{"ok": true, "data": {"codes": ["GOAL_DECLINED"]}}'}]
    assert goal_progress.is_acted(msgs, "m") is True


@pytest.mark.asyncio
async def test_resume_continues_normally_when_no_pending_claim_and_handles_pending_claim():
    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)
    await asyncio.to_thread(goal_mode.create, TID, "g")
    fake = _Client(lambda msg: {"acted": True, "close": "complete"})
    await wake_delivery.deliver_pending(db, client=_SDK(fake), get_store=state_db.get_job_store, thread_id=TID)
    assert len(fake.runs) == 1
    assert "Continue working toward" in fake.runs[0]["kwargs"]["input"]["messages"][0]["content"]
    await _settle_fake_run(fake, fake.runs[0])
    assert goal_mode.load(TID)["status"] == "complete"


# ── the graph: approvals and the prompt block ────────────────────────────────


@pytest.mark.asyncio
async def test_a_run_submission_during_a_goal_executes_without_a_card(tmp_path, monkeypatch):
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from tests.agent.test_permission_gating import _build_graph, _tool_call_response

    # Match test_permission_gating's fast background grace threshold (avoid waiting the 120s default).
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.01")

    seen: list = []
    compiled = _build_graph(tmp_path, [_tool_call_response("run_workflow", {"action": "start"}),
                                       AIMessage(content="started")], seen=seen)
    await asyncio.to_thread(goal_mode.create, "t-goal", "reproduce the paper")
    await asyncio.to_thread(_freeze, "t-goal")
    cfg = {"configurable": {"thread_id": "t-goal"}}
    await compiled.ainvoke({"messages": [HumanMessage(content="go")], "approval_mode": "interactive",
                            "pending_approval": None}, cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == ()
    tool_msgs = [m for m in snap.values["messages"] if isinstance(m, ToolMessage)]
    assert json.loads(tool_msgs[0].content)["status"] == "background"
    assert goal_mode.load("t-goal")["auto_approvals"] == 1
    # every model call sees the goal
    from topdown_agent.agent.turn_block import platform_context_text

    tail = platform_context_text(seen[0][-1])
    assert "## Active goal" in tail and "reproduce the paper" in tail


@pytest.mark.asyncio
async def test_without_a_goal_the_same_submission_still_asks(tmp_path):
    from langchain_core.messages import AIMessage, HumanMessage
    from tests.agent.test_permission_gating import _build_graph, _tool_call_response

    compiled = _build_graph(tmp_path, [_tool_call_response("run_workflow", {"action": "start"}),
                                       AIMessage(content="started")])
    cfg = {"configurable": {"thread_id": "t-nogoal"}}
    await compiled.ainvoke({"messages": [HumanMessage(content="go")], "approval_mode": "interactive",
                            "pending_approval": None}, cfg)
    assert (await compiled.aget_state(cfg)).next == ("await_approval",)


@pytest.mark.asyncio
async def test_during_a_goal_a_delete_of_an_old_file_is_declined_not_carded(tmp_path):
    from langchain_core.messages import AIMessage, HumanMessage
    from tests.agent.test_permission_gating import _build_graph, _tool_call_response

    compiled = _build_graph(tmp_path, [_tool_call_response("file_delete", {"file_path": "result.tsv"}),
                                       AIMessage(content="deleted")])
    await asyncio.to_thread(goal_mode.create, "t-goal2", "g")
    cfg = {"configurable": {"thread_id": "t-goal2"}}
    await compiled.ainvoke({"messages": [HumanMessage(content="go")], "approval_mode": "auto",
                            "pending_approval": None}, cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == ()                                     # no card: the goal goes on
    from langchain_core.messages import ToolMessage
    answer = [m for m in snap.values["messages"] if isinstance(m, ToolMessage)][0]
    assert json.loads(answer.content)["error_code"] == "GOAL_DECLINED"
    goal = goal_mode.load("t-goal2")
    assert goal["auto_approvals"] == 0 and goal["declines"] == 1


@pytest.mark.asyncio
async def test_the_goal_arrives_with_the_users_message(tmp_path):
    """The chat sends the goal in the run's config; the first model call of that
    very run already sees it."""
    from langchain_core.messages import AIMessage, HumanMessage
    from tests.agent.test_permission_gating import _build_graph

    seen: list = []
    compiled = _build_graph(tmp_path, [AIMessage(content="on it")], seen=seen)
    cfg = {"configurable": {"thread_id": "t-sent", "goal_objective": "reproduce figure 2", "model_id": "builtin"}}
    await compiled.ainvoke({"messages": [HumanMessage(content="reproduce figure 2", id="u1")],
                            "approval_mode": "auto",
                            "pending_approval": None}, cfg)
    goal = goal_mode.load("t-sent")
    assert goal["objective"] == "reproduce figure 2" and goal["origin"] == "u1"
    assert goal["config"]["configurable"]["model_id"] == "builtin"
    from topdown_agent.agent.turn_block import platform_context_text

    tail = platform_context_text(seen[0][-1])
    assert "reproduce figure 2" in tail and "## Active goal" in tail


@pytest.mark.asyncio
async def test_automatic_goal_turn_reads_current_thread_model():
    from unittest.mock import AsyncMock

    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)
    await asyncio.to_thread(
        goal_mode.create, TID, "g",
        config={"configurable": {"ui_lang": "en", "model_id": "old-model"}},
    )
    client = SimpleNamespace(
        threads=SimpleNamespace(
            get=AsyncMock(return_value={"metadata": {"model_id": "new-model"}}),
            get_state=AsyncMock(return_value={"values": {"messages": []}, "tasks": []}),
        ),
        runs=SimpleNamespace(
            list=AsyncMock(return_value=[]),
            create=AsyncMock(return_value={"run_id": "r1"}),
        ),
    )
    await wake_delivery.deliver_pending(db, client=client, get_store=state_db.get_job_store, thread_id=TID)
    assert client.runs.create.call_args.kwargs["config"]["configurable"] == {
        "ui_lang": "en", "model_id": "new-model",
    }
    assert goal_mode.load(TID)["config"]["configurable"]["model_id"] == "old-model"


# ── an exit for a goal that cannot be fully met, and a brake on busywork ──────
# cai2019 td_ect: one requirement unreachable with its data, not a user-only block;
# 30 automatic turns of small re-checks of a finished report, stopped only by budget.


@pytest.mark.asyncio
async def test_gap_claim_verifies_to_confirm_closure_without_audit_turn(tmp_path, monkeypatch):
    from topdown_agent.agent import goal_ledger
    from topdown_agent.runtime import state_db
    from topdown_agent.runtime.models import NodeFact

    orig_get = state_db.get_job_store
    store = await make_job_store(tmp_path)
    monkeypatch.setattr(state_db, "get_job_store", lambda: store)
    try:
        await seed_thread(store, TID)
        await asyncio.to_thread(goal_mode.create, TID, "Run search and quantify cTnI", origin="u-gap")
        await store.create_run(run_id="r-ok", thread_id=TID, panel="top-down", tab_id="t1", job_group_id="g0", plan={})
        await store.finish_run("r-ok", aggregate_status="COMPLETED")
        await store.ensure_lineage_root("rt1", "/input1", thread_id=TID)
        await store.create_run(run_id="r-a1", thread_id=TID, panel="top-down", tab_id="t1", job_group_id="g1", plan={})
        await store.insert_node(NodeFact(
            node_id="n-a1", root_id="rt1", parent_node_id=None, job_group_id="g1",
            tool="topfd", status="FAILED",
        ))
        await store.finish_run("r-a1", aggregate_status="FAILED")
        await store.ensure_lineage_root("rt2", "/input2", thread_id=TID)
        await store.create_run(run_id="r-a2", thread_id=TID, panel="top-down", tab_id="t1", job_group_id="g2", plan={})
        await store.insert_node(NodeFact(
            node_id="n-a2", root_id="rt2", parent_node_id=None, job_group_id="g2",
            tool="toppic", status="FAILED",
        ))
        await store.finish_run("r-a2", aggregate_status="FAILED")

        await asyncio.to_thread(goal_ledger._freeze_sync, TID, [
            {"excerpt": "Run search", "source": "objective", "check_kind": "run", "acceptance": "r-ok done"},
            {"excerpt": "quantify cTnI", "source": "objective", "check_kind": "artifact", "acceptance": "cTnI"},
        ])
        env = await _call(
            "update_goal",
            action="claim",
            requirements=[
                {"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "r-ok"}]},
                {"id": "R2", "outcome": "gap", "evidence": [
                    {"kind": "gap", "attempts": ["run:r-a1", "run:r-a2"], "why": "cTnI tried by two routes"},
                ]},
            ],
            note="all but cTnI done",
        )
        assert env["ok"], env
        fake = _Client(lambda msg: {})
        await _settle_fake_run(fake, {"run_id": "u-gap", "status": "success", "kwargs": {}}, seg_kind=SegmentKind.USER)
        goal = await _run_until_stopped(fake)
        assert goal["status"] == "waiting_user"
        assert goal["wait_kind"] == "confirm_closure"
        assert goal["wait_params"]["proposed_label"] == "complete_with_gaps"
        assert len(fake.runs) == 1
    finally:
        monkeypatch.setattr(state_db, "get_job_store", orig_get)
        await store.close()


def test_the_goal_block_and_continuation_offer_the_gaps_exit():
    goal = goal_mode.create(TID, "g")
    assert "outcome='gap'" in goal_mode.prompt_block(goal)
    assert "outcome='gap'" in goal_mode.continuation_prompt(goal)


@pytest.mark.asyncio
async def test_turns_without_a_new_run_first_ask_for_a_decision_then_stall():
    await asyncio.to_thread(goal_mode.create, TID, "g")
    fake = _Client(lambda msg: {"acted": True})          # busy, no authoritative progress
    goal = await _run_until_stopped(fake)
    texts = _texts(fake)
    assert goal["status"] == "waiting_user" and goal["wait_kind"] == "no_progress"
    assert goal["turns"] == goal_mode.STALL_LIMIT
    nudged = [i for i, t in enumerate(texts) if "no change in authoritative state" in t]
    assert nudged and nudged[0] == goal_mode.STALL_NUDGE_TURNS  # the turn after the 4th
    assert all("Decide now" not in t for t in texts)
    assert "waiting_user (no_progress)" in texts[-1]      # one wrap-up turn
    assert len(texts) == goal_mode.STALL_LIMIT + 1


@pytest.mark.asyncio
async def test_starting_a_run_resets_the_stall_count(tmp_path, monkeypatch):
    from topdown_agent.workspace import ledger as ws_ledger

    store = state_db.get_job_store()
    await ensure_open(store.database)
    ws = tmp_path / "ws"
    ws.mkdir()
    await seed_thread(store, TID, workspace=ws)
    goal_controller.set_adapter_provider(lambda: SimpleNamespace(_workspace_root=ws))
    await asyncio.to_thread(goal_mode.create, TID, "g")
    k = goal_mode.STALL_LIMIT - 1
    out_file = ws / "report.md"

    def step_outcome(idx: int) -> dict[str, Any]:
        if idx == k:
            out_file.write_text("# result\n", encoding="utf-8")
            ws_ledger.record_write(ws, TID, out_file, "write_file")
            return {"ran": True}
        if idx == 2 * k:
            return {"acted": True, "close": "complete"}
        return {"acted": True}

    idx = {"n": 0}

    def on_turn(_msg: dict[str, Any]) -> dict[str, Any]:
        res = step_outcome(idx["n"])
        idx["n"] += 1
        return res

    fake = _Client(on_turn)
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "complete"
    assert goal["turns"] == 2 * k + 1


def test_resume_starts_the_stall_count_over():
    goal_mode.create(TID, "g")
    goal_mode.update(TID, lambda g: g.__setitem__("stall_streak", 7))
    goal_mode.set_status(TID, "paused")
    goal_mode.set_status(TID, goal_mode.ACTIVE)
    assert goal_mode.load(TID)["stall_streak"] == 0


@pytest.mark.asyncio
async def test_a_claim_made_at_the_stall_limit_is_verified_without_stalling(tmp_path, monkeypatch):
    from topdown_agent.workspace import ledger as ws_ledger

    ws = tmp_path / "ws"
    ws.mkdir()
    await asyncio.to_thread(goal_mode.create, TID, "g")
    out = ws / "out.tsv"
    out.write_text("col\n1\n", encoding="utf-8")
    ws_ledger.record_write(ws, TID, out, "write_file")
    await asyncio.to_thread(_freeze, TID, "artifact")
    await asyncio.to_thread(goal_mode.update, TID, lambda g: g.update(stall_streak=goal_mode.STALL_LIMIT - 1))
    adp = SimpleNamespace(_workspace_root=ws, _resolver=None)
    goal_controller.set_adapter_provider(lambda: adp)

    async def create(thread_id, assistant_id, **kw):
        msg = kw["input"]["messages"][0]
        rid = f"r{len(fake.runs) + 1}"
        run = await real_create(thread_id, assistant_id, **kw)
        if "Continue working toward" in msg["content"]:
            await _call("update_goal", turn=rid, adapter=adp, **_claim_payload("file"))
        return run

    fake = _Client(lambda msg: {"acted": True})
    real_create = fake.runs_api.create
    fake.runs_api.create = create
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "complete"


@pytest.mark.asyncio
async def test_no_turn_starts_while_the_threads_jobs_are_running():
    """Controller emits no goal_continue while waiting_background; continuation runs once job wakes."""
    await asyncio.to_thread(goal_mode.create, TID, "g", origin="u-bg")
    waiting_dec = goal_controller.decide(
        goal_mode.load(TID),
        {"run_id": "r-bg", "segment_kind": "goal_continue", "segment_mode": "continue", "exit": "waiting_background"},
        {},
    )
    assert waiting_dec.action is None
    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)
    async with db.write() as tx:
        await goal_controller.enqueue_goal_event_tx(tx, TID, goal_mode.load(TID)["goal_id"], "goal_continue", seq=1)
    fake = _Client(lambda msg: {"acted": True, "close": "complete"})
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "complete" and goal["turns"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("seg_exit,has_action", [
    (SegmentExit.WAITING_BACKGROUND, False),
    (SegmentExit.REPLY_DONE, True),
])
async def test_only_a_turn_the_round_brake_cut_goes_on_while_its_runs_go(seg_exit, has_action):
    await asyncio.to_thread(goal_mode.create, TID, "g", origin="u-cut")
    dec = goal_controller.decide(
        goal_mode.load(TID),
        {"run_id": "r-1", "segment_kind": "goal_continue", "segment_mode": "continue", "exit": seg_exit},
        {"acted": True},
    )
    assert (dec.action == "goal_continue") is has_action


@pytest.mark.asyncio
async def test_the_turn_after_a_brake_cut_clears_the_mark():
    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)
    await asyncio.to_thread(goal_mode.create, TID, "g", origin="u-cut2")
    fake = _Client(lambda msg: {"acted": True, "close": "complete"})
    await _settle_fake_run(fake, {"run_id": "u-cut2", "status": "success", "kwargs": {}},
                           extra_obs={"acted": True})
    async with db.read() as conn:
        assert await wake_outbox.has_undelivered(conn, TID) is True
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "complete" and len(fake.runs) == 1
    async with db.read() as conn:
        assert await wake_outbox.has_undelivered(conn, TID) is False


def test_a_brake_cut_does_not_outlive_a_pause():
    goal_mode.create(TID, "g")
    goal_mode.set_status(TID, "paused", "user")
    goal_mode.set_status(TID, "active", "user")
    assert goal_mode.load(TID)["status"] == "active"


@pytest.mark.asyncio
async def test_a_failed_model_call_backs_off_instead_of_counting_an_empty_turn(monkeypatch):
    monkeypatch.setattr(goal_controller, "LLM_BACKOFF_SECONDS", 0.05)
    await asyncio.to_thread(goal_mode.create, TID, "g")
    turns = iter([{"model_failed": True}] * 2 + [{"acted": True, "close": "complete"}])
    fake = _Client(lambda msg: next(turns))
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "complete" and goal["turns"] == 3
    assert goal.get("empty_streak", 0) == 0


@pytest.mark.asyncio
async def test_backoff_is_honoured_before_starting_a_turn():
    from datetime import timedelta

    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)
    created = await asyncio.to_thread(goal_mode.create, TID, "g", origin="u-bo")
    async with db.write() as tx:
        await goal_controller.enqueue_goal_event_tx(
            tx, TID, created["goal_id"], "goal_continue", seq=1,
            meta={"next_try_at": datetime.now(UTC) + timedelta(seconds=60)},
        )
    fake = _Client(lambda msg: {"acted": True})
    res = await wake_delivery.deliver_pending(db, client=_SDK(fake), get_store=state_db.get_job_store, thread_id=TID)
    assert res == {} and fake.runs == []


# ── a confirmed completion needs its report ──────────────────────────────────

class _WsAdapter:
    def __init__(self, root):
        self.root = root

    async def _workspace_root_for(self, thread_id):
        return self.root


def test_a_closed_goal_asks_for_the_final_answer():
    goal = {"objective": "reproduce the paper", "status": "complete_with_gaps"}
    text = goal_mode.wrapup_prompt(goal)
    assert "closed as complete_with_gaps" in text and "final answer" in text
    assert "no_progress" not in text
    assert "waiting_user (no_progress)" in goal_mode.wrapup_prompt(
        {**goal, "status": "waiting_user", "wait_kind": "no_progress"})


# ── the provider says how long ───────────────────────────────────────────────

def test_the_providers_retry_after_sets_the_wait():
    now = datetime(2026, 11, 24, tzinfo=UTC)
    g = {"goal_id": "g1", "thread_id": TID, "objective": "g", "status": "active",
         "turns": 0, "budget": {}, "error_streak": 0, "llm_error_streak": 0}
    row = {"run_id": "r1", "exit": SegmentExit.ERROR, "exit_code": "LLM_UPSTREAM"}
    dec = goal_controller.decide(g, row, {"retry_after": 3600.0}, now=now)
    assert dec.goal["retry_after"] == now.timestamp() + 3600.0
    dec_default = goal_controller.decide(g, row, {"retry_after": None}, now=now)
    assert dec_default.goal["retry_after"] == now.timestamp() + goal_controller.LLM_BACKOFF_SECONDS


def test_retry_after_seconds_reads_the_header():
    from types import SimpleNamespace
    from topdown_agent.agent.providers.user_error import retry_after_seconds
    assert retry_after_seconds(SimpleNamespace(headers={"retry-after": "3842"})) == 3842.0
    assert retry_after_seconds(SimpleNamespace(
        response=SimpleNamespace(headers={"Retry-After": "120"}))) == 120.0
    assert retry_after_seconds(SimpleNamespace(headers={})) is None
    assert retry_after_seconds(ValueError("x")) is None
    assert retry_after_seconds(SimpleNamespace(headers={"retry-after": "soon"})) is None


@pytest.mark.asyncio
async def test_a_failed_turn_waits_as_long_as_the_provider_asked():
    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)
    await asyncio.to_thread(goal_mode.create, TID, "g")
    turns = iter([{"model_failed": True, "retry_after": 3600}])
    fake = _Client(lambda msg: next(turns))
    before = time.time()
    await wake_delivery.deliver_pending(db, client=_SDK(fake), get_store=state_db.get_job_store, thread_id=TID)
    assert len(fake.runs) == 1
    await _settle_fake_run(fake, fake.runs[0], skip_backoff=False)
    goal = goal_mode.load(TID)
    assert 3590 <= goal["retry_after"] - before <= 3700      # not 120 s
    res = await wake_delivery.deliver_pending(db, client=_SDK(fake), get_store=state_db.get_job_store, thread_id=TID)
    assert res == {} and len(fake.runs) == 1                 # and no retry meanwhile


# ── PF-54: turn call limit and token budget ──────────────────────────────────


def _ai(n: int, tokens: int = 0, **extra):
    from langchain_core.messages import AIMessage
    usage = {"input_tokens": tokens, "output_tokens": 0, "total_tokens": tokens} if tokens else None
    return AIMessage(content="", id=f"a{n}", tool_calls=[{"name": "x", "args": {}, "id": f"c{n}"}],
                     usage_metadata=usage, **extra)


def _human(text="go"):
    from langchain_core.messages import HumanMessage
    return HumanMessage(content=text)


def test_turn_usage_counts_ai_calls_and_tokens_since_the_last_human():
    msgs = [_human(), _ai(0, 500), _human("continue"), _ai(1, 100), _ai(2, 200)]
    assert goal_mode.turn_usage(msgs) == (2, 300)
    assert goal_mode.turn_usage([_human()]) == (0, 0)
    assert goal_mode.turn_usage([]) == (0, 0)
    # a failed call's notice is not a call; a call without usage is a call of 0 tokens
    from langchain_core.messages import AIMessage
    failed = AIMessage(content="unavailable", response_metadata={"llm_error": "X"})
    assert goal_mode.turn_usage([_human(), failed, _ai(1)]) == (1, 0)


def test_turn_usage_reads_dicts_like_the_workers_state():
    msgs = [{"type": "human", "id": "m"}, {"type": "ai", "usage_metadata": {"input_tokens": 7, "output_tokens": 3}}]
    assert goal_mode.turn_usage(msgs) == (1, 10)
    bad = [{"type": "human"}, {"type": "ai", "usage_metadata": {"input_tokens": "9", "output_tokens": -4}}]
    assert goal_mode.turn_usage(bad) == (1, 0)


def _goal_with(**budget) -> dict:
    g = goal_mode.create(TID, "g", **budget)
    return g


@pytest.mark.parametrize("calls,expected", [
    (0, None), (46, None), (47, None), (48, ("soft", "turn_calls", 48)),
    (59, ("soft", "turn_calls", 59)), (60, ("hard", "turn_calls", 60)), (75, ("hard", "turn_calls", 75)),
])
def test_guard_decision_table_for_the_turn_call_limit(calls, expected):
    goal = _goal_with()
    assert goal_mode.guard(goal, [_human(), *[_ai(i) for i in range(calls)]]) == expected


def test_guard_token_cause_comes_first_and_reads_the_persisted_total():
    goal = _goal_with(max_tokens=1000, max_turn_calls=3)
    goal["tokens"] = 999
    assert goal_mode.guard(goal, [_human()]) == ("soft", goal_mode.CAP_TOKENS_SOFT, 0)
    goal["tokens"] = 1000
    assert goal_mode.guard(goal, [_human()]) == ("hard", "tokens", 0)
    # the messages' own usage is not read: the ledger is the only count
    goal["tokens"] = 0
    assert goal_mode.guard(goal, [_human(), _ai(0, 900_000)]) is None
    # both causes at once: the token one (it ends the goal, the other only the turn)
    goal["tokens"] = 1000
    assert goal_mode.guard(goal, [_human(), _ai(0), _ai(1), _ai(2)]) == ("hard", "tokens", 3)


def test_guard_small_limits_scale_the_soft_line_and_bad_goal_fields_fall_back():
    goal = _goal_with(max_turn_calls=8)
    assert goal_mode.guard(goal, [_human(), *[_ai(i) for i in range(5)]]) is None
    assert goal_mode.guard(goal, [_human(), *[_ai(i) for i in range(6)]])[0] == "soft"
    goal["budget"] = {"max_tokens": "lots", "max_turn_calls": None}
    goal["tokens"] = [1]
    assert goal_mode.max_tokens(goal) == goal_mode.DEFAULT_MAX_TOKENS
    assert goal_mode.max_turn_calls(goal) == goal_mode.TURN_CALL_LIMIT
    assert goal_mode.guard(goal, [_human(), _ai(0, 10)]) is None
    legacy = {"thread_id": TID, "objective": "g"}          # a goal file from before PF-54
    assert goal_mode.guard(legacy, [_human(), _ai(0, 10)]) is None


def _ai_dict(n: int, tokens: int, **meta):
    return {"type": "ai", "id": f"ai{n}", "usage_metadata": {"input_tokens": tokens, "output_tokens": 0},
            "tool_calls": [{"name": "bash", "id": f"c{n}"}], "response_metadata": meta}


def _tokens() -> int:
    return goal_mode.load(TID)["tokens"]


def _book_seg(run_id: str, tokens: int | None) -> dict | None:
    def _apply(g: dict) -> bool | None:
        tok = max(0, int(tokens or 0))
        res = goal_controller.account(g, {"run_id": run_id, "input_tokens": tok, "output_tokens": 0})
        if res == g:
            return False
        g.clear()
        g.update(res)
        return None

    return goal_mode.update(TID, _apply)


@pytest.mark.asyncio
async def test_settle_no_longer_books_tokens():
    await asyncio.to_thread(goal_mode.create, TID, "g", origin="u-tok")
    fake = _Client(lambda msg: {"acted": True})
    await _settle_fake_run(fake, {"run_id": "r1", "status": "success", "kwargs": {}},
                           extra_obs={"acted": True})
    assert _tokens() == 0


@pytest.mark.asyncio
async def test_token_budget_ends_the_goal_and_a_turn_that_already_closed_gets_no_second_report():
    await asyncio.to_thread(goal_mode.create, TID, "g", max_tokens=5000)
    turns = iter([
        {"acted": True, "input_tokens": 3000},
        {"acted": True, "input_tokens": 3000, "exit_code": ExitCode.GOAL_TOKENS},
    ])
    fake = _Client(lambda msg: next(turns))
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "budget_paused" and goal["limit"] == "tokens"
    assert goal["tokens"] == 6000 and goal["turns"] == 2
    assert len(_texts(fake)) == 2 and "wrapup" not in goal      # no third, wrap-up run
    assert not any("used its budget" in t for t in _texts(fake))


@pytest.mark.asyncio
async def test_token_budget_reached_without_a_closing_call_gets_the_wrap_up_turn():
    await asyncio.to_thread(goal_mode.create, TID, "g", max_tokens=2000)
    turns = iter([{"acted": True, "input_tokens": 2500}, {"acted": False}])
    fake = _Client(lambda msg: next(turns))
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "budget_paused" and goal["limit"] == "tokens"
    texts = _texts(fake)
    assert len(texts) == 2 and "used its budget" in texts[-1] and "tokens used" in texts[-1]


@pytest.mark.asyncio
async def test_only_a_token_stop_can_be_continued_with_a_larger_token_budget():
    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)

    def stopped():
        goal_mode.delete(TID)
        created = goal_mode.create(TID, "the objective", max_tokens=1000, origin="u-stop")
        goal_mode.update(TID, lambda g: g.update({"status": "budget_paused", "limit": "tokens", "tokens": 1200}))
        return created

    await asyncio.to_thread(stopped)
    with pytest.raises(goal_mode.GoalError):
        await asyncio.to_thread(goal_store.extend_goal, TID, {"tokens": 0})
    with pytest.raises(goal_mode.GoalError):
        await asyncio.to_thread(goal_store.extend_goal, TID, {"tokens": 200})      # 1000 + 200 <= 1200 used
    assert goal_mode.load(TID)["status"] == "budget_paused"
    g = await asyncio.to_thread(goal_store.extend_goal, TID, {"tokens": 4000})
    assert g["status"] == "active" and g["budget"]["max_tokens"] == 5000 and "limit" not in g
    assert g["tokens"] == 1200 and g["turns"] == 0
    with pytest.raises(goal_mode.GoalError):
        await asyncio.to_thread(goal_store.extend_goal, TID, {"tokens": 1000})      # active: not this transition
    c = await asyncio.to_thread(stopped)
    async with db.write() as tx:
        await goal_controller.enqueue_goal_event_tx(tx, TID, c["goal_id"], "goal_closing", seq="w")
    with pytest.raises(goal_mode.GoalError):
        await asyncio.to_thread(goal_store.extend_goal, TID, {"tokens": 4000})      # closing turn pending
    await asyncio.to_thread(goal_mode.update, TID, lambda g: g.update(status="complete", limit="tokens"))
    with pytest.raises(goal_mode.GoalError):
        await asyncio.to_thread(goal_store.extend_goal, TID, {"tokens": 4000})      # closed goals stay closed
    await asyncio.to_thread(goal_mode.delete, TID)
    with pytest.raises(goal_mode.GoalError):
        await asyncio.to_thread(goal_store.extend_goal, TID, {"tokens": 4000})


# ── PF-54 fix 2: tokens are accounted at segment end, once per run_id ────────


def test_a_call_is_booked_once_per_message_id():
    goal_mode.create(TID, "g")
    _book_seg("m1", 400)
    _book_seg("m1", 400)                 # the same segment handled again
    _book_seg("m2", 500)
    assert _tokens() == 900
    _book_seg("m3", None)                # a segment that reported no usage
    _book_seg("m4", 0)
    assert _tokens() == 900


def test_the_dedup_list_is_bounded_and_keeps_the_newest():
    goal_mode.create(TID, "g")
    g = goal_mode.load(TID)
    for i in range(goal_controller.BOOKED_KEPT + 20):
        g = goal_controller.account(g, {"run_id": f"m{i}", "input_tokens": 1, "output_tokens": 0})
    booked = g["accounted_run_ids"]
    assert len(booked) == goal_controller.BOOKED_KEPT and booked[-1] == f"m{goal_controller.BOOKED_KEPT + 19}"
    g2 = goal_controller.account(g, {"run_id": f"m{goal_controller.BOOKED_KEPT + 19}", "input_tokens": 1})
    assert g2["tokens"] == goal_controller.BOOKED_KEPT + 20


def test_resuming_an_already_active_goal_skips_nothing():
    goal_mode.create(TID, "g")
    _book_seg("a", 100)
    goal_mode.set_status(TID, "active")                 # PATCH active on an active goal
    _book_seg("b", 200)
    assert _tokens() == 300


def test_a_rolled_back_call_stays_counted_and_the_replacement_is_counted_too():
    goal_mode.create(TID, "g")
    _book_seg("a1", 300)
    _book_seg("a2", 400)
    _book_seg("a2-redo", 500)
    assert _tokens() == 1200


def _run_concurrent_bookings(rounds: int) -> None:
    goal_mode.create(TID, "g")
    import threading
    errors: list = []

    def book(prefix: str) -> None:
        try:
            for i in range(rounds):
                _book_seg(f"{prefix}{i}", 1)
                goal_mode.count_auto_approval(TID)
        except Exception as exc:                          # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=book, args=(c,)) for c in "abcd"]
    [t.start() for t in threads]
    [t.join() for t in threads]
    g = goal_mode.load(TID)
    assert not errors and g["tokens"] == 4 * rounds and g["auto_approvals"] == 4 * rounds


# Each synchronous write reopens the state db (~0.2s), so the default run uses few rounds.
@pytest.mark.timeout(120, method="thread")
def test_booking_is_one_transaction_with_the_goals_other_updates():
    _run_concurrent_bookings(8)


@pytest.mark.timeout(900, method="thread")
def test_booking_is_one_transaction_with_the_goals_other_updates_50_rounds():
    _run_concurrent_bookings(50)


def test_legacy_watermark_fields_are_ignored_and_a_bad_goal_db_books_nothing(tmp_path):
    goal_mode.create(TID, "g")
    goal_mode.update(TID, lambda g: g.update(wm="a1", wm_skip=True, tokens=50, accounted_run_ids="oops"))
    _book_seg("n", 10)
    assert _tokens() == 60
    state_db_file(tmp_path).write_bytes(b"{not sqlite")
    with pytest.raises(StateBootstrapError):
        _book_seg("n2", 10)


@pytest.mark.asyncio
async def test_a_settle_replayed_for_an_old_turn_changes_nothing():
    await asyncio.to_thread(goal_mode.create, TID, "g", origin="u-rep")
    fake = _Client(lambda msg: {"acted": True})
    fake.outcomes["r1"] = {"acted": True, "input_tokens": 1000}
    await _settle_fake_run(fake, {"run_id": "r1", "status": "error", "kwargs": {}})
    before = goal_mode.load(TID)
    assert before["tokens"] == 1000 and before["error_streak"] == 1
    replayed = goal_controller.account(before, {"run_id": "r1", "input_tokens": 1000, "segment_kind": "goal_continue"})
    assert replayed["tokens"] == before["tokens"] and replayed["turns"] == before["turns"]


@pytest.mark.asyncio
async def test_an_adopt_without_a_run_id_checks_which_turn_it_is_for():
    """Already-accounted segment run_ids do not double-count turns."""
    await asyncio.to_thread(goal_mode.create, TID, "g")
    g = goal_controller.account(goal_mode.load(TID), {"run_id": "r1", "segment_kind": "goal_continue"})
    g = goal_controller.account(g, {"run_id": "r2", "segment_kind": "goal_continue"})
    assert g["turns"] == 2
    replayed = goal_controller.account(g, {"run_id": "r1", "segment_kind": "goal_continue"})
    assert replayed["turns"] == 2


@pytest.mark.asyncio
async def test_an_adopt_for_the_current_turn_still_adopts_the_run():
    await asyncio.to_thread(goal_mode.create, TID, "g", origin="u-cur")
    fake = _Client(lambda msg: {"acted": True})
    await _settle_fake_run(fake, {"run_id": "r1", "status": "success", "kwargs": {}})
    after = goal_mode.load(TID)
    assert after["turns"] == 1 and "r1" in after["accounted_run_ids"]


def test_the_round_cause_is_not_used_when_max_turn_calls_is_higher():
    goal = _goal_with()
    rounds = [_human(), *[_ai(i) for i in range(goal_mode.TURN_ROUND_LIMIT - 1)]]
    assert goal_mode.guard(goal, rounds) == ("soft", "turn_calls", goal_mode.TURN_ROUND_LIMIT - 1)
    assert goal_mode.guard(goal, [*rounds, _ai(99)])[:2] == ("hard", "turn_calls")
    goal_mode.delete(TID)
    goal = _goal_with(max_turn_calls=500)
    assert goal_mode.guard(goal, [*rounds, _ai(99)]) is None


# ── PF-54 fix 3: a failed write is carried to the next one ───────────────────


@pytest.fixture(autouse=True)
def _no_pending_left():
    yield


@pytest.mark.asyncio
async def test_a_write_that_failed_is_booked_with_the_next_one(monkeypatch):
    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)
    await asyncio.to_thread(goal_mode.create, TID, "g", max_tokens=1000, origin="u-rw")
    await asyncio.to_thread(_book_seg, "a", 100)
    real = goals_repo.save

    async def flaky(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(goals_repo, "save", flaky)
    with pytest.raises(OSError, match="disk full"):
        async with db.write() as tx:
            await goal_controller.apply_segment_end(
                tx, {"run_id": "b", "thread_id": TID, "input_tokens": 500, "output_tokens": 0}, None,
            )
    assert _tokens() == 100
    assert goal_mode.guard(goal_mode.load(TID), [_human()], extra_tokens=500) is None
    over = goal_mode.guard({**goal_mode.load(TID), "tokens": 600}, [_human()], extra_tokens=500)
    assert over[:2] == ("hard", "tokens")
    monkeypatch.setattr(goals_repo, "save", real)
    await asyncio.to_thread(_book_seg, "b", 900)
    g = goal_mode.load(TID)
    assert g["tokens"] == 1000
    await asyncio.to_thread(_book_seg, "b", 200)                           # replay of an accounted id: once
    assert _tokens() == 1000


@pytest.mark.asyncio
async def test_a_closing_call_whose_write_failed_still_marks_the_token_stop():
    await asyncio.to_thread(goal_mode.create, TID, "g", max_tokens=100, origin="u-tc")
    fake = _Client(lambda msg: {})
    fake.outcomes["r-close"] = {"input_tokens": 150, "exit_code": ExitCode.GOAL_TOKENS}
    await _settle_fake_run(fake, {"run_id": "r-close", "status": "success", "kwargs": {}})
    g = goal_mode.load(TID)
    assert g["tokens"] == 150 and g["status"] == "budget_paused" and g["limit"] == "tokens"


def test_pending_usage_of_a_deleted_or_replaced_goal_is_dropped():
    goal_mode.create(TID, "g")
    goal_mode.delete(TID)
    assert _book_seg("x", 5) is None


# ── PF-54 fix 4: one budget test everywhere ──────────────────────────────────


def test_one_function_decides_the_token_stop_for_guard_and_worker():
    goal_mode.create(TID, "g", max_tokens=1000)
    goal_mode.update(TID, lambda g: g.update(tokens=900))
    g = goal_mode.load(TID)
    assert g["tokens"] == 900 and goal_mode.tokens_total(g, extra_tokens=100) == 1000
    assert goal_controller._over_tokens({**g, "tokens": 1000}) is True
    assert goal_mode.guard(g, [_human()], extra_tokens=100)[:2] == ("hard", "tokens")


@pytest.mark.asyncio
async def test_a_closing_call_whose_write_failed_does_not_get_a_second_closing_turn():
    """Work (900) then closing call (100) with GOAL_TOKENS -> budget_paused with no second closing turn."""
    await asyncio.to_thread(goal_mode.create, TID, "g", max_tokens=1000, origin="u-nc")
    await asyncio.to_thread(goal_mode.update, TID, lambda g: g.update(tokens=900))
    fake = _Client(lambda msg: {"acted": True})
    fake.outcomes["r-cap"] = {"input_tokens": 100, "exit_code": ExitCode.GOAL_TOKENS}
    await _settle_fake_run(fake, {"run_id": "r-cap", "status": "success", "kwargs": {}})
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "budget_paused" and goal["limit"] == "tokens"
    assert goal["tokens"] == 1000 and _texts(fake) == []


def test_a_larger_budget_is_measured_against_what_is_pending_too():
    goal_mode.create(TID, "g", max_tokens=1000)
    goal_mode.update(TID, lambda g: g.update(status="budget_paused", limit="tokens", tokens=1200))
    with pytest.raises(goal_mode.GoalError):
        goal_store.extend_goal(TID, {"tokens": 100})
    with pytest.raises(goal_mode.GoalError):
        goal_store.extend_goal(TID, {"tokens": 200})       # 1200 <= what is spent
    assert goal_store.extend_goal(TID, {"tokens": 201})["budget"]["max_tokens"] == 1201


def test_run_end_notice_omits_update_goal_directive():
    assert "update_goal" not in run_wake.notice_text("{}")
    text = run_wake.notice_text("{}")
    assert "update_goal" not in text
    assert text.rstrip().endswith("{}")


@pytest.mark.asyncio
async def test_run_end_report_keeps_job_facts_across_goal_states(monkeypatch, tmp_path):
    from tests.agent.test_run_wake import _Client
    from tests.helpers.state import seed_thread, state_env
    from topdown_agent.agent import wake_delivery
    from topdown_agent.db.bootstrap import ensure_open
    from topdown_agent.runtime import state_db

    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(wake_delivery, "MAX_POLL_SECONDS", 0.02)
    store = state_db.get_job_store()
    await ensure_open(store.database)
    await seed_thread(store, TID)
    await asyncio.to_thread(goal_mode.create, TID, "g", origin="u-job")
    client = _Client()

    task = asyncio.get_running_loop().create_future()
    task.set_result(None)
    try:
        await store.create_run(
            run_id="j1", thread_id=TID, panel="bottom-up", tab_id="tab-j1", job_group_id="j1", plan={},
        )
        assert await run_wake.arm(
            task, job_id="j1", thread_id=TID, config=None, report=None,
            client=client, get_store=state_db.get_job_store,
        )
        await store.finish_run("j1", aggregate_status="COMPLETED")
        for _ in range(100):
            if len(client.created) >= 1:
                break
            await asyncio.sleep(0.01)
        first_content = client.created[0]["input"]["messages"][0]["content"]
        assert "update_goal" not in first_content and '"job_id": "j1"' in first_content

        await asyncio.to_thread(goal_mode.set_status, TID, "complete", "done")
        await store.create_run(
            run_id="j2", thread_id=TID, panel="bottom-up", tab_id="tab-j2", job_group_id="j2", plan={},
        )
        assert await run_wake.arm(
            task, job_id="j2", thread_id=TID, config=None, report=None,
            client=client, get_store=state_db.get_job_store,
        )
        await store.finish_run("j2", aggregate_status="COMPLETED")
        for _ in range(100):
            if len(client.created) >= 2:
                break
            await asyncio.sleep(0.01)
        second_content = client.created[1]["input"]["messages"][0]["content"]
        assert "update_goal" not in second_content and '"job_id": "j2"' in second_content
    finally:
        await run_wake.shutdown()
        await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_during_a_goal_a_command_that_does_not_parse_is_a_syntax_error_not_a_declined_decision(tmp_path):
    """G5FIX-P1: an unclosed quote was answered as "only the user decides", which sent the
    model looking for an approval path instead of fixing the quote."""
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from tests.agent.test_permission_gating import _build_graph, _tool_call_response

    compiled = _build_graph(tmp_path, [_tool_call_response("bash", {"commands": "rm 'unclosed"}),
                                       AIMessage(content="ok")])
    await asyncio.to_thread(goal_mode.create, "t-goal-syntax", "g")
    cfg = {"configurable": {"thread_id": "t-goal-syntax"}}
    await compiled.ainvoke({"messages": [HumanMessage(content="go")], "approval_mode": "auto",
                            "pending_approval": None}, cfg)
    snap = await compiled.aget_state(cfg)
    answer = [m for m in snap.values["messages"] if isinstance(m, ToolMessage)][0]
    body = json.loads(answer.content)
    assert body["error_code"] == "BASH_SYNTAX_ERROR", body
    assert "only the user decides" not in body["message"]
    assert not goal_mode.load("t-goal-syntax").get("declines")


# ── FIX-GM5: a sample list the agent proposed waits for the user ─────────────


def _pending(monkeypatch, names: list[str]) -> list[list[str]]:
    box = [list(names)]

    async def look(conn, ws) -> list[str]:
        return list(box[0])

    monkeypatch.setattr(goal_controller, "pending_manifest_names_ro", look)
    return box


@pytest.mark.asyncio
async def test_a_pending_sample_list_blocks_the_goal_at_once_with_a_written_notice(monkeypatch):
    await asyncio.to_thread(goal_mode.create, TID, "g", origin="u-man")
    _pending(monkeypatch, ["batch-a"])
    fake = _Client(lambda msg: {"acted": False})
    await _settle_fake_run(fake, {"run_id": "u-man", "status": "success", "kwargs": {}}, seg_kind=SegmentKind.USER)
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "waiting_user" and goal["wait_kind"] == "sample_manifest" and goal["turns"] == 0
    assert goal.get("wait_params") == {"names": ["batch-a"]} and "样本清单" not in goal["reason"]
    # one written notice reached the conversation, naming what needs confirming
    texts = _texts(fake)
    assert len(texts) == 1 and "batch-a" in texts[0] and "sample list" in texts[0]


@pytest.mark.asyncio
async def test_a_list_proposed_in_a_turn_blocks_after_that_turn_not_after_three(monkeypatch):
    await asyncio.to_thread(goal_mode.create, TID, "g")
    box = _pending(monkeypatch, [])

    def turn(msg):
        if "Continue working" in msg["content"]:
            box[0] = ["batch-a"]        # the agent proposed a list in this turn
        return {"acted": True}

    fake = _Client(turn)
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "waiting_user" and goal["wait_kind"] == "sample_manifest" and goal["turns"] == 1


@pytest.mark.asyncio
async def test_the_goal_continues_after_the_user_decides_the_list(monkeypatch):
    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)
    created = await asyncio.to_thread(goal_mode.create, TID, "g", origin="u-man2")
    box = _pending(monkeypatch, ["batch-a"])
    fake = _Client(lambda msg: {"acted": True, "close": "complete"}
                   if "Continue working" in msg["content"] else {})
    await _settle_fake_run(fake, {"run_id": "u-man2", "status": "success", "kwargs": {}}, seg_kind=SegmentKind.USER)
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "waiting_user" and goal["awaiting_manifest"]
    box[0] = []                         # the user confirmed it
    await asyncio.to_thread(goal_mode.set_status, TID, "active", "", allowed_from=("paused", "active", "waiting_user"))
    assert "awaiting_manifest" not in goal_mode.load(TID)
    async with db.write() as tx:
        await goal_controller.enqueue_goal_event_tx(tx, TID, created["goal_id"], "goal_continue", seq="resumed-1")
    goal = await _run_until_stopped(fake)
    assert goal["status"] == "complete" and goal["turns"] == 1


def test_goal_mode_guidance_says_do_not_propose_when_grouping_is_determined():
    block = goal_mode.prompt_block({"objective": "x", "budget": {}})
    assert "do not propose a list" in block and "grouping assumption" in block


@pytest.mark.asyncio
async def test_pending_lists_are_found_in_single_workspace_mode(tmp_path):
    """The controller query discovers pending manifests for a single resolved workspace root."""
    from topdown_agent.path_bounds import path_key

    store = state_db.get_job_store()
    db = store.database
    await ensure_open(db)
    ws = tmp_path / "ws"
    ws.mkdir()
    key = path_key(ws.resolve())
    async with db.write() as tx:
        await tx.execute(
            "INSERT INTO roots (root_id, kind, abs_path, created_at) "
            "VALUES ('r1', 'workspace', ?, '2026-11-24T00:00:00Z')",
            (key,),
        )
        await tx.execute(
            "INSERT INTO sample_manifests (manifest_id, project_root_id, name, created_at) "
            "VALUES ('m1', 'r1', 'batch-a', '2026-11-24T00:00:00Z')",
        )
        await tx.execute(
            "INSERT INTO sample_manifest_versions "
            "(manifest_id, version, status, origin, rows_json, content_hash, created_at) "
            "VALUES ('m1', 1, 'proposed', 'agent', '[]', 'h1', '2026-11-24T00:00:00Z')",
        )
    async with db.read() as conn:
        assert await goal_controller.pending_manifest_names_ro(conn, ws) == ["batch-a"]


# ── FIX-GC8: a claim that is already recorded, or a goal already closed ──────
@pytest.mark.asyncio
async def test_td_r2_sequence_a_second_claim_is_refused_and_keeps_the_first(tmp_path):
    from topdown_agent.workspace import ledger as ws_ledger

    ws = tmp_path / "ws"
    ws.mkdir()
    await asyncio.to_thread(goal_mode.create, TID, "g")
    out = ws / "out.tsv"
    out.write_text("col\n1\n", encoding="utf-8")
    ws_ledger.record_write(ws, TID, out, "write_file")
    await asyncio.to_thread(_freeze, TID, "artifact")
    adp = SimpleNamespace(_workspace_root=ws, _resolver=None)
    first = await _call("update_goal", turn="do-not-render-goal-t1", adapter=adp,
                        **_claim_payload("file", note="claim"))
    assert first["ok"] and "platform verification" in first["message"]
    claim = goal_mode.load(TID)["completion_claim"]
    for _ in range(3):
        env = await _call("update_goal", adapter=adp, **_claim_payload("file", note="again"))
        assert env["ok"] is False and env["error_code"] == "GOAL_CLAIM_PENDING", env
        assert env["error_code"] in goal_mode.TURN_ENDING_CODES
    goal = goal_mode.load(TID)
    assert goal["status"] == "active" and goal["completion_claim"] == claim


@pytest.mark.asyncio
async def test_a_failed_verification_then_a_new_claim_can_close(tmp_path, monkeypatch):
    from topdown_agent.agent import goal_store, goal_verify
    from topdown_agent.workspace import ledger as ws_ledger

    ws = tmp_path / "ws"
    ws.mkdir()
    await asyncio.to_thread(goal_mode.create, TID, "g")
    out = ws / "out.tsv"
    out.write_text("col\n1\n", encoding="utf-8")
    ws_ledger.record_write(ws, TID, out, "write_file")
    await asyncio.to_thread(_freeze, TID, "artifact")
    adp = SimpleNamespace(_workspace_root=ws, _resolver=None)
    goal_controller.set_adapter_provider(lambda: adp)

    first = await _call("update_goal", adapter=adp, **_claim_payload("file", note="claim"))
    assert first["ok"]
    out.write_text("col\nmutated\n", encoding="utf-8")
    res1 = await goal_verify.verify_and_apply_pending_claim(
        goal_store._database(), goal_id=goal_mode.load(TID)["goal_id"], workspace=ws,
    )
    assert res1 is not None and res1.claim_state == "failed"
    assert "completion_claim" not in goal_mode.load(TID)

    ws_ledger.record_write(ws, TID, out, "write_file")
    second = await _call("update_goal", turn="do-not-render-goal-t2", adapter=adp,
                         **_claim_payload("file", call_id="c-w2", note="fixed"))
    assert second["ok"], second
    res2 = await goal_verify.verify_and_apply_pending_claim(
        goal_store._database(), goal_id=goal_mode.load(TID)["goal_id"], workspace=ws,
    )
    assert res2 is not None and res2.claim_state == "passed"
    for turn in ("do-not-render-goal-a2", "", "do-not-render-goal-t3"):
        env = await _call("update_goal", turn=turn, adapter=adp, **_claim_payload("file", call_id="c-w2", note="again"))
        assert env["error_code"] == "GOAL_ALREADY_COMPLETE", env
        assert "already complete" in env["message"]
    goal = goal_mode.load(TID)
    assert goal["status"] == "complete" and goal["reason"] == "fixed"


@pytest.mark.asyncio
async def test_blocked_or_paused_goals_still_answer_goal_not_active():
    await asyncio.to_thread(goal_mode.create, TID, "g")
    await asyncio.to_thread(_freeze, TID, "judgment")
    await asyncio.to_thread(goal_mode.set_status, TID, "paused", "p")
    env = await _call("update_goal", **_claim_payload("judgment"))
    assert env["error_code"] == "GOAL_NOT_ACTIVE"
    await asyncio.to_thread(goal_mode.set_status, TID, "active")
    await asyncio.to_thread(goal_mode.set_status, TID, "complete", "done")
    env = await _call("update_goal", action="needs_user", reason="x")
    assert env["error_code"] == "GOAL_NOT_ACTIVE"


@pytest.mark.asyncio
async def test_a_repeat_without_a_valid_report_is_still_the_repeat(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    out = root / "out.tsv"
    out.write_text("col\n1\n", encoding="utf-8")
    tools = {t.name: t for t in build_goal_tools(adapter=_WsAdapter(root))}

    async def call(**args):
        out_str = await tools["update_goal"].coroutine(
            **args, config={"configurable": {"thread_id": TID}})
        return json.loads(out_str)

    await asyncio.to_thread(goal_mode.create, TID, "g")
    await asyncio.to_thread(_freeze, TID, "artifact")
    await asyncio.to_thread(goal_mode.update, TID, lambda g: g.update(created_at=0))
    env = await call(**_claim_payload("file", note="claim"))
    assert "platform verification" in env["message"]
    env = await call(**_claim_payload("file", note="again"))
    assert env["error_code"] == "GOAL_CLAIM_PENDING", env
    await asyncio.to_thread(goal_mode.set_status, TID, "complete", "done")
    env = await call(**_claim_payload("file", note="again"))
    assert env["error_code"] == "GOAL_ALREADY_COMPLETE", env


async def test_g12_claim_receipt_ends_the_turn_without_verification_or_tools(tmp_path):
    (tmp_path / "out.tsv").write_text("col\n1\n", encoding="utf-8")
    adp = SimpleNamespace(_workspace_root=tmp_path, _resolver=None)
    await asyncio.to_thread(goal_mode.create, TID, "compare results")
    await asyncio.to_thread(_freeze, TID, "judgment")
    receipt = await _call("update_goal", adapter=adp, **_claim_payload("judgment", note="ready"))
    message = receipt["message"]
    assert receipt["ok"] and "platform verification" in message
    assert "do not call update_goal again" in message
    assert goal_mode.load(TID)["status"] == "active"


@pytest.mark.parametrize("tokens,expected", [
    (799, None), (800, ("soft", "tokens_soft", 0)),
    (999, ("soft", "tokens_soft", 0)), (1000, ("hard", "tokens", 0)),
])
def test_g12_token_warning_at_eighty_percent(tokens, expected):
    goal = _goal_with(max_tokens=1000)
    goal["tokens"] = tokens
    assert goal_mode.guard(goal, [_human()]) == expected


def test_g12_token_warning_counts_pending_usage_and_yields_to_hard_caps():
    goal = _goal_with(max_tokens=1000, max_turn_calls=2)
    goal["tokens"] = 750
    assert goal_mode.guard(goal, [_human()], extra_tokens=50) == ("soft", "tokens_soft", 0)
    assert goal_mode.guard(goal, [_human(), _ai(0), _ai(1)]) == ("hard", "turn_calls", 2)
    goal["completion_claim"] = {"id": "claim"}
    assert goal_mode.guard(goal, [_human()], extra_tokens=50) == ("soft", "tokens_soft", 0)


def test_g12_token_warning_discourages_new_branches():
    goal = _goal_with(max_tokens=1000)
    goal["tokens"] = 800
    block = goal_mode.cap_block("soft", "tokens_soft", 0, goal)
    assert "800 of 1,000" in block
    assert "claim completion as soon as the deliverables are ready" in block
    assert "Do not open new branches" in block


@pytest.mark.parametrize("calls", [47, 48, 59])
def test_g12_token_and_turn_warnings_both_appear_at_their_soft_limits(calls):
    goal = _goal_with(max_tokens=1000, max_turn_calls=60)
    goal["tokens"] = 800
    guard = goal_mode.guard(goal, [_human(), *[_ai(i) for i in range(calls)]])
    assert guard == ("soft", "tokens_soft", calls)
    block = goal_mode.cap_block(*guard, goal)
    assert block.count("## Token budget warning") == 1
    assert block.count("## Turn call limit") == (1 if calls >= 48 else 0)
    if calls >= 48:
        assert f"{calls} model calls; it is cut off at 60" in block


@pytest.mark.parametrize("run_status", ["PENDING", "RUNNING", "CANCEL_REQUESTED"])
async def test_g13_completion_waits_for_unfinished_thread_runs(tmp_path, monkeypatch, run_status):
    from topdown_agent.runtime import state_db
    from topdown_agent.runtime.models import NodeFact
    from topdown_agent.service.models import ToolResult

    orig_get = state_db.get_job_store
    store = await make_job_store(tmp_path)
    monkeypatch.setattr(state_db, "get_job_store", lambda: store)
    try:
        for node_id, thread, state in (("finished", TID, "COMPLETED"),
                                       ("pending", TID, run_status),
                                       ("unrelated", "another-thread", "RUNNING")):
            await seed_thread(store, thread)
            await store.ensure_lineage_root(node_id, "/input", thread_id=thread)
            await store.insert_node(NodeFact(node_id=node_id, root_id=node_id,
                                             parent_node_id=None, job_group_id=None,
                                             tool="search", status=state))
        await store.create_run(
            run_id="r-ev", thread_id=TID, panel="top-down", tab_id="t1", job_group_id="g-ev", plan={},
        )
        await store.finish_run("r-ev", aggregate_status="COMPLETED")
        await asyncio.to_thread(goal_mode.create, TID, "compare results")
        await asyncio.to_thread(_freeze, TID, "judgment")
        receipt = await _call("update_goal", **_claim_payload("judgment", note="report ready", run_id="r-ev"))
        assert not receipt["ok"], receipt
        assert receipt["error_code"] == "GOAL_RUNS_PENDING"
        assert "wait" in receipt["next_step"] and "finish" in receipt["next_step"]
        goal = goal_mode.load(TID)
        assert goal["status"] == "active" and "completion_claim" not in goal
        await store.finalize_node("pending", ToolResult(
            tool="search", run_id="run", status="completed", output_dir="/output",
            output_files=(), params_used={}, exit_code=0, started_at="now",
            finished_at="now", duration_seconds=1))
        receipt = await _call("update_goal", **_claim_payload("judgment", note="all runs ended", run_id="r-ev"))
        assert receipt["ok"], receipt
        assert goal_mode.load(TID)["completion_claim"]["note"] == "all runs ended"
    finally:
        monkeypatch.setattr(state_db, "get_job_store", orig_get)
        await store.close()


@pytest.mark.parametrize("tokens,expected", [
    (799, None), (800, ("soft", "tokens_soft", 0)),
    (999, ("soft", "tokens_soft", 0)), (1000, ("hard", "tokens", 0)),
])
def test_g13_claim_keeps_budget_warning_and_hard_cap(tokens, expected):
    goal = _goal_with(max_tokens=1000)
    goal.update(tokens=tokens, completion_claim={"id": "claim"})
    assert goal_mode.guard(goal, [_human()]) == expected


def test_g13_budget_warning_does_not_invite_a_repeat_claim():
    goal = _goal_with(max_tokens=1000)
    goal.update(tokens=800, completion_claim={"id": "claim"})
    block = goal_mode.cap_block("soft", "tokens_soft", 0, goal)
    assert "800 of 1,000" in block and "at least 80%" in block
    assert "Completion is already claimed" in block
    assert "platform verification" in block
    assert "claim completion as soon" not in block
