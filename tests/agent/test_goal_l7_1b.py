"""Behavior contract tests for L7-1b: active duration, status codes, LLM failures, usage, and prompt cleanup."""
from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import anthropic
import httpx
import openai
import pytest
import pytest_asyncio

from tests.helpers.state import state_db_file, state_env
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import goal_controller, goal_store, goal_verify, reason_steps, wake_delivery
from topdown_agent.agent.tools import goal as tools_goal
from topdown_agent.agent.tools.goal import build_goal_tools
from topdown_agent.db.bootstrap import ensure_open
from topdown_agent.models.errors import ModelCallError, classify
from topdown_agent.repos import agent_segments, wake_outbox
from topdown_agent.repos import goals as goals_repo
from topdown_agent.runtime import state_db, thread_events

TID = "11111111-1111-1111-1111-111111111111"


class _NotFound(Exception):
    response = SimpleNamespace(status_code=404)


class _FakeClient:
    """Minimal LangGraph client stand-in for goal worker settlement tests."""

    def __init__(self, on_turn: Callable[[dict], dict]) -> None:
        self.on_turn = on_turn
        self.metadata: dict[str, Any] = {}
        self.messages: list[dict[str, Any]] = []
        self._run_rows: list[dict[str, Any]] = []
        outer = self

        class _Runs:
            async def list(self, thread_id: str, limit: int = 10, offset: int = 0) -> list[dict]:
                return list(reversed(outer._run_rows))[offset:offset + limit]

            async def create(self, thread_id: str, assistant_id: str, **kw: Any) -> dict:
                msg = kw["input"]["messages"][0]
                outer.messages.append({"type": "human", "id": msg["id"], "content": msg["content"]})
                outcome = outer.on_turn(msg) or {}
                n = len(outer._run_rows) + 1
                if outcome.get("ran"):
                    outer.messages.append({"type": "ai", "id": f"ai{n}", "tool_calls": [
                        {"name": "run_workflow", "id": f"c{n}", "args": {"action": "start"}}]})
                    outer.messages.append({"type": "tool", "tool_call_id": f"c{n}",
                                            "content": json.dumps({"ok": True})})
                if outcome.get("acted"):
                    outer.messages.append({"type": "ai", "id": f"ai{n}",
                                            "tool_calls": [{"name": "bash", "id": f"c{n}"}]})
                if outcome.get("llm_kind") or outcome.get("model_failed"):
                    kind = outcome.get("llm_kind")
                    meta: dict[str, Any] = {"llm_error": "ModelCallError"}
                    if kind is not None:
                        meta["llm_failure"] = {"kind": kind, "retryable": outcome.get("retryable", True),
                                               "status_code": outcome.get("status_code")}
                    if outcome.get("retry_after") is not None:
                        meta["llm_retry_after"] = outcome["retry_after"]
                    outer.messages.append({"type": "ai", "id": f"ai{n}e", "content": "error",
                                            "response_metadata": meta})
                elif outcome.get("err_msg") is not None:
                    err = outcome["err_msg"]
                    outer.messages.append({
                        "type": "ai", "id": f"ai{n}e", "content": err.content,
                        "response_metadata": dict(err.response_metadata or {}),
                    })
                elif not outcome.get("acted"):
                    outer.messages.append({"type": "ai", "id": f"ai{n}", "content": "ok"})
                run = {"run_id": f"r{n}", "status": outcome.get("status", "success"),
                       "created_at": datetime.now(UTC).isoformat(),
                       "kwargs": {"input": kw["input"]}}
                outer._run_rows.append(run)
                return {"run_id": run["run_id"]}

            async def join(self, thread_id: str, run_id: str) -> dict:
                return {}

            async def get(self, thread_id: str, run_id: str) -> dict:
                for run in outer._run_rows:
                    if run["run_id"] == run_id:
                        return run
                raise _NotFound("404")

        class _Threads:
            async def get(self, thread_id: str) -> dict:
                return {"metadata": outer.metadata}

            async def get_state(self, thread_id: str) -> dict:
                return {"values": {"messages": outer.messages}, "tasks": []}

        self.runs = _Runs()
        self.threads = _Threads()


async def _deliver_and_settle_once(
    store: Any,
    fake: _FakeClient,
    outcome_for_last: dict[str, Any] | None = None,
    *,
    segment_kind: str = "goal_continue",
    input_tokens: int = 0,
    cache_read_tokens: int = 0,
) -> dict[str, Any] | None:
    db = store.database
    prev_runs = len(fake._run_rows)
    await wake_delivery.deliver_pending(db, client=fake, get_store=lambda: store, thread_id=TID)
    if len(fake._run_rows) == prev_runs:
        return None
    run = fake._run_rows[-1]
    out = dict(outcome_for_last if outcome_for_last is not None else (fake.on_turn({}) or {}))
    exit_name = "reply_done"
    exit_code = None
    retry_after = out.get("retry_after")
    if out.get("llm_kind"):
        exit_name = "error"
        exit_code = f"LLM_{str(out['llm_kind']).upper()}"
    elif (err := out.get("err_msg")) is not None:
        exit_name = "error"
        kind = (
            ((getattr(err, "response_metadata", None) or {}).get("llm_failure") or {}).get("kind")
            or "response_error"
        )
        exit_code = f"LLM_{str(kind).upper()}"
    acted = bool(out.get("acted") or out.get("ran"))
    ts = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    async with db.write() as tx:
        await tx.execute("INSERT OR IGNORE INTO threads (thread_id, created_at) VALUES (?, ?)", (TID, ts))
        await tx.execute(
            "INSERT OR IGNORE INTO agent_request (request_id, thread_id, state, opened_by, created_at, updated_at) "
            "VALUES (?, ?, 'working', 'goal', ?, ?)",
            ("req-l71b", TID, ts, ts),
        )
        seg_row = {
            "run_id": run["run_id"],
            "request_id": "req-l71b",
            "thread_id": TID,
            "segment_kind": segment_kind,
            "segment_mode": "continue",
            "started_at": ts,
            "ended_at": ts,
            "duration_ms": 10,
            "exit": exit_name,
            "exit_code": exit_code,
            "waiting_run_ids_json": "[]",
            "tool_calls": 1 if acted else 0,
            "input_tokens": input_tokens,
            "output_tokens": 0,
            "cache_read_tokens": cache_read_tokens,
            "app_version": "0.1.0",
        }
        await agent_segments.insert(tx, seg_row)
    seg_stub = SimpleNamespace(
        thread_id=TID,
        counters=SimpleNamespace(error_kinds={}, repeat_counts=lambda: {}),
        retry_after=retry_after,
    )
    prep = await goal_controller.prepare_segment_end(db, seg_stub, seg_row)
    async with db.write() as tx:
        await goal_controller.apply_segment_end(tx, seg_row, prep)
    return await asyncio.to_thread(goal_mode.load_latest, TID)


@pytest_asyncio.fixture(autouse=True)
async def _isolated_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "state").mkdir(exist_ok=True)
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    state_db.get_job_store.cache_clear()
    state_db.get_thread_store.cache_clear()
    goal_controller.set_adapter_provider(None)
    yield tmp_path
    goal_controller.set_adapter_provider(None)
    await goal_mode.shutdown()
    await state_db.aclose_stores()
    state_db.get_job_store.cache_clear()
    state_db.get_thread_store.cache_clear()


def test_active_duration_excludes_paused_time_and_clamps_negative(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [1_800_000_000.0]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    monkeypatch.setattr(goal_mode.time, "time", lambda: clock[0])
    monkeypatch.setattr(goal_store.time, "time", lambda: clock[0])

    g = goal_mode.create(TID, "Long proteomics analysis", max_hours=24.0)
    assert g["status"] == "active"

    # 1 hour active
    clock[0] += 3600.0
    g = goal_mode.set_status(TID, "paused", "user pause")
    assert g["status"] == "paused"
    assert g["active_seconds"] == pytest.approx(3600.0, abs=1e-3)
    assert g["active_since"] is None

    # 30 hours paused
    clock[0] += 30 * 3600.0
    resumed = goal_mode.set_status(TID, "active", "")
    assert resumed["status"] == "active"
    assert resumed["active_seconds"] == pytest.approx(3600.0, abs=1e-3)
    assert goal_controller._over_budget(resumed, clock[0]) == (False, False)
    assert "1.0 h of 24.0 h" in goal_mode._budget_line(resumed)

    # Backward clock jump never reduces active duration.
    clock[0] -= 600.0
    assert goal_mode.active_duration_seconds(resumed) == pytest.approx(3600.0, abs=1e-3)


@pytest.mark.asyncio
async def test_new_status_codes_check_constraints_and_uq_goal_open(tmp_path: Path) -> None:
    for legacy in ("blocked", "budget_limited", "stalled"):
        assert legacy not in goal_mode.STATUSES
        assert legacy not in goal_mode.AGENT_STATUSES

    # Check DB CHECK constraints and uq_goal_open directly against SQLite.
    await asyncio.to_thread(goal_mode.create, TID, "First goal")
    db = sqlite3.connect(state_db_file(tmp_path))
    try:
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(
                "INSERT INTO goal (goal_id, thread_id, objective, status, created_at, updated_at) "
                "VALUES ('bad-paused', 't-chk', 'o', 'paused', '2027-01-01T00:00:00Z', '2027-01-01T00:00:00Z')"
            )
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(
                "INSERT INTO goal (goal_id, thread_id, objective, status, created_at, updated_at) "
                "VALUES ('bad-wait', 't-chk', 'o', 'waiting_user', '2027-01-01T00:00:00Z', '2027-01-01T00:00:00Z')"
            )
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(
                "INSERT INTO goal (goal_id, thread_id, objective, status, active_since, created_at, updated_at) "
                "VALUES ('dup-open', ?, 'o', 'waiting_user', NULL, '2027-01-01T00:00:00Z', '2027-01-01T00:00:00Z')",
                (TID,),
            )
    finally:
        db.close()

    # Non-terminal waiting_user & budget_paused block creating a second goal.
    await asyncio.to_thread(
        goal_mode.update, TID,
        lambda g: g.update({"status": "waiting_user", "wait_kind": "empty_turns"}),
    )
    with pytest.raises(goal_mode.GoalError, match="unfinished"):
        await asyncio.to_thread(goal_mode.create, TID, "Second goal")
    assert not state_db_file(tmp_path).with_name("goals").exists()


@pytest.mark.asyncio
async def test_sample_manifest_wait_sets_wait_params_without_chinese_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(goal_controller, "pending_manifest_names_ro", AsyncMock(return_value=["batch-a", "batch-b"]))
    store = state_db.get_job_store()
    await ensure_open(store.database)
    await asyncio.to_thread(goal_mode.create, TID, "Analyze samples")

    fake = _FakeClient(lambda _msg: {"acted": True})
    await _deliver_and_settle_once(store, fake, {"acted": True})

    loaded = await asyncio.to_thread(goal_mode.load, TID)
    assert loaded["status"] == "waiting_user"
    assert loaded["wait_kind"] == "sample_manifest"
    assert loaded["wait_params"] == {"names": ["batch-a", "batch-b"]}
    assert not any("\u4e00" <= ch <= "\u9fff" for ch in (loaded.get("reason") or ""))
    assert not any("\u4e00" <= ch <= "\u9fff" for ch in (loaded.get("agent_note") or ""))
    prompt = goal_mode.wrapup_prompt(loaded)
    assert "batch-a" in prompt and "batch-b" in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["rate_limit", "quota", "authentication", "permission", "not_configured"])
async def test_immediate_model_unavailable_kinds_pause_without_wrapup(kind: str) -> None:
    store = state_db.get_job_store()
    await ensure_open(store.database)
    await asyncio.to_thread(goal_mode.create, TID, "Analyze")
    fake = _FakeClient(lambda _msg: {"llm_kind": kind, "retry_after": 90})
    await _deliver_and_settle_once(store, fake, {"llm_kind": kind, "retry_after": 90})
    goal = await asyncio.to_thread(goal_mode.load_latest, TID)

    assert goal["status"] == "paused"
    assert goal["cause"] == "model_unavailable"
    async with store.database.read() as conn:
        assert await wake_outbox.has_undelivered(conn, TID) is False
    assert len(fake._run_rows) == 1
    assert goal.get("retry_after") is not None


@pytest.mark.asyncio
async def test_transient_llm_failure_backs_off_then_pauses_at_three(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(goal_controller, "LLM_BACKOFF_SECONDS", 0.01)
    monkeypatch.setattr(goal_controller, "LLM_BACKOFF_MAX", 0.05)

    store = state_db.get_job_store()
    await ensure_open(store.database)
    await asyncio.to_thread(goal_mode.create, TID, "Analyze")

    fake = _FakeClient(lambda _msg: {"llm_kind": "connection"})
    await _deliver_and_settle_once(store, fake, {"llm_kind": "connection"})
    after_one = await asyncio.to_thread(goal_mode.load, TID)
    assert after_one["status"] == "active"
    assert after_one.get("retry_after") is not None
    assert after_one.get("llm_error_streak") == 1

    await asyncio.to_thread(goal_mode.update, TID, lambda g: g.pop("retry_after", None))
    async with store.database.write() as tx:
        await tx.execute("UPDATE wake_outbox SET next_try_at = NULL WHERE thread_id = ?", (TID,))
    await _deliver_and_settle_once(store, fake, {"llm_kind": "connection"})
    after_two = await asyncio.to_thread(goal_mode.load, TID)
    assert after_two["status"] == "active"
    assert after_two.get("llm_error_streak") == 2

    await asyncio.to_thread(goal_mode.update, TID, lambda g: g.pop("retry_after", None))
    async with store.database.write() as tx:
        await tx.execute("UPDATE wake_outbox SET next_try_at = NULL WHERE thread_id = ?", (TID,))
    await _deliver_and_settle_once(store, fake, {"llm_kind": "connection"})
    after_three = await asyncio.to_thread(goal_mode.load, TID)
    assert after_three["status"] == "paused"
    assert after_three["cause"] == "model_unavailable"
    async with store.database.read() as conn:
        assert await wake_outbox.has_undelivered(conn, TID) is False


@pytest.mark.asyncio
async def test_turn_error_llm_kind_counts_toward_turn_errors() -> None:
    store = state_db.get_job_store()
    await ensure_open(store.database)
    await asyncio.to_thread(goal_mode.create, TID, "Analyze")
    fake = _FakeClient(lambda _msg: {"llm_kind": "bad_request", "retryable": False, "status_code": 400})
    for _ in range(goal_mode.ERROR_LIMIT):
        await _deliver_and_settle_once(
            store, fake, {"llm_kind": "bad_request", "retryable": False, "status_code": 400},
        )
    goal = await asyncio.to_thread(goal_mode.load_latest, TID)

    assert goal["status"] == "paused"
    assert goal["cause"] == "turn_errors"
    assert len(fake._run_rows) == goal_mode.ERROR_LIMIT


def test_reason_steps_records_model_call_error_kind() -> None:
    msg_rl = reason_steps._build_llm_error_message(
        ModelCallError("rate_limit", status_code=429, retry_after_s=120.0), [], {}, None,
    )
    assert msg_rl is not None
    assert msg_rl.response_metadata["llm_failure"]["kind"] == "rate_limit"
    assert msg_rl.response_metadata["llm_retry_after"] == 120.0

    msg_nc = reason_steps._build_llm_error_message(
        ModelCallError("not_configured"), [], {}, None,
    )
    assert msg_nc is not None
    assert msg_nc.response_metadata["llm_failure"]["kind"] == "not_configured"

    msg_rt = reason_steps._build_llm_error_message(
        httpx.ReadTimeout("timed out"), [], {}, None,
    )
    assert msg_rt is not None
    assert msg_rt.response_metadata["llm_failure"]["kind"] == "read_timeout"


@pytest.mark.asyncio
async def _settle_usage_claim_seg(db: Any, tid: str, goal_id: str) -> None:
    ts = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    async with db.write() as tx:
        await tx.execute("INSERT OR IGNORE INTO threads (thread_id, created_at) VALUES (?, ?)", (tid, ts))
        await tx.execute(
            "INSERT OR IGNORE INTO agent_request "
            "(request_id, thread_id, state, opened_by, user_message_id, created_at, updated_at) "
            "VALUES (?, ?, 'done', 'user', 'u-usage', ?, ?)",
            ("req-u1", tid, ts, ts),
        )
        seg_row = {
            "run_id": "seg-claim-1", "request_id": "req-u1", "thread_id": tid,
            "segment_kind": "user", "segment_mode": "continue", "started_at": ts, "ended_at": ts, "duration_ms": 10,
            "exit": "reply_done", "exit_code": None, "waiting_run_ids_json": "[]", "tool_calls": 1,
            "input_tokens": 450, "output_tokens": 0, "cache_read_tokens": 350, "app_version": "0.1.0",
        }
        await agent_segments.insert(tx, seg_row)
        dec = await goal_controller.apply_segment_end(tx, seg_row, None)
        assert dec is not None and dec.verify_goal_id == goal_id


@pytest.mark.asyncio
async def test_usage_final_wrapup_usage_line_and_prompt_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.workspace import ledger as ws_ledger

    ws = tmp_path / "ws"
    ws.mkdir()
    store = state_db.get_job_store()
    await ensure_open(store.database)
    report = ws / "report.md"
    created = await asyncio.to_thread(goal_mode.create, TID, "Check report and usage", origin="u-usage")
    report.write_text("# Report\n", encoding="utf-8")
    ws_ledger.record_write(ws, TID, report, "write_file")
    await asyncio.to_thread(goal_mode.count_auto_approval, TID)
    await asyncio.to_thread(goal_mode.record_decline, TID, "file_delete", "declined")

    assert "update_plan" not in goal_mode.prompt_block(created)
    assert "0.4–1.0M" not in goal_mode.cap_block("soft", goal_mode.CAP_TOKENS_SOFT, 1, created)
    assert "db/" not in goal_mode.prompt_block(created) and "db/" not in goal_mode.continuation_prompt(created)
    assert not hasattr(tools_goal, "_report_problem")

    ws_adapter = SimpleNamespace(_workspace_root=ws, _resolver=None, _workspace_root_for=AsyncMock(return_value=ws))
    goal_controller.set_adapter_provider(lambda: ws_adapter)
    tools = {t.name: t for t in build_goal_tools(adapter=ws_adapter)}
    req_item = {"excerpt": "Check report and usage", "source": "objective",
                "check_kind": "artifact", "acceptance": "report.md written"}
    await tools["update_goal"].ainvoke(
        {"action": "set_requirements", "requirements": [req_item]}, {"configurable": {"thread_id": TID}},
    )
    ev = [{"kind": "file", "path": "report.md", "produced_by": "call:call-w1"}]
    claim_out = json.loads(await tools["update_goal"].ainvoke({
        "action": "claim", "requirements": [{"id": "R1", "outcome": "met", "evidence": ev}],
        "note": "Verified without audit turn",
    }, {"configurable": {"thread_id": TID}}))
    assert claim_out["ok"] is True, claim_out

    await _settle_usage_claim_seg(store.database, TID, created["goal_id"])
    await goal_verify.verify_and_apply_pending_claim(store.database, goal_id=created["goal_id"], workspace=ws)

    closed = await asyncio.to_thread(goal_mode.load, TID)
    assert closed["status"] == "complete" and closed["agent_note"] == "Verified without audit turn"
    assert closed["tokens"] == 100 and closed["tokens_total_incl_cache"] == 450
    assert closed["usage_final"] == {
        "turns": 0, "active_seconds": closed["usage_final"]["active_seconds"],
        "tokens": 100, "tokens_total_incl_cache": 450, "auto_approvals": 1, "declines": 1,
    }
    async with store.database.read() as conn:
        pending = [dict(r) for r in await wake_outbox.pending(conn, thread_id=TID)]
    assert any(r["thread_id"] == TID and r["event"] == "goal_closing" for r in pending)
    assert "tokens used: 100 of" in goal_controller.render_goal_notice("goal_closing", closed)


def test_end_goal_publishes_only_on_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    published: list[tuple[str, str]] = []
    monkeypatch.setattr(thread_events, "publish", lambda tid, topic: published.append((tid, topic)) or 1)

    goal_mode.create(TID, "Publish end event")
    published.clear()

    with monkeypatch.context() as mp:
        mp.setattr(goals_repo, "save", AsyncMock(side_effect=RuntimeError("boom")))
        with pytest.raises(RuntimeError, match="boom"):
            goal_store.end_goal(TID)
        assert published == []

    ended = goal_store.end_goal(TID)
    assert ended is not None and ended["status"] == "ended"
    assert published == [(TID, "goal")]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["rate_limit", "quota", "authentication", "not_configured"])
async def test_unavailable_llm_after_acted_tool_call_pauses_immediately(kind: str) -> None:
    store = state_db.get_job_store()
    await ensure_open(store.database)
    await asyncio.to_thread(goal_mode.create, TID, "Analyze")
    fake = _FakeClient(lambda _msg: {"acted": True, "llm_kind": kind, "retryable": False})
    await _deliver_and_settle_once(store, fake, {"acted": True, "llm_kind": kind, "retryable": False})

    goal = await asyncio.to_thread(goal_mode.load_latest, TID)
    assert goal is not None
    assert goal["status"] == "paused"
    assert goal["cause"] == "model_unavailable"


@pytest.mark.asyncio
async def test_response_body_error_counts_toward_turn_errors_not_empty_turns() -> None:
    store = state_db.get_job_store()
    await ensure_open(store.database)
    await asyncio.to_thread(goal_mode.create, TID, "Analyze")

    def build_err(_msg: dict) -> dict:
        err_msg = reason_steps._build_llm_error_message(
            ModelCallError("bad_request"),
            [], {}, None,
        )
        assert err_msg is not None
        return {"err_msg": err_msg}

    fake = _FakeClient(build_err)
    for _ in range(goal_mode.ERROR_LIMIT):
        await _deliver_and_settle_once(store, fake, build_err({}))

    goal = await asyncio.to_thread(goal_mode.load_latest, TID)
    assert goal is not None
    assert goal["status"] == "paused"
    assert goal["cause"] == "turn_errors"
    assert goal.get("empty_streak", 0) == 0


def test_tool_description_and_decline_message_use_waiting_user_not_blocked(tmp_path: Path) -> None:
    tools = {t.name: t for t in build_goal_tools(adapter=SimpleNamespace(_workspace_root=tmp_path, _resolver=None))}
    desc = tools["update_goal"].description
    assert "waiting_user" in desc and "blocked" not in desc
    dec = goal_mode.decline_message("outside workspace")
    assert "waiting_user" in dec and "blocked" not in dec


def _sdk_resp(status: int, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(status, request=httpx.Request("POST", "https://upstream.example/v1"), headers=headers)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc", "expected_kind"),
    [
        (anthropic.RateLimitError("busy", response=_sdk_resp(429, {"retry-after": "30"}), body=None), "rate_limit"),
        (anthropic.APIStatusError("quota", response=_sdk_resp(402), body=None), "quota"),
        (
            openai.RateLimitError(
                "quota", response=_sdk_resp(429), body={"error": {"code": "insufficient_quota"}},
            ),
            "quota",
        ),
        (anthropic.AuthenticationError("bad key", response=_sdk_resp(401), body=None), "authentication"),
        (anthropic.PermissionDeniedError("egress", response=_sdk_resp(403), body=None), "permission"),
        (ModelCallError("not_configured"), "not_configured"),
    ],
    ids=["rate-limit-429", "quota-402", "quota-429", "auth-401", "permission-403", "not-configured"],
)
async def test_sdk_model_unavailable_exceptions_classify_and_pause_goal(
    exc: BaseException, expected_kind: str,
) -> None:
    store = state_db.get_job_store()
    await ensure_open(store.database)
    await asyncio.to_thread(goal_mode.create, TID, "Analyze")
    classified = exc if isinstance(exc, ModelCallError) else classify(exc, stream_started=False)
    assert classified.kind == expected_kind
    err_msg = reason_steps._build_llm_error_message(classified, [], {}, None)
    assert err_msg is not None and err_msg.response_metadata["llm_failure"]["kind"] == expected_kind

    fake = _FakeClient(lambda _msg: {"err_msg": err_msg})
    await _deliver_and_settle_once(store, fake, {"err_msg": err_msg})
    loaded = await asyncio.to_thread(goal_mode.load_latest, TID)
    assert loaded is not None
    assert (loaded["status"], loaded["cause"]) == ("paused", "model_unavailable")
