"""Event-driven goal controller: pure accounting, transition decisions, and outbox guards."""
from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from topdown_agent.agent import goal_ledger, goal_progress, goal_state, goal_store, goal_verify
from topdown_agent.agent.request_state import ExitCode, SegmentExit, SegmentKind
from topdown_agent.agent.tools._shared import error_envelope
from topdown_agent.db.bootstrap import ensure_open
from topdown_agent.db.connection import Database, ReadConn, WriteTx
from topdown_agent.path_bounds import path_key
from topdown_agent.repos import agent_requests, wake_outbox
from topdown_agent.repos import goals as goals_repo
from topdown_agent.runtime import deletion_gate

logger = logging.getLogger(__name__)

DEFAULT_MAX_TURNS = 60
DEFAULT_MAX_HOURS = 24.0
TURN_CALL_LIMIT = 60
DEFAULT_MAX_TOKENS = 8_000_000
BOOKED_KEPT = 256
EMPTY_LIMIT = goal_progress.EMPTY_TURNS_LIMIT

LLM_BACKOFF_SECONDS = 120.0
LLM_BACKOFF_MAX = 1800.0
LLM_RETRY_HINT_MAX = 6 * 3600.0
LLM_TRANSIENT_LIMIT = goal_state.LLM_TRANSIENT_LIMIT

CLOSING_STATUSES = frozenset({
    goal_state.BUDGET_PAUSED,
    goal_state.WAITING_USER,
    goal_state.COMPLETE,
    goal_state.COMPLETE_WITH_GAPS,
    goal_state.IMPOSSIBLE,
})
PAUSED_REPORT_STATUSES = frozenset({
    goal_state.PAUSED,
    goal_state.BUDGET_PAUSED,
    goal_state.WAITING_USER,
})

ControllerAction = Literal["goal_continue", "goal_closing", "schedule_verify"] | None


@dataclass(frozen=True, slots=True)
class ControllerDecision:
    """Result of evaluating one completed segment against an open goal."""

    goal: dict[str, Any]
    action: ControllerAction = None
    next_try_at: datetime | None = None
    goal_changed: bool = True


def notice_id(goal_id: str, seq: int | str, action: str) -> str:
    """Build deterministic outbox notice ID for a goal segment transition."""
    return f"{goal_id}-{seq}-{action}"


def row_tokens(row: Mapping[str, Any]) -> tuple[int, int]:
    """Return ``(uncached_tokens, total_incl_cache_tokens)`` from a segment row."""
    inp = max(0, int(row.get("input_tokens") or 0))
    out = max(0, int(row.get("output_tokens") or 0))
    cache = max(0, int(row.get("cache_read_tokens") or 0))
    uncached = max(0, inp - min(cache, inp)) + out
    return uncached, inp + out


def should_deliver_goal_event(
    event: str,
    goal: Mapping[str, Any] | None,
    *,
    facts: Mapping[str, Any] | None = None,
    has_pending_claim: bool = False,
    waiting_background: bool = False,
) -> bool:
    """Return whether ``goal_continue`` or ``goal_closing`` is still valid to deliver."""
    if event not in ("goal_continue", "goal_closing"):
        return True
    if goal is None:
        return False
    expected_gid = (facts or {}).get("goal_id")
    if expected_gid and str(goal.get("goal_id") or "") != str(expected_gid):
        return False
    status = str(goal.get("status") or "")
    if event == "goal_continue":
        return (
            status == goal_state.ACTIVE
            and not has_pending_claim
            and not goal.get("completion_claim")
            and not waiting_background
        )
    return status in CLOSING_STATUSES


async def _goal_delivery_blockers(
    db: Database | None, thread_id: str, goal: Mapping[str, Any],
) -> tuple[bool, bool]:
    has_claim = bool(goal.get("completion_claim"))
    if not thread_id:
        return has_claim, False
    target_db = db or goal_store._database()
    if not target_db.is_open:
        await ensure_open(target_db)
    async with target_db.read() as conn:
        if not has_claim and goal.get("goal_id"):
            has_claim = (await goals_repo.pending_claim(conn, str(goal["goal_id"]))) is not None
        latest = await agent_requests.latest(conn, thread_id)
        waiting_bg = bool(latest is not None and str(latest["state"]) == "waiting_background")
        if not waiting_bg and latest is not None:
            async with conn.execute(
                "SELECT 1 FROM runs WHERE request_id = ? "
                "AND state IN ('QUEUED', 'RUNNING', 'CANCEL_REQUESTED') LIMIT 1",
                (str(latest["request_id"]),),
            ) as cur:
                waiting_bg = (await cur.fetchone()) is not None
    return has_claim, waiting_bg


async def is_stale_outbox_row(
    row: Mapping[str, Any],
    facts: Mapping[str, Any],
    *,
    db: Database | None = None,
    goal: Mapping[str, Any] | None = None,
) -> bool:
    """Pre-delivery check so stale goal events drop without opening a report run."""
    event = str(row["event"] or "")
    if event not in ("goal_continue", "goal_closing"):
        return False
    tid = str(row["thread_id"] or "")
    loaded = goal if goal is not None else (await asyncio.to_thread(goal_store.load, tid) if tid else None)
    if not should_deliver_goal_event(event, loaded, facts=facts):
        return True
    if event != "goal_continue" or loaded is None:
        return False
    has_claim, waiting_bg = await _goal_delivery_blockers(db, tid, loaded)
    return not should_deliver_goal_event(
        event, loaded, facts=facts, has_pending_claim=has_claim, waiting_background=waiting_bg,
    )


def paused_launch_refusal(thread_id: str, job_kind: str, goal: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Refuse background/compute launches during a paused-goal report segment (L7 §5.5)."""
    if not thread_id or goal is None or goal.get("status") not in PAUSED_REPORT_STATUSES:
        return None
    from topdown_agent.agent.request_scope import segments

    seg = segments.for_thread(thread_id)
    if seg is None or seg.mode != "report":
        return None
    return error_envelope(
        "GOAL_PAUSED",
        f"Cannot launch {job_kind} computation while the goal is paused ({goal.get('status')}).",
        "Report current findings to the user and wait for them to decide whether to continue the goal.",
        needs_human=True,
        data={"job_kind": job_kind, "goal_status": goal.get("status")},
    )


def paused_report_block(goal: Mapping[str, Any]) -> str:
    """Build factual system block injected into report-mode wake turns when a goal is paused."""
    status = str(goal.get("status") or "paused")
    detail = goal.get("wait_kind") or goal.get("limit") or goal.get("cause") or ""
    suffix = f" ({detail})" if detail else ""
    return (
        "## Paused goal (report mode)\n\n"
        f"The goal for this conversation has status `{status}`{suffix}. "
        "While paused, run_workflow, sweep, library, and background bash are rejected by the platform "
        "with GOAL_PAUSED; whether to resume, extend, or end the goal is up to the user."
    )


def enrich_render_facts(facts: dict[str, Any], goal: Any) -> dict[str, Any]:
    """Attach goal metadata needed by wake rendering and delivery config resolution."""
    out = dict(facts)
    if not isinstance(goal, Mapping):
        return out
    event = str(out.get("event") or "")
    if event in ("goal_continue", "goal_closing"):
        out["_goal"] = goal
        if "config" not in out and isinstance(goal.get("config"), Mapping):
            out["config"] = dict(goal["config"])
        if "assistant_id" not in out and goal.get("assistant_id"):
            out["assistant_id"] = goal["assistant_id"]
    return out


def render_goal_notice(event: str, goal: Mapping[str, Any]) -> str:
    """Render continuation or closing report prompt text for a goal outbox delivery."""
    from topdown_agent.agent import goal as goal_mode

    if event == "goal_closing":
        return goal_mode.wrapup_prompt(dict(goal))
    return goal_mode.continuation_prompt(dict(goal))


def _max_tokens(goal: Mapping[str, Any]) -> int:
    raw = (goal.get("budget") or {}).get("max_tokens")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or raw <= 0:
        return DEFAULT_MAX_TOKENS
    return int(raw)


def _over_tokens(goal: Mapping[str, Any]) -> bool:
    return int(goal.get("tokens") or 0) >= _max_tokens(goal)


def _over_budget(goal: Mapping[str, Any], now_ts: float) -> tuple[bool, bool]:
    by_tokens = _over_tokens(goal)
    budget = goal.get("budget") or {}
    max_turns = budget.get("max_turns")
    max_hours = budget.get("max_hours")
    active_hours = goal_state.active_duration_seconds(goal, now=now_ts) / 3600.0
    over_turns = int(goal.get("turns") or 0) >= int(DEFAULT_MAX_TURNS if max_turns is None else max_turns)
    over_hours = active_hours >= float(DEFAULT_MAX_HOURS if max_hours is None else max_hours)
    return by_tokens, (over_turns or over_hours)


def _parse_ts_value(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, datetime):
        return value.timestamp()
    if isinstance(value, str):
        return goal_store._iso_to_ts(value)
    return None


def _was_active_at_start(goal: Mapping[str, Any], row: Mapping[str, Any]) -> bool:
    if goal.get("status") == goal_state.ACTIVE:
        return True
    started_ts = _parse_ts_value(row.get("started_at"))
    updated_ts = _parse_ts_value(goal.get("updated_at"))
    return started_ts is not None and updated_ts is not None and updated_ts >= started_ts


def account(goal: Mapping[str, Any], row: Mapping[str, Any], *, now: float | None = None) -> dict[str, Any]:
    """Idempotently book one completed segment's tokens, turn count, and active duration."""
    g = copy.deepcopy(dict(goal))
    run_id = str(row.get("run_id") or "")
    accounted = [str(x) for x in (g.get("accounted_run_ids") or []) if x]
    if run_id and run_id in accounted:
        return g
    if run_id:
        accounted.append(run_id)
        g["accounted_run_ids"] = accounted[-BOOKED_KEPT:]

    now_ts = time.time() if now is None else float(now)
    if g.get("status") == goal_state.ACTIVE:
        since = g.get("active_since")
        if isinstance(since, (int, float)) and not isinstance(since, bool):
            delta = max(0.0, now_ts - float(since))
            g["active_seconds"] = max(0.0, float(g.get("active_seconds") or 0.0)) + delta
            g["active_since"] = now_ts

    seg_kind = str(row.get("segment_kind") or "")
    seg_mode = str(row.get("segment_mode") or "continue")
    if seg_kind == SegmentKind.GOAL_CONTINUE or (seg_kind == SegmentKind.WAKE and seg_mode == "continue"):
        g["turns"] = int(g.get("turns") or 0) + 1

    uncached, incl_cache = row_tokens(row)
    if seg_mode == "report" or not _was_active_at_start(g, row):
        g["tokens_while_paused"] = int(g.get("tokens_while_paused") or 0) + uncached
    else:
        g["tokens"] = int(g.get("tokens") or 0) + uncached
        g["tokens_total_incl_cache"] = int(g.get("tokens_total_incl_cache") or 0) + incl_cache
        if isinstance(g.get("usage_final"), Mapping):
            g["usage_final"] = goal_state.build_usage_final(g)
    return g


def classify_llm_exit(exit_code: str | None) -> str | None:
    """Extract normalized ``ModelCallError.kind`` from ``LLM_<KIND>`` segment exit codes."""
    if not exit_code:
        return None
    code = str(exit_code)
    if code.startswith("LLM_"):
        return code[4:].lower()
    return None


def _row_repeat_deltas(row: Mapping[str, Any]) -> dict[str, int]:
    fp = row.get("repeat_fingerprint")
    cnt = int(row.get("max_repeat_call") or 0)
    return {str(fp): cnt} if fp and cnt > 0 else {}


def _decide_error_exit(
    g: dict[str, Any], exit_code: str, observations: Mapping[str, Any], now_dt: datetime,
) -> ControllerDecision:
    now_ts = now_dt.timestamp()
    llm_kind = classify_llm_exit(exit_code) or (
        str(observations["llm_kind"]).lower() if observations.get("llm_kind") else None
    )
    hint = observations.get("retry_after")
    valid_hint = (
        min(float(hint), LLM_RETRY_HINT_MAX)
        if isinstance(hint, (int, float)) and not isinstance(hint, bool) and hint > 0
        else None
    )
    retry_after_ts = (now_ts + valid_hint) if valid_hint is not None else None
    if llm_kind in goal_state.LLM_UNAVAILABLE_KINDS:
        next_g = goal_state.transition(
            g, goal_state.ModelCallFailed(llm_kind, retry_after=retry_after_ts), now=now_ts,
        ).goal
        assert next_g is not None
        return ControllerDecision(next_g, action=None)
    if llm_kind in goal_state.LLM_TRANSIENT_KINDS:
        streak = int(g.get("llm_error_streak") or 0) + 1
        delay = min(LLM_BACKOFF_MAX, LLM_BACKOFF_SECONDS * (2 ** (streak - 1)))
        if valid_hint is not None:
            delay = max(delay, valid_hint)
        backoff_dt = now_dt + timedelta(seconds=delay)
        next_g = goal_state.transition(
            g,
            goal_state.ModelCallFailed(
                llm_kind, retry_after=retry_after_ts, backoff_until=backoff_dt.timestamp(),
            ),
            now=now_ts,
        ).goal
        assert next_g is not None
        if streak >= LLM_TRANSIENT_LIMIT:
            return ControllerDecision(next_g, action=None)
        return ControllerDecision(next_g, action="goal_continue", next_try_at=backoff_dt)
    next_g = goal_state.transition(g, goal_state.TurnError(), now=now_ts).goal
    assert next_g is not None
    action: ControllerAction = "goal_continue" if next_g["status"] == goal_state.ACTIVE else None
    return ControllerDecision(next_g, action=action)


def _decide_stuck_or_budget(
    g: dict[str, Any], row: Mapping[str, Any], observations: Mapping[str, Any], now_dt: datetime,
) -> ControllerDecision:
    now_ts = now_dt.timestamp()
    acted = bool(observations["acted"]) if "acted" in observations else int(row.get("tool_calls") or 0) > 0
    if acted:
        g["empty_streak"] = 0
    else:
        g["empty_streak"] = int(g.get("empty_streak") or 0) + 1
        if g["empty_streak"] >= EMPTY_LIMIT:
            out = goal_state.transition(g, goal_state.StuckDetected("empty_turns"), now=now_ts)
            assert out.goal is not None
            return ControllerDecision(out.goal, action="goal_closing" if out.closing_turn else None)

    facts = goal_progress.TurnSettleFacts(
        snapshot=dict(observations.get("snapshot") or g.get("progress_snapshot") or goal_progress.empty_snapshot()),
        verified_wait=bool(observations.get("verified_wait", False)),
        acted=acted,
        repeat_deltas=dict(observations.get("repeat_deltas") or _row_repeat_deltas(row)),
        repeat_tools=dict(observations.get("repeat_tools") or {}),
        seg_row=row,
    )
    if (stuck := goal_progress.apply_turn_accounting(g, facts)) is not None:
        out = goal_state.transition(g, stuck, now=now_ts)
        assert out.goal is not None
        return ControllerDecision(out.goal, action="goal_closing" if out.closing_turn else None)

    exit_code = str(row.get("exit_code") or "")
    by_tokens, over_other = _over_budget(g, now_ts)
    cap_tokens = exit_code in (ExitCode.GOAL_TOKENS, "CAP_TOKENS")
    if by_tokens or over_other or cap_tokens:
        closing_sent = bool((by_tokens or cap_tokens) and (cap_tokens or g.pop("token_capped", False)))
        out = goal_state.transition(
            g,
            goal_state.BudgetReached(
                limit="tokens" if (by_tokens or cap_tokens) else "turns_or_hours",
                closing_already_sent=closing_sent,
            ),
            now=now_ts,
        )
        assert out.goal is not None
        return ControllerDecision(out.goal, action="goal_closing" if out.closing_turn else None)
    return ControllerDecision(g, action="goal_continue")


@dataclass(frozen=True, slots=True)
class SegmentEndPrep:
    """Read-only observations collected outside the segment-end write transaction."""

    goal_id: str
    thread_id: str
    observations: dict[str, Any]


@dataclass(frozen=True, slots=True)
class GoalEndEffect:
    """Post-commit notifications/scheduling produced inside the segment-end transaction."""

    goal_changed: bool = False
    kick_outbox: bool = False
    verify_goal_id: str | None = None


_adapter_provider: Callable[[], Any] | None = None
_verify_tasks: dict[str, asyncio.Task[None]] = {}
_verify_threads: dict[str, str] = {}


def set_adapter_provider(provider: Callable[[], Any] | None) -> None:
    """Register callback yielding the live AgentAdapter (for claim verification)."""
    global _adapter_provider
    _adapter_provider = provider


async def _resolve_claim_workspace(thread_id: str) -> Path:
    adapter = None
    with contextlib.suppress(Exception):
        adapter = _adapter_provider() if _adapter_provider is not None else None
    ws = await goal_ledger._claim_workspace(adapter, thread_id)
    if ws != Path("/__no_workspace__"):
        return ws
    db = goal_store._database()
    if not db.is_open:
        await ensure_open(db)
    async with db.read() as conn:
        return await goal_progress._resolve_workspace_async(conn, thread_id, None) or ws


async def pending_manifest_names_ro(conn: ReadConn | WriteTx, ws: Path | None) -> list[str]:
    """Read proposed unconfirmed sample manifest names under ``ws`` without locking writes."""
    if ws is None or not str(ws):
        return []
    key = await asyncio.to_thread(lambda: path_key(Path(ws).expanduser().resolve()))
    async with conn.execute(
        """
        SELECT DISTINCT m.name
        FROM sample_manifest_versions v
        JOIN sample_manifests m USING (manifest_id)
        JOIN roots r ON r.root_id = m.project_root_id
        WHERE r.kind = 'workspace' AND r.abs_path = ? AND m.archived_at IS NULL AND v.status = 'proposed'
          AND NOT EXISTS (
              SELECT 1 FROM sample_manifest_versions c
              WHERE c.manifest_id = v.manifest_id AND c.status = 'confirmed' AND c.version > v.version
          )
        ORDER BY m.name
        """,
        (key,),
    ) as cur:
        return sorted({str(r[0]) for r in await cur.fetchall() if r[0]})


def _segment_acted(row: Mapping[str, Any], seg: Any) -> bool:
    declined = int(seg.counters.error_kinds.get("GOAL_DECLINED", 0))
    if max(0, int(row.get("tool_calls") or 0) - declined) > 0:
        return True
    return any(
        row.get(col) not in (None, "", "[]")
        for col in ("submitted_run_ids_json", "subagent_task_ids_json")
    )


async def prepare_segment_end(db: Database, seg: Any, row: Mapping[str, Any]) -> SegmentEndPrep | None:
    """Collect FS/manifest/run observations read-only before entering the segment-end write tx."""
    tid = str(seg.thread_id or "")
    if not tid:
        return None
    async with db.read() as conn:
        goal_row = await goals_repo.open_for_thread(conn, tid)
        if goal_row is None:
            return None
        gid = str(goal_row["goal_id"])
        has_claim = (await goals_repo.pending_claim(conn, gid)) is not None
        active = str(goal_row["status"]) == goal_state.ACTIVE
        seg_exit = str(row.get("exit") or "")
        skip_heavy = (not active) or seg_exit in (
            SegmentExit.STOPPED, SegmentExit.WAITING_BACKGROUND, SegmentExit.WAITING_APPROVAL, SegmentExit.ERROR,
        )
        ws = await goal_progress._resolve_workspace_async(conn, tid, None)
        vwait = False if skip_heavy else await goal_progress.is_verified_wait(conn, row)
        snap = None
        manifests: list[str] = []
        if not skip_heavy:
            prev_snap = goal_store._parse_json(goal_row["controller_json"], {}).get("progress_snapshot")
            ctrl_created = goal_store._parse_json(goal_row["controller_json"], {}).get("created_at")
            if ctrl_created is not None:
                created_ts = float(ctrl_created)
            else:
                created_ts = goal_store._iso_to_ts(goal_row["created_at"]) or 0.0
            snap = await goal_progress._build_snapshot_from_conn(conn, tid, gid, created_ts, ws, prev_snap)
            if not has_claim:
                manifests = await pending_manifest_names_ro(conn, ws)
    repeat_deltas = {str(k): int(v) for k, v in seg.counters.repeat_counts().items()}
    repeat_deltas.update(_row_repeat_deltas(row))
    obs: dict[str, Any] = {
        "has_pending_claim": has_claim,
        "verified_wait": vwait,
        "snapshot": snap,
        "pending_manifests": manifests,
        "acted": _segment_acted(row, seg),
        "repeat_deltas": repeat_deltas,
        "retry_after": getattr(seg, "retry_after", None),
    }
    return SegmentEndPrep(goal_id=gid, thread_id=tid, observations=obs)


async def enqueue_goal_event_tx(
    tx: WriteTx,
    thread_id: str,
    goal_id: str,
    event: str,
    *,
    seq: int | str,
    meta: Mapping[str, Any] | None = None,
) -> str:
    """Enqueue ``goal_continue`` or ``goal_closing`` into ``wake_outbox`` inside caller tx."""
    opts = meta or {}
    await wake_outbox.drop_pending_goal_events(tx, thread_id)
    req_id = str(opts.get("request_id") or "") or None
    if req_id is None:
        latest = await agent_requests.latest(tx, thread_id)
        if latest is not None and latest["state"] != "superseded":
            req_id = str(latest["request_id"])
    nid = notice_id(goal_id, seq, event)
    facts = {"goal_id": goal_id, "request_id": req_id, "segment_run_id": opts.get("segment_run_id")}
    await wake_outbox.enqueue(
        tx, notice_id=nid, thread_id=thread_id, request_id=req_id, event=event,
        facts_json=json.dumps({k: v for k, v in facts.items() if v is not None}, ensure_ascii=False),
        next_try_at=opts.get("next_try_at"),
    )
    return nid


async def _freeze_fallback_and_sync(
    tx: WriteTx, saved_row: Any, dec_goal: Mapping[str, Any], prev_claim: Any,
) -> int:
    frozen = await goal_ledger.freeze_fallback_in_tx(tx, saved_row)
    if frozen is None:
        return int(saved_row["rev"])
    rev = int(frozen["rev"])
    snap = dec_goal.get("progress_snapshot")
    if not isinstance(snap, dict) or "digest" not in snap:
        return rev
    refreshed = goal_store._row_to_goal(frozen, prev_claim)
    synced_snap = {**snap, "ledger_version": int(frozen["ledger_version"]), "req_statuses": [["R1", "open"]]}
    synced_snap["digest"] = goal_progress._canonical_digest(synced_snap)
    refreshed["progress_snapshot"] = synced_snap
    if (after_sync := await goal_store._persist_update_row(tx, frozen, prev_claim, refreshed)) is not None:
        return int(after_sync["rev"])
    return rev


async def _drop_pending_goal_continue_tx(tx: WriteTx, thread_id: str) -> None:
    async with tx.execute(
        "SELECT notice_id, thread_id, request_id, run_id, facts_json, next_try_at FROM wake_outbox "
        "WHERE thread_id = ? AND delivered_at IS NULL AND event = 'goal_closing' ORDER BY created_at, notice_id",
        (thread_id,),
    ) as cur:
        closing = await cur.fetchall()
    if not await wake_outbox.drop_pending_goal_events(tx, thread_id):
        return
    for r in closing:
        next_at = datetime.fromisoformat(str(r["next_try_at"])) if r["next_try_at"] else None
        await wake_outbox.enqueue(
            tx, notice_id=str(r["notice_id"]), thread_id=str(r["thread_id"]), event="goal_closing",
            facts_json=str(r["facts_json"]), request_id=r["request_id"], run_id=r["run_id"], next_try_at=next_at,
        )


async def apply_segment_end(
    tx: WriteTx, row: Mapping[str, Any], prep: SegmentEndPrep | None, *, account_only: bool = False,
) -> GoalEndEffect | None:
    """Pure SQL segment-end goal accounting, transition, and outbox update inside caller tx."""
    tid = str(row.get("thread_id") or "")
    goal_row = await goals_repo.open_for_thread(tx, tid) if tid else None
    if goal_row is None:
        return None
    gid = str(goal_row["goal_id"])
    prev_claim = await goals_repo.pending_claim(tx, gid)
    current = goal_store._row_to_goal(goal_row, prev_claim)
    accounted = account(current, row)
    if account_only or accounted["status"] != goal_state.ACTIVE:
        await goal_store._persist_update(tx, goal_row, prev_claim, accounted)
        return GoalEndEffect(goal_changed=True)
    obs = dict(prep.observations) if prep is not None and prep.goal_id == gid else {}
    obs["has_pending_claim"] = prev_claim is not None
    dec = decide(accounted, row, obs)
    saved_row = await goal_store._persist_update_row(tx, goal_row, prev_claim, dec.goal)
    if saved_row is None:
        return None
    rev = int(saved_row["rev"])
    if (str(saved_row["status"]) == goal_state.ACTIVE and str(saved_row["ledger_state"]) == "draft"
            and int(dec.goal.get("draft_turns") or 0) >= goal_ledger.DRAFT_FALLBACK_TURNS):
        rev = await _freeze_fallback_and_sync(tx, saved_row, dec.goal, prev_claim)
    if dec.action in ("goal_continue", "goal_closing"):
        meta = {
            "request_id": str(row.get("request_id") or "") or None,
            "segment_run_id": str(row.get("run_id") or ""),
            "next_try_at": dec.next_try_at,
        }
        await enqueue_goal_event_tx(tx, tid, gid, dec.action, seq=rev, meta=meta)
        return GoalEndEffect(goal_changed=True, kick_outbox=True)
    await _drop_pending_goal_continue_tx(tx, tid)
    return GoalEndEffect(
        goal_changed=True,
        verify_goal_id=(gid if dec.action == "schedule_verify" else None),
    )


async def _run_verify_task(db: Database, *, goal_id: str, thread_id: str) -> None:
    if deletion_gate.is_deleting(thread_id):
        return
    ws = await _resolve_claim_workspace(thread_id)
    await goal_verify.verify_and_apply_pending_claim(db, goal_id=goal_id, workspace=ws)


def schedule_verify(db: Database, *, goal_id: str, thread_id: str) -> None:
    """Schedule background claim verification outside the committed segment transaction."""
    prev = _verify_tasks.get(goal_id)
    if prev is not None and not prev.done():
        return
    task = asyncio.get_running_loop().create_task(
        _run_verify_task(db, goal_id=goal_id, thread_id=thread_id), name=f"goal-verify-{goal_id}",
    )
    _verify_tasks[goal_id] = task
    _verify_threads[goal_id] = thread_id
    task.add_done_callback(lambda t: _cleanup_verify_task(goal_id, t))


def _cleanup_verify_task(goal_id: str, task: asyncio.Task[None]) -> None:
    if _verify_tasks.get(goal_id) is task:
        _verify_tasks.pop(goal_id, None)
        _verify_threads.pop(goal_id, None)
    if not task.cancelled() and task.exception() is not None:
        logger.exception("goal verification task %s failed", goal_id, exc_info=task.exception())


async def cancel_verify(thread_id: str) -> None:
    """Cancel any in-flight verification tasks belonging to ``thread_id``."""
    gids = [gid for gid, tid in _verify_threads.items() if tid == thread_id]
    for gid in gids:
        task = _verify_tasks.get(gid)
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task


async def shutdown_verify() -> None:
    """Cancel all active background verification tasks during shutdown."""
    for task in list(_verify_tasks.values()):
        if not task.done():
            task.cancel()
    for task in list(_verify_tasks.values()):
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task


async def recover_pending_claims(db: Database | None = None) -> int:
    """Re-verify pending claims whose originating segment row is already persisted (D-522)."""
    target_db = db or goal_store._database()
    if not target_db.is_open:
        await ensure_open(target_db)
    async with target_db.read() as conn:
        claims = await goals_repo.pending_claims_with_completed_segment(conn)
        goal_rows = {
            str(r["goal_id"]): r
            for r in [await goals_repo.get(conn, str(c["goal_id"])) for c in claims]
            if r is not None
        }
    count = 0
    for c in claims:
        gr = goal_rows.get(str(c["goal_id"]))
        if gr is None or str(gr["status"]) != goal_state.ACTIVE:
            continue
        tid = str(gr["thread_id"])
        if deletion_gate.is_deleting(tid):
            continue
        await _run_verify_task(target_db, goal_id=str(c["goal_id"]), thread_id=tid)
        count += 1
    return count


def decide(
    goal: Mapping[str, Any],
    row: Mapping[str, Any],
    observations: Mapping[str, Any] | None = None,
    *,
    now: datetime | None = None,
) -> ControllerDecision:
    """Pure segment-end transition & next-action policy for an accounted goal."""
    g = copy.deepcopy(dict(goal))
    obs = observations or {}
    now_dt = datetime.now(UTC) if now is None else now
    now_ts = now_dt.timestamp()
    if g.get("status") != goal_state.ACTIVE:
        return ControllerDecision(g, action=None, goal_changed=False)

    seg_exit = str(row.get("exit") or "")
    exit_code = str(row.get("exit_code") or "")
    if (esc := goal_progress.escalation_stuck(row)) is not None:
        out = goal_state.transition(g, esc, now=now_ts)
        assert out.goal is not None
        return ControllerDecision(out.goal, action="goal_closing" if out.closing_turn else None)
    if seg_exit in (
        SegmentExit.WAITING_BACKGROUND, SegmentExit.WAITING_APPROVAL, SegmentExit.STOPPED, SegmentExit.WAITING_USER,
    ):
        return ControllerDecision(g, action=None)
    if seg_exit == SegmentExit.ERROR:
        return _decide_error_exit(g, exit_code, obs, now_dt)
    if exit_code in (ExitCode.GOAL_TOKENS, "CAP_TOKENS"):
        g.pop("token_capped", None)
        out = goal_state.transition(
            g, goal_state.BudgetReached(limit="tokens", closing_already_sent=True), now=now_ts,
        )
        assert out.goal is not None
        return ControllerDecision(out.goal, action=None)

    g["error_streak"] = 0
    g["llm_error_streak"] = 0
    g.pop("retry_after", None)
    reports = g.get("block_reports") or []
    if reports and row.get("run_id") != reports[-1]:
        g["block_reports"] = []
    goal_ledger.advance_draft_turn_in_memory(g)

    if obs.get("has_pending_claim") or g.get("completion_claim"):
        return ControllerDecision(g, action="schedule_verify")
    if manifests := [str(m) for m in (obs.get("pending_manifests") or ()) if m]:
        out = goal_state.transition(g, goal_state.WaitForUser("sample_manifest", {"names": manifests}), now=now_ts)
        assert out.goal is not None
        return ControllerDecision(out.goal, action="goal_closing" if out.closing_turn else None)
    return _decide_stuck_or_budget(g, row, obs, now_dt)
