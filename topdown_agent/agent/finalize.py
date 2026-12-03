"""Graph finalize node: centralizes turn-end hooks, one-shot reply checks, and END exits."""
from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END
from langgraph.types import Command

from topdown_agent.agent import continuation, hooks, reason_steps, retry_ledger, run_wake, thread_stop, wake
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.continuation import MEMORY_RECEIPT_ID_PREFIX
from topdown_agent.agent.hooks import GateContext, HookContext
from topdown_agent.agent.request_scope import Segment, normalize_memory_op, segments
from topdown_agent.agent.request_state import ExitCode, SegmentExit, SegmentKind
from topdown_agent.agent.state import AgentState
from topdown_agent.agent.turn_block import is_platform_context
from topdown_agent.common.timeutil import isoformat_z
from topdown_agent.obs.segment_row import MemoryOperation, SegmentOutcome
from topdown_agent.repos import agent_segments
from topdown_agent.runtime import run_table

logger = logging.getLogger(__name__)

_MEMORY_OP_LABELS: dict[str, dict[str, str]] = {
    "zh": {"create": "新增", "str_replace": "更新", "delete": "删除"},
    "en": {"create": "created", "str_replace": "updated", "delete": "deleted"},
}
_MEMORY_SCOPE_LABELS: dict[str, dict[str, str]] = {
    "zh": {"user": "用户级记忆", "workspace": "工作区级记忆"},
    "en": {"user": "user memory", "workspace": "workspace memory"},
}
_STOP_HOOK = "stop_hook"
_UNKEPT_PROMISE = "unkept_promise"
_ESCALATABLE_SEGMENTS = frozenset({
    SegmentKind.USER,
    SegmentKind.WAKE,
    SegmentKind.APPROVAL_RESUME,
    SegmentKind.GOAL_CONTINUE,
    SegmentKind.OTHER,
})


@dataclass(frozen=True)
class _FinalizeCtx:
    """Immutable turn-end evaluation context built from state and config."""

    thread_id: str
    messages: list[BaseMessage]
    last_ai: AIMessage | None
    ctx_all: dict[str, Any]
    uh: dict[str, Any]
    workspace_root: str | None
    gate_base: GateContext
    ordinary: bool
    lang: str
    hook_ctx: HookContext
    clear_pending_approval: bool


def _entered_on_human_turn(messages: list[BaseMessage], last_ai: AIMessage | None) -> bool:
    idx = len(messages) - 1
    if idx >= 0 and last_ai is not None and messages[idx] is last_ai:
        idx -= 1
    while idx >= 0 and (
        is_platform_context(messages[idx])
        or (
            isinstance(messages[idx], AIMessage)
            and str(messages[idx].id or "").startswith("model-fallback-")
        )
    ):
        idx -= 1
    return idx >= 0 and isinstance(messages[idx], HumanMessage)


async def _build_finalize_ctx(
    state: AgentState,
    config: RunnableConfig,
    *,
    seg: Segment,
    adapter: AgentAdapter,
    bg_model: BaseChatModel | None,
    title_model: Any,
) -> _FinalizeCtx:
    cfg = (config or {}).get("configurable") or {}
    thread_id = str(cfg.get("thread_id") or "")
    messages = list(state.get("messages") or [])
    last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    ctx_all = dict(state.get("context") or {})
    uh = dict(ctx_all.get("user_hooks") or {})
    workspace_root, _ = await reason_steps.resolve_workspace_data_roots(adapter, thread_id)
    hook_cwd = workspace_root or str(getattr(adapter, "_workspace_root", "") or "")
    gate_base = GateContext(
        event="",
        thread_id=thread_id,
        session_id=str(state.get("session_id") or ""),
        cwd=hook_cwd,
        permission_mode=state.get("approval_mode") or "auto",
    )
    goal = await asyncio.to_thread(goal_mode.load, thread_id) if thread_id else None
    ordinary = bool(thread_id) and goal is None and bool(continuation.origin(messages)[0])
    # Turn-end observers expect the pre-reply message list in HookContext.messages.
    messages_before_ai = messages[:-1] if (last_ai is not None and messages and messages[-1] is last_ai) else messages
    hook_ctx = HookContext(
        thread_id=thread_id,
        state=state,
        messages=messages_before_ai,
        config=config,
        adapter=adapter,
        ai_response=last_ai,
        bg_model=bg_model,
        title_model=title_model,
    )
    return _FinalizeCtx(
        thread_id=thread_id,
        messages=messages,
        last_ai=last_ai,
        ctx_all=ctx_all,
        uh=uh,
        workspace_root=workspace_root,
        gate_base=gate_base,
        ordinary=ordinary,
        lang=continuation.language(config, messages),
        hook_ctx=hook_ctx,
        clear_pending_approval=(
            seg.kind == SegmentKind.USER
            and state.get("pending_approval") is not None
            and _entered_on_human_turn(messages, last_ai)
        ),
    )


def _with_pending_clear(update: dict[str, Any], fctx: _FinalizeCtx) -> dict[str, Any]:
    if not fctx.clear_pending_approval:
        return update
    return {**update, "pending_approval": None}


def _check_error(seg: Segment, name: str) -> None:
    seg.checks_fired.append(f"{name}:error")
    logger.exception("Finalize check %s failed for run %s", name, seg.run_id)


async def _run_stop_hook(
    fctx: _FinalizeCtx, seg: Segment,
) -> Command[Literal["compact", "__end__"]] | None:
    stop_active = bool(fctx.uh.get("stop_blocks")) or _STOP_HOOK in seg.fired_checks
    try:
        out = await hooks.dispatch_gate(
            hooks.STOP,
            replace(fctx.gate_base, event=hooks.STOP, stop_hook_active=stop_active),
        )
        blocked = out.block and not stop_active and await seg.mark_check_fired(_STOP_HOOK)
    except Exception:  # noqa: BLE001 - isolation point: a broken check must allow the reply.
        _check_error(seg, _STOP_HOOK)
        return None
    if blocked:
        return Command(
            update=_with_pending_clear(
                {
                    "context": {
                        **fctx.ctx_all,
                        "user_hooks": {**fctx.uh, "stop_context": out.reason, "stop_blocks": 1},
                    }
                },
                fctx,
            ),
            goto="compact",
        )
    return None


async def _promise_nudge(fctx: _FinalizeCtx, seg: Segment) -> BaseMessage | None:
    if _UNKEPT_PROMISE in seg.fired_checks:
        return None
    reply = continuation.reply_text(fctx.last_ai.content) if fctx.last_ai is not None else ""
    try:
        nudge = await asyncio.to_thread(continuation.reply_check, reply, fctx.lang)
        if nudge is not None and await seg.mark_check_fired(_UNKEPT_PROMISE):
            return nudge
    except Exception:  # noqa: BLE001 - isolation point: a broken check must allow the reply.
        _check_error(seg, _UNKEPT_PROMISE)
    return None


async def _ordinary_reply_nudge(
    state: AgentState, fctx: _FinalizeCtx, seg: Segment, background: bool,
) -> BaseMessage | None:
    latest_human = next(
        (m for m in reversed(fctx.messages) if isinstance(m, HumanMessage) and not is_platform_context(m)),
        None,
    )
    pending_approval = state.get("pending_approval")
    denied_active = bool(state.get("denied_approval_ids"))
    waiting = bool(
        pending_approval
        or background
        or denied_active
        or (
            latest_human is not None
            and (run_wake.is_notice(latest_human) or "system_event" in latest_human.additional_kwargs)
        )
    )
    return None if waiting else await _promise_nudge(fctx, seg)


def _receipted_run_ids(messages: Sequence[BaseMessage]) -> set[str]:
    covered: set[str] = set()
    for msg in messages:
        if not isinstance(msg, AIMessage):
            continue
        meta = getattr(msg, "response_metadata", None)
        if isinstance(meta, Mapping) and isinstance(runs := meta.get("memory_receipt_runs"), (list, tuple)):
            covered.update(str(r) for r in runs if r)
        mid = getattr(msg, "id", None)
        if isinstance(mid, str) and mid.startswith(MEMORY_RECEIPT_ID_PREFIX) and (
            run_id := mid.removeprefix(MEMORY_RECEIPT_ID_PREFIX)
        ):
            covered.add(run_id)
    return covered


def _parse_memory_ops(raw: Any) -> list[MemoryOperation]:
    if not isinstance(raw, str) or not raw:
        return []
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        return []
    return [op for item in parsed if (op := normalize_memory_op(item)) is not None]


async def _prior_memory_ops(
    seg: Segment, covered: set[str],
) -> tuple[list[MemoryOperation], list[str]]:
    if seg.database is None or not seg.request_id:
        return [], []
    try:
        async with seg.database.read() as conn:
            rows = await agent_segments.for_request(conn, seg.request_id)
    except Exception:
        # isolation point: memory receipt attachment must fail open and never block turn end.
        logger.exception("Failed to read prior memory ops for request %s", seg.request_id)
        return [], []
    ops: list[MemoryOperation] = []
    run_ids: list[str] = []
    for row in rows:
        run_id = str(row["run_id"] or "")
        if not run_id or run_id == seg.run_id or run_id in covered:
            continue
        try:
            row_ops = _parse_memory_ops(row["memory_ops_json"])
        except Exception:
            # isolation point: corrupt historical memory_ops_json must fail open.
            logger.exception("Failed to parse memory_ops_json for run %s", run_id)
            continue
        if row_ops:
            ops.extend(row_ops)
            run_ids.append(run_id)
    return ops, run_ids


def _format_memory_receipt(ops: Sequence[MemoryOperation], lang: str) -> str:
    key = "en" if lang == "en" else "zh"
    op_labels = _MEMORY_OP_LABELS[key]
    scope_labels = _MEMORY_SCOPE_LABELS[key]
    unique_ops = list(dict.fromkeys((op["op"], op["scope"], op["name"]) for op in ops))
    items = [
        f"{op_labels.get(op_name, op_name)} {scope_labels.get(scope, scope)} {name}"
        for op_name, scope, name in unique_ops
    ]
    if key == "en":
        return f"[System note] Memory updated: {'; '.join(items)}. View or undo in Settings → Memory."
    return f"[系统记录] 记忆变更：{'、'.join(items)}。可在「设置 → 记忆」查看或撤销。"


async def _build_memory_receipt(
    messages: Sequence[BaseMessage], config: RunnableConfig, seg: Segment,
) -> AIMessage | None:
    covered = _receipted_run_ids(messages)
    ops, covered_runs = await _prior_memory_ops(seg, covered)
    if seg.run_id not in covered:
        current_ops = [op for item in seg.memory_ops if (op := normalize_memory_op(item)) is not None]
        if current_ops:
            ops.extend(current_ops)
            if seg.run_id:
                covered_runs.append(seg.run_id)
    if not ops:
        return None
    lang = continuation.language(config, list(messages))
    text = _format_memory_receipt(ops, lang)
    return AIMessage(
        content=text,
        id=f"{MEMORY_RECEIPT_ID_PREFIX}{seg.run_id or uuid4().hex}",
        response_metadata={"system_generated": True, "memory_receipt_runs": covered_runs},
    )


async def _end_with_receipt(
    messages: Sequence[BaseMessage],
    config: RunnableConfig,
    seg: Segment,
    update: dict[str, Any],
) -> Command[Literal["compact", "__end__"]]:
    merged = dict(update)
    try:
        receipt = await _build_memory_receipt(messages, config, seg)
    except Exception:
        # isolation point: memory receipt attachment must fail open and never block turn end.
        logger.exception("Memory receipt appender failed for run %s", seg.run_id)
        receipt = None
    if receipt is not None:
        existing = list(merged.get("messages") or [])
        merged["messages"] = [*existing, receipt]
    return Command(update=merged, goto=END)


async def _handle_ordinary_checks(
    state: AgentState, fctx: _FinalizeCtx, seg: Segment, background: bool
) -> Command[Literal["compact", "__end__"]] | None:
    nudge = await _ordinary_reply_nudge(state, fctx, seg, background)
    if nudge is not None:
        if fctx.thread_id and await thread_stop.is_stopped(fctx.thread_id):
            seg.outcome = SegmentOutcome(SegmentExit.STOPPED, ExitCode.USER_STOP)
            return await _end_with_receipt(
                fctx.messages, fctx.hook_ctx.config, seg, _with_pending_clear({}, fctx),
            )
        if fctx.last_ai is not None:
            reason_steps.dispatch_turn_end(fctx.hook_ctx, fctx.last_ai, is_turn_final=False)
        return Command(
            update=_with_pending_clear({"messages": [nudge]}, fctx),
            goto="compact",
        )
    if fctx.last_ai is not None:
        reason_steps.dispatch_turn_end(fctx.hook_ctx, fctx.last_ai, is_turn_final=True)
    return None


async def _end_turn_command(
    adapter: AgentAdapter,
    seg: Segment,
    fctx: _FinalizeCtx,
    outcome: SegmentOutcome,
) -> Command[Literal["compact", "__end__"]]:
    from topdown_agent.agent import graph as _graph

    raw_listed = getattr(adapter, "_listed_interruptions", None) or {}
    listed = list(raw_listed.get(fctx.thread_id) or []) if isinstance(raw_listed, dict) else []
    ctx_end = _graph._ledger_update({}, fctx.ctx_all, listed, fctx.last_ai)
    seg.outcome = outcome
    upd = {**_with_pending_clear(ctx_end, fctx), "request_id": seg.request_id}
    return await _end_with_receipt(fctx.messages, fctx.hook_ctx.config, seg, upd)


# Only kinds whose sole wake_delivery history-downgrade path is L1-F3 seen_in_segment may hold WAITING_BACKGROUND.
_UNSEEN_HOLD_KINDS = frozenset({"bash", "subagent"})


def _parse_facts_dict(raw_facts: Any) -> dict[str, Any]:
    if not isinstance(raw_facts, str) or not raw_facts:
        return {}
    try:
        parsed = json.loads(raw_facts)
    except (ValueError, TypeError):
        return {}
    return dict(parsed) if isinstance(parsed, Mapping) else {}


def _is_last_wake(row: Mapping[str, Any], facts: Mapping[str, Any]) -> bool:
    if "is_last" in facts:
        return bool(facts["is_last"])
    return bool(row.get("is_last", True))


def _attempt_advanced(row: Mapping[str, Any], facts: Mapping[str, Any]) -> bool:
    facts_attempt = facts.get("attempt")
    row_attempt = row.get("attempt")
    if isinstance(facts_attempt, bool) or not isinstance(facts_attempt, int):
        return False
    if isinstance(row_attempt, bool) or not isinstance(row_attempt, int):
        return False
    return row_attempt > facts_attempt


def _eligible_for_unseen_hold(row: Mapping[str, Any], facts: Mapping[str, Any]) -> bool:
    if str(row.get("kind") or "") not in _UNSEEN_HOLD_KINDS:
        return False
    for key in ("job_kind", "source"):
        val = facts.get(key)
        if val is not None and str(val) not in _UNSEEN_HOLD_KINDS:
            return False
    return _is_last_wake(row, facts) and not _attempt_advanced(row, facts)


def _expected_wake_message_ids(notice_id: str, facts: Mapping[str, Any]) -> set[str]:
    expected: set[str] = set()
    if notice_id:
        expected.update({f"{wake.NOTICE_ID_PREFIX}{notice_id}", f"sys-run_wake-{notice_id}", notice_id})
    explicit = facts.get("message_id")
    if isinstance(explicit, str) and explicit:
        expected.add(explicit)
    return expected


def _is_matching_final_wake_msg(msg: Any, expected_ids: set[str], run_id: str, request_id: str) -> bool:
    mid = msg.get("id") if isinstance(msg, Mapping) else getattr(msg, "id", None)
    if isinstance(mid, str) and mid in expected_ids:
        return True
    extra = msg.get("additional_kwargs") if isinstance(msg, Mapping) else getattr(msg, "additional_kwargs", None)
    sys_ev = extra.get("system_event") if isinstance(extra, Mapping) else None
    if not isinstance(sys_ev, Mapping) or sys_ev.get("event") != "final":
        return False
    if str(sys_ev.get("job_id") or "") != run_id:
        return False
    ev_req = str(sys_ev.get("request_id") or "")
    return not ev_req or ev_req == request_id


def _final_wake_already_in_messages(
    row: Mapping[str, Any], facts: Mapping[str, Any], messages: Sequence[BaseMessage], request_id: str,
) -> bool:
    run_id = str(row.get("run_id") or "")
    expected_ids = _expected_wake_message_ids(str(row.get("notice_id") or ""), facts)
    return any(_is_matching_final_wake_msg(msg, expected_ids, run_id, request_id) for msg in messages)


def _last_model_start_dt(messages: Sequence[BaseMessage]) -> datetime | None:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage) and not is_platform_context(msg):
            extra = msg.additional_kwargs if isinstance(msg.additional_kwargs, Mapping) else {}
            if "skill_invocation" not in extra:
                break
        meta = msg.response_metadata if isinstance(msg, AIMessage) else None
        mid = str(msg.id or "")
        if not isinstance(meta, Mapping) or mid.startswith(("do-not-render-", "model-fallback-")) or any(
            meta.get(k) for k in ("llm_error", "system_generated", "stopped_partial")
        ):
            continue
        timing = meta.get("timing")
        raw = timing.get("started_at") if isinstance(timing, Mapping) else None
        if not isinstance(raw, bool) and isinstance(raw, (int, float)):
            return datetime.fromtimestamp(float(raw), tz=UTC)
    return None


def _is_unseen_pending_wake(
    row: Mapping[str, Any],
    prior_segs: Sequence[Any],
    current_seg: Mapping[str, Any],
    fctx: _FinalizeCtx,
    last_ai_start: datetime | None,
) -> bool:
    facts = _parse_facts_dict(row.get("facts_json"))
    if not _eligible_for_unseen_hold(row, facts):
        return False
    req_id = str(current_seg["request_id"])
    if _final_wake_already_in_messages(row, facts, fctx.messages, req_id):
        return False
    req_stub = {"request_id": req_id}
    if prior_segs and wake.job_seen_in_segment("final", row, req_stub, prior_segs, fctx.messages):
        return False
    fin_dt = wake.parse_utc_ts(row.get("finished_at"))
    if fin_dt is None or last_ai_start is None or fin_dt > last_ai_start:
        return True
    return not wake.job_seen_in_segment("final", row, req_stub, (current_seg,), fctx.messages)


def _unseen_pending_wake_ids(
    seg: Segment,
    fctx: _FinalizeCtx,
    pending_wakes: Sequence[Mapping[str, Any]],
    prior_segs: Sequence[Any],
    now_utc: datetime,
) -> tuple[str, ...]:
    if not pending_wakes or not seg.request_id:
        return ()
    current_seg = {
        "run_id": seg.run_id,
        "request_id": seg.request_id,
        "started_at": isoformat_z(seg.started_at),
        "ended_at": isoformat_z(now_utc),
        "exit": SegmentExit.REPLY_DONE.value,
        "waiting_run_ids_json": "[]",
    }
    last_ai_start = _last_model_start_dt(fctx.messages)
    return tuple(
        str(row["run_id"])
        for row in pending_wakes
        if row.get("run_id") and _is_unseen_pending_wake(row, prior_segs, current_seg, fctx, last_ai_start)
    )


async def _load_waiting_run_ids(seg: Segment, fctx: _FinalizeCtx) -> tuple[str, ...]:
    """Return in-flight job IDs plus terminal same-request jobs whose final wake is unseen."""
    assert seg.database is not None
    async with seg.database.read() as conn:
        jobs = await run_table.jobs_in_flight(conn, seg.request_id)
        pending_wakes = await run_table.pending_final_wake_runs(
            conn, seg.request_id, kinds=tuple(sorted(_UNSEEN_HOLD_KINDS)),
        )
        prior_segs = await agent_segments.for_request(conn, seg.request_id) if pending_wakes else []
    in_flight = [job.run_id for job in jobs]
    unseen = _unseen_pending_wake_ids(seg, fctx, pending_wakes, prior_segs, datetime.now(UTC))
    return tuple(dict.fromkeys((*in_flight, *unseen)))


def make_finalize_node(
    *, adapter: AgentAdapter, bg_model: BaseChatModel | None, title_model: Any
) -> Callable[[AgentState, RunnableConfig], Awaitable[Command[Literal["compact", "__end__"]]]]:
    """Create the finalize node that runs end-of-turn checks and closes the run."""

    async def finalize(
        state: AgentState, config: RunnableConfig
    ) -> Command[Literal["compact", "__end__"]]:
        seg = segments.current(config)
        if seg.exit_hint is not None:
            seg.outcome = seg.exit_hint
            return await _end_with_receipt(
                list(state.get("messages") or []), config, seg, {"request_id": seg.request_id},
            )
        fctx = await _build_finalize_ctx(
            state, config, seg=seg, adapter=adapter, bg_model=bg_model, title_model=title_model
        )
        if (
            seg.kind in _ESCALATABLE_SEGMENTS
            and retry_ledger.active_escalation(state.get("tool_failures"), seg.request_id) is not None
        ):
            if fctx.ordinary and fctx.last_ai is not None:
                reason_steps.dispatch_turn_end(fctx.hook_ctx, fctx.last_ai, is_turn_final=True)
            return await _end_turn_command(
                adapter, seg, fctx, SegmentOutcome(SegmentExit.WAITING_USER, ExitCode.ESCALATED)
            )
        stop_cmd = (
            await _run_stop_hook(fctx, seg)
            if seg.kind in {SegmentKind.USER, SegmentKind.APPROVAL_RESUME}
            else None
        )
        if stop_cmd is not None:
            return stop_cmd
        waiting_ids = await _load_waiting_run_ids(seg, fctx)
        background = bool(waiting_ids)
        if fctx.ordinary:
            check_cmd = await _handle_ordinary_checks(state, fctx, seg, background)
            if check_cmd is not None:
                return check_cmd
        outcome = SegmentOutcome(
            SegmentExit.WAITING_BACKGROUND if background else SegmentExit.REPLY_DONE,
            waiting_run_ids=waiting_ids,
        )
        return await _end_turn_command(adapter, seg, fctx, outcome)

    return finalize
