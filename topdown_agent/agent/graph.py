"""LangGraph agent: reason → gate → await_approval → tools → finalize.

Graph topology:
  START → reason → gate → tools → reason → …
                ↘ finalize → END   ↘ await_approval → gate
                                   ↘ reason

Node responsibilities:
  reason         — prune refs, inject lineage context, call LLM (LLM only)
  gate           — central decide() point + approval-payload build; emits one
                   verdict per tool_call (execute / answer) and writes no results
  await_approval — HITL approval via interrupt(); on approve patches args + loops
                   to gate, on reject hands `tools` the verdicts for the batch
  tools          — the ONLY producer of tool results: runs consecutive read-only
                   calls concurrently, mutating calls alone, and answers every
                   call exactly once (M2 §2, §3)
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import RunnableConfig
from langgraph.graph import START, StateGraph
from langgraph.types import Command, interrupt

from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.approval import (
    EXPECTED_RUN_FPS,
    UNREADABLE_FPS,
    approval_graph_key,
    build_edit_workflow_approval,
    build_generic_approval,
    build_register_toolpack_approval,
    build_run_workflow_approval,
    compute_approval_id,
    run_core_fingerprints,
    stale_message,
    stale_tabs,
)
from topdown_agent.agent.heal import make_heal_node
from topdown_agent.agent.hooks import GateContext, HookContext
from topdown_agent.agent.permissions import _PATH_ARGS, PermissionFacts, _effective_policy, decide, is_read_only
from topdown_agent.agent.request_scope import segments

# isort: split
from topdown_agent.agent import (
    anomaly,
    approval_tiers,
    bash_rules,
    capabilities,
    closing_report,
    continuation,
    finalize,
    hooks,
    reason_steps,
    retry_ledger,
    thread_stop,
    turn_block,
)
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import tool_result_storage as _trs
from topdown_agent.agent.request_state import ExitCode, SegmentExit
from topdown_agent.agent.state import AgentState
from topdown_agent.agent.tool_result import _envelope as _tool_envelope
from topdown_agent.agent.tool_result import with_status
from topdown_agent.agent.tools import StableStructuredTool
from topdown_agent.agent.tools._shared import error_envelope, exception_to_error, workspace_not_selected_envelope
from topdown_agent.agent.tools.file_ops import resolve_tools_workspace
from topdown_agent.agent.tools.plan import plan_unchanged_reply
from topdown_agent.models.config import Role
from topdown_agent.models.errors import (
    ModelCallError,
    check_response_envelope,
    classify,
    empty_reply_info,
    reply_text_and_blocks,
)
from topdown_agent.models.factory import get_model, model_limits, model_record
from topdown_agent.models.secrets import SecretError
from topdown_agent.obs.segment_row import SegmentCounters, SegmentOutcome
from topdown_agent.runtime.state_db import get_job_store

#: ``run_workflow`` actions that operate on an existing run without a new run fingerprint.
_NOT_A_START = ("cancel", "retry_failed", "exclude_and_continue", "accept_and_continue", "resume")

_log = logging.getLogger(__name__)

# Matches the marker prepended by agent-chat-ui/src/components/thread/index.tsx when
# the user clicks a node before sending a message. Keep the pattern in sync with
# the UI's regex in messages/human.tsx.
_SELECTED_NODE_MARKER_RE = re.compile(
    r"^\[context: user selected node ([a-f0-9-]+) \([^,]*,\s*[^)]*\)\]"
)


def _reply_text(content: Any) -> str:
    """The text of a reply, whether ``content`` is a string or a list of blocks."""
    return continuation.reply_text(content)


def _ledger_update(ctx_update: dict, ctx_all: dict, listed: list[str], ai_response: Any) -> dict:
    """The turn showed the restart interruptions in ``listed`` and ends in this
    reply: record them as disclosed (DEC-065). No reply text, nothing recorded.
    The ledger is a union with what the context already holds; runs on one
    thread are serialized, and this node is the key's only writer."""
    if not listed or not _reply_text(getattr(ai_response, "content", "")).strip():
        return ctx_update
    return {"context": {**(ctx_update.get("context") or ctx_all),
                        "disclosed_interruptions": sorted(
                            set(ctx_all.get("disclosed_interruptions") or []) | set(listed))}}


def _is_skill_invocation(message: BaseMessage) -> bool:
    return "skill_invocation" in (getattr(message, "additional_kwargs", None) or {})


def _parse_selected_node_id(messages: list[BaseMessage]) -> str | None:
    """Return the node_id from the most recent HumanMessage's selected-node
    marker, or None if no such marker is present."""
    from topdown_agent.agent.turn_block import is_platform_context

    for msg in reversed(messages):
        if not isinstance(msg, HumanMessage) or _is_skill_invocation(msg) or is_platform_context(msg):
            continue
        content = msg.content
        if not isinstance(content, str):
            continue
        match = _SELECTED_NODE_MARKER_RE.match(content)
        if match:
            return match.group(1)
        return None
    return None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _now_iso_plus_hours(n: int) -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=n)).isoformat()


GRAPH_RETRY = 1
_DEFAULT_TOTAL_TIMEOUT_S = 900.0
_STOP_REASONS_EXHAUSTED = frozenset({"max_tokens", "length"})


def _logical_timeout(role: Role = "main") -> float:
    try:
        return model_record(role).timeout.total
    except ModelCallError:
        return _DEFAULT_TOTAL_TIMEOUT_S


def _live_aux_model(*, thinking_off: bool = False) -> Any:
    try:
        return get_model("aux", thinking_off=thinking_off)
    except (ModelCallError, SecretError):
        return None


def _compact_model_info() -> tuple[str, int | None]:
    try:
        rec = model_record("main")
    except ModelCallError:
        return "builtin", None
    return rec.model, rec.capabilities.context_window


async def _bounded_model_call(awaitable: Any, seconds: float) -> Any:
    """Await ``awaitable`` within ``seconds`` wall-clock cap (0 = unbounded)."""
    if not seconds:
        return await awaitable
    deadline: asyncio.Timeout | None = None
    try:
        async with asyncio.timeout(seconds) as deadline:
            return await awaitable
    except TimeoutError as exc:
        if deadline is not None and deadline.expired():
            raise ModelCallError("total_timeout") from exc
        raise


def _is_context_overflow_error(exc: BaseException) -> bool:
    """Detect a provider 400 caused by exceeding the model's context window.

    One list of phrasings, in ``compaction``. It used to be copied here as
    well; identical copies of a provider-quirk list are the kind of thing that
    stays identical only until one of them is updated (m3a §六-1).
    """
    return _compaction.is_context_overflow_error(exc)   # imported below


def _trim_prompt_for_overflow(prompt_msgs: list[BaseMessage]) -> list[BaseMessage]:
    """Aggressively shorten ``prompt_msgs`` to survive a context-overflow 400.

    Strategy: keep the stable head (leading SystemMessages — SYSTEM_PROMPT +
    knowledge cards), keep the volatile tail (trailing SystemMessages built by
    ``build_prompt_messages`` — tree YAML, session state, etc.), and replace
    the middle chat history with a single stub SystemMessage so the model is
    aware that prior history was dropped. This is a last-ditch path: callers
    should size their prompts to never hit it, but when they do we'd rather
    return *something* than crash the whole graph turn and orphan the user's
    in-flight work.
    """
    if len(prompt_msgs) <= 3:
        return prompt_msgs
    from langchain_core.messages import SystemMessage  # local: avoid top-level coupling

    from topdown_agent.agent.turn_block import is_platform_context, strip_thinking_blocks

    head: list[BaseMessage] = []
    for m in prompt_msgs:
        if isinstance(m, SystemMessage):
            head.append(m)
        else:
            break
    trailing: list[BaseMessage] = []
    for m in reversed(prompt_msgs):
        if isinstance(m, SystemMessage) or is_platform_context(m):
            trailing.insert(0, m)
        else:
            break
    middle = prompt_msgs[len(head):len(prompt_msgs) - len(trailing)] if trailing else prompt_msgs[len(head):]
    # Keep only the last 2 chat messages so the model still sees what the user
    # most recently said; collapse earlier messages into a HumanMessage stub and
    # strip thinking blocks from surviving assistant replies (H4).
    raw_kept = middle[-2:] if middle else []
    kept_tail = [strip_thinking_blocks(m) for m in raw_kept]
    stub = HumanMessage(content=[{
        "type": "text",
        "text": (
            f"[context auto-trimmed after a provider context-length 400 — "
            f"{max(0, len(middle) - len(kept_tail))} earlier chat messages were "
            "dropped to survive the retry; ask the user to re-state any details "
            "you need that aren't in the system blocks below.]"
        ),
    }])
    return head + [stub] + kept_tail + trailing


def _turn_inlined_chars(messages: list[BaseMessage]) -> int:
    """How many characters of tool results this user turn has already inlined.

    The turn starts at the most recent ``HumanMessage``; everything after it is
    the agent's own back-and-forth. Results already replaced by an L0 handle do
    not count — they are a couple of KB each, which is the point of spilling.

    Without this the "per-turn" budget was really a per-batch budget: 20 tool
    rounds in one user turn meant 20 independent 200K budgets (m3a §六-2).
    """
    from topdown_agent.agent.turn_block import is_platform_context

    total = 0
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            if is_platform_context(m) or _is_skill_invocation(m):
                continue
            break
        if isinstance(m, ToolMessage) and _trs.counts_toward_turn_budget(m.name):
            content = m.content if isinstance(m.content, str) else str(m.content)
            if not _trs.is_handle(content):
                total += len(content)
    return total


def _timing_record(started_at: float, t0: float, **extra: Any) -> dict:
    """One call's wall-clock record for ``response_metadata["timing"]``.

    ``response_metadata`` is never sent to a provider, so this costs no prompt
    tokens; ``started_at``/``ended_at`` are epoch seconds, ``duration_s`` comes
    from the monotonic clock (immune to wall-clock steps).
    """
    dur = time.perf_counter() - t0
    return {"started_at": round(started_at, 3), "ended_at": round(started_at + dur, 3),
            "duration_s": round(dur, 3), **extra}


def _tool_response_metadata(message: ToolMessage) -> dict:
    metadata = dict(message.response_metadata or {})
    if message.name == "convert_library" and isinstance(message.content, str):
        try:
            result = json.loads(message.content)
        except ValueError:
            result = None
        if isinstance(result, dict):
            if isinstance(result.get("data"), dict):
                result = {**result, **result["data"]}
            keys = ("task_id", "submitted_at", "completed_at", "status")
            if all(result.get(key) for key in keys):
                metadata["conversion_order"] = {key: result[key] for key in (*keys, "output_path", "step_id", "tab_id", "workflow_id")
                                                if result.get(key)}
    return metadata


def _apply_l0_to_tool_messages(
    tool_messages: list[ToolMessage], *, workspace_root: str, thread_id: str,
    already_inlined: int = 0, tool_calls: list[dict] | None = None,
) -> list[ToolMessage]:
    """L0 (Spec A §3): spill oversized tool results to disk + replace content
    with a handle. Single-result rule first, then the per-turn aggregate budget.

    ``already_inlined`` is what earlier batches of the SAME user turn left
    inline; the budget is judged on the sum, and only THIS batch's results are
    candidates for spilling (re-deciding earlier ones would bust the prefix
    cache).

    Returns NEW ToolMessage objects with the same ``tool_call_id``/``name`` so
    no tool-pair is orphaned. Persisted to ``tool_result_storage.results_dir``.
    """
    if not workspace_root or not thread_id or not tool_messages:
        return tool_messages
    args_by_id = {tc["id"]: tc.get("args") or {} for tc in tool_calls or []}
    items = [
        {"content": m.content if isinstance(m.content, str) else str(m.content),
         "tool_name": m.name or "tool", "tool_call_id": m.tool_call_id,
         "tool_args": args_by_id.get(m.tool_call_id, {})}
        for m in tool_messages
    ]
    for it in items:
        it["content"] = _trs.spill_tool_result(
            it["content"], tool_name=it["tool_name"],
            tool_call_id=it["tool_call_id"], workspace_root=workspace_root, thread_id=thread_id,
            tool_args=it["tool_args"],
        )
    items = _trs.enforce_turn_budget(
        items, workspace_root=workspace_root, thread_id=thread_id, already_inlined=already_inlined)
    for it in items:
        if _trs.reads_tool_results(it["tool_name"], it["tool_args"], thread_id=thread_id):
            continue
        it["content"] = _trs.archive_tool_result(it["content"], tool_call_id=it["tool_call_id"],
                                                 workspace_root=workspace_root, thread_id=thread_id)
    return [
        ToolMessage(content=it["content"], tool_call_id=it["tool_call_id"],
                    name=it["tool_name"], status=m.status,
                    response_metadata=_tool_response_metadata(m))
        for it, m in zip(items, tool_messages)
    ]


from topdown_agent.agent import compaction as _compaction
from topdown_agent.agent.compaction_config import L2_MIN_NEW_MESSAGES
from topdown_agent.config.settings import studio_compaction_settings


def _compact_result(view: list, ctx: dict, tokens: int, trigger: int) -> dict[str, Any]:
    if tokens <= trigger:
        ctx.pop("pre_compact_memory_reminder", None)
    return {"llm_input_messages": view, "context": ctx}


def _pre_compact_memory_defer(view: list, ctx: dict, tokens: int, trigger: int) -> dict[str, Any] | None:
    if tokens <= trigger:
        return _compact_result(view, ctx, tokens, trigger)
    if ctx.get("pre_compact_memory_reminder") not in ("pending", "done"):
        ctx["pre_compact_memory_reminder"] = "pending"
        return {"llm_input_messages": view, "context": ctx}
    ctx["pre_compact_memory_reminder"] = "done"
    return None


def _make_compact_node(*, summary_model, adapter, rescue_hook=None, tool_tokens: int = 0):
    """Build the ``compact`` graph node (docs/design/context-compaction-v2.md).

    Every step the view is rebuilt from the state alone (``build_view``): the
    frozen, masked prefix up to the last checkpoint plus everything after it
    verbatim — append-only, so the prompt cache keeps hitting. Only when that
    view passes CHECKPOINT_TRIGGER does a checkpoint run: move the boundary so
    the recent tail stays verbatim and mask the rest (no model call); if that
    is not enough to reach CHECKPOINT_TARGET, fold the masked span into the
    running summary (L2). Rescue runs on what a checkpoint newly masks or
    drops, before it is gone.
    """

    async def compact(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        messages = list(state.get("messages") or [])
        cfg_dict = config.get("configurable") or {}
        thread_id = str(cfg_dict.get("thread_id") or "")
        new_context = dict(state.get("context") or {})
        workspace_root = (await adapter._workspace_root_for(thread_id)
                          if hasattr(adapter, "_workspace_root_for") else None)
        if workspace_root is None and getattr(adapter, "_resolver", None) is None:
            workspace_root = getattr(adapter, "_workspace_root", None)

        if not messages:
            return {"llm_input_messages": messages, "context": new_context}
        if thread_id and await thread_stop.is_stopped(thread_id):
            view_only = await asyncio.to_thread(
                _compaction.build_view, messages, new_context, workspace_root=workspace_root, thread_id=thread_id,
            )
            return {"llm_input_messages": view_only, "context": new_context}

        effective_model_id, context_window = _compact_model_info()

        # tree_yaml for honest measurement — same cached call reason uses.
        tree_yaml: str | None = None
        if thread_id:
            try:
                selected = _parse_selected_node_id(messages)
                tree_yaml = await adapter.build_tree_context_cached(
                    thread_id, selected_node_id=selected,
                )
            except Exception:
                tree_yaml = None

        def estimate(view: list, ctx: dict) -> int:
            return _compaction.measure_prompt_tokens(
                {**state, "context": ctx}, view, tree_yaml=tree_yaml,
                token_counter=count_tokens_approximately,
            ) + tool_tokens

        # DEC-189: all thresholds are in what the model actually reads. The
        # character estimate runs about half of that on real histories, so it
        # is scaled by the ratio the last model reply measured: its usage over
        # the estimate of the prompt that produced it. At the trigger this is
        # that usage plus the scaled estimate of what came after; with no
        # usage the plain estimate (system prompt + tools + history) stands.
        # A checkpoint records the scale it used and the last message then; a
        # reply from before that mark was priced on the unmasked prompt, so
        # only replies after it can re-anchor — until one arrives (a failed or
        # cancelled call, a new user turn) the recorded scale stands.
        # Mid-thread model switch: only anchor on replies from the active model
        # and discard a checkpoint scale calibrated against a different tokenizer.
        _cp0 = new_context.get("compaction") or {}
        _cp_model = _cp0.get("model_id")
        _same_cp_model = (
            _cp_model in (None, "builtin")
            if effective_model_id == "builtin"
            else _cp_model == effective_model_id
        )
        scale = float(_cp0.get("scale") or 1.0) if _same_cp_model else 1.0
        view0 = await asyncio.to_thread(_compaction.build_view, messages, new_context,
                                        workspace_root=workspace_root, thread_id=thread_id)
        start = 0
        if _cp0.get("scale_after"):
            start = next((i + 1 for i, m in enumerate(view0)
                          if getattr(m, "id", None) == _cp0["scale_after"]), len(view0))

        def _matches_active_model(msg: BaseMessage) -> bool:
            rm = getattr(msg, "response_metadata", None) or {}
            mid = rm.get("model_id") if isinstance(rm, dict) else None
            if mid:
                return mid == effective_model_id
            return effective_model_id == "builtin"

        anchor = next((i for i in range(len(view0) - 1, start - 1, -1)
                       if _compaction.usage_prompt_tokens(view0[i]) > 0
                       and _matches_active_model(view0[i])), None)
        if anchor is not None:
            base = estimate(view0[:anchor], new_context)
            if base > 0:
                scale = max(1.0, _compaction.usage_prompt_tokens(view0[anchor]) / base)

        def measure(view: list, ctx: dict) -> int:
            return int(scale * estimate(view, ctx))

        def real_count(msgs: list) -> int:
            return int(scale * count_tokens_approximately(msgs))

        calibrated = anchor is not None or (_same_cp_model and "scale" in _cp0)
        compaction_cfg = studio_compaction_settings()
        budgets = _compaction.compute_compaction_budgets(context_window, settings=compaction_cfg)
        trigger = budgets["trigger_tokens"]
        target = budgets["target_tokens"]
        c_trig = compaction_cfg.clear_trigger_tokens
        clear_trigger = min(c_trig, trigger) if c_trig is not None else trigger

        # For the chat UI's context meter: where compaction starts and aims.
        limits_meta: dict[str, Any] = {"trigger_tokens": trigger, "target_tokens": target}
        prev_limits = new_context.get("compaction_limits") or {}
        if effective_model_id != "builtin" or context_window is not None or "model_id" in prev_limits:
            limits_meta["model_id"] = effective_model_id
            if context_window is not None:
                limits_meta["context_window"] = context_window
        new_context["compaction_limits"] = limits_meta
        view = view0
        tokens = measure(view, new_context)
        if deferred := _pre_compact_memory_defer(view, new_context, tokens, clear_trigger):
            return deferred

        track_model = effective_model_id != "builtin" or context_window is not None or "model_id" in _cp0

        # ── checkpoint ① move the boundary and mask (no model call) ─────────
        prev_summary, summarized_ids = _compaction.read_summary_state(state)
        live = [m for m in messages if getattr(m, "id", None) not in summarized_ids]
        cp = dict(new_context.get("compaction") or {})
        old_idx = next((i for i, m in enumerate(live)
                        if getattr(m, "id", None) == cp.get("masked_until")), -1)
        head, _tail = _compaction.split_tail(
            live, tail_tokens=budgets["tail_tokens"],
            min_messages=compaction_cfg.tail_min_messages,
            token_counter=real_count,
        )
        cut = _compaction.align_to_turn_boundary(live, len(head))
        should_mask = cut > old_idx + 1
        if should_mask and compaction_cfg.clear_at_least_tokens > 0:
            probe_ctx = {**new_context, "compaction": {**cp, "masked_until": live[cut - 1].id}}
            probe_view = await asyncio.to_thread(
                _compaction.build_view, messages, probe_ctx, workspace_root=workspace_root, thread_id=thread_id,
            )
            should_mask = tokens - measure(probe_view, probe_ctx) >= compaction_cfg.clear_at_least_tokens
        recorded_span = False
        if should_mask:
            await _compaction.record_compacted_span(
                live[old_idx + 1:cut], new_context, rescue_hook=rescue_hook, thread_id=thread_id,
            )
            recorded_span = True
            cp["masked_until"] = live[cut - 1].id
            cp["scale_after"] = getattr(messages[-1], "id", None)
            if calibrated:
                cp["scale"] = scale
            else:
                cp.pop("scale", None)
            if track_model:
                cp["model_id"] = effective_model_id
            new_context["compaction"] = cp
            view = await asyncio.to_thread(_compaction.build_view, messages, new_context,
                                           workspace_root=workspace_root, thread_id=thread_id)
            tokens = measure(view, new_context)
        if tokens <= target or cut <= 0 or (compaction_cfg.clear_trigger_tokens is not None and tokens <= trigger):
            return _compact_result(view, new_context, tokens, clear_trigger)

        # ── checkpoint ② fold the masked span into the running summary (L2) ──
        if len(messages) - int(cp.get("l2_at", -10**9)) < L2_MIN_NEW_MESSAGES:
            return _compact_result(view, new_context, tokens, trigger)   # thrash guard
        cooling = _compaction.in_cooldown(thread_id)
        if cooling and tokens > budgets["bypass_tokens"]:
            # 规则 3：冷却是为了别把挂掉的摘要模型打死，但 prompt 还在涨到阈值
            # 1.5 倍（且不超过模型安全窗口）时死等就会撞上下文窗口 —— 每个冷却周期强制压一次。
            if _try_bypass_cooldown(thread_id):
                cooling = False
                _log.warning("L2 冷却期内 prompt 已达 %d tokens，强制压缩一次", tokens)
        if cooling:
            return _compact_result(view, new_context, tokens, trigger)
        span = live[:cut]
        keep_users = _compaction.user_messages_within_budget(
            span, budget_tokens=budgets["user_budget_tokens"],
            token_counter=real_count,
        )
        kept = [span[i] for i in sorted(keep_users)]
        drop = [m for i, m in enumerate(span) if i not in keep_users]
        if not drop:
            return _compact_result(view, new_context, tokens, trigger)
        if not recorded_span and cut > old_idx + 1:
            await _compaction.record_compacted_span(
                live[old_idx + 1:cut], new_context, rescue_hook=rescue_hook, thread_id=thread_id,
            )
        try:
            active_summary = summary_model if summary_model is not None else _live_aux_model()
            if active_summary is None:
                raise ModelCallError("not_configured")
            new_summary = await thread_stop.await_abortable(
                thread_id,
                _bounded_model_call(_compaction.l2_update(
                    active_summary, prev_summary=prev_summary,
                    dropped_messages=await asyncio.to_thread(_compaction.mask_span, drop, all_messages=messages,
                                                            workspace_root=workspace_root, thread_id=thread_id),
                    max_summary_tokens=budgets["max_summary_tokens"], config=config,
                    verbatim_user_messages=kept,
                ), _logical_timeout("aux")),
            )
        except thread_stop.RunStoppedByUser:
            return _compact_result(view, new_context, tokens, trigger)
        except Exception as exc:
            _compaction.set_cooldown(thread_id)
            _log.warning("L2 summary failed (non-fatal, cooling down): %s", exc)
            return _compact_result(view, new_context, tokens, trigger)
        covered = sorted(set(summarized_ids) | {m.id for m in drop if getattr(m, "id", None)})
        new_context["running_summary"] = {"summary": new_summary, "summarized_ids": covered}
        # The kept user messages are all that is left of the span: the last of
        # them (or nothing) is the new boundary, and they are never masked.
        cp["masked_until"] = kept[-1].id if kept else None
        cp["l2_at"] = len(messages)
        cp["scale_after"] = getattr(messages[-1], "id", None)
        if calibrated:
            cp["scale"] = scale
        else:
            cp.pop("scale", None)
        if track_model:
            cp["model_id"] = effective_model_id
        new_context["compaction"] = cp
        view = await asyncio.to_thread(_compaction.build_view, messages, new_context,
                                       workspace_root=workspace_root, thread_id=thread_id)
        return _compact_result(view, new_context, measure(view, new_context), trigger)

    async def compact_with_skill_visibility(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        from topdown_agent.agent.tools.knowledge import _skill_key, forget_skills_not_in_view

        out = await compact(state, config)
        summary, _ = _compaction.read_summary_state({**state, "context": out["context"]})
        await asyncio.to_thread(forget_skills_not_in_view, _skill_key(config),
                                out["llm_input_messages"], summary)
        return out

    return compact_with_skill_visibility


def _record_stage3_compaction(thread_id: str | None) -> None:
    if thread_id and (seg := segments.for_thread(thread_id)) is not None:
        seg.counters.stage3_compactions += 1


def _try_bypass_cooldown(thread_id: str | None) -> bool:
    if not _compaction.try_bypass_cooldown(thread_id):
        return False
    _record_stage3_compaction(thread_id)
    return True


def _trim_for_overflow(prompt_msgs: list[BaseMessage], thread_id: str | None) -> list[BaseMessage]:
    _record_stage3_compaction(thread_id)
    return _trim_prompt_for_overflow(prompt_msgs)


class _EmptyReplySignal(Exception):
    def __init__(self, error: ModelCallError) -> None:
        self.error = error


def _check_empty_or_refusal(resp: AIMessage, *, role: Role, model: Any = None) -> None:
    if getattr(resp, "tool_calls", None):
        return
    text, block_types = reply_text_and_blocks(resp)
    if text.strip():
        return
    info = empty_reply_info(resp, block_types)
    max_tokens, effort = model_limits(model, role)
    extra = {"role": role, **info, "max_tokens": max_tokens, "effort": effort}
    _log.warning(
        "Model reply has empty text (role=%(role)s, stop_reason=%(stop_reason)s, "
        "stop_category=%(stop_category)s, block_types=%(block_types)s, output_tokens=%(output_tokens)s, "
        "thinking_tokens=%(thinking_tokens)s, max_tokens=%(max_tokens)s, effort=%(effort)s, "
        "thinking_exhausted=%(thinking_exhausted)s)",
        extra,
        extra=extra,
    )
    if info["stop_reason"] == "refusal":
        raise _EmptyReplySignal(ModelCallError("refusal", retry_owner="none"))
    if info["stop_reason"] in _STOP_REASONS_EXHAUSTED:
        raise _EmptyReplySignal(ModelCallError("max_tokens_exhausted", retry_owner="none"))
    raise _EmptyReplySignal(ModelCallError("empty_response", retry_owner="graph"))


def _attempt_disposition(exc: Exception, attempt_ctx: dict[str, Any]) -> str:
    accounting: dict[str, Any] = attempt_ctx["accounting"]
    can_retry: bool = attempt_ctx["can_retry"]
    if isinstance(exc, ModelCallError):
        accounting["failure_kind"] = exc.kind
        if exc.kind == "context_overflow" and not attempt_ctx["overflow_retried"] and can_retry:
            return "overflow"
        return "raise"
    checker = accounting.get("stream_started")
    started = checker() if callable(checker) else bool(checker)
    failure = classify(exc, stream_started=started)
    accounting["failure_kind"] = failure.kind
    if failure.kind == "context_overflow" and not attempt_ctx["overflow_retried"] and can_retry:
        return "overflow"
    if failure.retry_owner != "graph" or not can_retry:
        return "raise"
    return "retry"


async def _run_single_attempt(
    bound_model: Any,
    prompt_msgs: list[BaseMessage],
    config: RunnableConfig,
    eff_tid: str,
    attempt_ctx: dict[str, Any],
) -> tuple[str, Any]:
    accounting: dict[str, Any] = attempt_ctx["accounting"]
    try:
        resp = await thread_stop.await_abortable(eff_tid, bound_model.ainvoke(prompt_msgs, config))
        if (envelope_err := check_response_envelope(resp)) is not None:
            accounting["failure_kind"] = envelope_err.kind
            if envelope_err.retry_owner != "graph" or not attempt_ctx["can_retry"]:
                raise envelope_err
            return "retry", None
        _check_empty_or_refusal(resp, role=attempt_ctx["role"], model=bound_model)
        return "ok", resp
    except _EmptyReplySignal as sig:
        accounting["failure_kind"] = sig.error.kind
        if sig.error.retry_owner != "graph" or not attempt_ctx["can_retry"]:
            raise sig.error from None
        return "retry", None
    except thread_stop.RunStoppedByUser:
        raise
    except asyncio.CancelledError as exc:
        if eff_tid and await thread_stop.is_stopped(eff_tid):
            raise thread_stop.RunStoppedByUser(eff_tid) from exc
        raise
    except Exception as exc:
        action = _attempt_disposition(exc, attempt_ctx)
        if action == "overflow":
            _log.warning("LLM returned context-overflow (%s); trimming prompt and retrying once", type(exc).__name__)
            return "overflow", _trim_for_overflow(prompt_msgs, eff_tid)
        if action == "raise":
            raise
        return "retry", None


async def _llm_ainvoke_with_retry(
    bound_model: Any,
    prompt_msgs: list[BaseMessage],
    config: RunnableConfig,
    *,
    stats: dict | None = None,
    accounting: dict | None = None,
    thread_id: str = "",
    role: Role = "main",
) -> AIMessage:
    """Reraise ModelCallError unchanged (with one trim retry for context overflow);
    classify native SDK/transport exceptions with classify() and retry graph-owned failures once."""
    accounting = {} if accounting is None else accounting
    eff_tid = thread_id or str((config.get("configurable") or {}).get("thread_id") or "")
    max_attempts = 1 + GRAPH_RETRY
    overflow_retried = False
    deadline: asyncio.Timeout | None = None
    try:
        async with asyncio.timeout(_logical_timeout(role)) as deadline:
            for attempt in range(1, max_attempts + 1):
                if stats is not None:
                    stats["retries"] = attempt - 1
                accounting["attempts"] = attempt
                ctx = {"accounting": accounting, "can_retry": attempt < max_attempts,
                       "overflow_retried": overflow_retried, "role": role}
                status, payload = await _run_single_attempt(bound_model, prompt_msgs, config, eff_tid, ctx)
                if status == "ok":
                    return payload
                if status == "overflow":
                    overflow_retried, prompt_msgs = True, payload
                    continue
                _log.warning(
                    "LLM call failed transiently (kind=%s); retry %d/%d",
                    accounting.get("failure_kind"), attempt, GRAPH_RETRY,
                )
                await thread_stop.await_abortable(eff_tid, asyncio.sleep(0))
    except TimeoutError as exc:
        if deadline is not None and deadline.expired():
            accounting["failure_kind"] = "total_timeout"
            raise ModelCallError("total_timeout") from exc
        raise
    raise AssertionError("unreachable")  # pragma: no cover


# Read-only "thinking" tools: listing, searching, describing, status queries.
# Their results (success OR failure) are neither progress nor a stuck signal,
# so they don't reset or extend the tool-error streak. Without this, an agent
# can interleave dozens of successful list_directory calls between failed
# pipeline-build attempts and the circuit breaker never sees the real loop
# (observed: a 236s trace that wandered 40 cycles and never submitted).
#
# The hand-written set this used to carry is gone: ToolPolicy.read_only is the
# one place that answers "does this call change anything", so the breaker and
# the parallel gate cannot drift apart.


#: Upper bound on how many read-only calls of one segment run at once, so a
#: model that emits 30 read_file calls cannot open 30 files / sockets at once.
PARALLEL_READ_MAX = 8


def _segment_tool_calls(
    tool_calls: list[dict], runnable: list[int],
) -> list[list[int]]:
    """Split *runnable* call indexes into "run these together" segments.

    A maximal run of consecutive read-only calls becomes one concurrent
    segment; every mutating call is a segment of its own, so writes stay
    serialized against each other and against the reads around them. Segments
    are executed strictly in order, which is what keeps the observable
    behaviour identical to the old serial loop (M2 §2.1).

    Read-only is decided by ``permissions.is_read_only(name, real args)`` and
    nothing else — ``bash`` is judged command by command, so ``ls`` parallelizes
    while ``rm -rf`` does not (M8 §10).
    """
    segments: list[list[int]] = []
    current: list[int] = []
    for i in runnable:
        tc = tool_calls[i]
        if is_read_only(tc["name"], dict(tc["args"])):
            current.append(i)
            continue
        if current:
            segments.append(current)
            current = []
        segments.append([i])
    if current:
        segments.append(current)
    return segments


def _pre_gate_answer(
    tc: dict,
    *,
    integrate_id: str | None,
    tool_failures: Any,
    request_id: str,
) -> dict | None:
    if integrate_id is not None and tc["id"] != integrate_id:
        return _answer_verdict(error_envelope(
            "BATCH_CONFLICT",
            "Not run: task(profile='integrate_tool') must be called in its own batch.",
            _NEXT_WAIT_INTEGRATION,
        ))
    esc = retry_ledger.gate_escalation_verdict(
        tool_failures, request_id=request_id, tool_name=tc["name"],
    )
    return _answer_verdict(esc) if esc is not None else None


def _compute_idempotency_key(thread_id: str, tool_name: str, args: dict) -> str:
    payload = f"{thread_id}:{tool_name}:{json.dumps(args, sort_keys=True, ensure_ascii=True)}"
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _compute_approval_id(thread_id: str, tool_name: str, args: dict,
                         *, graph: str = "") -> str:
    return compute_approval_id(thread_id, tool_name, args, graph=graph)


def _patch_tool_call_args(ai_msg: AIMessage, call_id: str, new_args: dict) -> AIMessage:
    """Return a new AIMessage with the specified tool_call's args replaced.

    Preserves ``additional_kwargs`` and ``response_metadata`` — in particular
    DeepSeek-reasoner's ``additional_kwargs["reasoning_content"]``, which the
    API requires to be replayed on the next turn (dropping it triggers a 400
    "reasoning_content … must be passed back"). Strips Anthropic thinking blocks
    since rewriting tool_call args alters earlier history (H5), and drops stale
    provider-native ``tool_calls`` from carried kwargs.
    """
    from topdown_agent.agent.turn_block import strip_thinking_blocks

    updated = [
        {**tc, "args": new_args} if tc["id"] == call_id else tc
        for tc in (ai_msg.tool_calls or [])
    ]
    extra_kwargs = {
        k: v for k, v in (ai_msg.additional_kwargs or {}).items() if k != "tool_calls"
    }
    clean_content = strip_thinking_blocks(ai_msg).content
    return AIMessage(
        content=clean_content,
        tool_calls=updated,
        id=ai_msg.id,
        name=ai_msg.name,
        additional_kwargs=extra_kwargs,
        response_metadata=ai_msg.response_metadata or {},
        usage_metadata=ai_msg.usage_metadata,
    )


def _envelope_message(tc: dict, body: dict) -> ToolMessage:
    """One tool result, keyed to the call it answers.

    Every path that answers a tool_call without running it goes through here,
    so "an answer" is one shape in one place instead of six hand-rolled
    ``json.dumps`` blocks that each had to remember the id and the name.
    """
    return ToolMessage(
        content=json.dumps(body, ensure_ascii=False),
        tool_call_id=tc["id"],
        name=tc["name"],
    )


def _record_tool_batch(
    counters: SegmentCounters, calls: list[dict], receipts: list[ToolMessage], workspace_root: str,
) -> None:
    by_id = {call["id"]: call for call in calls}
    for receipt in receipts:
        call = by_id[receipt.tool_call_id]
        name = call["name"]
        args = dict(call["args"])
        for key in _PATH_ARGS.get(name, ()):
            path = args.get(key)
            if workspace_root and isinstance(path, str) and path:
                args[key] = os.path.abspath(os.path.join(workspace_root, path))
        body = _tool_envelope(receipt.content) or {}
        failed = receipt.status == "error"
        counters.add_tool_receipt(
            name, args, ok=not failed and body.get("ok") is not False, error_code=body.get("error_code"), failed=failed,
        )


def _batch_has_write_progress(calls: list[dict], receipts: list[ToolMessage]) -> bool:
    by_id = {call["id"]: call for call in calls}
    for receipt in receipts:
        call = by_id.get(receipt.tool_call_id)
        if call is None or is_read_only(call["name"], call["args"]):
            continue
        body = _tool_envelope(receipt.content) or {}
        if receipt.status == "error" or body.get("ok") is False:
            continue
        if call["name"] == "bash":
            text = str(receipt.content)
            generated = _trs.is_handle(text) and text.rstrip().endswith(_trs.HANDLE_CLOSE)
            line = _trs.handle_receipt(text) if generated else _trs.final_receipt(text)
            if line.startswith("[Command failed"):
                continue
        return True
    return False


async def _finish_tool_batch(
    seg: Any,
    calls: list[dict],
    tool_messages: list[ToolMessage],
    workspace_root: str,
    submitted_by_index: dict[int, list[str]],
    *,
    tool_failures: dict[str, Any] | None = None,
) -> None:
    _record_tool_batch(seg.counters, calls, tool_messages, workspace_root)
    for i in sorted(submitted_by_index):
        seg.submitted_run_ids.extend(submitted_by_index[i])
    if submitted_by_index or _batch_has_write_progress(calls, tool_messages):
        seg.counters.last_progress_at = anomaly.utc_now()
    await anomaly.evaluate_batch(seg, tool_failures=tool_failures)


_APPROVED_NOTE = ("This call was approved by the user on an approval card before it ran. "
                  "State it that way; do not say it ran without approval.")


def _attach_user_approval(result_str: str) -> str:
    """Record on the result of a gated call that the user approved it. Done once, here at the
    gate, for every tool: the model otherwise has no way to know an approval card was shown."""
    try:
        parsed = json.loads(result_str)
    except Exception:
        return result_str
    if not isinstance(parsed, dict):
        return result_str
    parsed["approval"] = {"approved_by_user": True, "note": _APPROVED_NOTE}
    return json.dumps(parsed, ensure_ascii=False)


def _attach_hook_note(result_str: str, note: str) -> str:
    """Add a PostToolUse hook's objection to a result that has already happened.

    Added as one more key when the result is a JSON envelope, because the
    envelope is what the UI and `_answered` parse — appending prose after the
    closing brace turns every reader of that result into a parse error, and we
    have shipped that mistake before elsewhere.
    """
    if not note:
        return result_str
    try:
        parsed = json.loads(result_str)
    except Exception:
        parsed = None
    if isinstance(parsed, dict):
        parsed["hook_note"] = note
        return json.dumps(parsed, ensure_ascii=False)
    return f"{result_str}\n\n[extension check] {note}"


_NEXT_RESEND_ALONE = "Issue this call again on its own once the other call is settled."
_NEXT_WAIT_INTEGRATION = "Wait for the integration result before calling this again."


def _first_integrate_call_id(tool_calls: list[dict[str, Any]]) -> str | None:
    """Return the first ``task(profile='integrate_tool')`` call id when mixed in a batch."""
    if len(tool_calls) <= 1:
        return None
    for tc in tool_calls:
        args = tc.get("args")
        if tc.get("name") == "task" and isinstance(args, dict) and args.get("profile") == "integrate_tool":
            return tc.get("id")
    return None
_NEXT_REAPPROVE = "Issue the operation again; the user is asked to approve it afresh."
_NEXT_REJECTED = "Do not resend the same call: change the arguments, or ask the user what to do instead."
_NEXT_STOPPED = "Do not resend it; wait for the user's next message."
_NEXT_DECLINED = "Do not resend the same call; take a way that stays within what is allowed, or tell the user."


def _answer_verdict(envelope: dict) -> dict:
    """A verdict that says "do not run this call, answer it with *envelope*"."""
    return {"action": "answer", "envelope": envelope}


def _answer_whole_batch(
    last_ai: AIMessage | None, specific: dict[str, dict], *, sibling_message: str,
) -> dict[str, dict]:
    """Answer EVERY call in *last_ai*: the ones named in *specific* with their
    own envelope, the rest with BATCH_ABORTED.

    The main endpoint rejects a history with an unanswered tool_call outright
    (m1-a §5), so "answer the one we gated" is never enough — the siblings that
    never ran need an answer too.
    """
    out: dict[str, dict] = {}
    for tc in ((last_ai.tool_calls if last_ai is not None else None) or []):
        envelope = specific.get(tc["id"])
        if envelope is None:
            envelope = error_envelope("BATCH_ABORTED", sibling_message, _NEXT_RESEND_ALONE)
        out[tc["id"]] = _answer_verdict(envelope)
    return out


def _reject_batch_verdicts(
    last_ai: AIMessage | None,
    gated_tc_id: str,
    *,
    error_code: str,
    message: str,
) -> dict[str, dict]:
    """Verdicts for an approval rejection / expiry / id mismatch.

    The gated call (matching ``gated_tc_id``; fallback: the first call) carries
    the specific rejection; sibling calls get BATCH_ABORTED. Answering them is
    what lets the flow route back to ``reason`` with no unanswered tool_call
    (provider 400).

    An outright rejection is the user's decision, so it needs the user and must
    not be resent unchanged; an expired or mismatched approval is issued again.
    """
    tool_calls = (last_ai.tool_calls if last_ai is not None else None) or []
    if not tool_calls:
        return {}
    target = gated_tc_id if any(tc["id"] == gated_tc_id for tc in tool_calls) else tool_calls[0]["id"]
    rejected = error_code == "APPROVAL_REJECTED"
    return _answer_whole_batch(
        last_ai,
        {target: error_envelope(error_code, message, _NEXT_REJECTED if rejected else _NEXT_REAPPROVE,
                                needs_human=rejected)},
        sibling_message=("Not run: another call in the same batch was not approved; "
                         "issue this call on its own."),
    )


def _merge_confirmed_params(confirmed_params: dict, original_args: dict) -> dict:
    """Merge the frontend's confirmed_params PATCH onto the full original args.

    Returns COMPLETE tool args (non-param keys like input_path/fasta_path/
    submission_idempotency_key preserved) ready to patch into the AIMessage.
    confirmed_params contains only user-modified keys.

    The per-step deep-merge branch this used to carry keyed off
    ``submit_pipeline`` / ``submit_ic_pipeline``; neither has been a tool since
    tool layer v3, so the branch could not be reached (M2 §6).
    """
    if not confirmed_params:
        return dict(original_args)
    merged = dict(original_args)
    merged.update(confirmed_params)
    return merged


def _submitted_job_ids(parsed: dict) -> list[str]:
    """Record the individual jobs represented by a submission receipt."""
    per_run = (parsed.get("data") or {}).get("job_refs")
    refs = per_run if isinstance(per_run, list) and per_run else [parsed["job_ref"]]
    return [job_id for ref in refs if (job_id := ref.get("job_id"))]


async def _record_explicit_skills(
    messages: list[BaseMessage], config: RunnableConfig, segment_id: str,
) -> None:
    from topdown_agent.agent.tools.knowledge import record_explicit_skill_load

    for msg in messages:
        skill_name = (getattr(msg, "additional_kwargs", None) or {}).get("skill_invocation")
        if isinstance(skill_name, str) and skill_name:
            await asyncio.to_thread(record_explicit_skill_load, config, segment_id, skill_name)


def _checks_active_job_quota(tool_name: str, args: dict) -> bool:
    _, policy = _effective_policy(tool_name, args)
    return policy is not None and policy.quota_check


def _build_model_bindings(
    model: BaseChatModel | None, tools: list[StableStructuredTool],
) -> reason_steps.ModelBindings:
    tool_map: dict[str, StableStructuredTool] = {t.name: t for t in tools}
    if model is None:
        return reason_steps.ModelBindings(model=None, tools=tools, tool_map=tool_map, bound_model=None)
    default_tools = [t for t in tools if t.name != "update_plan"]
    bound_model = model.bind_tools(sorted(default_tools, key=lambda t: t.name))
    return reason_steps.ModelBindings(model=model, tools=tools, tool_map=tool_map, bound_model=bound_model)


def build_agent_graph(
    model: BaseChatModel | None,
    tools: list[StableStructuredTool],
    adapter: AgentAdapter,
    *,
    annotate_model: BaseChatModel | None = None,
    rescue_hook=None,
) -> StateGraph:
    """Build and return the compiled LangGraph agent graph."""
    bindings = _build_model_bindings(model, tools)
    tool_map = bindings.tool_map
    bg_model = annotate_model or model
    hooks.setup_builtin_hooks()
    hooks.setup_user_hooks()

    # ── reason node ───────────────────────────────────────────────────────────

    async def reason(
        state: AgentState, config: RunnableConfig
    ) -> Command[Literal["gate", "finalize"]]:
        thread_id = str(((config or {}).get("configurable") or {}).get("thread_id") or "")
        with thread_stop.run_scope(thread_id):
            try:
                if thread_id and await thread_stop.is_stopped(thread_id):
                    return reason_steps.halt_for_user_stop(config)
                ctx = await reason_steps.segment_view(state, config, adapter=adapter)
                blocks = await reason_steps.gather_context_blocks(adapter, ctx)
                ctx = await reason_steps.ensure_goal_from_config(ctx, config)
                brake = await reason_steps.compute_brake(ctx, config, workspace_root=blocks.workspace_root)
                live_bg = bg_model if (bg_model is not None or model is not None) else _live_aux_model()
                live_title = (
                    annotate_model if (annotate_model is not None or model is not None)
                    else _live_aux_model(thinking_off=True)
                )
                hook_ctx = HookContext(
                    thread_id=ctx.thread_id, state=state, messages=ctx.messages,
                    config=config, adapter=adapter, ai_response=None, bg_model=live_bg, title_model=live_title,
                )
                hook_outcome = await reason_steps.run_turn_hooks(ctx, blocks, hook_ctx=hook_ctx)
                if hook_outcome.blocked_command is not None:
                    return hook_outcome.blocked_command
                injected = await reason_steps.assemble_injections(
                    ctx, brake, hook_outcome, workspace_root=blocks.workspace_root,
                )
                view = await reason_steps.build_model_view(state, ctx, blocks, injected_blocks=injected, config=config)
                turn_msgs = turn_block.new_turn_messages(view, ctx.messages)
                res = await reason_steps._invoke_model_with_fallback(
                    ctx, hook_outcome, view, brake, bindings, turn_msgs=turn_msgs,
                )
                if isinstance(res, Command):
                    return res
                turn_msgs = await closing_report.turn_msgs_with_registration(
                    res, ctx.messages, turn_msgs, bindings.tool_map, config,
                )
                return await reason_steps.route_after_model(
                    res[0], ctx, blocks, hook_outcome, res[1], turn_msgs=turn_msgs,
                )
            except thread_stop.RunStoppedByUser:
                return reason_steps.halt_for_user_stop(config)
            except asyncio.CancelledError:
                if thread_id and await thread_stop.is_stopped(thread_id):
                    return reason_steps.halt_for_user_stop(config)
                raise

    # ── gate node ─────────────────────────────────────────────────────────────

    async def gate(
        state: AgentState, config: RunnableConfig
    ) -> Command[Literal["await_approval", "tools", "compact"]]:
        """Decide, per call, what happens to it — and write nothing else.

        The gate used to answer some calls itself, which is how two batches
        ended up half-answered (M2 §1.3): the pre-denied branch dropped the
        approved siblings, and a failed pre-flight answered only the call it
        gated. Now every branch produces the same thing — one verdict per call
        in ``batch_verdicts`` — and ``tools`` is the only node that turns a
        verdict into a ``ToolMessage``. A new branch can no longer answer half
        a batch, because it cannot answer at all.
        """
        messages = list(state.get("messages") or [])
        last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        if last_ai is None or not last_ai.tool_calls:
            return Command(goto="compact")

        thread_id: str = config.get("configurable", {}).get("thread_id", "")
        if thread_id and await thread_stop.is_stopped(thread_id):
            cancelled_verdicts = {
                tc["id"]: _answer_verdict(error_envelope(
                    "CANCELLED", "The user stopped this operation; the call was not executed.", _NEXT_STOPPED))
                for tc in last_ai.tool_calls
            }
            return Command(
                update={
                    "messages": [last_ai],
                    "batch_verdicts": cancelled_verdicts,
                    "approved_call_ids": [],
                    "approved_run_fps": {},
                    "approved_demo_plans": {},
                },
                goto="tools",
            )
        try:
            _ws = await adapter.get_workspace_for_thread(thread_id)
            ws_root = str(_ws.root) if _ws is not None else None
        except Exception:
            ws_root = None

        integrate_id = _first_integrate_call_id(last_ai.tool_calls)
        authorized = set(state.get("approved_call_ids") or [])
        previously_denied_ids: set[str] = set(state.get("denied_approval_ids") or [])
        active_job_count = 0
        if thread_id and any(
            (integrate_id is None or tc["id"] == integrate_id)
            and _checks_active_job_quota(tc["name"], tc["args"])
            for tc in last_ai.tool_calls
        ):
            store = await asyncio.to_thread(get_job_store)
            active_job_count = await store.count_active_jobs(thread_id)

        req_id = retry_ledger.resolve_request_id(state, thread_id)
        tool_failures = state.get("tool_failures")
        verdicts: dict[str, dict] = {}
        run_fps: dict[str, dict[str, str]] = {}
        first_ask = None
        first_ask_dec = None
        denied: list = []
        for tc in last_ai.tool_calls:
            if (pre := _pre_gate_answer(
                tc, integrate_id=integrate_id, tool_failures=tool_failures, request_id=req_id,
            )) is not None:
                verdicts[tc["id"]] = pre
                continue
            if tc["id"] in authorized:
                plan = (state.get("approved_demo_plans") or {}).get(tc["id"])
                verdicts[tc["id"]] = {"action": "execute", "authorized": True,
                                      "demo_sandbox_plan": plan}
                continue
            args = dict(tc["args"])
            # What the operation acts on beyond its args, computed the way its
            # card computes it: the graph, and for a run also its inputs (B6,
            # P6). Without it the denial record never matched the card's id,
            # and one approved run approved every later run in the thread.
            run_start = tc["name"] == "run_workflow" and args.get("action") not in _NOT_A_START
            # an exclusion is bound to its run and its exclusion set (P4), like a start to its inputs
            exclusion = tc["name"] == "run_workflow" and args.get("action") == "exclude_and_continue"
            op_key = ""
            if run_start or exclusion or (previously_denied_ids and tc["name"] == "edit_workflow"):
                try:
                    op_key = await approval_graph_key(adapter, thread_id, tc["name"], args)
                except Exception:  # noqa: BLE001 — fall back to the args alone
                    _log.exception("approval fingerprint failed for %s", tc["name"])
                    op_key = _compute_idempotency_key(thread_id, tc["name"], args)
                if run_start:
                    # What the run is approved as, tab by tab. A failed read records a value
                    # nothing equals, so the recheck still refuses instead of being skipped.
                    try:
                        run_fps[tc["id"]] = await run_core_fingerprints(adapter, thread_id, args)
                    except Exception:  # noqa: BLE001
                        _log.exception("approval core fingerprint failed for %s", tc["name"])
                        run_fps[tc["id"]] = dict(UNREADABLE_FPS)
            # If this call's approval_id was already denied this turn, answer it
            # directly without re-prompting the user.
            if previously_denied_ids:
                tc_approval_id = _compute_approval_id(thread_id, tc["name"], args, graph=op_key)
                if tc_approval_id in previously_denied_ids:
                    verdicts[tc["id"]] = _answer_verdict(error_envelope(
                        "APPROVAL_REJECTED", "The user already rejected this operation in this turn.",
                        _NEXT_REJECTED, needs_human=True))
                    continue
            facts = PermissionFacts(active_job_count=active_job_count,
                                    operation_key=op_key if (run_start or exclusion) else None)
            dec = await asyncio.to_thread(
                decide, tc["name"], args, state, workspace_root=ws_root, thread_id=thread_id, facts=facts,
            )
            if dec.behavior == "deny":
                denied.append((tc, dec))
            elif dec.behavior == "ask":
                # 目标模式（docs/design/goal-mode.md §3.4）：用户交代了目标、人不在场，
                # 卡片只会让目标停住。每个询问都得到答复：驱动脚本替人点掉的那几类、
                # 只动本目标期间 agent 自己产出的东西 → 放行；其余 → 拒绝并把理由回给
                # agent。
                _review = None
                terminal_write = (tc["name"] == "terminal" and args.get("action") == "write"
                                  and await asyncio.to_thread(goal_mode.is_demo, thread_id) is not False)
                if not terminal_write:
                    _review = await asyncio.to_thread(
                        goal_mode.review_ask, thread_id, dec.code,
                        unsandboxed=bash_rules.unsandboxed(), code_args=dec.code_args,
                        tool=tc["name"], args=args, workspace_root=ws_root,
                        approval_mode=state.get("approval_mode") or "auto")
                if _review == "approve":
                    _log.info("goal mode approved %s (%s) on %s", tc["name"], dec.code, thread_id)
                    await asyncio.to_thread(goal_mode.count_auto_approval, thread_id)
                    verdicts[tc["id"]] = {
                        "action": "execute",
                        "demo_sandbox_plan": (_review.plan
                                              if isinstance(_review, goal_mode.DemoSandboxApproval) else None),
                    }
                elif _review == "decline" and dec.code == "bash_unparsed" and bash_rules.UNPARSEABLE in dec.reason:
                    # Not a decision the user keeps: the shell text itself is broken. Say
                    # so, and do not count it as a refusal the goal is stuck on.
                    verdicts[tc["id"]] = _answer_verdict(error_envelope(
                        "BASH_SYNTAX_ERROR", "Not run: the shell command could not be parsed (unclosed quote "
                        "or syntax error). Nothing was refused by policy.", "Fix the command text and send it again."))
                elif _review == "decline":
                    _log.info("goal mode declined %s (%s) on %s", tc["name"], dec.code, thread_id)
                    await asyncio.to_thread(goal_mode.record_decline, thread_id,
                                            tc["name"], dec.reason)
                    verdicts[tc["id"]] = _answer_verdict(error_envelope(
                        "GOAL_DECLINED", goal_mode.decline_message(dec.reason), _NEXT_DECLINED))
                elif first_ask is None:
                    first_ask, first_ask_dec = tc, dec
            else:
                verdicts[tc["id"]] = {"action": "execute", "demo_sandbox_plan": dec.demo_sandbox_plan}

        # Defensive: decide() never returns deny today. If it ever does, answer
        # the denied tool_calls and bounce to reason (do not execute the batch).
        if denied:
            return Command(
                update={
                    "batch_verdicts": _answer_whole_batch(
                        last_ai,
                        {tc["id"]: error_envelope("PERMISSION_DENIED", dec.reason, _NEXT_DECLINED,
                                                  needs_human=True) for tc, dec in denied},
                        sibling_message=("Not run: another call in the same batch was denied; "
                                         "issue this call on its own."),
                    ),
                    "approved_call_ids": [],
                },
                goto="tools",
            )

        if first_ask is not None:
            tc_name = first_ask["name"]
            tc_args = dict(first_ask["args"])
            if tc_name == "run_workflow":
                pending, verr = await build_run_workflow_approval(
                    adapter, tc_args, thread_id, first_ask["id"])
            elif tc_name == "edit_workflow":
                pending, verr = await build_edit_workflow_approval(
                    adapter, tc_args, thread_id, first_ask["id"])
            elif tc_name == "register_toolpack" and (tc_args.get("action") or "register") != "check":
                pending, verr = await build_register_toolpack_approval(
                    adapter, tc_args, thread_id, first_ask["id"])
            else:
                pending, verr = build_generic_approval(
                    tc_name, tc_args, thread_id, first_ask["id"],
                    category=first_ask_dec.category, reason=first_ask_dec.reason,
                    workspace_root=ws_root,
                    code=first_ask_dec.code, code_args=first_ask_dec.code_args)
            if verr is not None:
                # Pre-flight refused this call. Its siblings never ran either,
                # so they are answered too — leaving them unanswered is the
                # 400 m1-a §5 measured on the main endpoint (缺陷 B).
                return Command(
                    update={
                        "batch_verdicts": _answer_whole_batch(
                            last_ai, {first_ask["id"]: verr},
                            sibling_message=("Not run: another call in the same batch failed pre-flight "
                                             "validation; fix it and issue the calls again."),
                        ),
                        "approved_call_ids": [],
                    },
                    goto="tools",
                )
            pending["tc_id"] = first_ask["id"]
            pending["category"] = first_ask_dec.category
            if tc_name in {"bash", "terminal"} and thread_id:
                identity = await asyncio.to_thread(goal_mode.is_demo, thread_id)
                if identity is True:
                    plan = await asyncio.to_thread(goal_mode._demo_session_plan, thread_id, ws_root,
                                                   unsandboxed=bash_rules.unsandboxed())
                    if plan is not None:
                        pending["demo_sandbox_plan"] = plan
            if first_ask["id"] in run_fps:
                pending["run_fp"] = run_fps[first_ask["id"]]
            if continuation.origin(messages)[0] and not await asyncio.to_thread(goal_mode.load, thread_id):
                pending.update(continuation.stop_metadata(messages, "waiting_approval", "approval"))
                _approval_lang = continuation.language(config, messages)
                pending["stop_message"] = continuation.stop_reason("waiting_approval", _approval_lang)
                if _approval_detail := continuation.waiting_approval_detail(pending, messages, _approval_lang):
                    pending["stop_message"] += "\n" + _approval_detail
            seg = segments.current(config)
            seg.counters.approvals_requested += 1
            seg.exit_hint = SegmentOutcome(SegmentExit.WAITING_APPROVAL)
            return Command(update={"pending_approval": pending}, goto="await_approval")

        # Nothing left to ask: every call now carries a verdict — execute for the
        # allowed / authorized ones, answer for the ones denied earlier this turn.
        # Those two used to be different exits; the pre-denied one dropped the
        # approved siblings on the floor (缺陷 A).
        #
        # A run start carries the fingerprint it was cleared under — the card's for an approved
        # one, this pass's for an allowed one — and `tools` checks it again against the tab as it
        # is when the call really runs (DEC-112). A sibling edit_workflow in the same batch, or a
        # grant remembered from the last turn, can no longer change what the approval covered.
        _fps = state.get("approved_run_fps") or {}
        for tc in last_ai.tool_calls:
            v = verdicts.get(tc["id"])
            if v and v.get("action") == "execute":
                fp = _fps.get(tc["id"]) if v.get("authorized") else run_fps.get(tc["id"])
                if fp:
                    v["run_fp"] = fp
        return Command(
            update={"messages": [last_ai], "batch_verdicts": verdicts,
                    "approved_call_ids": [], "approved_run_fps": {}, "approved_demo_plans": {}},
            goto="tools",
        )

    # ── await_approval node ───────────────────────────────────────────────────

    async def await_approval(
        state: AgentState, config: RunnableConfig
    ) -> Command[Literal["gate", "tools"]]:
        pending = state.get("pending_approval") or {}
        segments.current(config)

        # interrupt() MUST be the first operation — pauses here until user resumes
        approval_response: dict = interrupt(pending)

        approved: bool = bool(approval_response.get("approved", False))
        confirmed_params: dict = dict(approval_response.get("confirmed_params") or {})
        response_approval_id: str = approval_response.get("approval_id", "")
        expected_approval_id: str = pending.get("approval_id", "")

        # Shared by all rejection paths and the approve path: locate the gated call.
        # Every rejection hands `tools` a verdict for the whole batch (gated call
        # → specific code, siblings → BATCH_ABORTED); `tools` writes the messages
        # and loops through compact to reason, so the LLM reacts in-turn on a
        # properly-paired tool result (no END + next-turn heal).
        tc_id: str = pending.get("tc_id", "")
        last_ai = next(
            (m for m in reversed(state.get("messages") or []) if isinstance(m, AIMessage)),
            None,
        )

        # Require exact approval_id match (missing or wrong both rejected)
        if not response_approval_id or response_approval_id != expected_approval_id:
            return Command(
                update={
                    "batch_verdicts": _reject_batch_verdicts(
                        last_ai, tc_id, error_code="APPROVAL_EXPIRED",
                        message=("The approval does not match this operation or has expired; "
                                 "issue the operation again.")),
                    "pending_approval": None, "approved_call_ids": [],
                },
                goto="tools",
            )

        # Check expiry
        expires_at_str: str = pending.get("expires_at", "")
        if expires_at_str:
            try:
                expires_at = datetime.fromisoformat(expires_at_str)
                if datetime.now(timezone.utc) > expires_at:
                    return Command(
                        update={
                            "batch_verdicts": _reject_batch_verdicts(
                                last_ai, tc_id, error_code="APPROVAL_EXPIRED",
                                message=("The approval window (24 hours) has expired; "
                                         "issue the operation again.")),
                            "pending_approval": None, "approved_call_ids": [],
                        },
                        goto="tools",
                    )
            except ValueError:
                pass

        thread_id = config.get("configurable", {}).get("thread_id", "")
        if not approved:
            denied_ids = list(state.get("denied_approval_ids") or [])
            denied_approval_id = pending.get("approval_id") or expected_approval_id
            if denied_approval_id and denied_approval_id not in denied_ids:
                denied_ids.append(denied_approval_id)
            return Command(
                update={
                    "batch_verdicts": _reject_batch_verdicts(
                        last_ai, tc_id, error_code="APPROVAL_REJECTED",
                        message=approval_response.get("reason") or "The user rejected this operation."),
                    "pending_approval": None, "approved_call_ids": [],
                    "denied_approval_ids": denied_ids,
                },
                goto="tools",
            )

        # Approved. Patch the approved call's args with the user's confirmed
        # edits, authorize it for execution this turn, and loop back to gate.
        gated_tc = None
        if last_ai and last_ai.tool_calls:
            gated_tc = next((tc for tc in last_ai.tool_calls if tc["id"] == tc_id), None)

        if (gated_tc and gated_tc["name"] == "terminal"
                and (gated_tc.get("args") or {}).get("action") == "write"
                and (pending.get("demo_sandbox_plan") is not None
                     or await asyncio.to_thread(goal_mode.is_demo, thread_id) is not False)):
            displayed = pending.get("params") or {}
            original_args = dict(gated_tc["args"])
            if original_args != displayed or _merge_confirmed_params(confirmed_params, original_args) != displayed:
                return Command(
                    update={
                        "batch_verdicts": _reject_batch_verdicts(
                            last_ai, tc_id, error_code="APPROVAL_EXPIRED",
                            message="The terminal input changed after it was shown for approval; issue it again."),
                        "pending_approval": None, "approved_call_ids": [],
                    },
                    goto="tools",
                )

        if gated_tc and gated_tc["name"] == "register_toolpack":
            from topdown_agent.agent.tools.toolpack_check import approval_args_match

            original_args = dict(gated_tc.get("args") or {})
            merged_args = _merge_confirmed_params(confirmed_params, original_args)
            if not approval_args_match(pending, original_args, merged_args):
                return Command(
                    update={
                        "batch_verdicts": _reject_batch_verdicts(
                            last_ai, tc_id, error_code="APPROVAL_EXPIRED",
                            message=("The tool pack operation changed after it was shown for "
                                     "approval; issue the operation again.")),
                        "pending_approval": None, "approved_call_ids": [],
                    },
                    goto="tools",
                )

        update: dict = {"pending_approval": None}
        if gated_tc is not None and last_ai is not None:
            merged = _merge_confirmed_params(confirmed_params, dict(gated_tc["args"]))
            update["messages"] = [_patch_tool_call_args(last_ai, tc_id, merged)]

        approved_ids = list(state.get("approved_call_ids") or [])
        if tc_id and tc_id not in approved_ids:
            approved_ids.append(tc_id)
        update["approved_call_ids"] = approved_ids
        if tc_id and pending.get("demo_sandbox_plan") is not None:
            update["approved_demo_plans"] = {**(state.get("approved_demo_plans") or {}),
                                               tc_id: pending["demo_sandbox_plan"]}
        if tc_id and pending.get("run_fp"):
            update["approved_run_fps"] = {**(state.get("approved_run_fps") or {}),
                                          tc_id: pending["run_fp"]}

        # Standing grant. The category is now the *granularity* of what was
        # approved (M8 §4.1): "tool:<tool>" / "op:<tool>.<op>" / a bash rule's
        # prefix "bash:<rule_id>:<prefix>" / "path:<abs>". Approving one bash
        # command no longer opens the whole tool for the rest of the thread.
        # `remember: False` in the response is the card's「只这一次」button —
        # absent (every client today) keeps the standing grant.
        cat = pending.get("category")
        approved_cats = list(state.get("approved_categories") or [])
        elevated = list(state.get("elevated_paths") or [])
        remember = approval_response.get("remember", True)
        if remember and cat and cat not in approved_cats:
            approved_cats.append(cat)
        if cat and (cat.startswith("path:") or cat.startswith("fs_elevation:")):
            p = cat.split(":", 1)[1]
            if p and p not in elevated:
                elevated.append(p)
        update["approved_categories"] = approved_cats
        update["elevated_paths"] = elevated

        return Command(update=update, goto="gate")

    # ── tools node (custom executor) ──────────────────────────────────────────

    async def tools_node(
        state: AgentState, config: RunnableConfig
    ) -> Command[Literal["compact", "finalize"]]:
        """Execute the batch the gate cleared, answering EVERY tool_call.

        The batch is cut into segments by :func:`_segment_tool_calls` — a run
        of consecutive read-only calls runs concurrently, every mutating call
        runs alone — and results are written back by index, so the order the
        model sees is always the order it asked for (M2 §2).
        """
        config = {**config, "configurable": {
            **(config.get("configurable") or {}),
            "__user_turn_start_time_ms__": state.get("user_turn_start_ms"),
        }}
        messages = list(state.get("messages") or [])
        last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)

        if last_ai is None or not last_ai.tool_calls:
            return Command(goto="compact")

        seg = segments.current(config)
        req_id = retry_ledger.resolve_request_id(state, seg=seg)
        ledger = retry_ledger.ensure_ledger(state.get("tool_failures"), req_id)
        calls = list(last_ai.tool_calls)
        # One slot per tool_call, filled by index — never appended to — so a
        # concurrent segment cannot reorder the batch.
        results: list[ToolMessage | None] = [None] * len(calls)
        submitted_by_index: dict[int, list[str]] = {}
        plan_by_index: dict[int, list] = {}

        # One verdict per call, written by gate / await_approval (M2 §3.2).
        verdicts: dict = dict(state.get("batch_verdicts") or {})
        runnable: list[int] = []
        user_approved: set[int] = set()
        lost: list[str] = []
        for i, tc in enumerate(calls):
            verdict = verdicts.get(tc["id"]) or {}
            action = verdict.get("action")
            if action == "answer":
                results[i] = _envelope_message(tc, verdict.get("envelope") or {})
                continue
            if action != "execute":
                # `batch_verdicts` is deliberately not checkpointed, so a process
                # restart between gate and tools lands here. Executing on a
                # missing verdict would run calls the user had just rejected;
                # answering the batch costs one model round-trip and nothing else.
                lost.append(tc["id"])
                results[i] = _envelope_message(tc, error_envelope(
                    "BATCH_ABORTED", "The permission verdict was lost when this run resumed, so the batch was not run.",
                    "Issue the calls again."))
                continue
            plan_disabled = tc["name"] == "update_plan" and not state.get("plan_tool_enabled")
            if tc["name"] not in tool_map or plan_disabled:
                results[i] = _envelope_message(tc, error_envelope(
                    "TOOL_NOT_FOUND", f"Unknown tool: {tc['name']}", "Call one of the tools you were given."))
                continue
            if verdict.get("authorized"):
                user_approved.add(i)
            runnable.append(i)
        if lost:
            _log.warning(
                "tools node reached with no verdict for %d/%d call(s) (%s); the "
                "batch was answered as aborted instead of executed",
                len(lost), len(calls), ", ".join(lost),
            )

        # Resolved once, up here rather than next to L0 where it used to live:
        # a PreToolUse hook has to be told the directory it will run in, and
        # that answer must not be raced for by the concurrent segment below.
        thread_id = str((config.get("configurable") or {}).get("thread_id") or "")
        workspace_root, missing_demo_ws = await resolve_tools_workspace(adapter, thread_id)
        if missing_demo_ws:
            for i in runnable:
                results[i] = _envelope_message(calls[i], workspace_not_selected_envelope())
            runnable = []
        hook_base = GateContext(
            event="", thread_id=thread_id,
            session_id=str(state.get("session_id") or ""),
            cwd=workspace_root,
            permission_mode=state.get("approval_mode") or "auto",
        )

        async def _run_one(i: int) -> None:
            """Execute call *i* and write its result into ``results[i]``.

            Never raises except on cancellation: every tool failure becomes a
            RUNTIME_ERROR envelope, so one call blowing up inside a concurrent
            segment cannot take its siblings' results with it.
            """
            tc = calls[i]
            args = dict(tc["args"])
            if thread_id:
                identity = await asyncio.to_thread(goal_mode.is_demo, thread_id)
                needs_plan = (tc["name"] == "bash" or
                              (tc["name"] == "terminal" and args.get("action") in {"open", "write"}))
                plan = (verdicts.get(tc["id"]) or {}).get("demo_sandbox_plan")
                human_approved = (verdicts.get(tc["id"]) or {}).get("authorized") is True
                if not human_approved and (identity is None or (identity and needs_plan and not isinstance(plan, dict))):
                    results[i] = _envelope_message(tc, error_envelope(
                        "APPROVAL_EXPIRED", "The session identity or approved sandbox plan is unavailable.",
                        _NEXT_REAPPROVE))
                    return
            # The run the user approved (or the grant covered) is the one on the tab NOW, or it
            # does not run: re-read, re-fingerprint, compare (DEC-112). Fails closed.
            _expect_fp = (verdicts.get(tc["id"]) or {}).get("run_fp")
            if _expect_fp:
                try:
                    _now_fp = await run_core_fingerprints(adapter, thread_id, dict(tc["args"]))
                except Exception:  # noqa: BLE001
                    _log.exception("approval recheck failed for %s", tc["name"])
                    _now_fp = None
                if _now_fp != _expect_fp:
                    # one tab off in a multi-tab start: the whole batch is refused, the tab named
                    _changed = stale_tabs(_expect_fp, _now_fp)
                    results[i] = _envelope_message(tc, error_envelope(
                        "APPROVAL_STALE", stale_message(_changed if len(_expect_fp) > 1 else None),
                        _NEXT_REAPPROVE, data={"stale_tabs": _changed}))
                    return
            # Inject elevated_paths only when the tool declares that parameter.
            if approval_tiers.should_inject_elevated_paths(tool_map[tc["name"]]):
                args["elevated_paths"] = state.get("elevated_paths") or []
            # `task` judges its sub-agent's calls with the parent's own grants
            # and never widens them (M2 §4.2), so the permission-relevant slice
            # of state rides in with the call. Not in the tool's JSON schema:
            # it is not the model's to set.
            if tc["name"] == "task":
                args["parent_permissions"] = {
                    "approved_categories": state.get("approved_categories") or [],
                    "elevated_paths": state.get("elevated_paths") or [],
                }

            # ── user hooks: PreToolUse ──────────────────────────────────
            # The hook is shown the model's own arguments, not `args`: the
            # injected fields below (elevated paths, the parent's grants) are
            # this process's business and handing them to an external script
            # would be leaking the permission state to it.
            tool_ctx = replace(
                hook_base, event=hooks.PRE_TOOL_USE, tool_name=tc["name"],
                tool_input=dict(tc["args"]), tool_use_id=tc["id"],
            )
            pre = await hooks.dispatch_gate(hooks.PRE_TOOL_USE, tool_ctx)
            if pre.block:
                # One call, one result — even when the result is a refusal. The
                # siblings in this batch run and are answered as usual; a
                # refusal that returned early without writing results[i] is what
                # leaves the AIMessage holding a tool_call nobody answered, and
                # the main provider 400s the whole thread on the next turn.
                results[i] = _envelope_message(tc, error_envelope(
                    "HOOK_BLOCKED", f"An extension check configured by the user refused this call: {pre.reason}",
                    _NEXT_DECLINED))
                return

            fp_token = EXPECTED_RUN_FPS.set(_expect_fp or None)
            from topdown_agent.service.sandbox import DEMO_CONFINED_EXECUTION, HUMAN_APPROVED_EXECUTION

            verdict = verdicts.get(tc["id"]) or {}
            plan = verdict.get("demo_sandbox_plan")
            demo_sandbox_token = DEMO_CONFINED_EXECUTION.set(plan) if plan is not None else None
            human_token = HUMAN_APPROVED_EXECUTION.set(verdict.get("authorized") is True)
            _tool_t0, _tool_wall = time.perf_counter(), time.time()
            try:
                tool_config: RunnableConfig = {**config, "configurable": {
                    **config["configurable"], "request_id": seg.request_id,
                    "segment_id": seg.run_id, "tool_call_id": tc["id"],
                }}
                result_str: str = await tool_map[tc["name"]].ainvoke(args, tool_config)
            except Exception as exc:  # noqa: BLE001 - isolation point: a tool's failure is answered, not raised
                result_str = exception_to_error(exc, tc["name"], args)
            finally:
                HUMAN_APPROVED_EXECUTION.reset(human_token)
                if demo_sandbox_token is not None:
                    DEMO_CONFINED_EXECUTION.reset(demo_sandbox_token)
                EXPECTED_RUN_FPS.reset(fp_token)
                _tool_timing = _timing_record(_tool_wall, _tool_t0)

            try:
                parsed = json.loads(result_str)
            except Exception:
                parsed = {}
            if parsed.get("ok") and parsed.get("kind") == "submission" and parsed.get("job_ref"):
                submitted_by_index[i] = _submitted_job_ids(parsed)
            # `update_plan` returns the new step list; putting it in state is
            # the executor's job so the tool can stay a pure function of its arguments.
            if parsed.get("ok") and parsed.get("kind") == "plan":
                plan_by_index[i] = list((parsed.get("data") or {}).get("plan") or [])
                _same = plan_unchanged_reply(state.get("plan"), plan_by_index[i],
                                             str((parsed.get("data") or {}).get("note") or ""))
                if _same is not None:
                    result_str = _same
            # ── user hooks: PostToolUse ─────────────────────────────────
            # The call has already happened, so a block here cannot undo it and
            # is not described as undoing it: all it does is attach the reason
            # to the result the model reads next.
            post = await hooks.dispatch_gate(
                hooks.POST_TOOL_USE,
                replace(tool_ctx, event=hooks.POST_TOOL_USE, tool_response=result_str),
            )
            if post.block:
                result_str = _attach_hook_note(result_str, post.reason)
            if verdict.get("authorized") is True:
                result_str = _attach_user_approval(result_str)

            results[i] = ToolMessage(
                content=result_str, tool_call_id=tc["id"], name=tc["name"],
                response_metadata={"timing": _tool_timing},
            )

        semaphore = asyncio.Semaphore(PARALLEL_READ_MAX)

        async def _run_guarded(i: int) -> None:
            async with semaphore:
                await _run_one(i)

        async def _run_sequential(indices: list[int]) -> None:
            for idx in indices:
                await _run_guarded(idx)

        in_flight: list[asyncio.Task] = []
        cancelled = False
        with thread_stop.run_scope(thread_id):
            try:
                for segment in _segment_tool_calls(calls, runnable):
                    if ((thread_id and await thread_stop.is_stopped(thread_id))
                            or thread_stop.current_event_set()):
                        cancelled = True
                        break
                    launch: list[int] = []
                    for i in segment:
                        tc = calls[i]
                        if i not in user_approved and (
                            esc_env := retry_ledger.maybe_pre_escalate_call(
                                ledger, tc["name"], tc.get("args"),
                            )
                        ) is not None:
                            results[i] = _envelope_message(tc, esc_env)
                            continue
                        launch.append(i)
                    if not launch:
                        continue
                    # Run load_skill calls sequentially in call order so the per-segment cap
                    # assigns slots deterministically while other calls keep running concurrently.
                    skill_calls = [i for i in launch if calls[i]["name"] == "load_skill"]
                    other_calls = [i for i in launch if calls[i]["name"] != "load_skill"]
                    in_flight = [asyncio.create_task(_run_guarded(i)) for i in other_calls]
                    if skill_calls:
                        in_flight.append(asyncio.create_task(_run_sequential(skill_calls)))
                    await thread_stop.await_abortable(thread_id, asyncio.gather(*in_flight))
                    in_flight = []
            except (asyncio.CancelledError, thread_stop.RunStoppedByUser):
                # The user clicked Stop. Absorbing the cancellation costs us the
                # "this run was cancelled" bookkeeping; NOT absorbing it costs the
                # thread a checkpoint whose AIMessage has tool_calls nobody ever
                # answered — which the main provider rejects with a 400 on the very
                # next turn (m1-a §5). Answer the batch, then END so the model is
                # not called again after the user asked to stop (M2 §3.3, P1).
                cancelled = True
                for task in in_flight:
                    task.cancel()
                if in_flight:
                    try:
                        await asyncio.wait(in_flight, timeout=0.5)
                    except BaseException:
                        pass
        if cancelled:
            _log.warning(
                "tools node cancelled mid-batch; answering %d unfinished call(s) "
                "with CANCELLED so the history stays well-formed",
                sum(1 for r in results if r is None),
            )
            for i, tc in enumerate(calls):
                if results[i] is None:
                    results[i] = _envelope_message(tc, error_envelope(
                        "CANCELLED", "The user interrupted this operation; the call did not finish.", _NEXT_STOPPED))

        tool_messages = [with_status(m) for m in results if m is not None]
        ledger, tool_messages = retry_ledger.record_batch(
            ledger, request_id=req_id, calls=calls, messages=tool_messages,
        )
        await _finish_tool_batch(
            seg, calls, tool_messages, workspace_root, submitted_by_index, tool_failures=ledger,
        )
        # Full replacement, so the last plan written in call order is the plan.
        # Two `update_plan` calls in one batch is a model bug, not a merge
        # problem — and they cannot even run concurrently, since the tool is
        # not read-only and the gate gives each its own segment.
        plan_update = {"plan": plan_by_index[max(plan_by_index)]} if plan_by_index else {}
        loaded = state.get("loaded_capabilities") or {}
        if any(tc.get("name") == "load_skill" for tc in calls):
            loaded = await asyncio.to_thread(capabilities.capture, calls, tool_messages, loaded)
        capability_update = {"loaded_capabilities": loaded} if loaded else {}
        user_stopped = bool(
            thread_id
            and (await thread_stop.is_stopped(thread_id)
                 or thread_stop.current_event_set())
        )
        if cancelled or user_stopped:
            # Skip L0: it does disk I/O on a task that is being torn down.
            seg.exit_hint = SegmentOutcome(SegmentExit.STOPPED, ExitCode.USER_STOP)
            return Command(
                update={"messages": tool_messages, "tool_failures": ledger, **plan_update, **capability_update},
                goto="finalize",
            )

        # L0 — spill oversized tool results to disk + handle (Spec A §3).
        if workspace_root:
            # L0 does blocking disk I/O (mkdir + write_text); offload off the
            # event loop so langgraph dev's blockbuster doesn't trip.
            tool_messages = await asyncio.to_thread(
                _apply_l0_to_tool_messages,
                tool_messages, workspace_root=workspace_root, thread_id=thread_id,
                already_inlined=_turn_inlined_chars(messages),
                tool_calls=calls,
            )

        # A goal turn that keeps calling tools without starting a run escapes the
        # goal's per-turn stall brake: reason's guard closes it (TURN_ROUND_LIMIT).
        goto = "compact"
        return Command(
            update={"messages": tool_messages, "tool_failures": ledger, **plan_update, **capability_update},
            goto=goto,
        )

    # ── Build graph ───────────────────────────────────────────────────────────

    # compact node — the self-built multi-level ladder (Spec A §7) that replaces
    # the langmem SummarizationNode. It writes state.llm_input_messages (the
    # LLM-ready view) and state.context.running_summary (six-section dict)
    # without ever mutating state.messages (the authoritative replayable
    # history). bg_model (= annotate_model or model) is the cheap summary
    # channel Spec §5.3 calls for; rescue_hook (B-3) is a no-op by default.
    compact_node = _make_compact_node(
        summary_model=bg_model, adapter=adapter, rescue_hook=rescue_hook,
        tool_tokens=_compaction.tool_schema_tokens(tools),
    )

    base_heal = make_heal_node()

    async def heal_with_request(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        res = dict(await base_heal(state))
        seg = segments.current(config)
        res["request_id"] = seg.request_id
        if res.get("messages"):
            await _record_explicit_skills(res["messages"], config, seg.run_id)
        return res

    graph = StateGraph(AgentState)
    graph.add_node("heal_messages", heal_with_request)
    graph.add_node("compact", compact_node)
    graph.add_node("reason", reason)
    graph.add_node("gate", gate)
    graph.add_node("await_approval", await_approval)
    graph.add_node("tools", tools_node)
    if model is None and annotate_model is None:
        async def finalize_node(
            state: AgentState, config: RunnableConfig
        ) -> Command[Literal["compact", "__end__"]]:
            node = finalize.make_finalize_node(
                adapter=adapter,
                bg_model=_live_aux_model(),
                title_model=_live_aux_model(thinking_off=True),
            )
            return await node(state, config)
    else:
        finalize_node = finalize.make_finalize_node(adapter=adapter, bg_model=bg_model, title_model=annotate_model)
    graph.add_node("finalize", finalize_node)

    # heal_messages repairs orphan tool-pairs; compact then runs the L1/L2
    # ladder and refreshes state.llm_input_messages (+ running summary) before
    # the prompt is built.
    graph.add_edge(START, "heal_messages")
    graph.add_edge("heal_messages", "compact")
    graph.add_edge("compact", "reason")
    # `tools` routes itself: compact normally, `finalize` when the user cancelled
    # mid-batch. It cannot be a static edge — a static edge fires whatever the
    # node's Command says, so `goto="finalize"` would still have run compact and then
    # reason, calling the model again right after the user clicked Stop.
    # Every route into reason goes through compact — including the ones where
    # gate or await_approval answers a tool call itself (rejected, pre-denied,
    # duplicate, validation error). Those used to go straight to reason with the
    # view compact built BEFORE the model's own tool call, so the model was
    # prompted as if its last turn had never happened: 7 of 168 entries into
    # reason in production, twice behind the "rejected approval keeps
    # re-prompting" loop. It also makes the view safe to leave unpersisted.

    return graph
