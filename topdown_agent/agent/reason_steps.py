"""Single-responsibility steps extracted from the agent graph's reason node."""
from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, replace
from email.utils import parsedate_to_datetime
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import merge_configs
from langgraph.types import Command

from topdown_agent.agent import closing_report, continuation, goal_controller, hooks, run_wake, thread_stop
from topdown_agent.agent import compaction as _compaction
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.canvas_summary import window_hint_from_messages
from topdown_agent.agent.hooks import GateContext, HookContext
from topdown_agent.agent.prompts import _build_cards_index_block, build_prompt_messages
from topdown_agent.agent.reason_failure import failure_log_reason
from topdown_agent.agent.request_scope import Segment, cached_skill_index, segments
from topdown_agent.agent.request_state import ExitCode, SegmentExit, SegmentKind
from topdown_agent.agent.state import AgentState
from topdown_agent.agent.stream_watch import StreamWatch
from topdown_agent.agent.tools import StableStructuredTool
from topdown_agent.agent.tools.artifact_ops import note_turn_start
from topdown_agent.agent.turn_block import is_platform_context
from topdown_agent.agent.ui_lang import ui_lang_from_config
from topdown_agent.config import settings as app_settings
from topdown_agent.models.errors import ModelCallError, classify, is_strict_schema_too_complex
from topdown_agent.models.factory import get_model, has_strict_tools, model_record
from topdown_agent.models.secrets import SecretError
from topdown_agent.obs.segment_row import SegmentOutcome
from topdown_agent.obs.usage import read_usage
from topdown_agent.workspace import WorkspaceNotSelectedError

_log = logging.getLogger(__name__)

_LIMIT_CODES = {
    goal_mode.CAP_TURN_CALLS: ExitCode.GOAL_TURN_CALLS, goal_mode.CAP_TOKENS: ExitCode.GOAL_TOKENS,
    goal_mode.CAP_ROUNDS: ExitCode.TURN_ROUND_LIMIT, goal_mode.CAP_GOAL_REPEAT: ExitCode.GOAL_REPEAT,
    ExitCode.STEP_BUDGET: ExitCode.STEP_BUDGET,
}


@dataclass(frozen=True)
class ModelBindings:
    """Graph-scoped model and tool bindings used during reasoning."""

    model: BaseChatModel | None
    tools: list[StableStructuredTool]
    tool_map: dict[str, StableStructuredTool]
    bound_model: Any


@dataclass(frozen=True)
class SegCtx:
    """Segment and request context derived from graph state and config."""

    thread_id: str
    approval_mode: str
    messages: list[BaseMessage]
    window_hint: dict[str, Any] | None
    is_new_user_turn: bool
    clear_denied: dict[str, Any]
    goal: dict[str, Any] | None
    ordinary: bool
    lang: str
    context_all: dict[str, Any]
    session_id: str
    pending_approval: Any
    plan: Any
    plan_tool_enabled: bool = False
    demo_mode: bool = False


@dataclass(frozen=True)
class ContextBlocks:
    """Read-only workspace, lineage, and tool status context blocks."""

    tree_yaml: str
    recent_ops_block: str
    failures_block: str
    listed: list[str]
    background_jobs_block: str
    canvas_summary: str
    workspace_root: str | None
    data_roots: list[str]
    project_memory_index: str | None
    unavailable_block: str
    hook_cwd: str


@dataclass(frozen=True)
class Brake:
    """Goal or ordinary-thread brake decision for the current step."""

    level: str
    kind: str
    detail: Any
    closing: str | None


@dataclass(frozen=True)
class HookOutcome:
    """Result of evaluating turn-level user hooks and preparing hook context."""

    blocked_command: Command | None
    gate_base: GateContext
    hook_ctx: HookContext
    ctx_all: dict[str, Any]
    ctx_update: dict[str, Any]
    injected_blocks: tuple[str, ...]


@dataclass(frozen=True)
class ModelSelection:
    """Resolved model binding, effective model id, and fallback notices."""

    model: Any
    effective_model_id: str
    notices: list[AIMessage]
    closing: str | None


def halt_for_user_stop(
    config: RunnableConfig, *, update: dict[str, Any] | None = None,
) -> Command[Literal["finalize"]]:
    """Close the current segment after a user stop."""
    segments.current(config).exit_hint = thread_stop.stopped_outcome(segments.current(config).thread_id)
    return Command(update=update if update is not None else {}, goto="finalize")


def _halt_with_ctx(ctx: SegCtx, hook_outcome: HookOutcome) -> Command[Literal["finalize"]]:
    return halt_for_user_stop(hook_outcome.hook_ctx.config, update={**hook_outcome.ctx_update, **ctx.clear_denied})


def _segment_request_update(config: RunnableConfig | None, thread_id: str) -> dict[str, str]:
    run_id = str((config or {}).get("run_id") or "")
    seg = segments.find(run_id) or (segments.for_thread(thread_id) if thread_id else None)
    return {"request_id": seg.request_id} if seg is not None and seg.request_id else {}


def _reason_command(
    messages: list[BaseMessage],
    ctx: SegCtx,
    ctx_part: dict[str, Any],
    goto: str,
    config: RunnableConfig | None = None,
) -> Command[Literal["gate", "finalize"]]:
    return Command(
        update={"messages": messages, **ctx_part, **ctx.clear_denied, **_segment_request_update(config, ctx.thread_id)},
        goto=goto,
    )


async def segment_view(
    state: AgentState, config: RunnableConfig, *, adapter: AgentAdapter | None = None
) -> SegCtx:
    """Build the immutable segment view from state and config.

    Side effects (preserved in original order):
    - Calls ``adapter.set_window_hint(thread_id, window_hint)`` when an adapter is provided.
    - Calls ``note_turn_start(configurable)`` when ``is_new_user_turn`` is True.
    """
    cfg = (config or {}).get("configurable") or {}
    thread_id = str(cfg.get("thread_id") or "")
    approval_mode = state.get("approval_mode") or "auto"
    messages = list(state.get("messages") or [])
    window_hint = window_hint_from_messages(messages)
    if adapter is not None:
        adapter.set_window_hint(thread_id, window_hint)

    # Clear per-turn denial memory only on the opening call of a user segment.
    seg = segments.current(config)
    is_new_user_turn = (seg.kind == SegmentKind.USER and seg.counters.llm_calls == 0
                        and bool(messages) and isinstance(messages[-1], HumanMessage))
    clear_denied: dict[str, Any] = {"denied_approval_ids": []} if is_new_user_turn else {}
    if is_new_user_turn:
        clear_denied["user_turn_start_ms"] = note_turn_start(cfg)
        clear_denied["pending_approval"] = None
    if not isinstance(plan_tool_enabled := state.get("plan_tool_enabled"), bool):
        plan_tool_enabled = clear_denied["plan_tool_enabled"] = await asyncio.to_thread(
            app_settings.plan_tool_enabled)
    if not isinstance(demo_mode := state.get("demo_mode"), bool):
        resolved = await asyncio.to_thread(goal_mode.is_demo, thread_id) if thread_id else False
        demo_mode = resolved is not False
        if thread_id and isinstance(resolved, bool):
            clear_denied["demo_mode"] = resolved

    goal = await asyncio.to_thread(goal_mode.load, thread_id) if thread_id else None
    ordinary = bool(thread_id) and goal is None and bool(continuation.origin(messages)[0])
    return SegCtx(
        thread_id=thread_id, approval_mode=approval_mode, messages=messages, window_hint=window_hint,
        is_new_user_turn=is_new_user_turn, clear_denied=clear_denied, goal=goal, ordinary=ordinary,
        lang=continuation.language(config, messages), context_all=dict(state.get("context") or {}),
        session_id=str(state.get("session_id") or ""), pending_approval=state.get("pending_approval"),
        plan=state.get("plan"), plan_tool_enabled=plan_tool_enabled, demo_mode=demo_mode,
    )


async def resolve_workspace_data_roots(adapter: AgentAdapter, thread_id: str) -> tuple[str | None, list[str]]:
    """The thread's workspace root and the data directories the user added outside it."""
    try:
        ws = await adapter.get_workspace_for_thread(thread_id)
        if ws is not None:
            resolver = getattr(adapter, "_resolver", None)
            return str(ws.root), await resolver.data_roots(thread_id) if resolver is not None else []
        if getattr(adapter, "_workspace_root", None):
            return str(adapter._workspace_root), []
    except (WorkspaceNotSelectedError, OSError, sqlite3.Error):
        return None, []
    return None, []


async def _read_project_memory_index(workspace_root: str | None, *, job_store: Any = None) -> str | None:
    if not workspace_root:
        return None
    from topdown_agent.runtime.memory import evidence, store

    try:
        invalid = await evidence.invalid_names_for_workspace(workspace_root, job_store=job_store)
    except (OSError, sqlite3.Error):
        invalid = frozenset()
    try:
        idx = await asyncio.to_thread(store.read_index, workspace_root, invalid_names=invalid)
    except (OSError, OverflowError):  # Directory scans and metadata parsing are best-effort.
        return None
    if idx:
        return (
            f"## 项目记忆索引（当前 workspace，{store.STALE_NOTICE}）\n\n"
            "下面是本项目跨会话累积的记忆条目。需要某条详情时，"
            "调用 `memory(op='view', scope='workspace', name='<文件名>')`。\n\n"
            f"{idx}"
        )
    return None


async def _read_unavailable_block(adapter: AgentAdapter, workspace_root: str | None) -> str:
    from topdown_agent.service import registry, tool_status

    try:
        view = await asyncio.to_thread(registry.view, workspace_root)
        return await asyncio.to_thread(tool_status.build_unavailable_block, view, getattr(adapter, "_svc", None))
    except (OSError, RuntimeError, TypeError, ValueError):
        return ""


async def gather_context_blocks(adapter: AgentAdapter, ctx: SegCtx) -> ContextBlocks:
    """Collect read-only lineage, workspace, memory, and unavailable-tool blocks."""
    from topdown_agent.agent import graph as _graph

    selected_node_id = _graph._parse_selected_node_id(ctx.messages)
    tree_yaml = await adapter.build_tree_context_cached(ctx.thread_id, selected_node_id=selected_node_id)
    recent_ops_block = await adapter.build_recent_user_ops_block(ctx.thread_id)
    disclosed = set(ctx.context_all.get("disclosed_interruptions") or [])
    failures_block = await adapter.build_unresolved_failures_block(ctx.thread_id, disclosed=disclosed)
    raw_listed = getattr(adapter, "_listed_interruptions", None) or {}
    listed = list(raw_listed.get(ctx.thread_id) or []) if isinstance(raw_listed, dict) else []
    background_jobs_block = await adapter.build_background_jobs_block(ctx.thread_id)
    canvas_summary = await adapter.build_canvas_summary(ctx.thread_id, hint=ctx.window_hint)
    workspace_root, data_roots = await resolve_workspace_data_roots(adapter, ctx.thread_id)
    jm = getattr(adapter, "_jm", None)
    project_memory_index = await _read_project_memory_index(workspace_root, job_store=getattr(jm, "_store", None))
    unavailable_block = await _read_unavailable_block(adapter, workspace_root)
    hook_cwd = workspace_root or str(getattr(adapter, "_workspace_root", "") or "")
    return ContextBlocks(
        tree_yaml=tree_yaml, recent_ops_block=recent_ops_block, failures_block=failures_block, listed=listed,
        background_jobs_block=background_jobs_block, canvas_summary=canvas_summary, workspace_root=workspace_root,
        data_roots=data_roots, project_memory_index=project_memory_index,
        unavailable_block=unavailable_block, hook_cwd=hook_cwd,
    )


async def ensure_goal_from_config(ctx: SegCtx, config: RunnableConfig) -> SegCtx:
    """Create a goal from configurable.goal_objective (idempotent by origin) and refresh ``SegCtx``."""
    cfg = (config or {}).get("configurable") or {}
    wanted = cfg.get("goal_objective")
    if not (ctx.thread_id and isinstance(wanted, str) and wanted.strip()):
        return ctx
    origin = next(
        (
            m.id
            for m in reversed(ctx.messages)
            if isinstance(m, HumanMessage)
            and m.id
            and not goal_mode.is_notice(m)
            and not run_wake.is_notice(m)
            and not continuation.is_notice(m)
            and not is_platform_context(m)
            and "skill_invocation" not in (m.additional_kwargs or {})
        ),
        None,
    )
    if not origin:
        return ctx
    goal_cfg = {"configurable": {k: cfg[k] for k in ("ui_lang", "model_id") if cfg.get(k)}}
    made = await asyncio.to_thread(goal_mode.from_run, ctx.thread_id, wanted, str(origin), goal_cfg)
    if made is None:
        return ctx
    goal = await asyncio.to_thread(goal_mode.load, ctx.thread_id)
    ordinary = bool(ctx.thread_id) and goal is None and bool(continuation.origin(ctx.messages)[0])
    return replace(ctx, goal=goal, ordinary=ordinary)


def _step_budget_brake(config: RunnableConfig) -> Brake | None:
    start_step = segments.current(config).start_step
    step = config.get("metadata", {}).get("langgraph_step")
    if start_step is not None and isinstance(step, int) and step - start_step >= config["recursion_limit"] - 10:
        return Brake(level="hard", kind=ExitCode.STEP_BUDGET, detail=None, closing=ExitCode.STEP_BUDGET)
    return None


async def compute_brake(ctx: SegCtx, config: RunnableConfig, *, workspace_root: str | None = None) -> Brake | None:
    """Compute any goal or ordinary-thread brake using live intra-turn segment counters."""
    if (step_brake := _step_budget_brake(config)) is not None:
        return step_brake
    messages, goal = ctx.messages, ctx.goal
    _ = workspace_root
    is_active_goal = bool(goal and goal.get("status") == goal_mode.ACTIVE)
    cap = goal_mode.repeat_brake(messages)
    if is_active_goal:
        assert goal is not None
        cnt = segments.current(config).counters
        live_tok = max(0, cnt.input_tokens - min(cnt.cache_read_tokens, cnt.input_tokens)) + cnt.output_tokens
        guard = goal_mode.guard(goal, messages, extra_tokens=live_tok)
        if cap is None or (guard and guard[:2] == ("hard", goal_mode.CAP_TOKENS)):
            cap = guard
    if not cap:
        return None
    return Brake(level=cap[0], kind=cap[1], detail=cap[2], closing=cap[1] if cap[0] == "hard" else None)


def _build_blocked_hook_command(out: Any, ctx: SegCtx, ctx_all: dict[str, Any]) -> Command:
    said = f"该请求已被扩展检查拦下：{out.reason}"
    if out.system_message:
        said = f"{said}\n\n{out.system_message}"
    return Command(
        update={"messages": [AIMessage(content=said, response_metadata={"system_generated": True})],
                "context": {**ctx_all, "user_hooks": {}}, **ctx.clear_denied},
        goto="finalize",
    )


async def _dispatch_new_turn_gates(
    ctx: SegCtx, gate_base: GateContext, ctx_all: dict[str, Any], hook_blocks: list[str]
) -> Command | None:
    if not any(isinstance(m, AIMessage) for m in ctx.messages):
        out = await hooks.dispatch_gate(hooks.SESSION_START, replace(gate_base, event=hooks.SESSION_START))
        if out.additional_context:
            hook_blocks.append(out.additional_context)
    out = await hooks.dispatch_gate(hooks.USER_PROMPT_SUBMIT, replace(
        gate_base, event=hooks.USER_PROMPT_SUBMIT, prompt=continuation.origin(ctx.messages)[1]))
    if out.additional_context:
        hook_blocks.append(out.additional_context)
    if out.block:
        return _build_blocked_hook_command(out, ctx, ctx_all)
    return None


async def run_turn_hooks(ctx: SegCtx, blocks: ContextBlocks, *, hook_ctx: HookContext) -> HookOutcome:
    """Consume stored Stop-hook context and dispatch SessionStart/UserPromptSubmit gates."""
    ctx_all = ctx.context_all
    uh: dict[str, Any] = {} if ctx.is_new_user_turn else dict(ctx_all.get("user_hooks") or {})
    uh_dirty = ctx.is_new_user_turn and bool(ctx_all.get("user_hooks"))
    gate_base = GateContext(
        event="", thread_id=ctx.thread_id, session_id=ctx.session_id,
        cwd=blocks.hook_cwd, permission_mode=ctx.approval_mode,
    )
    hook_blocks: list[str] = []
    stop_context = uh.pop("stop_context", None)
    if stop_context:
        uh_dirty = True
        hook_blocks.append(
            f"## 扩展检查的追加说明\n\n本回合结束前，用户配置的扩展检查要求继续处理，理由如下：\n\n{stop_context}"
        )
    blocked_cmd = (await _dispatch_new_turn_gates(ctx, gate_base, ctx_all, hook_blocks)
                   if ctx.is_new_user_turn else None)
    if blocked_cmd is not None:
        segments.current(hook_ctx.config).exit_hint = SegmentOutcome(
            SegmentExit.REPLY_DONE, ExitCode.USER_HOOK_BLOCKED,
        )
    ctx_update = {"context": {**ctx_all, "user_hooks": uh}} if uh_dirty else {}
    return HookOutcome(
        blocked_command=blocked_cmd,
        gate_base=gate_base,
        hook_ctx=hook_ctx,
        ctx_all=ctx_all,
        ctx_update=ctx_update,
        injected_blocks=tuple(hook_blocks),
    )


_WAKE_DIRECTIVES: dict[str, tuple[str, str]] = {
    "samples_confirmed": (
        "## Continue\n\nContinue with the confirmed sample manifest and do not propose it again.",
        "## 继续\n\n用户已确认该样本清单，请按确认清单继续，不要再提议清单。",
    ),
    "progress": (
        "## Progress update\n\nIf you keep waiting, tell the user in one short sentence and end this "
        "turn; do not start a second copy of the run.",
        "## 运行进度\n\n若决定继续等待，请用一句话向用户说明并结束本轮，不要重复提交相同运行；"
        "运行结束时仍会自动汇报。",
    ),
    "continue": (
        "## Continue\n\nAll background jobs for this request have finished. Read the produced outputs and "
        "recorded facts before reporting. If authorized executable steps remain for the request, continue "
        "and complete them; if the request is complete, summarize the results.",
        "## 继续\n\n本请求的后台作业已全部结束。汇报前请先读取产出文件与记录的事实数据；"
        "若请求中仍有已授权且可执行的步骤，请继续完成；若已完成，请汇总结果。",
    ),
    "report": (
        "## Report outcome\n\nRead the produced outputs and recorded facts before reporting. "
        "Report only this task's outcome and do not start new work.",
        "## 汇报结果\n\n汇报前请先读取产出文件与记录的事实数据。只汇报该次任务的最终结果，不要启动新工作。",
    ),
}


def _wake_directive_block(seg: Segment, lang: str) -> str:
    key = seg.event if seg.event in {"samples_confirmed", "progress"} else seg.mode
    en_text, zh_text = _WAKE_DIRECTIVES.get(key, _WAKE_DIRECTIVES["report"])
    return zh_text if str(lang or "").lower().startswith("zh") else en_text


_PRE_COMPACT_MEMORY_REMINDER = (
    "上下文即将压缩；如本会话中有需要长期保留的决定或偏好，请先用 memory 工具写入。"
)


async def assemble_injections(
    ctx: SegCtx, brake: Brake | None, hook_outcome: HookOutcome, *, workspace_root: str | None = None
) -> list[str]:
    """Collect turn-start, continuation, goal, pre-compact memory reminder, brake, and user-hook blocks."""
    injected_blocks = await hooks.gather_injections(hook_outcome.hook_ctx)
    seg = segments.current(hook_outcome.hook_ctx.config)
    if seg.kind == SegmentKind.WAKE and seg.counters.llm_calls == 0:
        injected_blocks.append(_wake_directive_block(seg, ctx.lang))
    if ctx.ordinary and (ctx.context_all.get("running_summary") or ctx.context_all.get("compaction")):
        tp_block = await asyncio.to_thread(
            continuation.toolpack_status_block, ctx.messages, workspace_root, ctx.lang, thread_id=ctx.thread_id
        )
        if tp_block:
            injected_blocks.append(tp_block)
    if ctx.context_all.get("pre_compact_memory_reminder") == "pending":
        injected_blocks.append(_PRE_COMPACT_MEMORY_REMINDER)
    if ctx.goal and ctx.goal.get("status") == goal_mode.ACTIVE:
        injected_blocks.append(goal_mode.prompt_block(ctx.goal))
    elif (ctx.goal and seg.kind == SegmentKind.WAKE and seg.mode == "report"
          and ctx.goal.get("status") in goal_controller.PAUSED_REPORT_STATUSES):
        injected_blocks.append(goal_controller.paused_report_block(ctx.goal))
    if brake is not None and brake.kind == ExitCode.STEP_BUDGET:
        injected_blocks.append(
            "## Closing reply\n\nThe graph step budget is nearly exhausted. Summarize the work completed, "
            "anything unfinished, and the next step. Do not start new work or call tools. "
            + closing_report.AUTO_REGISTERED_NOTE
        )
    elif brake is not None:
        cnt = seg.counters
        live_tok = max(0, cnt.input_tokens - min(cnt.cache_read_tokens, cnt.input_tokens)) + cnt.output_tokens
        injected_blocks.append(
            goal_mode.cap_block(brake.level, brake.kind, brake.detail, ctx.goal or {}, extra_tokens=live_tok)
        )
    injected_blocks.extend(hook_outcome.injected_blocks)
    return injected_blocks


async def build_model_view(
    state: AgentState, ctx: SegCtx, blocks: ContextBlocks, *, injected_blocks: list[str], config: RunnableConfig
) -> list[BaseMessage]:
    """Build the final message list handed to the chat model."""
    llm_msgs = list(state.get("llm_input_messages") or [])
    if not llm_msgs:
        llm_msgs = await asyncio.to_thread(
            _compaction.build_view, ctx.messages, state.get("context"), workspace_root=blocks.workspace_root,
            thread_id=ctx.thread_id,
        )
    llm_msgs = continuation.with_continuation_view(llm_msgs)
    return build_prompt_messages(
        state,
        llm_msgs,
        tree_yaml=blocks.tree_yaml,
        recent_user_ops=blocks.recent_ops_block,
        canvas_summary=blocks.canvas_summary,
        workspace_root=blocks.workspace_root,
        data_roots=blocks.data_roots,
        injected_blocks=injected_blocks,
        project_memory_index=blocks.project_memory_index,
        unresolved_failures=blocks.failures_block,
        background_jobs=blocks.background_jobs_block,
        unavailable_tools=blocks.unavailable_block,
        ui_lang=ui_lang_from_config(config),
        skill_index=cached_skill_index(config, ctx.thread_id, _build_cards_index_block),
        explicit_cache=_explicit_prompt_cache(),
    )


_FRIENDLY_MESSAGES: dict[str, tuple[str, str]] = {
    "connection": (
        "网络连接失败，请检查网络后重试。", "Model connection interrupted. Check your network and try again."),
    "upstream": (
        "模型服务暂时不可用，请稍后重试。", "Model service temporarily unavailable. Please try again later."),
    "rate_limit": ("模型服务当前请求过多，请稍后重试。", "The model service is busy. Please try again later."),
    "quota": ("模型服务额度不足，请充值后重试。", "Model quota exhausted. Contact your administrator."),
    "authentication": (
        "模型服务鉴权失败，请检查密钥配置后重试。", "Authentication failed. Check connection settings and retry."),
    "permission": ("模型服务拒绝了本次请求，请检查网络代理或出口后重试。",
                   "Model service declined this request. Please check your network proxy or egress and retry."),
    "not_found": ("模型服务未找到请求的模型，请检查模型配置后重试。", "Requested model not found. Check Settings."),
    "bad_request": (
        "模型服务拒绝了本次请求，可能是临时问题，请重试；若连续出现，请检查输入或模型配置。",
        "The model service rejected this request, possibly temporarily. Retry; if it persists, review your settings."),
    "stream_interrupted": (
        "模型响应流意外中断，请重试或检查网络连接。", "Model response stream interrupted. Please try again."),
    "read_timeout": (
        "模型服务响应超时，请稍后重试；持续出现时请联系管理员。", "Model service timed out. Please try again later."),
    "total_timeout": (
        "模型单次调用超过总时限，请稍后重试或简化输入。", "Model call exceeded its total time limit. Try again."),
    "error_envelope": (
        "模型服务未能处理本次请求，请稍后重试或联系管理员。", "Model error response returned. Please retry."),
    "empty_response": (
        "模型未返回有效内容，请重试或更换提示。", "The model returned an empty response. Please try again."),
    "max_tokens_exhausted": (
        "模型的思考用完了本次输出上限，未给出回答。", "Model thinking exhausted the output token limit."),
    "refusal": (
        "模型拒绝回答本次请求，请调整表述后重试。", "The model refused to respond. Please rephrase and try again."),
    "not_configured": ('当前未配置模型服务，请先在“设置 → 模型”中完成配置。',
                       "No model service is configured. Complete the setup under Settings → Models first."),
}


def _explicit_prompt_cache() -> bool:
    try:
        return model_record("main").capabilities.prompt_cache == "explicit"
    except ModelCallError:
        return False


async def _select_reason_binding(
    ctx: SegCtx, closing: str | None, bindings: ModelBindings,
) -> tuple[list[StableStructuredTool], Any]:
    hide_terminal = (
        not closing and ctx.demo_mode and "terminal" in bindings.tool_map and "bash" in bindings.tool_map
    )
    reason_tools = [
        t for t in bindings.tools
        if (ctx.plan_tool_enabled or t.name != "update_plan") and (not hide_terminal or t.name != "terminal")
    ]
    ordered = sorted(reason_tools, key=lambda t: t.name)
    if bindings.model is None:
        strict = False if ctx.context_all.get("strict_tools_disabled") else None
        selected = get_model("main") if closing else get_model("main", tools=ordered, strict=strict)
        if _explicit_prompt_cache() and hasattr(selected, "bind"):
            selected = selected.bind(cache_control={"type": "ephemeral"})
        return ordered, selected
    if closing:
        return ordered, bindings.model
    if not (ctx.plan_tool_enabled and "update_plan" in bindings.tool_map) and not hide_terminal:
        return ordered, bindings.bound_model
    return ordered, bindings.model.bind_tools(ordered)


def _closing_cause(config: RunnableConfig, thread_id: str) -> str | None:
    run_id = ((config or {}).get("configurable") or {}).get("run_id")
    seg = (segments.find(str(run_id)) if run_id else None) or (segments.for_thread(thread_id) if thread_id else None)
    return "goal_closing" if seg is not None and seg.kind == SegmentKind.GOAL_CLOSING else None


async def select_model(
    ctx: SegCtx, brake: Brake | None, config: RunnableConfig, bindings: ModelBindings
) -> ModelSelection:
    """Resolve the model binding and demo tool filtering."""
    closing = brake.closing if brake is not None else _closing_cause(config, ctx.thread_id)
    _, selected_model = await _select_reason_binding(ctx, closing, bindings)
    effective_model_id = model_record("main").model if bindings.model is None else "builtin"
    return ModelSelection(model=selected_model, effective_model_id=effective_model_id,
                          notices=[], closing=closing)


def _strip_closing_tool_calls(ai_response: AIMessage, closing: str) -> None:
    # A closing report ends the turn, so any tool calls returned by the provider are dropped.
    ai_response.tool_calls = []
    ai_response.invalid_tool_calls = []
    for key in ("tool_calls", "function_call"):
        ai_response.additional_kwargs.pop(key, None)
    ai_response.response_metadata = {**(ai_response.response_metadata or {}), "goal_cap": closing}


def _requested_model(selection: ModelSelection, metadata: dict[str, Any]) -> object:
    if selection.effective_model_id != "builtin":
        return selection.effective_model_id
    return metadata.get("model_name")


async def call_model(
    selection: ModelSelection, view: list[BaseMessage], ctx: SegCtx, config: RunnableConfig,
    *, watch: StreamWatch, timing_out: dict[str, Any],
) -> AIMessage:
    """Invoke the selected model and record call and stream timing."""
    from topdown_agent.agent import graph as _graph

    counters = segments.current(config).counters
    llm_stats: dict[str, Any] = {}
    llm_accounting: dict[str, Any] = {"stream_started": lambda: watch.stream_started}
    llm_t0, llm_wall = time.perf_counter(), time.time()
    try:
        return await _graph._llm_ainvoke_with_retry(
            selection.model, view, merge_configs(config, {"callbacks": [watch]}), stats=llm_stats,
            accounting=llm_accounting, thread_id=ctx.thread_id, role="main",
        )
    finally:
        counters.llm_calls += 1 + llm_stats.get("retries", 0)
        timing_out.update(_graph._timing_record(llm_wall, llm_t0, **llm_stats), **watch.record(counters))


async def _record_model_response(
    ai_response: AIMessage, selection: ModelSelection, ctx: SegCtx, config: RunnableConfig,
    timing: dict[str, Any],
) -> None:
    counters = segments.current(config).counters
    metadata = {**(ai_response.response_metadata or {}), "timing": timing, "model_id": selection.effective_model_id}
    ai_response.response_metadata = metadata
    usage = read_usage(ai_response)
    prov = (model_record("main").provider if selection.effective_model_id != "builtin"
            else metadata.get("model_provider"))
    counters.add_model_response(
        counters.request_model or _requested_model(selection, metadata), metadata.get("model_name"), prov, usage)
    if ai_response.tool_calls and isinstance(ai_response.additional_kwargs, dict):
        ai_response.additional_kwargs.pop("tool_calls", None)
    if selection.closing:
        _strip_closing_tool_calls(ai_response, selection.closing)
    if ctx.thread_id and not ai_response.id:
        ai_response.id = f"run-{uuid.uuid4().hex}"


def _retry_after_seconds(exc: BaseException) -> float | None:
    if isinstance(exc, ModelCallError):
        return exc.retry_after_s if exc.retry_after_s and exc.retry_after_s > 0 else None
    headers = getattr(exc, "headers", None) or getattr(getattr(exc, "response", None), "headers", None)
    val = (headers.get("retry-after") or headers.get("Retry-After") or "") if hasattr(headers, "get") else ""
    raw = str(val).strip()
    if not raw:
        return None
    try:
        sec = float(raw)
    except ValueError:
        try:
            sec = parsedate_to_datetime(raw).timestamp() - time.time()
        except (TypeError, ValueError):
            return None
    return sec if sec > 0 else None


def _model_failure_details(exc: Exception, *, stream_started: bool) -> tuple[str, bool, int | None, float | None]:
    if isinstance(exc, SecretError):
        return "authentication", False, None, None
    failure = exc if isinstance(exc, ModelCallError) else classify(exc, stream_started=stream_started)
    return failure.kind, failure.retry_owner != "none", failure.status_code, failure.retry_after_s


def _friendly_message_for_kind(exc: Exception, kind: str, lang: str) -> str | None:
    if kind in ("context_overflow", "unknown"):
        return None
    is_bare_api_err = (
        not isinstance(exc, (ModelCallError, SecretError))
        and type(exc).__name__ == "APIError"
        and getattr(exc, "body", None) is None
    )
    if is_bare_api_err:
        return None
    pair = _FRIENDLY_MESSAGES.get(kind)
    return None if pair is None else pair[lang == "en"]


def _build_llm_error_message(
    exc: Exception, messages: list[BaseMessage], config: RunnableConfig, timing: dict[str, Any] | None,
    *, stream_started: bool = False,
) -> AIMessage | None:
    lang = continuation.language(config, messages)
    kind, retryable, status_code, retry_hint = _model_failure_details(exc, stream_started=stream_started)
    friendly = _friendly_message_for_kind(exc, kind, lang)
    if friendly is None:
        return None
    _log.warning("LLM call failed (%s); ending turn with a user-facing message: %s",
                 type(exc).__name__, failure_log_reason(exc, status_code))
    last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    repeat = last_ai is not None and (last_ai.response_metadata or {}).get("llm_error") and last_ai.content == friendly
    error_id = f"do-not-render-llm-error-{uuid.uuid4().hex}" if repeat else None
    metadata: dict[str, Any] = {"llm_error": type(exc).__name__,
                                "llm_failure": {"kind": kind, "retryable": retryable, "status_code": status_code}}
    if timing:
        metadata["timing"] = timing
    if wait := _retry_after_seconds(exc) or retry_hint:
        metadata["llm_retry_after"] = wait
    return AIMessage(content=friendly, id=error_id, response_metadata=metadata)


def _model_error_kind(exc: Exception, stream_started: bool) -> str:
    return _model_failure_details(exc, stream_started=stream_started)[0]


async def _invoke_model_with_fallback(
    ctx: SegCtx, hook_outcome: HookOutcome,
    view: list[BaseMessage], brake: Brake | None, bindings: ModelBindings,
    *, turn_msgs: Sequence[BaseMessage] = (),
) -> tuple[AIMessage, ModelSelection] | Command:
    config, notices, timing, watch, invoking_model = hook_outcome.hook_ctx.config, [], {}, StreamWatch(), False
    try:
        notices, invoking_model = (selection := await select_model(ctx, brake, config, bindings)).notices, True
        try:
            ai_response = await call_model(selection, view, ctx, config, watch=watch, timing_out=timing)
        except Exception as exc:
            first = (bindings.model is None and not selection.closing
                     and model_record("main").capabilities.strict_tools and has_strict_tools(selection.model)
                     and not ctx.context_all.get("strict_tools_disabled")
                     and not any(isinstance(m, AIMessage) for m in ctx.messages)
                     and segments.current(config).counters.llm_calls <= 1)
            if not (first and is_strict_schema_too_complex(exc, stream_started=watch.stream_started)):
                raise
            _log.warning("Strict tool schema rejected with 400; disabling strict and retrying once")
            disabled = dict(hook_outcome.ctx_update.get("context") or hook_outcome.ctx_all, strict_tools_disabled=True)
            hook_outcome.ctx_all["strict_tools_disabled"], hook_outcome.ctx_update["context"] = True, disabled
            watch, timing = StreamWatch(), {}
            selection = await select_model(replace(ctx, context_all=disabled), brake, config, bindings)
            notices = selection.notices
            ai_response = await call_model(selection, view, ctx, config, watch=watch, timing_out=timing)
        invoking_model = False
        await _record_model_response(ai_response, selection, ctx, config, timing)
        return ai_response, selection
    except (thread_stop.RunStoppedByUser, asyncio.CancelledError) as exc:
        if isinstance(exc, asyncio.CancelledError):
            if not ctx.thread_id or not await thread_stop.is_stopped(ctx.thread_id):
                raise
            getattr(asyncio.current_task(), "uncancel", lambda: None)()
        partial = watch.stopped_message()
        stopped = _halt_with_ctx(ctx, hook_outcome)
        if partial is not None:
            stopped.update["messages"] = [*turn_msgs, partial]
        return stopped
    except Exception as exc:  # isolation point: provider failures may need a user-facing reply.
        exit_code = (f"LLM_{(await asyncio.to_thread(_model_error_kind, exc, watch.stream_started)).upper()}"
                     if invoking_model or isinstance(exc, (ModelCallError, SecretError))
                     else f"EXCEPTION:{type(exc).__name__}")
        seg = segments.current(config)
        seg.outcome = seg.exit_hint = SegmentOutcome(SegmentExit.ERROR, exit_code)
        err_msg = _build_llm_error_message(
            exc, ctx.messages, config, timing or None, stream_started=watch.stream_started)
        if err_msg is None:
            raise
        if retry := (err_msg.response_metadata or {}).get("llm_retry_after"):
            seg.retry_after = float(retry)
        return _reason_command([*notices, err_msg], ctx, hook_outcome.ctx_update, "finalize", config)


def dispatch_turn_end(hook_ctx: HookContext, response: AIMessage, *, is_turn_final: bool) -> None:
    """Emit fire-and-forget turn-end hooks with the finalized AI response."""
    hooks.dispatch_turn_end(replace(hook_ctx, ai_response=response, is_turn_final=is_turn_final))


async def route_after_model(
    ai_response: AIMessage, ctx: SegCtx, blocks: ContextBlocks,
    hook_outcome: HookOutcome, selection: ModelSelection,
    *, turn_msgs: Sequence[BaseMessage] = (),
) -> Command[Literal["gate", "finalize"]]:
    """Dispatch turn-end observers and route to gate or finalize."""
    tool_calls = ai_response.tool_calls or []
    notices = selection.notices
    if tool_calls or selection.closing or not ctx.ordinary:
        dispatch_turn_end(hook_outcome.hook_ctx, ai_response, is_turn_final=not tool_calls)
    if not tool_calls and selection.closing:
        if ctx.ordinary:
            ai_response.response_metadata.update(continuation.stop_metadata(ctx.messages, selection.closing))
        from topdown_agent.agent import graph as _graph

        ctx_end = _graph._ledger_update(hook_outcome.ctx_update, hook_outcome.ctx_all, blocks.listed, ai_response)
        if selection.closing in _LIMIT_CODES:
            segments.current(hook_outcome.hook_ctx.config).exit_hint = SegmentOutcome(
                SegmentExit.LIMIT, _LIMIT_CODES[selection.closing],
            )
        return _reason_command(
            [*turn_msgs, *notices, ai_response], ctx, ctx_end, "finalize", hook_outcome.hook_ctx.config,
        )
    if not tool_calls:
        # Preserve pending_approval until finalize evaluates one-shot reply checks.
        pending_deferred = {k: v for k, v in ctx.clear_denied.items() if k != "pending_approval"}
        upd = {"messages": [*turn_msgs, *notices, ai_response], **hook_outcome.ctx_update,
               **pending_deferred, **_segment_request_update(hook_outcome.hook_ctx.config, ctx.thread_id)}
        return Command(update=upd, goto="finalize")
    if ctx.thread_id and await thread_stop.is_stopped(ctx.thread_id):
        return _halt_with_ctx(ctx, hook_outcome)
    return _reason_command(
        [*turn_msgs, *notices, ai_response], ctx, hook_outcome.ctx_update, "gate", hook_outcome.hook_ctx.config,
    )
