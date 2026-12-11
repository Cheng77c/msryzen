from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.channels.delta import DeltaChannel
from langgraph.channels.untracked_value import UntrackedValue
# Private + "Experimental" upstream name. Aliased here so every reference sits
# in one place and `tests/agent/test_state.py::test_delta_reducer_is_importable`
# fails loudly if it is renamed, instead of the channel silently degrading.
from langgraph.graph.message import _messages_delta_reducer as _delta_reducer


ApprovalMode = Literal["auto", "interactive"]

#: Every Nth update to ``messages`` writes a full snapshot blob; the steps in
#: between store only their delta in the (pre-existing) ``writes`` table.
#: 20 is measured, not guessed — see ``docs/design/m9-session-state.md`` §1 and
#: the m9-0 report §五: it saves 96% of checkpoint bytes while keeping
#: "read latest" at current speed and making "read full history" 21% faster.
#: Changing it needs no data migration; the new cadence applies from the next
#: snapshot on.
MESSAGES_SNAPSHOT_FREQUENCY = 20

TERMINAL_NODE_STATUSES: frozenset[str] = frozenset(
    {"COMPLETED", "FAILED", "CANCELLED"}
)


class ActiveJobRef(TypedDict, total=False):
    # Pipeline submissions now share the same shape as single-step ones —
    # their ``node_id`` is the real root-step node_id, not a sentinel. The
    # only surviving kind is "node"; ``kind="pipeline"`` may still appear in
    # very old checkpoints and is actively pruned on load.
    kind: Literal["node"]
    job_id: str
    node_id: str
    root_id: str | None
    tool: str | None
    input_display_name: str | None
    # Last status read off the job table, stamped on by `reason` right before
    # it prunes. Absent on refs `tools_node` has just written.
    status: str | None


class AgentState(TypedDict, total=False):
    # conversation — full authoritative history, checkpointed & replayable.
    # DeltaChannel stores only the per-step delta in `writes` and a full
    # snapshot every MESSAGES_SNAPSHOT_FREQUENCY updates, which turns the
    # quadratic checkpoint growth into a linear one. This is a ONE-WAY DOOR:
    # threads written after the switch cannot be read back by `add_messages`
    # (their `messages` is not in `channel_values` at all). See
    # docs/design/m9-session-state.md §5.
    messages: Annotated[
        list[AnyMessage],
        DeltaChannel(_delta_reducer, snapshot_frequency=MESSAGES_SNAPSHOT_FREQUENCY),
    ]

    # LLM-ready view written by the summarization node; reason reads this
    # instead of `messages` so prompt assembly never re-slices the canonical
    # history. Overwritten every turn (no reducer).
    # Never checkpointed. It is a second copy of the conversation — half of every
    # checkpoint in production — and every checkpoint holds the whole state, so
    # persisting it doubled a history that already grows quadratically.
    # `compact` recomputes it before every `reason`, so nothing needs restoring.
    llm_input_messages: Annotated[list[AnyMessage], UntrackedValue(list)]

    # langmem RunningSummary lives here under key "running_summary".
    context: dict[str, Any]

    # session metadata
    user_id: str | None
    session_id: str
    # Start of the current user turn; approval resumes keep this checkpointed value.
    user_turn_start_ms: int | None

    # settings
    approval_mode: ApprovalMode

    # HITL — pending interrupt payload; None when no approval is in flight
    pending_approval: dict | None

    # 双面板 canvas 草稿（dual_panel_design §3.4）。Agent 与前端通过
    # LangGraph state 双向同步：
    #   { panel: "top-down" | "bottom-up",
    #     steps: [...], edges: [...], selection: [...],
    #     source: "user" | "agent",
    #     updated_at: iso }
    # 旧 thread 读到 None 时自动降级（前端按 panel_type metadata 默认）。
    draft_dag: dict | None

    # 权限：本线程已批准的风险类别（会话记忆）；已提权可越界访问的绝对路径
    approved_categories: list[str]
    elevated_paths: list[str]
    # 本轮 gate↔await_approval 循环内累计的 per-call 一次性授权；gate 路由到 tools 时清空
    approved_call_ids: list[str]
    # tool_call_id -> {tab_id: 批准时卡上那份 run_workflow 核心指纹}；tools 执行前按它复核（DEC-112）
    approved_run_fps: dict[str, dict[str, str]]
    approved_demo_plans: dict[str, dict]
    # 本轮被用户拒绝的 approval_id 集合（按 approval_id 去重，非 call_id）；新用户消息时清空
    denied_approval_ids: list[str]

    # Agent 自己的步骤清单（M2 §5）：`update_plan` 整份替换，tools 节点写入
    # （工具是参数的纯函数，执行器是 state 的唯一写者）。
    # **进** checkpoint：十几条短串、几百字节，与 m9-1 §4.1「除 messages 外没有
    # 字段因体积需要出 state」一致。刷新页面或恢复会话后计划还在——前端首屏读它、
    # 之后听 CUSTOM 的 plan_updated 事件（M10 §7）。
    plan: list[dict]
    # Thread-level plan tool toggle resolved once from app.yaml on the first segment.
    plan_tool_enabled: bool
    # Thread-level demo session flag resolved once from demo_sessions on the first readable segment.
    demo_mode: bool
    # Actual loaded skill sources and executable script paths, independent of summary prose.
    loaded_capabilities: dict

    # 本批次的逐条裁决（M2 §3.2）：``{tool_call_id: {"action": "execute"} |
    # {"action": "answer", "envelope": {...}}}``。gate / await_approval 只出裁决，
    # tools 是工具结果的唯一产出点 —— 「一个调用有且仅有一个结果」由此成为构造性
    # 不变式，而不是五个写入点各自记得答全批。
    # 不进 checkpoint（同 llm_input_messages）：它只需要活过 gate→tools 与
    # await_approval→tools 这两条同一次 run 内的边；审批恢复后 gate 会重新算一遍。
    # 进程若在 gate 与 tools 之间重启，tools 读到空裁决，按「整批未执行、可重试」
    # 答复 —— 宁可让模型重发，也不把刚被拒的调用当成已放行。
    batch_verdicts: Annotated[dict, UntrackedValue(dict)]

    # Reference to the request persisted by the root run callback.
    request_id: str

    # Per-request retry streak and escalation ledger owned by tools_node.
    tool_failures: dict[str, Any] | None



def make_thread_id(user_id: str, session_id: str) -> str:
    return f"{user_id}:{session_id}"
