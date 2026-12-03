"""``update_plan`` — the agent's own step list, kept as state (M2 §5).

**Full replacement, every call.** The model sends the whole list, so there is
no diff protocol, no ids for it to remember, and re-sending an unchanged list
is a no-op. ``ToolPolicy(risk="low", read_only=False)``: it writes state, so
the parallel gate gives it a segment of its own — two ``update_plan`` calls in
one batch would otherwise race to be the last writer.

**One truth, two consumers** (M2 §5.2 P3, M10 §7). The list lands in
``state["plan"]``, which *is* checkpointed — a page reload or a resumed session
still has the plan — and the same list rides out on a CUSTOM ``plan_updated``
event so an open page updates without polling. The event is the delta; the
state is the truth, and the plan tab reads state on first paint and listens
after that.

The ``tools`` node is what lifts ``data.plan`` out of the envelope into the
state update, exactly as it lifts ``job_ref`` out of a submission: the executor
stays the only writer of state, and the tool stays a pure function of its
arguments.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from topdown_agent.agent.tools._shared import (
    Field,
    StableStructuredTool,
    ToolArgsSchema,
    _emit,
    _json,
    _make_envelope,
    tool_error,
)

#: The states a step can be in. Kept as a tuple (not an enum) because it
#: is also the literal list quoted in the tool description and in the error
#: message the model reads back.
PLAN_STATUSES: tuple[str, ...] = ("pending", "in_progress", "completed", "skipped", "failed", "blocked")

#: Upper bound on the list. The whole premise of putting the plan in the
#: checkpoint is that it stays a few hundred bytes (m9-1 §4.1); an unbounded
#: field in a checkpointed state is how that premise quietly stops being true.
MAX_PLAN_ITEMS = 40

#: What a refused list is followed by: the message names the item at fault.
_NEXT_FIX_PLAN = "按提示修正 items 后，整份清单重新调用 update_plan。"


class UpdatePlanSchema(ToolArgsSchema):
    items: list[dict] = Field(description=(
        "完整的计划清单，**每次都整份给全** —— 它整份替换上一版，不是增量。"
        "每项一个扁平对象："
        "\n- {step: '一句话说明这一步做什么', status: 'pending'|'in_progress'|'completed'|'skipped'|'failed'|'blocked'}"
        "\n- completed 只用于有证据的成功；执行失败或超时记 failed，前置条件未满足记 blocked，"
        "不得把尝试结束当成成功。失败和受阻项仍是未完成义务。"
        "\nstatus 省略按 pending 处理；同一时刻最多标一项 in_progress。"
    ))
    note: str = Field(default="", description=(
        "可选：这次改动的一句话说明，例如「第 2 步跳过，用户已有该结果」。"
    ))


def normalise_plan(items: Any) -> tuple[list[dict], str]:
    """``(plan, error)``: the cleaned list, or ``([], why)``.

    Pure, and deliberately strict about the two things that would silently
    corrupt a checkpointed field: an unknown status (which the plan tab would
    not know how to render) and an unbounded list.
    """
    if not isinstance(items, list) or not items:
        return [], ("items 不能为空：计划至少要有一条。要表示「没有计划了」，"
                    "把每一条标成 completed 或 skipped。")
    if len(items) > MAX_PLAN_ITEMS:
        return [], f"计划最多 {MAX_PLAN_ITEMS} 条，收到 {len(items)} 条；请合并成更粗的步骤。"
    plan: list[dict] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            return [], f"第 {index + 1} 项不是对象；每项应为 {{step, status}}。"
        step = item.get("step")
        if not isinstance(step, str) or not step.strip():
            return [], f"第 {index + 1} 项缺 step（这一步做什么）。"
        status = item.get("status") or "pending"
        if status not in PLAN_STATUSES:
            return [], (f"第 {index + 1} 项的 status 是 {status!r}，"
                        f"应为 {'/'.join(PLAN_STATUSES)} 之一。")
        plan.append({"step": step.strip(), "status": status})
    return plan, ""


def _progress_line(plan: list[dict]) -> str:
    counts = {status: 0 for status in PLAN_STATUSES}
    for item in plan:
        counts[item["status"]] += 1
    progress = (f"计划共 {len(plan)} 步：已完成 {counts['completed']}、"
                f"进行中 {counts['in_progress']}、待办 {counts['pending']}、"
                f"已跳过 {counts['skipped']}、失败 {counts['failed']}、受阻 {counts['blocked']}。")
    if any(counts[s] for s in ("in_progress", "pending", "failed", "blocked")):
        progress += ("还有未完成步骤：下一步若不需要等待用户确认或后台运行结果，"
                     "本轮继续调用所需工具，不要只描述计划就结束。")
    return progress


def plan_unchanged_reply(previous: Any, plan: list[dict], note: str) -> str | None:
    """The reply for an ``update_plan`` whose items and statuses equal the stored plan.

    ``None`` when the plan did change (the full envelope stands). Used by the tools node, which
    is the one place that sees the stored plan; the tool itself stays a function of its arguments.
    """
    if not isinstance(previous, list) or previous != plan:
        return None
    if note.strip():
        return _json(_make_envelope(
            ok=True, kind="plan_note", data={"note": note},
            message="计划条目与状态未变化，仅记录了备注。"))
    return _json(_make_envelope(
        ok=True, kind="plan_unchanged", data={}, message="计划未变化，状态变化时再更新。"))


def build_plan_tools(adapter: Any) -> list[BaseTool]:
    """Build the ``update_plan`` tool.

    Takes ``adapter`` for symmetry with its sibling builders; this tool needs
    nothing from it — the plan is state, and state is the graph's to write.
    """

    async def update_plan(items: list[dict], note: str = "",
                          config: RunnableConfig = None) -> str:
        plan, error = normalise_plan(items)
        if error:
            return tool_error("INVALID_ARGUMENT", error, _NEXT_FIX_PLAN, field="items")
        # The event carries the same list the envelope does, so a page that
        # listens and a session that reloads cannot disagree about the plan.
        _emit("plan_updated", plan=plan, note=note,
              ts=datetime.now(timezone.utc).isoformat())
        return _json(_make_envelope(
            ok=True, kind="plan", data={"plan": plan, "note": note},
            message=_progress_line(plan),
        ))

    return [
        StableStructuredTool.from_function(
            coroutine=update_plan,
            name="update_plan",
            description=(
                "记录并更新你自己的工作计划，用户能看到它。"
                "\n**什么时候用**：一件事要分三步以上才做得完时，先用它列出步骤；"
                "计划变了（多一步、某步不用做了）也调它。"
                "每次调用都是完整的一轮模型调用，要重复付出整段上下文的代价："
                "进度更新放在**同一条回复**里，与下一个实际工作的调用一起发出，"
                "不要为标记进度单独占一轮；最后一步做完后不必再为收尾调一次，直接答复用户。"
                "\n**什么时候别用**：一两步就能做完的请求——列计划只会拖慢它。"
                "\n**整份替换**：每次都把完整清单传全，它替换上一版；不用记 id，也不用传增量。"
            ),
            args_schema=UpdatePlanSchema,
        )
    ]
