"""M2 §5 —— `update_plan`：整份替换、进 state、CUSTOM 事件与 state 一字不差。

判据来自计划卡 Task 2：「测试断言事件负载与 state 一致」。所以关键的两条用例
拿的是**同一次真实 graph run** 里的两样东西 —— `astream(stream_mode="custom")`
收到的事件负载，和 checkpoint 里的 `state["plan"]` —— 再逐字比对。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from topdown_agent.agent.tools import plan as plan_mod
from topdown_agent.agent.tools.plan import (
    MAX_PLAN_ITEMS,
    PLAN_STATUSES,
    build_plan_tools,
    normalise_plan,
)

_ITEMS = [
    {"step": "把 raw 转成 mzML", "status": "completed"},
    {"step": "跑 TopFD 去卷积", "status": "in_progress"},
    {"step": "跑 TopPIC 搜索", "status": "pending"},
]


def _tool():
    return build_plan_tools(object())[0]


async def _invoke(**kwargs) -> dict:
    return json.loads(await _tool().ainvoke({"items": _ITEMS, **kwargs}))


# ── 规范化（纯函数）─────────────────────────────────────────────────────────

def test_the_documented_shape_goes_through_unchanged() -> None:
    plan, error = normalise_plan(_ITEMS)
    assert error == ""
    assert plan == _ITEMS
    assert plan is not _ITEMS, "返回的是新列表，不是调用方那个"


def test_a_missing_status_defaults_to_pending() -> None:
    plan, error = normalise_plan([{"step": "查一下 FASTA"}])
    assert error == "" and plan == [{"step": "查一下 FASTA", "status": "pending"}]


@pytest.mark.parametrize("bad, why", [
    ([], "空"),
    ("not a list", "不是列表"),
    ([{"status": "pending"}], "缺 step"),
    ([{"step": "   "}], "step 是空白"),
    ([{"step": "x", "status": "done"}], "status 不在四个取值里"),
    ([{"step": "x"}] * (MAX_PLAN_ITEMS + 1), "超过上限"),
])
def test_what_is_refused(bad, why: str) -> None:
    plan, error = normalise_plan(bad)
    assert plan == [] and error, why


def test_the_supported_statuses_are_the_ones_the_panel_renders() -> None:
    assert PLAN_STATUSES == ("pending", "in_progress", "completed", "skipped", "failed", "blocked")


# ── 工具信封 ─────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_good_call_returns_the_plan_and_a_progress_line() -> None:
    env = await _invoke(note="第 1 步做完了")
    assert env["ok"] is True and env["kind"] == "plan"
    assert env["data"]["plan"] == _ITEMS and env["data"]["note"] == "第 1 步做完了"
    assert "共 3 步" in env["message"]


@pytest.mark.parametrize("status,unfinished", [
    ("pending", True), ("in_progress", True), ("completed", False), ("skipped", False),
])
async def test_unfinished_plan_receipt_requires_tool_work_only_when_not_waiting(status, unfinished):
    env = await _invoke(items=[{"step": "process samples", "status": status}])
    assert env["ok"] is True
    assert ("下一步若不需要等待用户确认或后台运行结果，本轮继续调用所需工具，"
            "不要只描述计划就结束。" in env["message"]) == unfinished


@pytest.mark.asyncio
async def test_a_bad_call_is_a_correctable_argument_error() -> None:
    env = json.loads(await _tool().ainvoke({"items": []}))
    assert env["ok"] is False
    assert env["error_code"] == "INVALID_ARGUMENT" and env["field"] == "items"
    assert env["next_step"] and "retryable" not in env


@pytest.mark.asyncio
async def test_the_event_carries_exactly_what_the_envelope_carries(monkeypatch) -> None:
    """同一次调用里，推给前端的和回给模型的必须是同一份清单。"""
    events: list[tuple] = []
    monkeypatch.setattr(plan_mod, "_emit",
                        lambda name, **data: events.append((name, data)))
    env = await _invoke(note="n")

    (emitted,) = [d for name, d in events if name == "plan_updated"]
    assert emitted["plan"] == env["data"]["plan"]
    assert emitted["note"] == env["data"]["note"] == "n"
    assert emitted["ts"].endswith("+00:00")


# ── 接线：事件负载 vs checkpoint 里的 state ──────────────────────────────────

def _call(items: list[dict], call_id: str, note: str = "") -> AIMessage:
    return AIMessage(content="", tool_calls=[{
        "name": "update_plan", "args": {"items": items, "note": note},
        "id": call_id, "type": "tool_call"}])


async def _drive(compiled, text: str, cfg: dict) -> list[dict]:
    """跑一轮，返回这一轮收到的全部 CUSTOM 事件。"""
    payloads: list[dict] = []
    async for chunk in compiled.astream(
        {"messages": [HumanMessage(content=text)], "approval_mode": "auto",
         "pending_approval": None},
        cfg, stream_mode="custom",
    ):
        if isinstance(chunk, dict) and chunk.get("event"):
            payloads.append(chunk)
    return payloads


@pytest.mark.asyncio
async def test_the_event_payload_and_the_checkpointed_state_agree(
    tmp_path: Path,
    plan_tool_on: Path,
) -> None:
    from tests.agent import test_permission_gating as pg

    compiled = pg._build_graph(tmp_path, [
        _call(_ITEMS, "tc-1", note="开工"), AIMessage(content="计划列好了。"),
    ])
    cfg = {"configurable": {"thread_id": "t-plan"}}
    events = await _drive(compiled, "帮我跑一条 TD 流程", cfg)
    snap = await compiled.aget_state(cfg)

    (event,) = [e for e in events if e["event"] == "plan_updated"]
    assert snap.values["plan"] == event["plan"] == _ITEMS
    # 工具结果里的那份也是同一份 —— 模型看到的、前端看到的、重载后读到的，三处一致。
    (msg,) = [m for m in snap.values["messages"] if isinstance(m, ToolMessage)]
    assert json.loads(msg.content)["data"]["plan"] == _ITEMS


@pytest.mark.asyncio
async def test_a_second_call_replaces_the_plan_rather_than_appending(
    tmp_path: Path,
    plan_tool_on: Path,
) -> None:
    from tests.agent import test_permission_gating as pg

    shorter = [{"step": "只剩收尾", "status": "in_progress"}]
    compiled = pg._build_graph(tmp_path, [
        _call(_ITEMS, "tc-1"), AIMessage(content="先这样。"),
        _call(shorter, "tc-2"), AIMessage(content="改了。"),
    ])
    cfg = {"configurable": {"thread_id": "t-plan-2"}}
    await _drive(compiled, "列个计划", cfg)
    assert (await compiled.aget_state(cfg)).values["plan"] == _ITEMS

    await _drive(compiled, "计划变了", cfg)
    assert (await compiled.aget_state(cfg)).values["plan"] == shorter


@pytest.mark.asyncio
async def test_a_refused_plan_leaves_the_previous_one_standing(
    tmp_path: Path,
    plan_tool_on: Path,
) -> None:
    """坏调用只答一条错误：state 里那份计划不该被清空。"""
    from tests.agent import test_permission_gating as pg

    compiled = pg._build_graph(tmp_path, [
        _call(_ITEMS, "tc-1"), AIMessage(content="好。"),
        _call([], "tc-2"), AIMessage(content="参数不对。"),
    ])
    cfg = {"configurable": {"thread_id": "t-plan-3"}}
    await _drive(compiled, "列个计划", cfg)
    await _drive(compiled, "清空", cfg)

    snap = await compiled.aget_state(cfg)
    assert snap.values["plan"] == _ITEMS
    bad = [m for m in snap.values["messages"]
           if isinstance(m, ToolMessage) and m.tool_call_id == "tc-2"]
    assert json.loads(bad[0].content)["error_code"] == "INVALID_ARGUMENT"
