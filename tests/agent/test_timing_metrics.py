"""T5：每次模型调用和工具调用的实测耗时（``response_metadata["timing"]``）。

要证的四件事：
1. 模型调用写在 AI 消息上、工具调用写在 ToolMessage 上，耗时与桩里设定的延迟相符；
2. 审批改写参数（``_patch_tool_call_args`` 重建消息）与 L0 溢出（重建 ToolMessage）之后仍在；
3. 不进提示词：同一组消息带与不带埋点，经 OpenAI 兼容转换函数后的请求体逐字节相同；
4. 重试次数记在 ``timing.retries``。
"""
from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openai.chat_models.base import _convert_message_to_dict
from langgraph.types import Command

from tests.agent import test_batch_invariants as bi
from tests.agent import test_permission_gating as pg
from tests.agent.test_gate_direct_execution import _interactive
from topdown_agent.agent import graph as graph_mod

MODEL_DELAY = 0.2
TOOL_DELAY = 0.3


def _slow_model(monkeypatch, delay: float = MODEL_DELAY) -> None:
    orig = graph_mod._llm_ainvoke_with_retry

    async def slow(*a, **k):
        await asyncio.sleep(delay)
        return await orig(*a, **k)

    monkeypatch.setattr(graph_mod, "_llm_ainvoke_with_retry", slow)


def _strip(msgs: list) -> list:
    out = []
    for m in msgs:
        c = copy.deepcopy(m)
        c.response_metadata = {k: v for k, v in (c.response_metadata or {}).items() if k != "timing"}
        out.append(c)
    return out


def _assert_no_timing_in_body(msgs: list) -> None:
    """请求体里不许出现任何一条埋点的值，无论埋点藏在消息的哪个字段里。"""
    body = _body(msgs).decode()
    seen_any = False
    for m in msgs:
        t = (m.response_metadata or {}).get("timing")
        if t:
            seen_any = True
            assert str(t["started_at"]) not in body and "duration_s" not in body
    assert seen_any
    assert "duration_s" not in body


def _body(msgs: list) -> bytes:
    return json.dumps([_convert_message_to_dict(m) for m in msgs],
                      sort_keys=True, ensure_ascii=False, default=str).encode()


@pytest.mark.asyncio
async def test_model_and_tool_calls_carry_timing(tmp_path: Path, monkeypatch) -> None:
    bi._register(monkeypatch, "r_slow")
    _slow_model(monkeypatch)
    seen: list = []
    monkeypatch.setattr(pg, "build_agent_tools",
                        lambda adapter: [bi._tool("r_slow", delay=TOOL_DELAY)])
    compiled = pg._build_graph(
        tmp_path, [bi._ai([("r_slow", {}, "c1")]), AIMessage(content="好了。")], seen=seen)
    cfg = {"configurable": {"thread_id": "tm-01"}}
    await compiled.ainvoke(bi._state("读"), cfg)
    msgs = (await compiled.aget_state(cfg)).values["messages"]

    ais = [m for m in msgs if isinstance(m, AIMessage)]
    tool = next(m for m in msgs if isinstance(m, ToolMessage))
    assert len(ais) == 2
    for m, want in [(ais[0], MODEL_DELAY), (ais[1], MODEL_DELAY), (tool, TOOL_DELAY)]:
        t = m.response_metadata["timing"]
        assert want <= t["duration_s"] < want + 0.5, t
        assert t["ended_at"] >= t["started_at"] > 1e9
        assert abs((t["ended_at"] - t["started_at"]) - t["duration_s"]) < 0.01
    assert ais[0].response_metadata["timing"]["retries"] == 0

    # 请求体不变：第二次发给模型的提示里已含带埋点的 AI/Tool 消息
    assert len(seen) == 2
    hist = [m for m in seen[1] if isinstance(m, (AIMessage, ToolMessage))]
    assert any("timing" in (m.response_metadata or {}) for m in hist), "提示里应含带埋点的消息"
    assert _body(seen[1]) == _body(_strip(seen[1]))
    _assert_no_timing_in_body(seen[1])


@pytest.mark.asyncio
async def test_timing_survives_approval_edit(tmp_path: Path, monkeypatch) -> None:
    """审批改写参数 -> _patch_tool_call_args 重建 AI 消息；埋点不能丢。"""
    victim = tmp_path / "ws" / "victim.txt"
    victim.parent.mkdir(parents=True, exist_ok=True)
    victim.write_text("x")
    _slow_model(monkeypatch, 0.1)
    resp = pg._tool_call_response("file_delete", {"file_path": "victim.txt"})
    compiled = pg._build_graph(tmp_path, [resp, AIMessage(content="已删除。")])
    cfg = {"configurable": {"thread_id": "tm-02"}}
    await compiled.ainvoke(_interactive("删掉"), cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == ("await_approval",)
    aid = snap.values["pending_approval"]["approval_id"]
    await compiled.ainvoke(Command(resume={"approved": True, "approval_id": aid,
                                           "confirmed_params": {}}), cfg)
    msgs = (await compiled.aget_state(cfg)).values["messages"]
    first = next(m for m in msgs if isinstance(m, AIMessage) and m.tool_calls)
    tool = next(m for m in msgs if isinstance(m, ToolMessage))
    assert first.response_metadata["timing"]["duration_s"] >= 0.1
    assert "timing" in tool.response_metadata


def test_patch_tool_call_args_keeps_timing() -> None:
    ai = AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "x", "args": {"a": 1}}],
                   response_metadata={"timing": {"duration_s": 1.5}})
    patched = graph_mod._patch_tool_call_args(ai, "tc-1", {"a": 2})
    assert patched.response_metadata["timing"] == {"duration_s": 1.5}


def test_l0_spill_keeps_timing(tmp_path: Path) -> None:
    """L0 把超长结果换成句柄时重建 ToolMessage；埋点不能丢。"""
    from topdown_agent.agent.compaction_config import TOOL_RESULT_SPILL_CHARS
    big = ToolMessage(content="x" * (TOOL_RESULT_SPILL_CHARS + 5000), tool_call_id="c1", name="r",
                      response_metadata={"timing": {"duration_s": 2.0}})
    small = ToolMessage(content="ok", tool_call_id="c2", name="r",
                        response_metadata={"timing": {"duration_s": 3.0}})
    out = graph_mod._apply_l0_to_tool_messages([big, small], workspace_root=str(tmp_path), thread_id="t")
    assert out[0].content != big.content, "夹具应触发溢出"
    assert [m.response_metadata["timing"]["duration_s"] for m in out] == [2.0, 3.0]


def test_request_body_ignores_timing() -> None:
    ai = AIMessage(content="好", tool_calls=[{"id": "c1", "name": "r", "args": {"a": 1}}],
                   response_metadata={"timing": {"started_at": 1.0, "ended_at": 2.0, "duration_s": 1.0}})
    tm = ToolMessage(content="{}", tool_call_id="c1", name="r",
                     response_metadata={"timing": {"started_at": 3.0, "ended_at": 3.5, "duration_s": 0.5}})
    msgs = [HumanMessage(content="q"), ai, tm]
    assert _body(msgs) == _body(_strip(msgs))
    _assert_no_timing_in_body(msgs)


@pytest.mark.asyncio
async def test_retries_recorded() -> None:
    calls = {"n": 0}

    class _Bound:
        async def ainvoke(self, msgs, cfg=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise httpx.ReadError("dropped")
            return AIMessage(content="ok")

    stats: dict = {}
    r = await graph_mod._llm_ainvoke_with_retry(
        _Bound(), [HumanMessage(content="x")], {}, stats=stats)
    assert r.content == "ok" and stats == {"retries": 1}
