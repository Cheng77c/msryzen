"""M2 §3 —— 「每个 tool_call 有且仅有一个 ToolMessage」是构造性不变式。

断言器就是 heal 的两个纯函数：一处生产（tools 节点），一处校验。12 条退出路径
逐条跑一遍，进 checkpoint 的 messages 不许留孤儿。
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from tests.agent import test_permission_gating as pg
from tests.helpers.request_scope import invoke_tools_node
from topdown_agent.agent import tool_registry
from topdown_agent.agent.compaction_config import TOOL_RESULT_SPILL_CHARS
from topdown_agent.agent.heal import find_orphan_tool_calls, find_orphan_tool_messages
from topdown_agent.agent.permissions import PermissionDecision


# ── 断言器 ───────────────────────────────────────────────────────────────────

def assert_no_orphans(messages: list, label: str) -> None:
    calls = find_orphan_tool_calls(messages)
    msgs = find_orphan_tool_messages(messages)
    assert calls == [], f"{label}：{len(calls)} 个调用没有结果 —— 主力端点直接 400"
    assert msgs == [], f"{label}：{len(msgs)} 条结果没有对应调用 —— 主力端点直接 400"


def _answered(messages: list) -> dict[str, str]:
    """``tool_call_id → error_code``（成功记作 OK）。"""
    out: dict[str, str] = {}
    for m in messages:
        if not isinstance(m, ToolMessage):
            continue
        try:
            out[m.tool_call_id] = json.loads(m.content).get("error_code") or "OK"
        except Exception:
            out[m.tool_call_id] = "OK"
    return out


# ── 夹具 ─────────────────────────────────────────────────────────────────────

class _FakeTool:
    def __init__(self, name: str, fn) -> None:
        self.name = name
        self._fn = fn

    async def ainvoke(self, args: dict, config=None) -> str:
        return await self._fn(args)


def _tool(name: str, payload: dict | None = None, *, delay: float = 0.0,
          calls: list | None = None) -> _FakeTool:
    async def _fn(args: dict) -> str:
        if calls is not None:
            calls.append(name)
        if delay:
            await asyncio.sleep(delay)
        return json.dumps(payload or {"ok": True, "kind": "data", "tool": name})
    return _FakeTool(name, _fn)


def _register(monkeypatch, name: str, *, risk: str = "low", read_only: bool = True) -> None:
    monkeypatch.setitem(tool_registry.TOOL_POLICY, name,
                        tool_registry.ToolPolicy(risk=risk, read_only=read_only))


def _graph(tmp_path: Path, monkeypatch, tools: list[_FakeTool], responses: list):
    monkeypatch.setattr(pg, "build_agent_tools", lambda adapter: tools)
    return pg._build_graph(tmp_path, responses)


def _ai(calls: list[tuple[str, dict, str]]) -> AIMessage:
    return AIMessage(content="", tool_calls=[
        {"name": n, "args": a, "id": i, "type": "tool_call"} for n, a, i in calls])


def _state(text: str, mode: str = "auto") -> dict:
    return {"messages": [HumanMessage(content=text)], "approval_mode": mode,
            "pending_approval": None, "approved_call_ids": []}


# ── 路径 1：正常执行 ────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_path_01_normal_execution(tmp_path: Path, monkeypatch) -> None:
    for n in ("r_one", "r_two"):
        _register(monkeypatch, n)
    tools = [_tool("r_one"), _tool("r_two")]
    compiled = _graph(tmp_path, monkeypatch, tools,
                      [_ai([("r_one", {}, "c1"), ("r_two", {}, "c2")]),
                       AIMessage(content="都读完了。")])
    cfg = {"configurable": {"thread_id": "inv-01"}}
    await compiled.ainvoke(_state("读两份"), cfg)
    snap = await compiled.aget_state(cfg)

    assert snap.next == ()
    assert_no_orphans(snap.values["messages"], "正常执行")
    assert _answered(snap.values["messages"]) == {"c1": "OK", "c2": "OK"}


# ── Path 2: escalation ───────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_path_02_escalated(tmp_path: Path, monkeypatch) -> None:
    _register(monkeypatch, "w_fail", read_only=False)
    tools = [_tool("w_fail", {"ok": False, "kind": "error",
                              "error_code": "SOMETHING_BROKE", "retryable": True})]
    compiled = _graph(tmp_path, monkeypatch, tools, [
        _ai([("w_fail", {}, "c1")]),
        _ai([("w_fail", {}, "c2")]),
        _ai([("w_fail", {}, "c3")]),
        AIMessage(content="Three attempts failed, stopping."),
    ])
    cfg = {"configurable": {"thread_id": "inv-02"}}
    await compiled.ainvoke({**_state("try three times"), "request_id": "req-02"}, cfg)
    snap = await compiled.aget_state(cfg)

    assert_no_orphans(snap.values["messages"], "escalation")
    assert _answered(snap.values["messages"]) == {
        "c1": "SOMETHING_BROKE", "c2": "SOMETHING_BROKE", "c3": "ESCALATED"}
    assert snap.values["tool_failures"]["escalated"]["tool"] == "w_fail"


# ── Path 2b: escalated call does not abort siblings in the same batch ─────────

@pytest.mark.asyncio
async def test_path_02b_escalation_blocks_one_call_siblings_still_run(
    tmp_path: Path, monkeypatch,
) -> None:
    """Two prior identical failures pre-escalate only the matching call; siblings run."""
    from topdown_agent.agent import retry_ledger

    _register(monkeypatch, "w_fail", read_only=False)
    _register(monkeypatch, "r_ok")
    ran: list = []
    failed = {"ok": False, "kind": "error", "error_code": "RUNTIME_ERROR",
              "message": "boom", "retryable": True}
    tools = [_tool("w_fail", failed), _tool("r_ok", calls=ran)]

    ledger: dict | None = None
    for cid in ("h1", "h2"):
        ledger, _ = retry_ledger.record_batch(
            ledger,
            request_id="req-u-02b",
            calls=[{"id": cid, "name": "w_fail", "args": {}}],
            messages=[ToolMessage(content=json.dumps(failed), tool_call_id=cid, name="w_fail")],
        )

    compiled = _graph(tmp_path, monkeypatch, tools, [
        _ai([("w_fail", {}, "c1"), ("r_ok", {}, "c2"), ("r_ok", {}, "c3")]),
        AIMessage(content="First call was escalated; explaining."),
    ])
    cfg = {"configurable": {"thread_id": "inv-02b"}}
    await compiled.ainvoke({
        "messages": [HumanMessage(content="continue", id="u-02b")],
        "approval_mode": "auto",
        "pending_approval": None,
        "approved_call_ids": [],
        "request_id": "req-u-02b",
        "tool_failures": ledger,
    }, cfg)
    snap = await compiled.aget_state(cfg)

    assert_no_orphans(snap.values["messages"], "escalate-one")
    answered = _answered(snap.values["messages"])
    assert answered["c1"] == "ESCALATED"
    assert answered["c2"] == "OK" and answered["c3"] == "OK"
    assert ran == ["r_ok", "r_ok"]

    broken = next(m for m in snap.values["messages"]
                  if isinstance(m, ToolMessage) and m.tool_call_id == "c1")
    payload = json.loads(broken.content)
    assert payload.get("needs_human") is True
    assert "RUNTIME_ERROR" in payload["message"]
    assert "boom" in payload["message"]
    assert "w_fail" in payload["message"]


# ── 路径 3：未知工具 ────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_path_03_unknown_tool(tmp_path: Path, monkeypatch) -> None:
    _register(monkeypatch, "r_real")
    _register(monkeypatch, "ghost_tool")          # 有策略、没实现
    tools = [_tool("r_real")]
    compiled = _graph(tmp_path, monkeypatch, tools,
                      [_ai([("ghost_tool", {}, "c1"), ("r_real", {}, "c2")]),
                       AIMessage(content="那个工具不存在。")])
    cfg = {"configurable": {"thread_id": "inv-03"}}
    await compiled.ainvoke(_state("调一个不存在的"), cfg)
    snap = await compiled.aget_state(cfg)

    assert_no_orphans(snap.values["messages"], "未知工具")
    assert _answered(snap.values["messages"]) == {"c1": "TOOL_NOT_FOUND", "c2": "OK"}


# ── 路径 4：deny 批 ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_path_04_denied_batch(tmp_path: Path, monkeypatch) -> None:
    _register(monkeypatch, "w_deny", read_only=False)
    _register(monkeypatch, "r_ok")
    ran: list = []
    tools = [_tool("w_deny", calls=ran), _tool("r_ok", calls=ran)]

    def _fake_decide(name, args, state, *, workspace_root=None, **_kw):
        if name == "w_deny":
            return PermissionDecision(behavior="deny", reason="策略禁止",
                                      category=f"tool:{name}")
        return PermissionDecision(behavior="allow", reason="ok",
                                  category=f"tool:{name}")
    monkeypatch.setattr("topdown_agent.agent.graph.decide", _fake_decide)

    compiled = _graph(tmp_path, monkeypatch, tools,
                      [_ai([("w_deny", {}, "c1"), ("r_ok", {}, "c2")]),
                       AIMessage(content="没权限，我说明一下。")])
    cfg = {"configurable": {"thread_id": "inv-04"}}
    await compiled.ainvoke(_state("干点被禁的"), cfg)
    snap = await compiled.aget_state(cfg)

    assert ran == [], "被拒的批次一条都不该执行"
    assert_no_orphans(snap.values["messages"], "deny 批")
    assert _answered(snap.values["messages"]) == {
        "c1": "PERMISSION_DENIED", "c2": "BATCH_ABORTED"}


# ── 路径 5：预拒绝 + 同批已批准（缺陷 A 回归）────────────────────────────────

@pytest.mark.asyncio
async def test_path_05_pre_denied_plus_approved_sibling(
    tmp_path: Path, monkeypatch,
) -> None:
    """缺陷 A：A 本轮已被拒、B 刚被批准，同一批里两条都必须有结果。

    改之前 gate 走 await_approval 分支时把 `pre_denied_msgs` 整个丢掉，第二趟
    gate 只答 A —— B 既没执行也没结果，下一次 reason 就是主力端点的 400。
    """
    _register(monkeypatch, "w_gated", risk="high", read_only=False)
    ran: list = []
    tools = [_tool("w_gated", calls=ran)]
    args_a = {"which": "A"}
    args_b = {"which": "B"}

    first = _ai([("w_gated", args_a, "tc-A1")])
    reemit = _ai([("w_gated", args_a, "tc-A2"), ("w_gated", args_b, "tc-B")])
    compiled = _graph(tmp_path, monkeypatch, tools,
                      [first, reemit, AIMessage(content="A 不做，B 做完了。")])
    cfg = {"configurable": {"thread_id": "inv-05"}}

    await compiled.ainvoke(_state("做 A", "interactive"), cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == ("await_approval",)
    aid_a = snap.values["pending_approval"]["approval_id"]

    # 用户拒绝 A —— A 的 approval_id 进 denied_approval_ids
    await compiled.ainvoke(
        Command(resume={"approved": False, "approval_id": aid_a}), cfg)
    snap = await compiled.aget_state(cfg)
    # 模型重发 [A, B]；A 被预拒绝直接答，B 落审批
    assert snap.next == ("await_approval",), snap.next
    assert snap.values["pending_approval"]["tc_id"] == "tc-B"
    aid_b = snap.values["pending_approval"]["approval_id"]

    await compiled.ainvoke(
        Command(resume={"approved": True, "approval_id": aid_b,
                        "confirmed_params": {}}), cfg)
    snap = await compiled.aget_state(cfg)

    assert snap.next == ()
    assert_no_orphans(snap.values["messages"], "预拒绝 + 同批已批准")
    answered = _answered(snap.values["messages"])
    assert answered["tc-A1"] == "APPROVAL_REJECTED"
    assert answered["tc-A2"] == "APPROVAL_REJECTED"
    assert answered["tc-B"] == "OK"
    assert ran == ["w_gated"], "被批准的 B 必须真的执行，且只执行一次"


# ── 路径 6：verr + 兄弟（缺陷 B 回归）───────────────────────────────────────

@pytest.mark.asyncio
async def test_path_06_validation_error_answers_the_siblings(
    tmp_path: Path, monkeypatch,
) -> None:
    """缺陷 B：预检失败只答被门住的那一条，同批兄弟全成孤儿。"""
    _register(monkeypatch, "w_gated", risk="high", read_only=False)
    _register(monkeypatch, "r_sib")
    ran: list = []
    tools = [_tool("w_gated", calls=ran), _tool("r_sib", calls=ran)]

    def _bad_card(tc_name, tc_args, thread_id, tc_id, **kw):
        return None, {"ok": False, "kind": "error",
                      "error_code": "VALIDATION_FAILED",
                      "message": "参数预检失败，请修正后重试",
                      "errors": [{"field": "which", "message": "bad"}]}
    monkeypatch.setattr("topdown_agent.agent.graph.build_generic_approval", _bad_card)

    compiled = _graph(tmp_path, monkeypatch, tools,
                      [_ai([("w_gated", {}, "c1"), ("r_sib", {}, "c2")]),
                       AIMessage(content="参数不对，我改一下。")])
    cfg = {"configurable": {"thread_id": "inv-06"}}
    await compiled.ainvoke(_state("两件事", "interactive"), cfg)
    snap = await compiled.aget_state(cfg)

    assert snap.next == ()
    assert ran == [], "预检失败的批次一条都不该执行"
    assert_no_orphans(snap.values["messages"], "verr + 兄弟")
    assert _answered(snap.values["messages"]) == {
        "c1": "VALIDATION_FAILED", "c2": "BATCH_ABORTED"}


# ── 路径 7：审批拒绝 ────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_path_07_approval_rejected(tmp_path: Path, monkeypatch) -> None:
    _register(monkeypatch, "w_gated", risk="high", read_only=False)
    _register(monkeypatch, "r_sib")
    ran: list = []
    tools = [_tool("w_gated", calls=ran), _tool("r_sib", calls=ran)]
    compiled = _graph(tmp_path, monkeypatch, tools,
                      [_ai([("w_gated", {}, "c1"), ("r_sib", {}, "c2")]),
                       AIMessage(content="好的，不做了。")])
    cfg = {"configurable": {"thread_id": "inv-07"}}
    await compiled.ainvoke(_state("两件事", "interactive"), cfg)
    snap = await compiled.aget_state(cfg)
    aid = snap.values["pending_approval"]["approval_id"]

    await compiled.ainvoke(Command(resume={"approved": False, "approval_id": aid}), cfg)
    snap = await compiled.aget_state(cfg)

    assert snap.next == ()
    assert ran == []
    assert_no_orphans(snap.values["messages"], "审批拒绝")
    assert _answered(snap.values["messages"]) == {
        "c1": "APPROVAL_REJECTED", "c2": "BATCH_ABORTED"}


# ── 路径 8：审批过期 ────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_path_08_approval_expired(tmp_path: Path, monkeypatch) -> None:
    _register(monkeypatch, "w_gated", risk="high", read_only=False)
    _register(monkeypatch, "r_sib")
    ran: list = []
    tools = [_tool("w_gated", calls=ran), _tool("r_sib", calls=ran)]

    def _stale_card(tc_name, tc_args, thread_id, tc_id, **kw):
        from topdown_agent.agent.approval import compute_approval_id
        return {
            "approval_id": compute_approval_id(thread_id, tc_name, tc_args),
            "action": "permission", "tool_names": [tc_name], "rationale": "r",
            "permission": {"category": f"tool:{tc_name}", "reason": "r", "tool": tc_name},
            "params": dict(tc_args),
            "created_at": "2020-01-01T00:00:00+00:00",
            "expires_at": "2020-01-02T00:00:00+00:00",     # 早就过期
        }, None
    monkeypatch.setattr("topdown_agent.agent.graph.build_generic_approval", _stale_card)

    compiled = _graph(tmp_path, monkeypatch, tools,
                      [_ai([("w_gated", {}, "c1"), ("r_sib", {}, "c2")]),
                       AIMessage(content="审批过期了。")])
    cfg = {"configurable": {"thread_id": "inv-08"}}
    await compiled.ainvoke(_state("两件事", "interactive"), cfg)
    snap = await compiled.aget_state(cfg)
    aid = snap.values["pending_approval"]["approval_id"]

    await compiled.ainvoke(
        Command(resume={"approved": True, "approval_id": aid, "confirmed_params": {}}), cfg)
    snap = await compiled.aget_state(cfg)

    assert snap.next == ()
    assert ran == []
    assert_no_orphans(snap.values["messages"], "审批过期")
    assert _answered(snap.values["messages"]) == {
        "c1": "APPROVAL_EXPIRED", "c2": "BATCH_ABORTED"}


# ── 路径 9：审批 ID 不符 ────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_path_09_approval_id_mismatch(tmp_path: Path, monkeypatch) -> None:
    _register(monkeypatch, "w_gated", risk="high", read_only=False)
    _register(monkeypatch, "r_sib")
    ran: list = []
    tools = [_tool("w_gated", calls=ran), _tool("r_sib", calls=ran)]
    compiled = _graph(tmp_path, monkeypatch, tools,
                      [_ai([("w_gated", {}, "c1"), ("r_sib", {}, "c2")]),
                       AIMessage(content="ID 不对。")])
    cfg = {"configurable": {"thread_id": "inv-09"}}
    await compiled.ainvoke(_state("两件事", "interactive"), cfg)

    await compiled.ainvoke(
        Command(resume={"approved": True, "approval_id": "approval:wrong",
                        "confirmed_params": {}}), cfg)
    snap = await compiled.aget_state(cfg)

    assert snap.next == ()
    assert ran == []
    assert_no_orphans(snap.values["messages"], "审批 ID 不符")
    assert _answered(snap.values["messages"]) == {
        "c1": "APPROVAL_EXPIRED", "c2": "BATCH_ABORTED"}


# ── 路径 10：取消（P1）──────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_path_10_cancel_answers_the_whole_batch(
    tmp_path: Path, monkeypatch,
) -> None:
    """用户点 Stop：已完成的用真结果，没跑完的补 CANCELLED，checkpoint 无孤儿。"""
    for n in ("r_quick", "r_slow"):
        _register(monkeypatch, n)
    tools = [_tool("r_quick", delay=0.02), _tool("r_slow", delay=5.0)]
    compiled = _graph(tmp_path, monkeypatch, tools,
                      [_ai([("r_quick", {}, "c1"), ("r_slow", {}, "c2")]),
                       AIMessage(content="不该走到这里。")])
    cfg = {"configurable": {"thread_id": "inv-10"}}

    task = asyncio.create_task(compiled.ainvoke(_state("读两份"), cfg))
    await asyncio.sleep(0.6)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass

    snap = await compiled.aget_state(cfg)
    assert_no_orphans(snap.values["messages"], "取消")
    answered = _answered(snap.values["messages"])
    assert answered["c1"] == "OK"
    assert answered["c2"] == "CANCELLED"
    # 点了 Stop 之后不该再调一次模型
    assert snap.next == ()
    assert not any(isinstance(m, AIMessage) and m.content == "不该走到这里。"
                   for m in snap.values["messages"])


# ── 路径 11：压缩后模型真正看到的那一份 ─────────────────────────────────────

@pytest.mark.asyncio
async def test_path_11_the_prompt_the_model_is_shown_has_no_orphans(
    tmp_path: Path, monkeypatch,
) -> None:
    """checkpoint 干净还不够 —— 真正发给端点的是 compact 算出来的视图。"""
    for n in ("r_one", "r_two"):
        _register(monkeypatch, n)
    tools = [_tool("r_one"), _tool("r_two")]
    seen: list = []
    monkeypatch.setattr(pg, "build_agent_tools", lambda adapter: tools)
    compiled = pg._build_graph(
        tmp_path,
        [_ai([("r_one", {}, "c1"), ("r_two", {}, "c2")]),
         AIMessage(content="读完了。")],
        seen=seen,
    )
    cfg = {"configurable": {"thread_id": "inv-11"}}
    await compiled.ainvoke(_state("读两份"), cfg)

    assert len(seen) == 2, "模型应被调两次：发调用、看结果"
    prompt = seen[-1]
    assert any(isinstance(m, ToolMessage) for m in prompt), "视图里应有工具结果"
    assert_no_orphans(prompt, "压缩后视图（模型看到的 prompt）")


# ── 路径 12：L0 落盘之后 ────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_path_12_after_l0_spill(tmp_path: Path, monkeypatch) -> None:
    _register(monkeypatch, "r_big")
    _register(monkeypatch, "r_small")
    big = {"ok": True, "kind": "data", "blob": "X" * (TOOL_RESULT_SPILL_CHARS + 10)}
    tools = [_tool("r_big", big), _tool("r_small")]
    compiled = _graph(tmp_path, monkeypatch, tools,
                      [_ai([("r_big", {}, "c1"), ("r_small", {}, "c2")]),
                       AIMessage(content="读完了。")])
    cfg = {"configurable": {"thread_id": "inv-12"}}
    await compiled.ainvoke(_state("读一份大的"), cfg)
    snap = await compiled.aget_state(cfg)

    tool_msgs = [m for m in snap.values["messages"] if isinstance(m, ToolMessage)]
    assert str(tool_msgs[0].content).startswith("<persisted-tool-result"), "没落盘"
    assert_no_orphans(snap.values["messages"], "L0 落盘后")
    assert [m.tool_call_id for m in tool_msgs] == ["c1", "c2"]


# ── 路径 13：用户 hook 拦下一条（M6 §4，R7）────────────────────────────────

@pytest.mark.asyncio
async def test_path_13_user_hook_block_keeps_the_batch_complete(
    tmp_path: Path, monkeypatch,
) -> None:
    """第 13 条退出路径：`PreToolUse` 钩子拒了一条。

    新增一个拒绝点就等于新增一条「调用没被执行」的路径，而这份不变量说的是
    「没被执行」和「没有结果」是两件事。前十二条路径证明不了第十三条——判据本身
    换了形状（拒绝来自图外部的一段脚本，不是 gate 的裁决）。
    """
    from topdown_agent.agent import hooks
    from topdown_agent.agent.hooks import GateContext, GateOutcome

    _register(monkeypatch, "r_one")
    _register(monkeypatch, "r_two")
    ran: list = []
    tools = [_tool("r_one", calls=ran), _tool("r_two", calls=ran)]
    compiled = _graph(tmp_path, monkeypatch, tools,
                      [_ai([("r_one", {}, "c1"), ("r_two", {}, "c2")]),
                       AIMessage(content="一个被拦了。")])

    async def deny_r_one(ctx: GateContext) -> GateOutcome:
        if ctx.tool_name == "r_one":
            return GateOutcome(block=True, reason="本机不允许")
        return GateOutcome()

    hooks.register_gate(hooks.PRE_TOOL_USE, deny_r_one)
    try:
        cfg = {"configurable": {"thread_id": "inv-13"}}
        await compiled.ainvoke(_state("跑两个"), cfg)
        snap = await compiled.aget_state(cfg)
    finally:
        hooks.reset_hooks_for_tests()

    assert ran == ["r_two"]
    assert _answered(snap.values["messages"]) == {"c1": "HOOK_BLOCKED", "c2": "OK"}
    assert_no_orphans(snap.values["messages"], "hook 拦下一条")


# ── 额外：裁决在恢复中丢失时不得放行 ────────────────────────────────────────

@pytest.mark.asyncio
async def test_missing_verdict_aborts_instead_of_executing(
    tmp_path: Path, monkeypatch,
) -> None:
    """`batch_verdicts` 不进 checkpoint：进程在 gate 与 tools 之间重启，tools 读到
    空裁决。这时按「整批未执行、可重试」答复，而不是把刚被拒的调用当成已放行。"""
    _register(monkeypatch, "w_any", read_only=False)
    ran: list = []
    tools = [_tool("w_any", calls=ran)]
    monkeypatch.setattr(pg, "build_agent_tools", lambda adapter: tools)
    compiled = pg._build_graph(tmp_path, [AIMessage(content="x")])
    node = compiled.builder.nodes["tools"].runnable

    last_ai = _ai([("w_any", {}, "c1"), ("w_any", {}, "c2")])
    out = await invoke_tools_node(
        node,
        {"messages": [last_ai], "elevated_paths": []},
        {"configurable": {"thread_id": "inv-lost"}},
    )

    assert ran == []
    assert _answered(out.update["messages"]) == {
        "c1": "BATCH_ABORTED", "c2": "BATCH_ABORTED"}
    assert_no_orphans([last_ai] + out.update["messages"], "裁决丢失")
