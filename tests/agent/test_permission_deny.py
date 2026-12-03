"""Phase 3 Task 3.3: gate deny 拦截。

验证：当 permissions.decide() 对某工具返回 "deny" 时，
gate 不执行该工具，而是注入 error_code=="PERMISSION_DENIED" 的 ToolMessage，
应答整个批次并回到 reason（工具本体不执行）。

设计逻辑：
- reason 节点只调用 LLM；所有 decide() 都在 gate 进行。
- gate 看到 behavior=="deny" → 应答 PERMISSION_DENIED，路由回 reason，工具不进 tools_node。
- 这正好说明 deny 现在由 gate 兜底拦截，符合新流程。
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from tests.helpers.request_scope import compile_test_graph
from topdown_agent.agent.adapter import AgentAdapter, PreflightResult
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.permissions import PermissionDecision
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.runtime.models import JobRef


def _valid_preflight() -> PreflightResult:
    return PreflightResult(
        valid=True, normalized_params={}, param_catalog={},
        warnings_structured=[], command_preview=[], errors=[],
    )


def _build_graph(tmp_path: Path, responses):
    """Compiled graph with MemorySaver, fake model, mock adapter（与 test_permission_gating.py 相同搭法）。"""
    if isinstance(responses, AIMessage):
        responses = [responses]
    (tmp_path / "sample.mzML").touch()
    jm = Mock()
    jm.submit_step = AsyncMock(
        return_value=JobRef(
            job_id="n-001", node_id="n-001", root_id="r-001",
            output_dir="/ws/jobs/n-001", log_path=None, mode="job",
        )
    )
    jm.cancel = AsyncMock(return_value=True)
    jm.get_job = AsyncMock(return_value=None)
    jm.get_lineage_tree = AsyncMock(return_value=None)
    jm.export_agent_context = AsyncMock(return_value=None)

    store = Mock()
    store.get_node = AsyncMock(return_value=None)
    store.list_children = AsyncMock(return_value=[])
    store.list_roots_by_thread = AsyncMock(return_value=[])
    store.list_nodes_by_root = AsyncMock(return_value=[])
    jm._store = store

    svc = Mock()
    svc.introspect = Mock(return_value=Mock(param_schema={}))
    svc.validate = AsyncMock(
        return_value=Mock(valid=True, normalized_params={}, errors=(), warnings=(), command_preview=[])
    )

    adapter = AgentAdapter(jm, svc, tmp_path / "ws")
    adapter.build_tree_context_cached = AsyncMock(return_value="")
    adapter.build_recent_user_ops_block = AsyncMock(return_value="")
    adapter.build_canvas_summary = AsyncMock(return_value="")
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    adapter.preflight = AsyncMock(return_value=_valid_preflight())

    tools = build_agent_tools(adapter)
    call_count = 0

    async def fake_ainvoke(msgs, cfg=None):
        nonlocal call_count
        r = responses[min(call_count, len(responses) - 1)]
        call_count += 1
        return r

    bound = Mock()
    bound.ainvoke = fake_ainvoke
    model = Mock()
    model.bind_tools = Mock(return_value=bound)
    model.ainvoke = AsyncMock(return_value=AIMessage(content="summary"))

    graph = build_agent_graph(model, tools, adapter)
    compiled = compile_test_graph(graph, checkpointer=MemorySaver())
    return compiled


def _tool_call_response(name: str, args: dict) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": "tc-deny-1", "type": "tool_call"}],
    )


@pytest.mark.asyncio
async def test_gate_deny_injects_permission_denied(tmp_path: Path) -> None:
    """decide() 返回 deny → gate 注入 PERMISSION_DENIED，工具本体不执行。

    使用 load_skill：patch decide 让它总是返回 deny，gate 在 decide() 处
    拦截该批次（应答 PERMISSION_DENIED、路由回 reason），工具不进 tools_node。
    """
    resp_tool = _tool_call_response("load_skill", {"name": "topfd"})
    resp_done = AIMessage(content="完成。")
    compiled = _build_graph(tmp_path, [resp_tool, resp_done])

    _deny = PermissionDecision("deny", "blocked by test", None)

    # patch graph 模块里的 decide（gate 通过闭包引用它）
    with patch("topdown_agent.agent.graph.decide", return_value=_deny):
        cfg = {"configurable": {"thread_id": "t-deny-1"}}
        state = {
            "messages": [HumanMessage(content="lookup topfd")],
            "approval_mode": "auto",
            "pending_approval": None,
        }
        result = await compiled.ainvoke(state, cfg)

    # 找到 tool_call_id=="tc-deny-1" 的 ToolMessage
    all_msgs = result.get("messages") or []
    tool_msgs = [
        m for m in all_msgs
        if isinstance(m, ToolMessage) and m.tool_call_id == "tc-deny-1"
    ]
    assert len(tool_msgs) == 1, (
        f"期望恰好 1 条 ToolMessage(tool_call_id='tc-deny-1')，实际 {len(tool_msgs)}；"
        f"所有消息类型: {[type(m).__name__ for m in all_msgs]}"
    )
    payload = json.loads(tool_msgs[0].content)
    assert payload.get("error_code") == "PERMISSION_DENIED", (
        f"期望 error_code='PERMISSION_DENIED'，实际 payload: {payload}"
    )
    assert payload.get("ok") is False
    assert "retryable" not in payload and payload.get("needs_human") is True


@pytest.mark.asyncio
async def test_gate_deny_aborts_batch_and_tool_not_executed(tmp_path: Path) -> None:
    """deny 在 gate 拦截：工具不进 tools_node，图应答 PERMISSION_DENIED 后回 reason，
    第二轮 LLM 给文字回复 → 跑到完成（snap.next=()）。

    非执行语义靠 "恰好一条 PERMISSION_DENIED ToolMessage、没有第二条真实工具结果"
    这一不变量证明（若工具本体执行了会多出一条真实 load_skill 结果）。
    """
    resp_tool = _tool_call_response("load_skill", {"name": "topfd"})
    resp_done = AIMessage(content="完成。")
    (tmp_path / "sub2").mkdir(exist_ok=True)
    compiled = _build_graph(tmp_path / "sub2", [resp_tool, resp_done])

    _deny = PermissionDecision("deny", "blocked by test", None)

    with patch("topdown_agent.agent.graph.decide", return_value=_deny):
        cfg = {"configurable": {"thread_id": "t-deny-3"}}
        state = {
            "messages": [HumanMessage(content="lookup topfd")],
            "approval_mode": "auto",
            "pending_approval": None,
        }
        result = await compiled.ainvoke(state, cfg)
        snap = await compiled.aget_state(cfg)

    # gate 应答 deny 后回 reason，第二轮文字回复 → 跑到完成
    assert snap.next == (), f"期望图跑到完成（snap.next=()），实际 {snap.next}"

    # 恰好一条 tc-deny-1 的 ToolMessage，且是 PERMISSION_DENIED（说明工具本体没执行，
    # 否则会有第二条真实 load_skill 结果）。
    all_msgs = result.get("messages") or []
    tc_msgs = [
        m for m in all_msgs
        if isinstance(m, ToolMessage) and m.tool_call_id == "tc-deny-1"
    ]
    assert len(tc_msgs) == 1, (
        f"期望恰好 1 条 ToolMessage(tc-deny-1)，实际 {len(tc_msgs)}；"
        f"若工具本体执行了会多出一条真实结果"
    )
    assert json.loads(tc_msgs[0].content).get("error_code") == "PERMISSION_DENIED"


def test_a_path_with_a_nul_byte_is_denied_without_calling_it_a_credential_location():
    from topdown_agent.agent import permissions
    decision = permissions._sensitive_denial("read_file", {"file_path": "data\x00/notes.txt"}, None)
    assert decision is not None and decision.behavior == "deny"
    assert "illegal character" in decision.reason
    assert "credential" not in decision.reason and "\x00" not in decision.reason
