"""Demo deployment workspace isolation tests for tools_node and _resolve_workspace."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from tests.agent import test_permission_gating as pg
from tests.helpers.request_scope import compile_test_graph
from tests.helpers.state import make_job_store, seed_thread, state_env
from topdown_agent.agent import bash_rules
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools import bash_ops, file_ops, find_tools, python_kernel
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.thread_store import ThreadStore
from topdown_agent.workspace import WorkspaceNotSelectedError, WorkspaceResolver


def _ai_calls(calls: list[tuple[str, dict, str]]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": n, "args": a, "id": cid, "type": "tool_call"} for n, a, cid in calls],
    )


def _answered(messages: list) -> dict[str, str]:
    out: dict[str, str] = {}
    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue
        try:
            out[msg.tool_call_id] = json.loads(msg.content).get("error_code") or "OK"
        except (TypeError, ValueError):
            out[msg.tool_call_id] = "OK"
    return out


async def _setup_tools_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, demo: bool, seed_ws: bool):
    state_env(monkeypatch, tmp_path)
    if demo:
        monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(tmp_path / "presets.json"))
    else:
        monkeypatch.delenv("STUDIO_DEMO_PRESETS", raising=False)
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    monkeypatch.setattr(bash_ops, "is_desktop", lambda: False)

    shared_ws = tmp_path / "shared_ws"
    shared_ws.mkdir()
    session_ws = tmp_path / "session_ws"
    session_ws.mkdir()

    store = await make_job_store(tmp_path)
    thread_id = "demo-thread"
    if seed_ws:
        await seed_thread(store, thread_id, session_ws)

    svc = Mock()
    svc.list_tools.return_value = []
    svc.locate.return_value = ("/bin/true", None)
    jm = JobManager(service=svc, workspace_root=shared_ws, store=store, lineage_store=LineageStore())
    adapter = AgentAdapter(jm, svc, shared_ws, resolver=WorkspaceResolver(ThreadStore(store.database)))

    bash_roots: list[str] = []
    kernel_roots: list[str] = []

    async def fake_bash(cmd: str, *, workspace: str, timeout_s: int = 30, thread_id: str | None = None) -> str:
        bash_roots.append(workspace)
        return "[Command succeeded with exit code 0]"

    async def fake_kernel(tid: str, workspace: str):
        kernel_roots.append(workspace)
        return SimpleNamespace(
            execute=AsyncMock(return_value=python_kernel.kernel_host.ExecResult(ok=True, value="2", cwd=workspace)),
            reset=AsyncMock(),
        )

    monkeypatch.setattr(bash_ops, "run_sandboxed", fake_bash)
    monkeypatch.setattr(python_kernel.kernel_host, "get_kernel", fake_kernel)
    monkeypatch.setattr(find_tools, "_search", lambda *a, **kw: ([], 0))

    tools = (
        file_ops.build_file_tools(adapter)
        + bash_ops.build_bash_tools(adapter)
        + python_kernel.build_python_kernel_tools(adapter)
        + find_tools.build_find_tools(adapter)
    )
    return SimpleNamespace(
        adapter=adapter, store=store, tools=tools, shared_ws=shared_ws,
        session_ws=session_ws, thread_id=thread_id, bash_roots=bash_roots, kernel_roots=kernel_roots,
    )


async def _run_batch(env, calls: list[tuple[str, dict, str]]) -> dict[str, str]:
    responses = [_ai_calls(calls), AIMessage(content="done")]
    call_idx = 0

    async def fake_ainvoke(msgs, cfg=None):
        nonlocal call_idx
        reply = responses[min(call_idx, len(responses) - 1)]
        call_idx += 1
        return reply

    bound = Mock()
    bound.ainvoke = fake_ainvoke
    side = Mock()
    side.ainvoke = AsyncMock(return_value=AIMessage(content=""))
    model = Mock()
    model.bind_tools = Mock(side_effect=pg._bind_tools_router(bound, side, env.tools))
    model.ainvoke = AsyncMock(return_value=AIMessage(content="summary"))

    compiled = compile_test_graph(build_agent_graph(model, env.tools, env.adapter), checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": env.thread_id}}
    await compiled.ainvoke({"messages": [HumanMessage(content="run tools")], "approval_mode": "auto"}, cfg)
    snap = await compiled.aget_state(cfg)
    return _answered(snap.values["messages"])


@pytest.mark.asyncio
async def test_demo_without_workspace_rejects_representative_tools_without_touching_shared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = await _setup_tools_env(tmp_path, monkeypatch, demo=True, seed_ws=False)
    try:
        answered = await _run_batch(env, [
            ("list_directory", {"dir_path": "."}, "c-file"),
            ("bash", {"commands": "ls"}, "c-bash"),
            ("python_kernel", {"action": "exec", "code": "1 + 1"}, "c-py"),
            ("find_tools", {"op": "search", "query": "topfd"}, "c-find"),
        ])
        assert answered == {
            "c-file": "WORKSPACE_NOT_SELECTED",
            "c-bash": "WORKSPACE_NOT_SELECTED",
            "c-py": "WORKSPACE_NOT_SELECTED",
            "c-find": "WORKSPACE_NOT_SELECTED",
        }
        assert env.bash_roots == []
        assert env.kernel_roots == []
        assert not (env.shared_ws / ".msryzen").exists()

        find_tool = next(t for t in env.tools if t.name == "find_tools")
        direct_find = json.loads(await find_tool.ainvoke(
            {"op": "search", "query": "topfd"}, {"configurable": {"thread_id": env.thread_id}},
        ))
        assert direct_find["error_code"] == "WORKSPACE_NOT_SELECTED"

        with pytest.raises(WorkspaceNotSelectedError):
            await file_ops._resolve_workspace(env.adapter, {"configurable": {"thread_id": env.thread_id}})
    finally:
        await env.store.close()


@pytest.mark.asyncio
async def test_demo_with_workspace_runs_representative_tools_in_session_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = await _setup_tools_env(tmp_path, monkeypatch, demo=True, seed_ws=True)
    try:
        answered = await _run_batch(env, [
            ("list_directory", {"dir_path": "."}, "c-file"),
            ("bash", {"commands": "ls"}, "c-bash"),
            ("python_kernel", {"action": "exec", "code": "1 + 1"}, "c-py"),
            ("find_tools", {"op": "search", "query": "topfd"}, "c-find"),
        ])
        assert answered == {"c-file": "OK", "c-bash": "OK", "c-py": "OK", "c-find": "OK"}
        assert env.bash_roots == [str(env.session_ws.resolve())]
        assert env.kernel_roots == [str(env.session_ws.resolve())]
        assert not (env.shared_ws / ".msryzen").exists()
    finally:
        await env.store.close()


@pytest.mark.asyncio
async def test_non_demo_without_workspace_keeps_shared_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = await _setup_tools_env(tmp_path, monkeypatch, demo=False, seed_ws=False)
    try:
        answered = await _run_batch(env, [
            ("list_directory", {"dir_path": "."}, "c-file"),
            ("bash", {"commands": "ls"}, "c-bash"),
            ("python_kernel", {"action": "exec", "code": "1 + 1"}, "c-py"),
            ("find_tools", {"op": "search", "query": "topfd"}, "c-find"),
        ])
        assert answered == {
            "c-file": "WORKSPACE_NOT_SELECTED",
            "c-bash": "OK",
            "c-py": "OK",
            "c-find": "OK",
        }
        assert env.bash_roots == [str(env.shared_ws.resolve())]
        assert env.kernel_roots == [str(env.shared_ws.resolve())]
    finally:
        await env.store.close()
