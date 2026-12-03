"""M2 §4 —— `task` 子 agent：只读白名单、权限继承、双预算、结构化返回。

这些用例一次真模型调用都不发：子 agent 的模型是脚本化的，工具是假的，所以断言
的是**接线**（谁被拒、谁真跑了、结果是什么形状），不是模型的判断力。
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from topdown_agent.agent import permissions
from topdown_agent.agent.tool_registry import TOOL_POLICY, policy_for
from topdown_agent.agent.tools import task as task_mod
from topdown_agent.agent.tools.task import TASK_TOOL_ALLOWLIST, build_task_tools


# ── 夹具 ─────────────────────────────────────────────────────────────────────

class _FakeTool:
    """一个记账用的假工具：记下每次收到的 args，回一条成功信封。"""

    def __init__(self, name: str, payload: dict | None = None) -> None:
        self.name = name
        self.calls: list[dict] = []
        self._payload = payload or {"ok": True, "kind": "data"}

    async def ainvoke(self, args: dict, config=None) -> str:
        self.calls.append(dict(args))
        return json.dumps(self._payload)


class _ScriptedModel:
    """按脚本逐轮回一条 AIMessage；脚本用完就一直回最后一条。"""

    def __init__(self, script: list) -> None:
        self.script = list(script)
        self.seen: list[list] = []

    async def ainvoke(self, messages, config=None):
        self.seen.append(list(messages))
        item = self.script[min(len(self.seen) - 1, len(self.script) - 1)]
        if isinstance(item, Exception):
            raise item
        return item


def _call(name: str, args: dict, call_id: str = "s1") -> AIMessage:
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": args, "id": call_id, "type": "tool_call"}])


def _adapter(root: Path) -> MagicMock:
    adapter = MagicMock()
    adapter.get_workspace_for_thread = AsyncMock(
        return_value=SimpleNamespace(root=root))
    return adapter


def _build(monkeypatch, root: Path, script: list, siblings: list) -> tuple:
    model = _ScriptedModel(script)
    monkeypatch.setattr(task_mod, "_bound_model", lambda subtools: model)
    tool = build_task_tools(_adapter(root), siblings)[0]
    return tool, model


_CFG = {"configurable": {"thread_id": "t-task"}}


async def _run(tool, **kwargs) -> dict:
    payload = {"instruction": "查清楚这批运行里哪几步失败了", **kwargs}
    return json.loads(await tool.ainvoke(payload, _CFG))


# ── 白名单本身 ───────────────────────────────────────────────────────────────

def test_the_allowlist_is_read_only() -> None:
    """P4：v1 白名单全只读。`bash` 是唯一一个静态标注为写、逐条命令判定的——
    所以它在表里是 read_only=False，实际能不能跑由前缀引擎逐条回答。"""
    assert TASK_TOOL_ALLOWLIST <= set(TOOL_POLICY)
    for name in sorted(TASK_TOOL_ALLOWLIST - {"bash"}):
        assert policy_for(name).read_only is True, name
    assert policy_for("bash").read_only is False
    assert permissions.is_read_only("bash", {"commands": "ls -l"}) is True
    assert permissions.is_read_only("bash", {"commands": "rm -rf build"}) is False


def test_the_allowlist_excludes_everything_that_changes_anything() -> None:
    for name in ("write_file", "edit_file", "file_delete", "edit_workflow",
                 "run_workflow", "start_autosearch", "manage_autosearch",
                 "create_skill", "register_toolpack", "task"):
        assert name not in TASK_TOOL_ALLOWLIST, name


def test_task_is_built_last_so_it_cannot_reach_itself() -> None:
    """子 agent 的工具表是 `task` 之前那些工具的只读子集——这是「不会自我递归」
    的构造性保证，不是一条约定。"""
    from topdown_agent.agent.tools import build_agent_tools
    names = [t.name for t in build_agent_tools(MagicMock())]
    assert names[-1] == "task"
    assert TASK_TOOL_ALLOWLIST <= set(names[:-1])


# ── 只读闸 ───────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_tool_outside_the_allowlist_is_refused_and_never_runs(
    tmp_path: Path, monkeypatch,
) -> None:
    writer = _FakeTool("write_file")
    tool, model = _build(
        monkeypatch, tmp_path,
        [_call("write_file", {"file_path": "a.txt", "content": "x"}),
         AIMessage(content="写不了，交回给你。")],
        [writer],
    )
    result = await _run(tool)

    assert writer.calls == [], "被拒的调用绝不能真的跑"
    answered = [m for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert json.loads(answered[0].content)["error_code"] == "TOOL_NOT_ALLOWED_IN_SUBAGENT"
    assert result["ok"] is True and result["data"]["stopped_by"] == "done"


@pytest.mark.asyncio
async def test_a_writing_bash_command_is_refused_but_a_read_only_one_runs(
    tmp_path: Path, monkeypatch,
) -> None:
    """R10 的形状：子 agent 撞到要审批/会写的调用，返回失败、继续干活，
    **不** interrupt——interrupt 会让整个 tools 节点在恢复时重跑。"""
    bash = _FakeTool("bash")
    tool, model = _build(
        monkeypatch, tmp_path,
        [_call("bash", {"commands": "rm -rf build"}, "s1"),
         _call("bash", {"commands": "ls -l"}, "s2"),
         AIMessage(content="- 只读那条跑了")],
        [bash],
    )
    result = await _run(tool)

    assert [c["commands"] for c in bash.calls] == ["ls -l"]
    refused = [m for m in model.seen[1] if isinstance(m, ToolMessage)]
    assert json.loads(refused[0].content)["error_code"] == "APPROVAL_REQUIRED_IN_SUBAGENT"
    assert result["data"]["stopped_by"] == "done"


@pytest.mark.asyncio
async def test_the_permission_call_is_always_made_in_auto_mode(
    tmp_path: Path, monkeypatch,
) -> None:
    """权限只继承、不放大，而且 mode 强制 auto：子 agent 弹不出审批卡，
    所以「ask」必须落成一个它能汇报的拒绝，而不是一个会去问用户的模式。"""
    seen_states: list[dict] = []

    def _spy(name, args, state, *, workspace_root, facts=None):
        seen_states.append(dict(state))
        return permissions.PermissionDecision("allow", "test")

    monkeypatch.setattr(task_mod, "decide", _spy)
    reader = _FakeTool("read_file")
    tool, _ = _build(monkeypatch, tmp_path,
                     [_call("read_file", {"file_path": "a.txt"}),
                      AIMessage(content="读完了")], [reader])
    await _run(tool, parent_permissions={
        "approval_mode": "interactive",
        "approved_categories": ["tool:bash"],
        "elevated_paths": ["/data/raw"],
    })

    assert seen_states[0]["approval_mode"] == "auto"
    assert seen_states[0]["approved_categories"] == ["tool:bash"]
    # 越界读要用的提权路径原样传给了受边界检查的工具。
    assert reader.calls[0]["elevated_paths"] == ["/data/raw"]


# ── 双预算 ───────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_the_round_budget_returns_a_partial_result_instead_of_raising(
    tmp_path: Path, monkeypatch,
) -> None:
    reader = _FakeTool("read_file")
    tool, _ = _build(monkeypatch, tmp_path,
                     [_call("read_file", {"file_path": "a.txt"})], [reader])
    # The closing summary call (g6fixQ1) gets its own scripted model: no provider here.
    monkeypatch.setattr(task_mod, "_summary_model",
                        lambda: _ScriptedModel([AIMessage(content="partial findings")]))
    result = await _run(tool)

    assert result["ok"] is True
    assert result["data"]["summary"] == "partial findings"
    assert result["data"]["iterations"] == task_mod.TASK_MAX_ITERATIONS == 12
    assert result["data"]["stopped_by"] == "budget"
    assert len(reader.calls) == 12


@pytest.mark.asyncio
async def test_the_wall_clock_stops_it(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(task_mod, "TASK_WALL_CLOCK_S", -1.0)
    reader = _FakeTool("read_file")
    tool, _ = _build(monkeypatch, tmp_path,
                     [_call("read_file", {"file_path": "a.txt"})], [reader])
    result = await _run(tool)

    assert result["data"]["stopped_by"] == "timeout"
    assert result["data"]["iterations"] == 0 and reader.calls == []


@pytest.mark.asyncio
async def test_a_model_failure_comes_back_as_a_result_not_an_exception(
    tmp_path: Path, monkeypatch,
) -> None:
    tool, _ = _build(monkeypatch, tmp_path, [RuntimeError("endpoint down")], [])
    result = await _run(tool)

    assert result["ok"] is False
    assert result["error_code"] == "SUBAGENT_FAILED" and result["next_step"]
    # The provider's own error text stays in the log, not in the receipt.
    assert "endpoint down" not in json.dumps(result)
    assert result["data"]["stopped_by"] == "blocked"


# ── 结构化返回与落盘 ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_finished_task_returns_summary_findings_and_the_files_it_read(
    tmp_path: Path, monkeypatch,
) -> None:
    reader = _FakeTool("read_file")
    lister = _FakeTool("list_directory")
    report = ("两步失败了，都是缺输入。\n"
              "- topfd 缺 mzML（见 jobs/aa/.run/status.json）\n"
              "- toppic 没跑（上游失败，见同一个 status.json）")
    tool, _ = _build(
        monkeypatch, tmp_path,
        [_call("read_file", {"file_path": "jobs/aa/.run/status.json"}, "s1"),
         _call("list_directory", {"dir_path": "jobs"}, "s2"),
         AIMessage(content=report)],
        [reader, lister],
    )
    data = (await _run(tool))["data"]

    assert data["summary"] == report
    assert data["findings"] == [
        "topfd 缺 mzML（见 jobs/aa/.run/status.json）",
        "toppic 没跑（上游失败，见同一个 status.json）",
    ]
    # files_read 是**观察**来的（子 agent 真的传了这些路径），不是它自己声称的。
    assert data["files_read"] == ["jobs/aa/.run/status.json", "jobs"]
    assert data["iterations"] == 3 and data["stopped_by"] == "done"


@pytest.mark.asyncio
async def test_the_transcript_is_persisted_and_only_its_path_comes_back(
    tmp_path: Path, monkeypatch,
) -> None:
    reader = _FakeTool("read_file", {"ok": True, "kind": "data",
                                     "body": "SUBAGENT-ONLY-PAYLOAD"})
    tool, _ = _build(monkeypatch, tmp_path,
                     [_call("read_file", {"file_path": "a.txt"}),
                      AIMessage(content="读完了")], [reader])
    data = (await _run(tool))["data"]

    assert data["transcript"].startswith(".msryzen/state/threads/t-task/subagents/")
    assert data["transcript"].endswith(".jsonl")
    assert not (tmp_path / ".msryzen/state/subagents").exists()
    rows = [json.loads(line) for line in
            (tmp_path / data["transcript"]).read_text(encoding="utf-8").splitlines()]
    assert [r["role"] for r in rows] == [
        "SystemMessage", "HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
    # 工具正文留在盘上，回给父 agent 的结果里没有它。
    assert "SUBAGENT-ONLY-PAYLOAD" in rows[3]["content"]
    assert "SUBAGENT-ONLY-PAYLOAD" not in json.dumps(data)


@pytest.mark.asyncio
async def test_without_a_workspace_the_result_still_comes_back(
    tmp_path: Path, monkeypatch,
) -> None:
    """落不了盘不是丢掉一次调查的理由。"""
    monkeypatch.setattr(task_mod, "_workspace_root", AsyncMock(return_value=None))
    tool, _ = _build(monkeypatch, tmp_path, [AIMessage(content="答完了")], [])
    data = (await _run(tool))["data"]

    assert data["transcript"] == "" and data["summary"] == "答完了"


# ── 主线程 ───────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_the_subagent_messages_never_enter_the_parent_thread(
    tmp_path: Path, monkeypatch,
) -> None:
    """m2-b 判据：跑一次 task，主线程只多 1 条 AIMessage + 1 条 ToolMessage。"""
    from tests.agent import test_permission_gating as pg

    monkeypatch.setattr(task_mod, "_bound_model", lambda subtools: _ScriptedModel(
        [_call("read_file", {"file_path": "a.txt"}),
         AIMessage(content="SUBAGENT-SAID-THIS")]))
    compiled = pg._build_graph(tmp_path, [
        _call("task", {"instruction": "查一下"}, "tc-1"),
        AIMessage(content="子 agent 查完了。"),
    ])
    cfg = {"configurable": {"thread_id": "t-sub"}}
    await compiled.ainvoke({"messages": [HumanMessage(content="帮我查")],
                            "approval_mode": "auto",
                            "pending_approval": None}, cfg)
    snap = await compiled.aget_state(cfg)
    messages = snap.values["messages"]

    from topdown_agent.agent.turn_block import is_platform_context

    assert [m.__class__.__name__ for m in messages if not is_platform_context(m)] == [
        "HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
    (tool_msg,) = [m for m in messages if isinstance(m, ToolMessage)]
    assert tool_msg.name == "task" and tool_msg.tool_call_id == "tc-1"
    body = json.loads(tool_msg.content)
    assert body["kind"] == "subagent_result"
    # 子 agent 那一轮 read_file 的调用与结果都没有进主线程 —— 主线程里唯一的工具
    # 结果是 task 自己的那条。子 agent 的答案只作为**结果里的一个字段**回来，
    # 不是一条自己的消息。
    assert body["data"]["summary"] == "SUBAGENT-SAID-THIS"
    assert [m.name for m in messages if isinstance(m, ToolMessage)] == ["task"]
    assert not any(
        any(c["name"] == "read_file" for c in (getattr(m, "tool_calls", None) or []))
        for m in messages
    )


@pytest.mark.asyncio
async def test_ainvoke_with_demo_plan_rewrites_tool_call_id_and_preserves_fields() -> None:
    from topdown_agent.agent.tools import task_subagent_job

    seen: list[dict] = []

    class _ProbeTool:
        async def ainvoke(self, args: dict, config=None) -> str:
            seen.append(dict(config or {}))
            return str(args.get("x", ""))

    tool = _ProbeTool()
    orig_cfg = {
        "tags": ["keep-tag"],
        "configurable": {
            "thread_id": "th-1", "request_id": "req-1", "segment_id": "seg-1",
            "skill_scope": "task-abc123", "tool_call_id": "parent-tc", "custom": 42,
        },
    }
    await task_subagent_job.ainvoke_with_demo_plan(tool, {"x": "a"}, orig_cfg, None, tool_call_id="b1")
    await task_subagent_job.ainvoke_with_demo_plan(tool, {"x": "b"}, orig_cfg, None, tool_call_id="task-abc123-1-1")
    await task_subagent_job.ainvoke_with_demo_plan(tool, {"x": "c"}, orig_cfg, None)

    assert orig_cfg["configurable"]["tool_call_id"] == "parent-tc"
    assert seen[0]["configurable"]["tool_call_id"] == "task-abc123/b1"
    assert seen[1]["configurable"]["tool_call_id"] == "task-abc123-1-1"
    assert seen[2]["configurable"]["tool_call_id"].startswith("task-abc123-")
    assert seen[2]["configurable"]["tool_call_id"] != "parent-tc"
    for entry in seen:
        assert entry["tags"] == ["keep-tag"]
        cfg = entry["configurable"]
        assert (cfg["thread_id"], cfg["request_id"], cfg["segment_id"], cfg["custom"]) == ("th-1", "req-1", "seg-1", 42)


@pytest.mark.asyncio
async def test_investigate_real_bash_runs_when_parent_id_in_store_and_missing_id_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shutil
    import subprocess

    from tests.helpers.state import make_job_store, seed_thread, state_env
    from topdown_agent.agent import bash_rules
    from topdown_agent.agent.adapter import AgentAdapter
    from topdown_agent.agent.tools import bash_ops
    from topdown_agent.repos import agent_requests
    from topdown_agent.runtime import run_table

    has_bwrap = bool(
        shutil.which("bwrap")
        and subprocess.run(
            ["bwrap", "--unshare-user", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "true"],
            capture_output=True, check=False,
        ).returncode == 0
    )
    if not has_bwrap:
        pytest.skip("bwrap user namespaces unavailable")

    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws = tmp_path / "ws"
        ws.mkdir(parents=True, exist_ok=True)
        await seed_thread(store, "t-inv-real", ws)
        async with store.transaction() as tx:
            await agent_requests.insert(tx, {
                "request_id": "req-inv", "thread_id": "t-inv-real", "opened_by": "user",
                "user_message_id": "msg-inv", "state": "working",
            })
        await store.create_job_run(
            run_id="task-preseed", kind="subagent", thread_id="t-inv-real", request_id="req-inv",
            options={"idempotency_key": "tc:tc-inv-parent", "state": run_table.RUNNING, "notify": 0},
        )
        monkeypatch.setenv("TOPDOWN_UNSANDBOXED", "")
        monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
        monkeypatch.setattr(bash_ops, "is_desktop", lambda: False)
        adapter = AgentAdapter(MagicMock(), None, ws)
        adapter._jm = SimpleNamespace(_store=store)
        bash_tool = bash_ops.build_bash_tools(adapter)[0]

        script = [
            AIMessage(content="", tool_calls=[
                {"id": "inv-b1", "name": "bash", "args": {"commands": "echo INV_WITH_ID"}},
                {"id": "", "name": "bash", "args": {"commands": "echo INV_MISSING_ID"}},
            ]),
            AIMessage(content="- both ran"),
        ]
        tool, model = _build(monkeypatch, ws, script, [bash_tool])
        cfg = {"configurable": {
            "thread_id": "t-inv-real",
            "request_id": "req-inv",
            "segment_id": "seg-inv",
            "tool_call_id": "tc-inv-parent",
        }}
        res = json.loads(await tool.ainvoke({"instruction": "check workspace"}, cfg))
        assert res["ok"] is True
        tool_msgs = [m for m in model.seen[1] if isinstance(m, ToolMessage)]
        assert "INV_WITH_ID" in tool_msgs[0].content
        assert "[Command succeeded with exit code 0]" in tool_msgs[0].content
        assert "INV_MISSING_ID" in tool_msgs[1].content
        assert "[Command succeeded with exit code 0]" in tool_msgs[1].content
        assert tool_msgs[0].tool_call_id == "inv-b1"
        assert tool_msgs[1].tool_call_id.endswith("-1-1")
    finally:
        await store.close()
