"""Tests for task sub-agent profiles, policy routing, batch conflict gate, and bwrap scope."""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel

from tests.helpers.request_scope import compile_test_graph
from tests.helpers.state import make_job_store, seed_thread, state_env
from tests.models.conftest import ANTHROPIC_RECORD, FAKE_KEY, record_dict
from topdown_agent.agent import bash_rules, permissions, retry_ledger
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.mcp import config as mcp_config
from topdown_agent.agent.mcp import policy as mcp_policy
from topdown_agent.agent.tool_registry import OP_POLICY, ToolPolicy
from topdown_agent.agent.tools import bash_ops
from topdown_agent.agent.tools import task as task_mod
from topdown_agent.agent.tools._shared import StableStructuredTool
from topdown_agent.agent.tools.find_tools import FindToolsSchema
from topdown_agent.models import factory as model_factory
from topdown_agent.models.config import ModelRecord, ModelsConfig
from topdown_agent.models.secrets import write_secret
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.thread_store import ThreadStore
from topdown_agent.service import sandbox, sandbox_subagent
from topdown_agent.workspace import Workspace, layout


def _bwrap_works() -> bool:
    bwrap = shutil.which("bwrap")
    if not bwrap:
        return False
    proc = subprocess.run(
        [bwrap, "--unshare-user", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "true"],
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


_BWRAP_WORKS = _bwrap_works()


class _TaskArgs(BaseModel):
    instruction: str
    profile: str = "investigate"
    tool_name: str | None = None


class _RegArgs(BaseModel):
    path: str
    action: str = "register"


class _ReadArgs(BaseModel):
    file_path: str


class _DeleteArgs(BaseModel):
    file_path: str


def _make_batch_tools(calls: list[tuple[str, dict[str, Any]]]) -> list[BaseTool]:
    def _task_fn(instruction: str, profile: str = "investigate", tool_name: str | None = None) -> str:
        calls.append(("task", {"instruction": instruction, "profile": profile, "tool_name": tool_name}))
        return json.dumps({"ok": True, "kind": "subagent_result", "data": {"status": "ready_to_register"}})

    def _reg_fn(path: str, action: str = "register") -> str:
        calls.append(("register_toolpack", {"path": path, "action": action}))
        return json.dumps({"ok": True, "kind": "toolpack_registered"})

    def _read_fn(file_path: str) -> str:
        calls.append(("read_file", {"file_path": file_path}))
        return json.dumps({"ok": True, "kind": "data", "content": "ok"})

    def _del_fn(file_path: str) -> str:
        calls.append(("file_delete", {"file_path": file_path}))
        return json.dumps({"ok": True, "kind": "file_deleted"})

    return [
        StructuredTool.from_function(func=_task_fn, name="task", description="task", args_schema=_TaskArgs),
        StructuredTool.from_function(
            func=_reg_fn, name="register_toolpack", description="reg", args_schema=_RegArgs,
        ),
        StructuredTool.from_function(func=_read_fn, name="read_file", description="read", args_schema=_ReadArgs),
        StructuredTool.from_function(func=_del_fn, name="file_delete", description="del", args_schema=_DeleteArgs),
    ]


def _build_gate_graph(tmp_path: Path, tools: list[BaseTool], responses: list[AIMessage]):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    jm = Mock()
    jm.export_agent_context = AsyncMock(return_value=None)
    adapter = AgentAdapter(jm, Mock(), ws)
    adapter.build_tree_context_cached = AsyncMock(return_value="")
    adapter.build_recent_user_ops_block = AsyncMock(return_value="")
    adapter.build_canvas_summary = AsyncMock(return_value="")
    adapter.build_unresolved_failures_block = AsyncMock(return_value="")
    adapter.build_active_sweeps_block = AsyncMock(return_value="")
    adapter.get_workspace_for_thread = AsyncMock(return_value=Workspace(str(ws)))

    idx = 0

    async def _ainvoke(msgs: list[Any], cfg: Any = None) -> AIMessage:
        nonlocal idx
        reply = responses[min(idx, len(responses) - 1)]
        idx += 1
        return reply

    bound = Mock()
    bound.ainvoke = _ainvoke
    model = Mock()
    model.bind_tools = Mock(return_value=bound)
    model.ainvoke = AsyncMock(return_value=AIMessage(content="summary"))
    return compile_test_graph(build_agent_graph(model, tools, adapter), checkpointer=MemorySaver())


def test_task_op_policy_profiles() -> None:
    assert OP_POLICY["task.investigate"] == ToolPolicy(risk="medium", background="never")
    assert OP_POLICY["task.integrate_tool"] == ToolPolicy(risk="medium", background="auto")
    assert OP_POLICY["task.investigate"].read_only is False
    assert OP_POLICY["task.integrate_tool"].read_only is False


@pytest.mark.parametrize(
    ("args", "expected_key", "expected_cat"),
    [
        ({"instruction": "x"}, "task.investigate", "op:task.investigate"),
        ({"instruction": "x", "profile": ""}, "task.investigate", "op:task.investigate"),
        ({"instruction": "x", "profile": "investigate"}, "task.investigate", "op:task.investigate"),
        (
            {"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"},
            "task.integrate_tool",
            "op:task.integrate_tool",
        ),
        ({"instruction": "x", "action": "integrate_tool"}, "task.investigate", "op:task.investigate"),
        ({"instruction": "x", "profile": "unknown"}, "task", "tool:task"),
    ],
)
def test_task_policy_keys_and_decide_by_profile(
    args: dict[str, Any], expected_key: str, expected_cat: str,
) -> None:
    eff_key, pol = permissions._effective_policy("task", args)
    assert eff_key == expected_key
    assert pol is not None and pol.risk == "medium"
    assert permissions.is_read_only("task", args) is False

    auto_dec = permissions.decide("task", args, {"approval_mode": "auto"}, workspace_root=None)
    assert auto_dec.behavior == "allow"
    assert auto_dec.category == expected_cat

    ask_dec = permissions.decide("task", args, {"approval_mode": "interactive"}, workspace_root=None)
    assert ask_dec.behavior == "ask"
    assert ask_dec.category == expected_cat


def test_task_profile_grants_are_isolated_and_non_task_ignores_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    inv_granted = {"approval_mode": "interactive", "approved_categories": ["op:task.investigate"]}
    assert permissions.decide("task", {"instruction": "x"}, inv_granted, workspace_root=None).behavior == "allow"
    int_args = {"instruction": "x", "profile": "integrate_tool", "tool_name": "demo"}
    assert permissions.decide("task", int_args, inv_granted, workspace_root=None).behavior == "ask"

    int_granted = {"approval_mode": "interactive", "approved_categories": ["op:task.integrate_tool"]}
    assert permissions.decide("task", int_args, int_granted, workspace_root=None).behavior == "allow"
    assert permissions.decide("task", {"instruction": "x"}, int_granted, workspace_root=None).behavior == "ask"

    reg_args = {"path": ".msryzen/toolpacks/demo", "profile": "check"}
    reg_key, reg_pol = permissions._effective_policy("register_toolpack", reg_args)
    assert reg_key == "register_toolpack"
    assert reg_pol is not None and reg_pol.risk == "high"
    reg_dec = permissions.decide("register_toolpack", reg_args, {"approval_mode": "auto"}, workspace_root=None)
    assert reg_dec.behavior == "ask"
    assert reg_dec.code == "every_call"

    reg = tmp_path / ".msryzen/state/registry"
    reg.mkdir(parents=True)
    (reg / mcp_config.SERVERS_FILE).write_text(
        json.dumps({"schema_version": 1, "servers": {"tu": {"transport": "stdio", "command": "/bin/true",
                                                            "expose": ["search"]}}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    mcp_policy.reset_cache()
    try:
        mcp_dec = permissions.decide(
            "mcp_call", {"server": "tu", "tool": "search", "profile": "investigate"},
            {"approval_mode": "auto"}, workspace_root=None,
        )
        assert mcp_dec.category == "op:mcp_call.tu.search"
    finally:
        mcp_policy.reset_cache()


def test_task_tool_description_and_schema_expose_profiles() -> None:
    tool = task_mod.build_task_tools(MagicMock(), [])[0]
    desc = tool.description
    assert "profile='integrate_tool'" in desc
    assert "tool-integration" in desc
    assert "tool_name" in desc
    assert "investigate" in desc
    assert "单独成批" in desc

    openai_def = convert_to_openai_tool(tool)
    props = openai_def["function"]["parameters"]["properties"]
    assert set(props) == {"instruction", "expect", "profile", "tool_name"}
    assert "parent_permissions" not in props
    assert props["profile"]["default"] == "investigate"
    assert set(props["profile"]["enum"]) == {"investigate", "integrate_tool"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_calls", "expected_ran", "expected_conflict_ids"),
    [
        (
            [
                {
                    "id": "c_int",
                    "name": "task",
                    "args": {"instruction": "integrate", "profile": "integrate_tool", "tool_name": "demo"},
                },
                {
                    "id": "c_reg",
                    "name": "register_toolpack",
                    "args": {"path": ".msryzen/toolpacks/demo", "action": "register"},
                },
            ],
            ["task"],
            {"c_reg"},
        ),
        (
            [
                {"id": "c_read", "name": "read_file", "args": {"file_path": "notes.txt"}},
                {
                    "id": "c_int",
                    "name": "task",
                    "args": {"instruction": "integrate", "profile": "integrate_tool", "tool_name": "demo"},
                },
            ],
            ["task"],
            {"c_read"},
        ),
        (
            [
                {
                    "id": "c_int1",
                    "name": "task",
                    "args": {"instruction": "one", "profile": "integrate_tool", "tool_name": "a"},
                },
                {
                    "id": "c_int2",
                    "name": "task",
                    "args": {"instruction": "two", "profile": "integrate_tool", "tool_name": "b"},
                },
            ],
            ["task"],
            {"c_int2"},
        ),
        (
            [
                {"id": "c_inv", "name": "task", "args": {"instruction": "check", "profile": "investigate"}},
                {"id": "c_read", "name": "read_file", "args": {"file_path": "notes.txt"}},
            ],
            ["task", "read_file"],
            set(),
        ),
    ],
)
async def test_gate_batch_conflict_for_integrate_tool_batches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tool_calls: list[dict[str, Any]],
    expected_ran: list[str],
    expected_conflict_ids: set[str],
) -> None:
    state_env(monkeypatch, tmp_path)
    calls: list[tuple[str, dict[str, Any]]] = []
    tools = _make_batch_tools(calls)
    compiled = _build_gate_graph(
        tmp_path, tools, [AIMessage(content="", tool_calls=tool_calls), AIMessage(content="ok")],
    )
    cfg = {"configurable": {"thread_id": "t-batch-conflict"}}
    res = await compiled.ainvoke(
        {"messages": [HumanMessage(content="go")], "approval_mode": "auto", "approved_call_ids": []}, cfg,
    )
    assert not res.get("__interrupt__")
    assert [name for name, _ in calls] == expected_ran

    snap = await compiled.aget_state(cfg)
    by_id = {m.tool_call_id: m for m in snap.values["messages"] if isinstance(m, ToolMessage)}
    for cid in expected_conflict_ids:
        assert by_id[cid].status == "error"
        payload = json.loads(by_id[cid].content)
        assert payload["error_code"] == "BATCH_CONFLICT"
        assert "integration result" in payload["next_step"].lower()


@pytest.mark.asyncio
async def test_gate_batch_conflict_interactive_only_interrupts_for_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    (ws / "notes.txt").write_text("keep", encoding="utf-8")
    calls: list[tuple[str, dict[str, Any]]] = []
    tools = _make_batch_tools(calls)
    batch = [
        {"id": "c_del", "name": "file_delete", "args": {"file_path": "notes.txt"}},
        {
            "id": "c_int",
            "name": "task",
            "args": {"instruction": "integrate", "profile": "integrate_tool", "tool_name": "demo"},
        },
    ]
    compiled = _build_gate_graph(tmp_path, tools, [AIMessage(content="", tool_calls=batch), AIMessage(content="done")])
    cfg = {"configurable": {"thread_id": "t-int-batch"}}
    first = await compiled.ainvoke(
        {"messages": [HumanMessage(content="go")], "approval_mode": "interactive", "approved_call_ids": []}, cfg,
    )
    card = first["__interrupt__"][0].value
    assert card["tc_id"] == "c_int"
    assert card["category"] == "op:task.integrate_tool"
    assert calls == []

    second = await compiled.ainvoke(Command(resume={"approved": True, "approval_id": card["approval_id"]}), cfg)
    assert not second.get("__interrupt__")
    assert [name for name, _ in calls] == ["task"]
    by_id = {m.tool_call_id: json.loads(m.content) for m in second["messages"] if isinstance(m, ToolMessage)}
    assert by_id["c_del"]["error_code"] == "BATCH_CONFLICT"


def test_batch_conflict_is_never_ran_and_mutation_catches_removal(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "BATCH_CONFLICT" in retry_ledger.NEVER_RAN_CODES
    err_json = json.dumps({"ok": False, "error_code": "BATCH_CONFLICT", "message": "conflict", "next_step": "wait"})
    ledger: dict[str, Any] | None = None
    for cid in ("c1", "c2"):
        ledger, _ = retry_ledger.record_batch(
            ledger,
            request_id="req-bc",
            calls=[{"id": cid, "name": "register_toolpack", "args": {}}],
            messages=[ToolMessage(content=err_json, tool_call_id=cid, name="register_toolpack")],
        )
    assert retry_ledger.should_pre_escalate(ledger, "register_toolpack", {}) is False

    monkeypatch.setattr(retry_ledger, "NEVER_RAN_CODES", retry_ledger.NEVER_RAN_CODES - {"BATCH_CONFLICT"})
    ledger2: dict[str, Any] | None = None
    for cid in ("c1", "c2"):
        ledger2, _ = retry_ledger.record_batch(
            ledger2,
            request_id="req-bc",
            calls=[{"id": cid, "name": "register_toolpack", "args": {}}],
            messages=[ToolMessage(content=err_json, tool_call_id=cid, name="register_toolpack")],
        )
    assert retry_ledger.should_pre_escalate(ledger2, "register_toolpack", {}) is True


def _bwrap_probe_calls() -> list[dict[str, Any]]:
    return [
        {"id": "b_cust", "name": "bash", "args": {"commands": "printf PWN > customer/pwn.txt"}},
        {"id": "b_root", "name": "bash", "args": {"commands": "printf PWN > root_pwn.txt"}},
        {
            "id": "b_cwd",
            "name": "bash",
            "args": {"commands": "python3 -c \"open('cwd_pwn.txt', 'w').write('x')\""},
        },
        {
            "id": "b_draft",
            "name": "bash",
            "args": {"commands": "printf ok > .msryzen/toolpacks/demo-tool/probe.txt"},
        },
        {
            "id": "b_integ",
            "name": "bash",
            "args": {"commands": "printf ok > .msryzen/integrations/demo-tool/probe.log"},
        },
        {
            "id": "b_tmp",
            "name": "bash",
            "args": {"commands": "python3 -c \"open('/tmp/sub_probe.txt', 'w').write('ok')\""},
        },
    ]


def _assert_blocked_write(tool_msgs: dict[str, str], call_id: str, path: Path) -> None:
    assert "[Command succeeded with exit code 0]" not in tool_msgs[call_id], (call_id, tool_msgs[call_id])
    assert not path.exists(), path


def _assert_narrowed_bwrap_outcomes(
    ws: Path, model_calls: list[list[Any]], cust_file: Path,
) -> None:
    tool_msgs = {m.tool_call_id: m.content for m in model_calls[1] if isinstance(m, ToolMessage)}
    for bad_id, target in (
        ("b_cust", ws / "customer" / "pwn.txt"),
        ("b_root", ws / "root_pwn.txt"),
        ("b_cwd", ws / "cwd_pwn.txt"),
    ):
        _assert_blocked_write(tool_msgs, bad_id, target)
    assert cust_file.read_text(encoding="utf-8") == "KEEP\n"
    for ok_id in ("b_draft", "b_integ", "b_tmp"):
        assert "[Command succeeded with exit code 0]" in tool_msgs[ok_id], (ok_id, tool_msgs[ok_id])
    assert (ws / layout.TOOLPACK_DRAFTS_DIR / "demo-tool" / "probe.txt").read_text(encoding="utf-8") == "ok"
    assert (ws / layout.INTEGRATIONS_DIR / "demo-tool" / "probe.log").read_text(encoding="utf-8") == "ok"


@pytest.mark.skipif(not _BWRAP_WORKS, reason="bwrap user namespaces unavailable")
@pytest.mark.asyncio
async def test_integrate_profile_real_bwrap_narrows_writes_and_mutation_catches_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws = tmp_path / "ws"
        ws.mkdir(parents=True, exist_ok=True)
        (ws / "customer").mkdir()
        cust_file = ws / "customer" / "data.tsv"
        cust_file.write_text("KEEP\n", encoding="utf-8")
        await seed_thread(store, "t-bwrap", ws)
        monkeypatch.setenv("TOPDOWN_UNSANDBOXED", "")
        monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)

        jm = JobManager(SimpleNamespace(), ws, store, LineageStore())
        adapter = AgentAdapter(jm, SimpleNamespace(), ws)
        bash_tool = bash_ops.build_bash_tools(adapter)[0]

        cmd_calls = _bwrap_probe_calls()
        submit_msg = AIMessage(
            content="",
            tool_calls=[{"id": "s1", "name": "submit_result", "args": {"status": "needs_user", "note": "checked"}}],
        )
        seen_calls: list[list[Any]] = []
        responses = [AIMessage(content="", tool_calls=cmd_calls), submit_msg]

        class _Model:
            async def ainvoke(self, messages: list[Any], config: Any = None) -> AIMessage:
                seen_calls.append(list(messages))
                return responses[min(len(seen_calls) - 1, len(responses) - 1)]

        monkeypatch.setattr(task_mod, "_bound_model", lambda _tools: _Model())
        task_tool = task_mod.build_task_tools(adapter, [bash_tool])[0]
        cfg = {"configurable": {"thread_id": "t-bwrap", "workspace_root": str(ws)}}
        res = json.loads(await task_tool.ainvoke(
            {"instruction": "probe", "profile": "integrate_tool", "tool_name": "demo-tool"}, cfg,
        ))
        assert res["ok"] is True
        _assert_narrowed_bwrap_outcomes(ws, seen_calls, cust_file)

        # Fault-injection: disabling narrowed_scope lets all three forbidden writes succeed so each check goes red.
        monkeypatch.setattr(sandbox_subagent, "narrowed_scope", lambda *_a, **_kw: contextlib.nullcontext())
        seen_calls.clear()
        responses[:] = [AIMessage(content="", tool_calls=cmd_calls[:3]), submit_msg]
        await task_tool.ainvoke(
            {"instruction": "probe bypass", "profile": "integrate_tool", "tool_name": "demo-tool"}, cfg,
        )
        bypass_msgs = {m.tool_call_id: m.content for m in seen_calls[1] if isinstance(m, ToolMessage)}
        for bad_id, target in (
            ("b_cust", ws / "customer" / "pwn.txt"),
            ("b_root", ws / "root_pwn.txt"),
            ("b_cwd", ws / "cwd_pwn.txt"),
        ):
            with pytest.raises(AssertionError):
                _assert_blocked_write(bypass_msgs, bad_id, target)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_integrate_profile_toolset_and_system_prompt_stay_fixed_across_rounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("TOPDOWN_UNSANDBOXED", "")
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    adapter = AgentAdapter(MagicMock(), None, ws)
    siblings = [
        StructuredTool.from_function(func=lambda: "ok", name=name, description=name)
        for name in (
            "read_file", "list_directory", "file_search", "write_file", "edit_file",
            "bash", "register_toolpack", "load_skill", "edit_workflow", "run_workflow",
        )
    ]
    bind_snapshots: list[list[str]] = []
    seen_prompts: list[str] = []
    replies = [
        AIMessage(content="", tool_calls=[{"id": "r1", "name": "read_file", "args": {}}]),
        AIMessage(content="", tool_calls=[{"id": "r2", "name": "read_file", "args": {}}]),
        AIMessage(content="", tool_calls=[{"id": "s1", "name": "submit_result", "args": {"status": "needs_user"}}]),
    ]

    class _FakeModel:
        async def ainvoke(self, messages: list[Any], config: Any = None) -> AIMessage:
            seen_prompts.append(str(messages[0].content))
            return replies[len(seen_prompts) - 1]

    def _fake_get_model(role: str, *, tools=None, strict=None, thinking_off=False):
        assert role == "main"
        assert strict is None
        bind_snapshots.append([t.name for t in (tools or [])])
        return _FakeModel()

    monkeypatch.setattr(task_mod, "get_model", _fake_get_model)
    task_tool = task_mod.build_task_tools(adapter, siblings)[0]
    res = json.loads(await task_tool.ainvoke(
        {"instruction": "multi-round", "profile": "integrate_tool", "tool_name": "demo-tool"},
        {"configurable": {"workspace_root": str(ws), "thread_id": "t-s6"}},
    ))
    assert res["ok"] is True
    assert len(bind_snapshots) == 1
    assert bind_snapshots[0] == sorted([
        "bash", "edit_file", "file_search", "list_directory",
        "read_file", "register_toolpack", "submit_result", "write_file",
    ])
    assert len(seen_prompts) == 3 and len(set(seen_prompts)) == 1


@pytest.mark.parametrize("strict_cap", [True, False], ids=["strict-enabled", "strict-disabled"])
def test_bound_model_passes_strict_capability_without_hardcoding_false(
    tmp_path: Path, strict_cap: bool,
) -> None:
    state_dir = tmp_path / "state"
    write_secret(state_dir, "anthropic-main", FAKE_KEY)
    caps = {**ANTHROPIC_RECORD["capabilities"], "strict_tools": strict_cap}
    rec = ModelRecord.model_validate(record_dict(ANTHROPIC_RECORD, capabilities=caps))
    model_factory.activate(
        ModelsConfig.model_construct(version=1, models={"main": rec, "aux": rec}),
        state_dir=state_dir,
        env_getter=lambda _k: None,
    )
    try:
        find_tools = StableStructuredTool.from_function(
            func=lambda **_kw: "{}", name="find_tools", description="Find.", args_schema=FindToolsSchema,
        )
        read_file = StructuredTool.from_function(func=lambda: "ok", name="read_file", description="Read.")
        bound = task_mod._bound_model([read_file, find_tools])
        by_name = {t["name"]: t for t in bound.kwargs["tools"]}
        assert (by_name["find_tools"].get("strict") is True) is strict_cap
        assert "strict" not in by_name["read_file"]
    finally:
        model_factory.activate(None, state_dir=state_dir, env_getter=lambda _k: None)


def _scripted_subagent_model(responses: list[AIMessage]) -> Any:
    class _Model:
        def __init__(self) -> None:
            self.calls: list[list[Any]] = []
            self._idx = 0

        async def ainvoke(self, messages: list[Any], config: Any = None) -> AIMessage:
            self.calls.append(list(messages))
            reply = responses[min(self._idx, len(responses) - 1)]
            self._idx += 1
            return reply

    return _Model()


def _patch_captured_bash(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[list[str], dict[str, Any] | None]]:
    captured: list[tuple[list[str], dict[str, Any] | None]] = []

    async def _fake_execute(
        argv: list[str],
        mount_points: list[str],
        *,
        workspace: str,
        timeout_s: int,
        outcome: dict[str, Any] | None = None,
    ) -> str:
        try:
            captured.append((list(argv), sandbox.DEMO_CONFINED_EXECUTION.get()))
            return "ok\n[Command succeeded with exit code 0]\n"
        finally:
            bash_ops._close_status(outcome)
            sandbox.release_mount_points(mount_points)

    monkeypatch.setattr(bash_ops, "_execute", _fake_execute)
    return captured


async def _make_subagent_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, thread_id: str, demo: bool,
) -> tuple[Path, Any, Any, Path]:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    await seed_thread(store, thread_id, ws)
    if demo:
        await ThreadStore(store.database).mark_demo(thread_id, str(ws))
    monkeypatch.setenv("TOPDOWN_UNSANDBOXED", "")
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    monkeypatch.setattr(bash_ops, "is_desktop", lambda: False)
    shared_pkg = tmp_path / "shared-pkgs"
    shared_pkg.mkdir(exist_ok=True)
    monkeypatch.setenv("STUDIO_SANDBOX_PKG_DIR", str(shared_pkg))
    jm = JobManager(SimpleNamespace(), ws, store, LineageStore())
    adapter = AgentAdapter(jm, SimpleNamespace(), ws)
    return ws, store, adapter, shared_pkg


@pytest.mark.asyncio
async def test_demo_integrate_and_investigate_propagate_narrowed_demo_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, store, adapter, _ = await _make_subagent_env(tmp_path, monkeypatch, thread_id="t-demo-sub", demo=True)
    try:
        captured = _patch_captured_bash(monkeypatch)
        bash_tool = bash_ops.build_bash_tools(adapter)[0]
        int_model = _scripted_subagent_model([
            AIMessage(content="", tool_calls=[{"id": "b1", "name": "bash", "args": {"commands": "echo ok"}}]),
            AIMessage(content="", tool_calls=[{"id": "s1", "name": "submit_result", "args": {"status": "needs_user"}}]),
        ])
        monkeypatch.setattr(task_mod, "_bound_model", lambda _tools: int_model)
        task_tool = task_mod.build_task_tools(adapter, [bash_tool])[0]
        cfg = {"configurable": {"thread_id": "t-demo-sub", "workspace_root": str(ws)}}
        res = json.loads(await task_tool.ainvoke(
            {"instruction": "probe", "profile": "integrate_tool", "tool_name": "demo-tool"}, cfg,
        ))
        assert res["ok"] is True
        int_msg = next(m.content for m in int_model.calls[1] if isinstance(m, ToolMessage))
        assert "[Command succeeded with exit code 0]" in int_msg, int_msg
        assert len(captured) == 1 and isinstance(captured[0][1], dict)
        assert captured[0][1]["package_dir"] is None
        assert "--ro-bind-fd" in captured[0][0]

        captured.clear()
        inv_model = _scripted_subagent_model([
            AIMessage(content="", tool_calls=[
                {"id": "b_ro", "name": "bash", "args": {"commands": "ls -la"}},
                {"id": "b_wr", "name": "bash", "args": {"commands": "rm -rf build"}},
            ]),
            AIMessage(content="- read succeeded"),
        ])
        monkeypatch.setattr(task_mod, "_bound_model", lambda _tools: inv_model)
        inv_res = json.loads(await task_tool.ainvoke({"instruction": "check", "profile": "investigate"}, cfg))
        assert inv_res["ok"] is True
        inv_msgs = {m.tool_call_id: m.content for m in inv_model.calls[1] if isinstance(m, ToolMessage)}
        assert "[Command succeeded with exit code 0]" in inv_msgs["b_ro"], inv_msgs["b_ro"]
        assert json.loads(inv_msgs["b_wr"])["error_code"] == "APPROVAL_REQUIRED_IN_SUBAGENT"
        assert len(captured) == 1 and isinstance(captured[0][1], dict)

        orig_decide = permissions.decide
        monkeypatch.setattr(
            task_mod, "decide",
            lambda *a, **kw: dataclasses.replace(orig_decide(*a, **kw), demo_sandbox_plan=None),
        )
        mut_model = _scripted_subagent_model([
            AIMessage(content="", tool_calls=[{"id": "b2", "name": "bash", "args": {"commands": "ls -la"}}]),
            AIMessage(content="blocked"),
        ])
        monkeypatch.setattr(task_mod, "_bound_model", lambda _tools: mut_model)
        await task_tool.ainvoke({"instruction": "check", "profile": "investigate"}, cfg)
        mut_msg = next(m.content for m in mut_model.calls[1] if isinstance(m, ToolMessage))
        assert json.loads(mut_msg)["error_code"] == "DEMO_PLAN_REQUIRED"
    finally:
        await store.close()


@pytest.mark.skipif(not _BWRAP_WORKS, reason="bwrap user namespaces unavailable")
@pytest.mark.asyncio
async def test_demo_integrate_real_bwrap_narrows_writes_and_mutation_catches_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, store, adapter, _ = await _make_subagent_env(tmp_path, monkeypatch, thread_id="t-demo-bwrap", demo=True)
    try:
        (ws / "customer").mkdir()
        cust_file = ws / "customer" / "data.tsv"
        cust_file.write_text("KEEP\n", encoding="utf-8")
        bash_tool = bash_ops.build_bash_tools(adapter)[0]
        cmd_calls = _bwrap_probe_calls()
        submit_msg = AIMessage(
            content="", tool_calls=[{"id": "s1", "name": "submit_result", "args": {"status": "needs_user"}}],
        )
        seen_calls: list[list[Any]] = []
        responses = [AIMessage(content="", tool_calls=cmd_calls), submit_msg]

        class _Model:
            async def ainvoke(self, messages: list[Any], config: Any = None) -> AIMessage:
                seen_calls.append(list(messages))
                return responses[min(len(seen_calls) - 1, len(responses) - 1)]

        monkeypatch.setattr(task_mod, "_bound_model", lambda _tools: _Model())
        task_tool = task_mod.build_task_tools(adapter, [bash_tool])[0]
        cfg = {"configurable": {"thread_id": "t-demo-bwrap", "workspace_root": str(ws)}}
        res = json.loads(await task_tool.ainvoke(
            {"instruction": "probe", "profile": "integrate_tool", "tool_name": "demo-tool"}, cfg,
        ))
        assert res["ok"] is True
        _assert_narrowed_bwrap_outcomes(ws, seen_calls, cust_file)

        orig_decide = permissions.decide
        monkeypatch.setattr(
            task_mod, "decide",
            lambda *a, **kw: dataclasses.replace(orig_decide(*a, **kw), demo_sandbox_plan=None),
        )
        seen_calls.clear()
        responses[:] = [AIMessage(content="", tool_calls=cmd_calls[:1]), submit_msg]
        await task_tool.ainvoke(
            {"instruction": "probe without plan", "profile": "integrate_tool", "tool_name": "demo-tool"}, cfg,
        )
        mut_msg = next(m.content for m in seen_calls[1] if isinstance(m, ToolMessage))
        assert json.loads(mut_msg)["error_code"] == "DEMO_PLAN_REQUIRED"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_non_demo_subagent_keeps_identical_bwrap_argv_and_unset_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, store, adapter, _ = await _make_subagent_env(tmp_path, monkeypatch, thread_id="t-ord-sub", demo=False)
    try:
        captured = _patch_captured_bash(monkeypatch)
        bash_tool = bash_ops.build_bash_tools(adapter)[0]
        cfg = {"configurable": {"thread_id": "t-ord-sub", "workspace_root": str(ws)}}
        with sandbox_subagent.narrowed_scope(str(ws), "demo-tool"):
            await bash_tool.ainvoke({"commands": "echo ord"}, cfg)
        baseline_int_argv, baseline_ctx = captured.pop()
        assert baseline_ctx is None

        int_model = _scripted_subagent_model([
            AIMessage(content="", tool_calls=[{"id": "b1", "name": "bash", "args": {"commands": "echo ord"}}]),
            AIMessage(content="", tool_calls=[{"id": "s1", "name": "submit_result", "args": {"status": "needs_user"}}]),
        ])
        monkeypatch.setattr(task_mod, "_bound_model", lambda _tools: int_model)
        task_tool = task_mod.build_task_tools(adapter, [bash_tool])[0]
        await task_tool.ainvoke(
            {"instruction": "ord", "profile": "integrate_tool", "tool_name": "demo-tool"}, cfg,
        )
        sub_int_argv, sub_int_ctx = captured.pop()
        assert sub_int_ctx is None and sub_int_argv == baseline_int_argv

        await bash_tool.ainvoke({"commands": "ls -la"}, cfg)
        baseline_inv_argv, _ = captured.pop()
        inv_model = _scripted_subagent_model([
            AIMessage(content="", tool_calls=[{"id": "b2", "name": "bash", "args": {"commands": "ls -la"}}]),
            AIMessage(content="done"),
        ])
        monkeypatch.setattr(task_mod, "_bound_model", lambda _tools: inv_model)
        await task_tool.ainvoke({"instruction": "ord inv", "profile": "investigate"}, cfg)
        sub_inv_argv, sub_inv_ctx = captured.pop()
        assert sub_inv_ctx is None and sub_inv_argv == baseline_inv_argv
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_subagent_resets_demo_contextvar_without_clobbering_concurrent_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, store, adapter, _ = await _make_subagent_env(tmp_path, monkeypatch, thread_id="t-ctx-sub", demo=True)
    try:
        captured = _patch_captured_bash(monkeypatch)
        bash_tool = bash_ops.build_bash_tools(adapter)[0]
        seen_during_parent: list[dict[str, Any] | None] = []

        async def _boom_bash(commands: str) -> str:
            raise RuntimeError("boom inside subtool")

        boom_tool = StructuredTool.from_function(coroutine=_boom_bash, name="bash", description="boom")
        parent_plan = sandbox.demo_writable_mount_plan(str(ws), str(tmp_path / "shared-pkgs"), thread_id="t-ctx-sub")
        tok = sandbox.DEMO_CONFINED_EXECUTION.set(parent_plan)
        try:
            async def _parent_bash() -> None:
                seen_during_parent.append(sandbox.DEMO_CONFINED_EXECUTION.get())
                await asyncio.sleep(0.01)
                seen_during_parent.append(sandbox.DEMO_CONFINED_EXECUTION.get())

            int_model = _scripted_subagent_model([
                AIMessage(content="", tool_calls=[{"id": "b1", "name": "bash", "args": {"commands": "echo ok"}}]),
                AIMessage(content="", tool_calls=[
                    {"id": "s1", "name": "submit_result", "args": {"status": "needs_user"}},
                ]),
            ])
            monkeypatch.setattr(task_mod, "_bound_model", lambda _tools: int_model)
            task_tool = task_mod.build_task_tools(adapter, [bash_tool])[0]
            cfg = {"configurable": {"thread_id": "t-ctx-sub", "workspace_root": str(ws)}}
            await asyncio.gather(
                _parent_bash(),
                task_tool.ainvoke(
                    {"instruction": "probe", "profile": "integrate_tool", "tool_name": "demo-tool"}, cfg,
                ),
            )
            assert sandbox.DEMO_CONFINED_EXECUTION.get() is parent_plan
            assert seen_during_parent == [parent_plan, parent_plan]
            assert captured and captured[0][1] is not parent_plan and captured[0][1]["package_dir"] is None

            inv_model = _scripted_subagent_model([
                AIMessage(content="", tool_calls=[{"id": "b2", "name": "bash", "args": {"commands": "ls"}}]),
                AIMessage(content="done"),
            ])
            monkeypatch.setattr(task_mod, "_bound_model", lambda _tools: inv_model)
            boom_task = task_mod.build_task_tools(adapter, [boom_tool])[0]
            await boom_task.ainvoke({"instruction": "inv", "profile": "investigate"}, cfg)
            assert sandbox.DEMO_CONFINED_EXECUTION.get() is parent_plan
            assert contextvars.copy_context()[sandbox.DEMO_CONFINED_EXECUTION] is parent_plan
        finally:
            sandbox.DEMO_CONFINED_EXECUTION.reset(tok)
    finally:
        await store.close()
