"""Tests for tool integration sub-agent profile, gates, and return contract."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from tests.helpers.state import make_job_store, seed_thread, state_env
from topdown_agent.agent import bash_rules, permissions
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import build_agent_tools, toolpack
from topdown_agent.agent.tools import task as task_mod
from topdown_agent.agent.tools._shared import _make_envelope
from topdown_agent.runtime.thread_store import ThreadStore
from topdown_agent.service import sandbox_subagent
from topdown_agent.workspace import layout, paths


class _PathTextArgs(BaseModel):
    file_path: str
    text: str = ""


class _EditArgs(BaseModel):
    file_path: str
    old_string: str = ""
    new_string: str = ""


class _BashArgs(BaseModel):
    commands: str


class _RegisterArgs(BaseModel):
    path: str
    action: str = "register"
    replace: bool = False


class _ReadArgs(BaseModel):
    file_path: str = Field(default="")


def _real_check_envelope(
    *,
    ready: bool = True,
    missing: list[str] | None = None,
    digest: str = "sha256:abc",
    records: int = 3,
) -> str:
    return json.dumps(
        _make_envelope(
            ok=True,
            kind="toolpack_checked",
            message="checked",
            data={
                "name": "demo-tool",
                "static": {"warnings": []},
                "availability": {"available": True, "verified": True, "reasons": []},
                "runtime": {"ran": True, "ok": True},
                "startup": {"ran": True, "ok": True, "exit_code": 0, "output_tail": "", "warnings": []},
                "example": {"present": True, "ran": True, "ok": ready, "records": records, "warnings": []},
                "trial": {"matched": False, "draft_digest": digest},
                "ready_to_register": ready,
                "missing": list(missing or []),
            },
        )
    )


def _make_siblings(
    ws: Path,
    calls: list[tuple[str, dict[str, Any]]],
    *,
    check_handler: Any = None,
    bash_handler: Any = None,
    register_tool: BaseTool | None = None,
) -> list[BaseTool]:
    def _record_write(file_path: str, text: str = "") -> str:
        calls.append(("write_file", {"file_path": file_path, "text": text}))
        raw = Path(file_path) if os.path.isabs(file_path) else (ws / file_path)
        target = paths.resolve_host(raw)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return json.dumps({"ok": True, "path": str(target)})

    def _record_edit(file_path: str, old_string: str = "", new_string: str = "") -> str:
        calls.append(("edit_file", {"file_path": file_path}))
        raw = Path(file_path) if os.path.isabs(file_path) else (ws / file_path)
        target = paths.resolve_host(raw)
        if target.is_file():
            target.write_text(target.read_text(encoding="utf-8").replace(old_string, new_string), encoding="utf-8")
        return json.dumps({"ok": True})

    def _record_bash(commands: str) -> str:
        calls.append(("bash", {"commands": commands, "scope": sandbox_subagent.current_scope()}))
        if bash_handler is not None:
            return bash_handler(commands)
        return json.dumps({"ok": True, "stdout": "", "stderr": "", "exit_code": 0})

    def _record_register(path: str, action: str = "register", replace: bool = False) -> str:
        calls.append(("register_toolpack", {"path": path, "action": action, "replace": replace}))
        if check_handler is not None:
            return check_handler(path, action, replace)
        return _real_check_envelope()

    def _noop_tool(name: str) -> BaseTool:
        return StructuredTool.from_function(func=lambda: json.dumps({"ok": True}), name=name, description=name)

    tools: list[BaseTool] = [
        StructuredTool.from_function(
            func=_record_write, name="write_file", description="write", args_schema=_PathTextArgs,
        ),
        StructuredTool.from_function(
            func=_record_edit, name="edit_file", description="edit", args_schema=_EditArgs,
        ),
        StructuredTool.from_function(
            func=_record_bash, name="bash", description="bash", args_schema=_BashArgs,
        ),
        register_tool
        or StructuredTool.from_function(
            func=_record_register, name="register_toolpack", description="reg", args_schema=_RegisterArgs,
        ),
        StructuredTool.from_function(
            func=lambda file_path="": json.dumps({"ok": True}),
            name="read_file",
            description="read",
            args_schema=_ReadArgs,
        ),
    ]
    for extra_name in (
        "list_directory",
        "file_search",
        "load_skill",
        "find_tools",
        "ptm_lookup",
        "inspect_autosearch",
        "uniprot_search",
        "uniprot_fetch",
        "run_workflow",
    ):
        tools.append(_noop_tool(extra_name))
    return tools


class _ScriptedModel:
    def __init__(self, responses: list[AIMessage | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[list[Any]] = []

    async def ainvoke(self, messages: list[Any], config: Any = None, **kwargs: Any) -> AIMessage:
        self.calls.append(list(messages))
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _setup_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    responses: list[AIMessage | Exception],
    *,
    check_handler: Any = None,
    bash_handler: Any = None,
    use_real_check: bool = False,
) -> tuple[Path, Any, list[tuple[str, dict[str, Any]]], list[list[str]], _ScriptedModel]:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    calls: list[tuple[str, dict[str, Any]]] = []
    seen_tool_names: list[list[str]] = []
    model = _ScriptedModel(responses)

    def _fake_bound(subtools: list[BaseTool]) -> _ScriptedModel:
        seen_tool_names.append(sorted(t.name for t in subtools))
        return model

    async def _fake_summary() -> _ScriptedModel:
        return _ScriptedModel([AIMessage(content="investigate summary")])

    monkeypatch.setattr(task_mod, "_bound_model", _fake_bound)
    monkeypatch.setattr(task_mod, "_summary_model", _fake_summary)
    monkeypatch.setenv("TOPDOWN_UNSANDBOXED", "")
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)

    adapter = AgentAdapter(MagicMock(), None, ws)
    reg_tool = toolpack.build_toolpack_tools(adapter)[0] if use_real_check else None
    siblings = _make_siblings(
        ws, calls, check_handler=check_handler, bash_handler=bash_handler, register_tool=reg_tool,
    )
    tools = task_mod.build_task_tools(adapter, siblings)
    return ws, tools[0], calls, seen_tool_names, model


def _submit_tc(status: str, **extra: Any) -> AIMessage:
    args = {"status": status, **extra}
    return AIMessage(content="", tool_calls=[{"id": "s1", "name": "submit_result", "args": args}])


def _check_tc(tc_id: str = "c1", path: str = ".msryzen/toolpacks/demo-tool", action: str = "check") -> dict[str, Any]:
    return {"id": tc_id, "name": "register_toolpack", "args": {"path": path, "action": action}}


@pytest.mark.asyncio
async def test_schema_defaults_and_tool_name_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fields = task_mod.TaskSchema.model_fields
    assert fields["profile"].default == "investigate"
    assert fields["tool_name"].default is None

    ws, task_tool, _, _, _ = _setup_task(tmp_path, monkeypatch, [])
    cfg = {"configurable": {"workspace_root": str(ws), "thread_id": "t1"}}

    for bad_name_args in (
        {"instruction": "x", "profile": "integrate_tool"},
        {"instruction": "x", "profile": "integrate_tool", "tool_name": ""},
        {"instruction": "x", "profile": "integrate_tool", "tool_name": "BadName"},
        {"instruction": "x", "profile": "integrate_tool", "tool_name": "../escape"},
    ):
        res = json.loads(await task_tool.ainvoke(bad_name_args, config=cfg))
        assert res["ok"] is False
        assert res["error_code"] == "INVALID_NAME"

    mismatch = json.loads(
        await task_tool.ainvoke({"instruction": "x", "profile": "investigate", "tool_name": "demo-tool"}, config=cfg)
    )
    assert mismatch["ok"] is False
    assert mismatch["error_code"] == "INVALID_ARGS"


@pytest.mark.asyncio
async def test_submit_result_absent_and_explicit_integrate_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    adapter = AgentAdapter(MagicMock(), MagicMock(), ws)
    parent_tools = build_agent_tools(adapter)
    assert "submit_result" not in {t.name for t in parent_tools}
    assert {t.name for t in task_mod.build_task_tools(adapter, parent_tools)} == {"task"}

    _, inv_task, _, inv_names, _ = _setup_task(
        tmp_path / "inv", monkeypatch, [AIMessage(content="done")],
    )
    inv_res = json.loads(
        await inv_task.ainvoke({"instruction": "inspect files"}, config={"configurable": {"thread_id": "ti"}})
    )
    assert inv_res["ok"] is True
    assert set(inv_names[0]) <= set(task_mod.TASK_TOOL_ALLOWLIST)

    disallowed_attempt = AIMessage(
        content="", tool_calls=[{"id": "d1", "name": "load_skill", "args": {}}],
    )
    _, int_task, _, int_names, int_model = _setup_task(
        tmp_path / "int",
        monkeypatch,
        [disallowed_attempt, _submit_tc("needs_user", note="need path")],
    )
    int_res = json.loads(
        await int_task.ainvoke(
            {"instruction": "integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"thread_id": "t2"}},
        )
    )
    assert int_res["ok"] is True
    assert int_res["kind"] == "subagent_result"
    expected_tools = {
        "read_file",
        "list_directory",
        "file_search",
        "write_file",
        "edit_file",
        "bash",
        "register_toolpack",
        "submit_result",
    }
    assert set(int_names[0]) == expected_tools
    assert "load_skill" not in int_names[0]
    assert "uniprot_search" not in int_names[0]
    tool_msgs = {m.tool_call_id: json.loads(m.content) for m in int_model.calls[1] if getattr(m, "type", "") == "tool"}
    assert tool_msgs["d1"]["error_code"] == "TOOL_NOT_ALLOWED_IN_SUBAGENT"


@pytest.mark.asyncio
async def test_unsandboxed_starts_integrate_tool_without_bash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, task_tool, _, seen_names, model = _setup_task(
        tmp_path, monkeypatch, [_submit_tc("needs_user", note="desktop mode")],
    )
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: True)
    res = json.loads(await task_tool.ainvoke(
        {"instruction": "integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
        config={"configurable": {"workspace_root": str(ws), "thread_id": "t1"}},
    ))
    assert res["ok"] is True and res["kind"] == "subagent_result"
    assert "bash" not in seen_names[0] and len(model.calls) == 1
    assert set(seen_names[0]) == {
        "read_file", "list_directory", "file_search", "write_file", "edit_file", "register_toolpack", "submit_result",
    }


@pytest.mark.asyncio
async def test_system_prompt_sandbox_scope_and_resume_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls_msg = [
        AIMessage(content="", tool_calls=[{"id": "b1", "name": "bash", "args": {"commands": "echo hi"}}]),
        _submit_tc("needs_user", note="paused"),
    ]
    ws, task_tool, calls, _, model = _setup_task(tmp_path, monkeypatch, calls_msg)

    draft_dir = ws / layout.TOOLPACK_DRAFTS_DIR / "demo-tool"
    integ_dir = ws / layout.INTEGRATIONS_DIR / "demo-tool"
    draft_dir.mkdir(parents=True)
    integ_dir.mkdir(parents=True)
    (draft_dir / "suite.yml").write_text("id: demo-tool\n", encoding="utf-8")
    (integ_dir / "check-1").mkdir()
    (integ_dir / "trial-1.json").write_text(json.dumps({"verdict": "passed"}), encoding="utf-8")

    res = json.loads(
        await task_tool.ainvoke(
            {"instruction": "continue", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"workspace_root": str(ws), "thread_id": "t-res"}},
        )
    )
    assert res["ok"] is True
    assert res["kind"] == "subagent_result"
    assert res["data"]["stopped_by"] == "done"

    from topdown_agent.agent.tools import task_integrate

    sys_msg = model.calls[0][0].content
    human_msg = model.calls[0][1].content
    assert not hasattr(task_integrate, "_INTEGRATE_SYSTEM_PROMPT")
    assert "demo-tool" in sys_msg
    assert "register_toolpack" in sys_msg
    for marker in ("action='plan'", "action='help'", "action='scaffold'", "action='check'", "submit_result"):
        assert marker in sys_msg, marker
    for gone in ("probe_tool.py", "scaffold_manifest.py", "lint_pack.py", "trial_report.py"):
        assert gone not in sys_msg, gone
    assert "续跑状态" in human_msg
    assert "suite.yml" in human_msg
    assert "check-1" in human_msg
    assert "trial-1.json" in human_msg

    bash_call = [c for c in calls if c[0] == "bash"][0]
    expected_scope = sandbox_subagent.SubagentMountScope(
        workspace=os.path.realpath(ws), tool_name="demo-tool",
    )
    assert bash_call[1]["scope"] == expected_scope
    assert sandbox_subagent.current_scope() is None


@pytest.mark.asyncio
async def test_write_scope_gate_blocks_outside_dotdot_and_symlink_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    draft = ".msryzen/toolpacks/demo-tool"
    integ = ".msryzen/integrations/demo-tool"
    tool_calls = [
        {"id": "w_ok1", "name": "write_file", "args": {"file_path": f"{draft}/suite.yml", "text": "v1"}},
        {
            "id": "w_ok2",
            "name": "edit_file",
            "args": {"file_path": f"{integ}/probe.json", "old_string": "a", "new_string": "b"},
        },
        {"id": "w_bad1", "name": "write_file", "args": {"file_path": "src/customer.py", "text": "x"}},
        {
            "id": "w_bad2",
            "name": "write_file",
            "args": {"file_path": ".msryzen/toolpacks/other-tool/suite.yml", "text": "x"},
        },
        {
            "id": "w_bad3",
            "name": "edit_file",
            "args": {"file_path": f"{draft}/../../secret.py", "old_string": "a", "new_string": "b"},
        },
        {"id": "w_bad4", "name": "write_file", "args": {"file_path": "/tmp/escape.txt", "text": "x"}},
        {"id": "w_bad5", "name": "write_file", "args": {"file_path": f"{draft}/extlink/pwn.txt", "text": "x"}},
        {
            "id": "w_bad6",
            "name": "write_file",
            "args": {"file_path": f"{draft}/custlink/../customer/data.tsv", "text": "PWNED"},
        },
        {
            "id": "w_bad7",
            "name": "edit_file",
            "args": {"file_path": f"{draft}/custlink/../customer/data.tsv", "old_string": "KEEP", "new_string": "PWN"},
        },
        _check_tc("c_bad", path=f"{draft}/custlink/../other-tool", action="check"),
    ]
    responses = [AIMessage(content="", tool_calls=tool_calls), _submit_tc("cannot_integrate", note="done")]
    ws, task_tool, calls, _, model = _setup_task(tmp_path, monkeypatch, responses)
    draft_dir = ws / layout.TOOLPACK_DRAFTS_DIR / "demo-tool"
    cust_dir = ws / "customer"
    draft_dir.mkdir(parents=True)
    cust_dir.mkdir(parents=True)
    cust_file = cust_dir / "data.tsv"
    cust_file.write_text("KEEP_CUSTOMER\n", encoding="utf-8")
    os.symlink(outside, draft_dir / "extlink")
    os.symlink(cust_dir, draft_dir / "custlink")

    res = json.loads(
        await task_tool.ainvoke(
            {"instruction": "test writes", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"workspace_root": str(ws), "thread_id": "t-w"}},
        )
    )
    assert res["ok"] is True
    assert cust_file.read_text(encoding="utf-8") == "KEEP_CUSTOMER\n"
    assert not (outside / "pwn.txt").exists()

    executed = {(n, a["file_path"]) for n, a in calls if n in {"write_file", "edit_file"}}
    assert executed == {("write_file", f"{draft}/suite.yml"), ("edit_file", f"{integ}/probe.json")}

    tool_msgs = {m.tool_call_id: json.loads(m.content) for m in model.calls[1] if getattr(m, "type", "") == "tool"}
    for bad_id in ("w_bad1", "w_bad2", "w_bad3", "w_bad4", "w_bad5", "w_bad6", "w_bad7", "c_bad"):
        assert tool_msgs[bad_id]["ok"] is False
        assert tool_msgs[bad_id]["error_code"] == "WRITE_OUT_OF_SCOPE_IN_SUBAGENT"


@pytest.mark.asyncio
async def test_register_action_gate_and_d288_ask_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_decide_kwargs: list[dict[str, Any]] = []

    def _fake_decide(
        name: str, args: dict[str, Any], state: dict[str, Any], **kwargs: Any,
    ) -> permissions.PermissionDecision:
        seen_decide_kwargs.append({"name": name, "kwargs": dict(kwargs)})
        if name == "bash":
            return permissions.PermissionDecision(behavior="ask", reason="confirm bash", category="tool:bash")
        if name == "read_file":
            return permissions.PermissionDecision(behavior="refuse", reason="blocked read", category="tool:read_file")
        return permissions.PermissionDecision(behavior="allow", reason="ok", category=f"tool:{name}")

    responses = [
        AIMessage(
            content="",
            tool_calls=[
                _check_tc("r_reg", action="register"),
                _check_tc("r_other", path=".msryzen/toolpacks/other-tool", action="check"),
                {"id": "b_ask", "name": "bash", "args": {"commands": "echo hi"}},
                {"id": "f_ref", "name": "read_file", "args": {"file_path": "secret.txt"}},
                _check_tc("r_ok", action="check"),
            ],
        ),
        _submit_tc("ready_to_register", note="checked"),
    ]
    ws, task_tool, calls, _, model = _setup_task(tmp_path, monkeypatch, responses)
    monkeypatch.setattr(task_mod, "decide", _fake_decide)

    res = json.loads(
        await task_tool.ainvoke(
            {"instruction": "check", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"workspace_root": str(ws), "thread_id": "t-g"}},
        )
    )
    assert res["ok"] is True
    assert res["kind"] == "subagent_result"
    assert res["data"]["status"] == "ready_to_register"
    assert res["data"]["checks_run"] == 1
    assert res["data"]["register_args"] == {"path": ".msryzen/toolpacks/demo-tool"}
    assert all("operation_key" not in entry["kwargs"] for entry in seen_decide_kwargs)

    reg_calls = [c for c in calls if c[0] == "register_toolpack"]
    assert len(reg_calls) == 1 and reg_calls[0][1]["action"] == "check"
    assert not any(c[0] == "bash" for c in calls)

    tool_msgs = {m.tool_call_id: json.loads(m.content) for m in model.calls[1] if getattr(m, "type", "") == "tool"}
    assert tool_msgs["r_reg"]["ok"] is False
    assert tool_msgs["r_other"]["ok"] is False
    assert tool_msgs["b_ask"]["error_code"] == "TOOL_NEEDS_APPROVAL"
    assert tool_msgs["f_ref"]["ok"] is False


@pytest.mark.asyncio
async def test_real_toolpack_check_receipt_flows_into_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    studio = tmp_path / "studio"
    studio.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))

    responses = [
        AIMessage(content="", tool_calls=[_check_tc()]),
        _submit_tc("needs_user", note="checked with real toolpack_check"),
    ]
    ws, task_tool, _, _, _ = _setup_task(tmp_path, monkeypatch, responses, use_real_check=True)
    from tests.helpers.user_pack import write_pack_from_legacy

    manifest = {
        "schema_version": 2,
        "name": "demo-tool",
        "version": "1.0",
        "label": "Demo Tool",
        "summary": "Real check test",
        "family": ["bottom-up"],
        "binary": {"program": "scripts/run.sh"},
        "supported_input_extensions": [".tsv"],
        "inputs": [{"role": "primary", "extensions": [".tsv"], "type": "file", "required": True}],
        "outputs": [{"pattern": "*.out.tsv", "type": "psm_tsv", "required": True}],
        "params": [{"name": "threads", "type": "int", "default": 1, "core": True, "description": "Threads"}],
        "run": {
            "kind": "steps",
            "steps": {
                "inputs": {"primary": {"suffixes": [".tsv"], "required": True}},
                "steps": [{"args": ["binary", "input:primary", "output_dir", "opt:--threads=int:threads"]}],
            },
        },
    }
    suite_dir = write_pack_from_legacy(ws / layout.TOOLPACK_DRAFTS_DIR, manifest)
    tool_dir = suite_dir / "tools" / "demo-tool"
    (tool_dir / "scripts").mkdir(parents=True)
    sh = tool_dir / "scripts" / "run.sh"
    sh.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    sh.chmod(sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    ex = tool_dir / "example"
    ex.mkdir()
    (ex / "sample.tsv").write_text("col_a\n1\n", encoding="utf-8")
    (ex / "example.yaml").write_text(yaml.safe_dump({"inputs": ["sample.tsv"]}), encoding="utf-8")

    res = json.loads(
        await task_tool.ainvoke(
            {"instruction": "real check", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"workspace_root": str(ws), "thread_id": "t-realchk"}},
        )
    )
    assert res["ok"] is True
    assert res["kind"] == "subagent_result"
    data = res["data"]
    assert data["status"] == "ready_to_register"
    assert data["register_args"] == {"path": ".msryzen/toolpacks/demo-tool"}
    assert data["check"]["ready_to_register"] is True
    assert str(data["check"]["draft_digest"]).startswith("sha256:")


@pytest.mark.asyncio
async def test_check_budget_stops_at_six(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    check_calls = [_check_tc(f"c{i}") for i in range(7)]
    responses = [AIMessage(content="", tool_calls=check_calls), _submit_tc("needs_user", note="budget")]
    ws, task_tool, calls, _, model = _setup_task(
        tmp_path,
        monkeypatch,
        responses,
        check_handler=lambda p, a, r: _real_check_envelope(ready=False, missing=["example"], digest=""),
    )

    res = json.loads(
        await task_tool.ainvoke(
            {"instruction": "check loop", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"workspace_root": str(ws), "thread_id": "t-chk"}},
        )
    )
    assert res["data"]["checks_run"] == 6
    assert len([c for c in calls if c[0] == "register_toolpack"]) == 6

    tool_msgs = {m.tool_call_id: json.loads(m.content) for m in model.calls[1] if getattr(m, "type", "") == "tool"}
    seventh = tool_msgs["c6"]
    assert seventh["ok"] is False
    assert seventh["error_code"] == "CHECK_BUDGET_EXHAUSTED"
    assert "submit_result" in json.dumps(seventh, ensure_ascii=False)


@pytest.mark.asyncio
async def test_mechanical_ready_to_register_truth_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, t_a, _, _, _ = _setup_task(tmp_path / "a", monkeypatch, [_submit_tc("ready_to_register", note="lying")])
    res_a = json.loads(await t_a.ainvoke({"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"}))
    assert res_a["data"]["status"] == "partial"
    assert res_a["data"]["check"] is None

    _, t_b, _, _, _ = _setup_task(
        tmp_path / "b",
        monkeypatch,
        [AIMessage(content="", tool_calls=[_check_tc()]), _submit_tc("ready_to_register", note="still lying")],
        check_handler=lambda p, a, r: _real_check_envelope(ready=False, missing=["probe"]),
    )
    res_b = json.loads(await t_b.ainvoke({"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"}))
    assert res_b["data"]["status"] == "partial"
    assert res_b["data"]["check"]["ready_to_register"] is False

    w_edit = {
        "id": "w1",
        "name": "write_file",
        "args": {"file_path": ".msryzen/toolpacks/demo-tool/extra.txt", "text": "x"},
    }
    _, t_c1, _, _, _ = _setup_task(
        tmp_path / "c1",
        monkeypatch,
        [
            AIMessage(content="", tool_calls=[_check_tc()]),
            AIMessage(content="", tool_calls=[w_edit]),
            _submit_tc("ready_to_register"),
        ],
    )
    res_c1 = json.loads(await t_c1.ainvoke({"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"}))
    assert res_c1["data"]["status"] == "partial"

    ws_c2 = tmp_path / "c2" / "ws"
    def _bash_mutator(cmd: str) -> str:
        (ws_c2 / layout.TOOLPACK_DRAFTS_DIR / "demo-tool" / "changed.txt").write_text("changed", encoding="utf-8")
        return json.dumps({"ok": True, "exit_code": 0})

    w_init = {
        "id": "w0",
        "name": "write_file",
        "args": {"file_path": ".msryzen/toolpacks/demo-tool/suite.yml", "text": "v1"},
    }
    _, t_c2, _, _, _ = _setup_task(
        tmp_path / "c2",
        monkeypatch,
        [
            AIMessage(content="", tool_calls=[w_init]),
            AIMessage(content="", tool_calls=[_check_tc()]),
            AIMessage(content="", tool_calls=[{"id": "b1", "name": "bash", "args": {"commands": "echo edit"}}]),
            _submit_tc("ready_to_register", note="stale bash"),
        ],
        bash_handler=_bash_mutator,
    )
    res_c2 = json.loads(await t_c2.ainvoke({"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"}))
    assert res_c2["data"]["status"] == "partial"

    _, t_d, _, _, _ = _setup_task(
        tmp_path / "d",
        monkeypatch,
        [AIMessage(content="", tool_calls=[_check_tc()]), _submit_tc("needs_user", note="unsure")],
    )
    res_d = json.loads(await t_d.ainvoke({"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"}))
    assert res_d["data"]["status"] == "ready_to_register"
    assert res_d["data"]["stopped_by"] == "done"


@pytest.mark.asyncio
async def test_plain_text_stop_clamps_4000_and_model_error_returns_subagent_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws1, t1, _, _, _ = _setup_task(
        tmp_path / "no_submit",
        monkeypatch,
        [AIMessage(content="no submit", usage_metadata={"input_tokens": 12, "output_tokens": 8, "total_tokens": 20})],
    )
    res1 = json.loads(
        await t1.ainvoke(
            {"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"thread_id": "t-ns"}},
        )
    )
    assert res1["ok"] is True and res1["kind"] == "subagent_result"
    assert res1["data"]["status"] == "partial"
    assert res1["data"]["stopped_by"] != "done"
    assert res1["data"]["usage"] == {"input_tokens": 12, "output_tokens": 8}
    assert (ws1 / res1["data"]["transcript"]).exists()

    big_questions = [
        {"question": "Q" * 400, "why": "W" * 400, "options": ["A" * 200, "B" * 200], "default": "A" * 200}
        for _ in range(7)
    ]
    lint_stdout = json.dumps({"warnings": [{"code": "LONG_DESC", "message": "x"}]})
    submit_msg = _submit_tc(
        "needs_user",
        questions=big_questions,
        parent_actions=[{"kind": "install_binary", "detail": "D" * 500} for _ in range(6)],
        exposed_params=[{"name": f"p{i}", "meaning": "M" * 400} for i in range(6)],
        note="N" * 2500,
    )
    submit_msg.usage_metadata = {"input_tokens": 50, "output_tokens": 25, "total_tokens": 75}
    responses: list[AIMessage | Exception] = [
        AIMessage(
            content="",
            tool_calls=[{"id": "b1", "name": "bash", "args": {"commands": "python3 lint_pack.py"}}],
            usage_metadata={"input_tokens": 100, "output_tokens": 40, "total_tokens": 140},
        ),
        submit_msg,
    ]
    _, t2, _, _, _ = _setup_task(
        tmp_path / "clamp", monkeypatch, responses,
        bash_handler=lambda c: json.dumps({"ok": True, "exit_code": 0, "stdout": lint_stdout}),
    )
    raw = await t2.ainvoke(
        {"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"},
        config={"configurable": {"thread_id": "t-cl"}},
    )
    assert len(raw) <= task_mod.TASK_SUMMARY_MAX_CHARS
    res2 = json.loads(raw)
    assert len(res2["data"]["questions"]) <= 5
    assert res2["data"]["usage"] == {"input_tokens": 150, "output_tokens": 65}
    assert "LONG_DESC" in res2["data"]["lint_warnings"]

    ws3, t3, _, _, _ = _setup_task(
        tmp_path / "fail",
        monkeypatch,
        [AIMessage(content="", tool_calls=[_check_tc()]), RuntimeError("provider down")],
    )
    raw_err = await t3.ainvoke(
        {"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"},
        config={"configurable": {"thread_id": "t-err"}},
    )
    assert len(raw_err) <= task_mod.TASK_SUMMARY_MAX_CHARS
    res_err = json.loads(raw_err)
    assert res_err["ok"] is False
    assert res_err["error_code"] == "SUBAGENT_FAILED"
    assert res_err["data"]["status"] == "partial"
    assert res_err["data"]["stopped_by"] == "blocked"
    assert res_err["data"]["checks_run"] == 1
    assert res_err["data"]["check"]["ready_to_register"] is True
    assert (ws3 / res_err["data"]["transcript"]).exists()


@pytest.mark.asyncio
async def test_extracts_example_sources_from_draft_and_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_ex = {
        "id": "w1",
        "name": "write_file",
        "args": {"file_path": ".msryzen/toolpacks/demo-tool/example/input.tsv", "text": "a\tb\n1\t2\n"},
    }
    responses = [AIMessage(content="", tool_calls=[write_ex, _submit_tc("needs_user", note="done").tool_calls[0]])]
    _, task_tool, _, _, _ = _setup_task(tmp_path, monkeypatch, responses)
    res = json.loads(
        await task_tool.ainvoke(
            {"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"thread_id": "t-ex"}},
        )
    )
    assert res["ok"] is True
    assert any("example/input.tsv" in src for src in res["data"]["example_sources"])


@pytest.mark.asyncio
async def test_smoke_reads_latest_trial_json_and_handles_non_list_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, task_tool, _, _, _ = _setup_task(
        tmp_path / "ok", monkeypatch, [_submit_tc("needs_user", note="smoke present")],
    )
    integ_dir = tmp_path / "ok" / "ws" / layout.INTEGRATIONS_DIR / "demo-tool"
    integ_dir.mkdir(parents=True)
    (integ_dir / "trial-1.json").write_text(
        json.dumps({"exit_code": 1, "products": [], "processed": [], "verdict": "failed"}), encoding="utf-8",
    )
    (integ_dir / "trial-2.json").write_text(
        json.dumps({
            "exit_code": 0,
            "products": [{"file": "out.tsv", "data_rows": 5, "bytes": 99, "columns": ["id"]}],
            "processed": ["example/in.tsv"],
            "verdict": "passed",
            "argv": ["--secret-flag"],
        }),
        encoding="utf-8",
    )
    res = json.loads(
        await task_tool.ainvoke(
            {"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"thread_id": "t-smk1"}},
        )
    )
    assert res["data"]["smoke"] == {
        "exit_code": 0,
        "products": [{"file": "out.tsv", "data_rows": 5}],
        "processed": ["example/in.tsv"],
        "verdict": "passed",
    }

    _, bad_tool, _, _, _ = _setup_task(
        tmp_path / "bad_types", monkeypatch, [_submit_tc("cannot_integrate", note="malformed")],
    )
    bad_integ = tmp_path / "bad_types" / "ws" / layout.INTEGRATIONS_DIR / "demo-tool"
    bad_integ.mkdir(parents=True)
    (bad_integ / "trial-1.json").write_text(
        json.dumps({"exit_code": True, "products": 123, "processed": {"k": 1}, "verdict": "failed"}),
        encoding="utf-8",
    )
    res_bad = json.loads(
        await bad_tool.ainvoke(
            {"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"thread_id": "t-smk-bad"}},
        )
    )
    assert res_bad["data"]["smoke"] == {"exit_code": None, "products": [], "processed": [], "verdict": "failed"}


@pytest.mark.asyncio
async def test_smoke_fallback_integ_dir_check_run_observation_and_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"exit_code": 0, "verdict": "passed"}), encoding="utf-8")

    # check-2/.run under integ_dir newer than trial-1.json; UPPERCASE FAILED status + observation.exit_code
    _, t1, _, _, _ = _setup_task(
        tmp_path / "c1", monkeypatch, [_submit_tc("cannot_integrate", note="run failed")],
    )
    ws1 = tmp_path / "c1" / "ws"
    integ1 = ws1 / layout.INTEGRATIONS_DIR / "demo-tool"
    integ1.mkdir(parents=True)
    (integ1 / "trial-1.json").write_text(
        json.dumps({"exit_code": 0, "products": [], "processed": [], "verdict": "passed"}), encoding="utf-8",
    )
    os.symlink(outside, integ1 / "trial-9.json")
    run2 = integ1 / "check-2" / ".run"
    run2.mkdir(parents=True)
    (run2 / "status.json").write_text(json.dumps({"status": "FAILED"}), encoding="utf-8")
    (run2 / "execution.json").write_text(
        json.dumps({
            "argv": ["tool"],
            "observation": {"exit_code": 0, "outputs": [{"file": "part.tsv", "rows": 0}]},
            "facts": {"processed": ["bad.raw"], "products": [{"file": "part.tsv", "data_rows": 0}]},
        }),
        encoding="utf-8",
    )

    res1 = json.loads(
        await t1.ainvoke(
            {"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"thread_id": "t-smk2"}},
        )
    )
    smoke1 = res1["data"]["smoke"]
    assert smoke1["exit_code"] == 0
    assert smoke1["verdict"] == "failed"
    assert smoke1["products"] == [{"file": "part.tsv", "data_rows": 0}]
    assert smoke1["processed"] == ["bad.raw"]
    assert "argv" not in smoke1

    _, t2, _, _, _ = _setup_task(tmp_path / "c2", monkeypatch, [_submit_tc("needs_user", note="unverified")])
    run_ok = tmp_path / "c2" / "ws" / layout.INTEGRATIONS_DIR / "demo-tool" / "check-1" / ".run"
    run_ok.mkdir(parents=True)
    (run_ok / "status.json").write_text(json.dumps({"status": "COMPLETED"}), encoding="utf-8")
    (run_ok / "execution.json").write_text(
        json.dumps({
            "observation": {"exit_code": 7},
            "facts": {"processed": ["in.raw"], "products": [{"file": "out.tsv", "data_rows": 4}]},
        }),
        encoding="utf-8",
    )
    res2 = json.loads(
        await t2.ainvoke(
            {"instruction": "x", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"thread_id": "t-smk3"}},
        )
    )
    assert res2["data"]["smoke"] == {
        "exit_code": 7,
        "products": [{"file": "out.tsv", "data_rows": 4}],
        "processed": ["in.raw"],
        "verdict": "failed",
    }


@pytest.mark.asyncio
async def test_integrate_gate_passes_thread_id_and_refuses_demo_ask_without_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws = tmp_path / "ws"
        ws.mkdir(parents=True, exist_ok=True)
        await seed_thread(store, "t-demo-ask", ws)
        await ThreadStore(store.database).mark_demo("t-demo-ask", str(ws))
        monkeypatch.setenv("TOPDOWN_UNSANDBOXED", "")
        monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)

        seen_tids: list[str | None] = []
        orig_decide = permissions.decide

        def _spy_decide(name: str, args: dict[str, Any], state: dict[str, Any], **kwargs: Any) -> Any:
            seen_tids.append(kwargs.get("thread_id"))
            return orig_decide(name, args, state, **kwargs)

        monkeypatch.setattr(task_mod, "decide", _spy_decide)
        calls: list[tuple[str, dict[str, Any]]] = []
        probe_path = Path(__file__).resolve().parents[2] / "topdown_agent/skills/tool-integration/scripts/probe_tool.py"
        ext_probe = f"python3 {probe_path} --program /opt/openms3/bin/FileInfo --name demo-tool"
        gated_cmd = "chmod +x outside_draft.sh"
        responses = [
            AIMessage(content="", tool_calls=[{"id": "b_probe", "name": "bash", "args": {"commands": ext_probe}}]),
            AIMessage(content="", tool_calls=[{"id": "b_ask", "name": "bash", "args": {"commands": gated_cmd}}]),
            _submit_tc("needs_parent", note="ask refused"),
        ]
        model = _ScriptedModel(responses)
        monkeypatch.setattr(task_mod, "_bound_model", lambda _t: model)
        adapter = AgentAdapter(MagicMock(), None, ws)
        task_tool = task_mod.build_task_tools(adapter, _make_siblings(ws, calls))[0]

        res = json.loads(await task_tool.ainvoke(
            {"instruction": "probe", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"workspace_root": str(ws), "thread_id": "t-demo-ask"}},
        ))
        assert res["ok"] is True
        assert seen_tids == ["t-demo-ask", "t-demo-ask"]
        assert len(calls) == 1 and calls[0][0] == "bash" and calls[0][1]["commands"] == ext_probe
        tool_msgs = {m.tool_call_id: json.loads(m.content) for m in model.calls[2] if getattr(m, "type", "") == "tool"}
        assert tool_msgs["b_ask"]["error_code"] == "TOOL_NEEDS_APPROVAL"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_integrate_exec_rewrites_tool_call_id_and_preserves_request_segment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_cfgs: list[dict[str, Any]] = []

    def _spy_read(file_path: str = "", config: RunnableConfig = None) -> str:
        seen_cfgs.append(dict((config or {}).get("configurable") or {}))
        return json.dumps({"ok": True, "file_path": file_path})

    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    calls: list[tuple[str, dict[str, Any]]] = []
    siblings = [t for t in _make_siblings(ws, calls) if t.name != "read_file"] + [
        StructuredTool.from_function(func=_spy_read, name="read_file", description="read", args_schema=_ReadArgs),
    ]
    responses = [
        AIMessage(content="", tool_calls=[
            {"id": "inner-1", "name": "read_file", "args": {"file_path": "a.txt"}},
            {"id": "", "name": "read_file", "args": {"file_path": "b.txt"}},
        ]),
        _submit_tc("needs_user", note="done"),
    ]
    model = _ScriptedModel(responses)
    monkeypatch.setattr(task_mod, "_bound_model", lambda _t: model)
    monkeypatch.setenv("TOPDOWN_UNSANDBOXED", "")
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    task_tool = task_mod.build_task_tools(AgentAdapter(MagicMock(), None, ws), siblings)[0]
    cfg = {"configurable": {
        "workspace_root": str(ws), "thread_id": "t-keep", "request_id": "req-keep",
        "segment_id": "seg-keep", "tool_call_id": "parent-tc-9",
    }}
    res = json.loads(await task_tool.ainvoke(
        {"instruction": "check", "profile": "integrate_tool", "tool_name": "demo-tool"}, config=cfg,
    ))
    assert res["ok"] is True
    assert len(seen_cfgs) == 2
    scope = seen_cfgs[0]["skill_scope"]
    assert scope.startswith("task-")
    assert seen_cfgs[0]["tool_call_id"] == f"{scope}/inner-1"
    assert seen_cfgs[1]["tool_call_id"].startswith(f"{scope}-")
    assert seen_cfgs[1]["tool_call_id"] != "parent-tc-9"
    for item in seen_cfgs:
        assert (item["thread_id"], item["request_id"], item["segment_id"]) == ("t-keep", "req-keep", "seg-keep")
    tool_msgs = [m for m in model.calls[1] if getattr(m, "type", "") == "tool"]
    assert [m.tool_call_id for m in tool_msgs] == ["inner-1", ""]


@pytest.mark.asyncio
async def test_subagent_prompt_and_resume_state_scope_check_limit_to_current_delegation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """System prompt and resume state clarify that prior check-* dirs do not consume this delegation's 6 checks."""
    responses = [
        AIMessage(content="", tool_calls=[_check_tc("c1")]),
        _submit_tc("ready_to_register", note="checked after prior delegation"),
    ]
    ws, task_tool, calls, _, model = _setup_task(tmp_path, monkeypatch, responses)
    draft_dir = ws / layout.TOOLPACK_DRAFTS_DIR / "demo-tool"
    integ_dir = ws / layout.INTEGRATIONS_DIR / "demo-tool"
    draft_dir.mkdir(parents=True)
    integ_dir.mkdir(parents=True)
    (draft_dir / "suite.yml").write_text("id: demo-tool\n", encoding="utf-8")
    for idx in range(1, 7):
        (integ_dir / f"check-{idx}").mkdir()

    res = json.loads(
        await task_tool.ainvoke(
            {"instruction": "resume check", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"workspace_root": str(ws), "thread_id": "t-res-limit"}},
        )
    )
    assert res["ok"] is True
    assert res["data"]["checks_run"] == 1
    assert len([c for c in calls if c[0] == "register_toolpack"]) == 1

    sys_msg = model.calls[0][0].content.lower()
    human_msg = model.calls[0][1].content.lower()
    assert "per delegation" in sys_msg or "this delegation" in sys_msg
    assert "check-*" in sys_msg and "do not count" in sys_msg
    assert "续跑状态" in human_msg
    assert "not counted" in human_msg and "delegation" in human_msg and "check-6" in human_msg
