"""Red/green tests for desktop integrate_tool sub-agent without bash (05-tool-packs §12 #63)."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, Mock

import pytest
import yaml
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel

from tests.api.conftest import _FakeService
from tests.helpers.state import make_thread_store, seed_thread
from tests.helpers.user_pack import write_pack_from_legacy
from topdown_agent import platform_layer
from topdown_agent.agent import bash_rules, permissions
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import file_ops, task_integrate, toolpack
from topdown_agent.agent.tools import task as task_mod
from topdown_agent.agent.tools.toolpack_onboard import RegisterToolpackSchema
from topdown_agent.db.bootstrap import data_dir_of
from topdown_agent.service import sandbox_subagent, tool_settings, toolsandbox, user_packs
from topdown_agent.service.service import ToolService
from topdown_agent.workspace import WorkspaceResolver, layout

_THREAD = "t-desktop-int"
_REPO_TOOL_SERVICE_TOML = Path(__file__).resolve().parents[3] / "tool_service.toml"


class _WriteArgs(BaseModel):
    file_path: str
    text: str = ""


class _BashArgs(BaseModel):
    commands: str


class _ReadArgs(BaseModel):
    file_path: str = ""


class _ExecArgs(BaseModel):
    code: str = ""


class _ScriptedModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[list[Any]] = []

    async def ainvoke(self, messages: list[Any], config: Any = None, **_: Any) -> AIMessage:
        self.calls.append(list(messages))
        return self._responses.pop(0)


def _desktop_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    studio = tmp_path / "studio"
    studio.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    monkeypatch.setenv("MSRYZEN_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    monkeypatch.delenv("TOPDOWN_UNSANDBOXED", raising=False)
    assert bash_rules.unsandboxed() is True
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    return ws


def _make_siblings(
    ws: Path,
    adapter: AgentAdapter,
    executed: list[tuple[str, dict[str, Any]]],
    *,
    use_real_register: bool = True,
) -> list[BaseTool]:
    real_reg = toolpack.build_toolpack_tools(adapter)[0]

    async def _reg(config: Any = None, **kwargs: Any) -> str:
        executed.append(("register_toolpack", dict(kwargs)))
        if use_real_register:
            return await real_reg.ainvoke(kwargs, config=config)
        return json.dumps({"ok": True})

    def _write(file_path: str, text: str = "") -> str:
        executed.append(("write_file", {"file_path": file_path}))
        target = ws / file_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return json.dumps({"ok": True})

    def _bash(commands: str) -> str:
        executed.append(("bash", {"commands": commands, "scope": sandbox_subagent.current_scope()}))
        return json.dumps({"ok": True, "stdout": "", "stderr": "", "exit_code": 0})

    def _noop(name: str) -> BaseTool:
        return StructuredTool.from_function(
            func=lambda: json.dumps({"ok": True}), name=name, description=name,
        )

    return [
        StructuredTool.from_function(
            coroutine=_reg, name="register_toolpack", description="toolpack", args_schema=RegisterToolpackSchema,
        ),
        StructuredTool.from_function(func=_write, name="write_file", description="write", args_schema=_WriteArgs),
        StructuredTool.from_function(func=_write, name="edit_file", description="edit", args_schema=_WriteArgs),
        StructuredTool.from_function(func=_bash, name="bash", description="bash", args_schema=_BashArgs),
        StructuredTool.from_function(
            func=lambda code="": json.dumps({"ok": True}), name="python_kernel",
            description="python_kernel", args_schema=_ExecArgs,
        ),
        StructuredTool.from_function(
            func=lambda code="": json.dumps({"ok": True}), name="terminal",
            description="terminal", args_schema=_ExecArgs,
        ),
        StructuredTool.from_function(
            func=lambda file_path="": json.dumps({"ok": True}), name="read_file",
            description="read", args_schema=_ReadArgs,
        ),
        _noop("list_directory"),
        _noop("file_search"),
        _noop("run_workflow"),
    ]


def _write_clean_draft(ws: Path, name: str, script_body: str, *, summary: str = "Clean test pack") -> Path:
    manifest = {
        "schema_version": 2,
        "name": name,
        "version": "1.0",
        "label": f"Pack {name}",
        "summary": summary,
        "family": ["bottom-up"],
        "binary": {"program": "scripts/run.sh"},
        "supported_input_extensions": [".tsv"],
        "inputs": [{"role": "primary", "extensions": [".tsv"], "type": "file", "required": True}],
        "outputs": [{"pattern": "*.out.tsv", "type": "psm_tsv", "required": True}],
        "params": [{"name": "threads", "type": "int", "default": 1, "core": True, "description": "Thread count"}],
        "run": {
            "kind": "steps",
            "steps": {
                "inputs": {"primary": {"suffixes": [".tsv"], "required": True}},
                "steps": [{"args": ["binary", "input:primary", "output_dir", "opt:--threads=int:threads"]}],
            },
        },
    }
    suite_dir = write_pack_from_legacy(ws / layout.TOOLPACK_DRAFTS_DIR, manifest)
    tool_dir = suite_dir / "tools" / name
    (tool_dir / "scripts").mkdir(parents=True, exist_ok=True)
    sh = tool_dir / "scripts" / "run.sh"
    sh.write_text(script_body, encoding="utf-8")
    sh.chmod(sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    ex = tool_dir / "example"
    ex.mkdir(exist_ok=True)
    (ex / "sample.tsv").write_text("col_a\tcol_b\n1\t2\n", encoding="utf-8")
    (ex / "example.yaml").write_text(
        yaml.safe_dump({"inputs": ["sample.tsv"], "params": {"threads": 1}}, sort_keys=False),
        encoding="utf-8",
    )
    return suite_dir


def _write_registered_suite(suite_id: str, platform: dict[str, Any], version: str = "1.0.0") -> None:
    suite_dir = tool_settings.user_packs_dir() / suite_id / version
    (suite_dir / "tools" / suite_id).mkdir(parents=True, exist_ok=True)
    suite = {
        "pack_schema": 1, "id": suite_id, "version": version, "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": platform, "win-64": platform},
        "requires_types": ["_formats>=1"],
        "probe": {"files": [suite_id]},
    }
    meta = {
        "id": suite_id, "label": f"Pack {suite_id}", "summary": "Test suite", "family": ["utility"],
        "binary": {"program": suite_id}, "supported_input_extensions": [".fasta"],
        "inputs": [{"role": "database", "extensions": [".fasta"], "required": True}],
        "outputs": [{"pattern": "*_out.tsv", "required": True}],
        "params": [{"name": "threads", "type": "int", "default": 1, "min": 1, "core": True, "description": "Threads"}],
        "run": {"kind": "steps", "steps": {"inputs": {"database": {"suffixes": [".fasta"], "required": True}},
                                           "steps": [{"args": ["binary", "input:database", "output_dir"]}]}},
    }
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite, sort_keys=False), encoding="utf-8")
    (suite_dir / "tools" / suite_id / "meta.yml").write_text(yaml.safe_dump(meta), encoding="utf-8")


@pytest.mark.asyncio
async def test_desktop_integrate_tool_starts_without_bash_or_exec_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _desktop_env(tmp_path, monkeypatch)
    executed: list[tuple[str, dict[str, Any]]] = []
    seen_tools: list[set[str]] = []
    model = _ScriptedModel([
        AIMessage(content="", tool_calls=[
            {"id": "b1", "name": "bash", "args": {"commands": "echo nope"}},
            {"id": "pk1", "name": "python_kernel", "args": {"code": "print(1)"}},
            {"id": "tm1", "name": "terminal", "args": {"code": "ls"}},
        ]),
        AIMessage(content="", tool_calls=[
            {"id": "s1", "name": "submit_result", "args": {"status": "needs_user", "note": "checked tools"}},
        ]),
    ])
    monkeypatch.setattr(task_mod, "_bound_model", lambda tools: seen_tools.append({t.name for t in tools}) or model)
    adapter = AgentAdapter(MagicMock(), _FakeService(), ws)
    task_tool = task_mod.build_task_tools(adapter, _make_siblings(ws, adapter, executed))[0]

    res = json.loads(await task_tool.ainvoke(
        {"instruction": "integrate demo-tool", "profile": "integrate_tool", "tool_name": "demo-tool"},
        config={"configurable": {"workspace_root": str(ws), "thread_id": _THREAD}},
    ))
    assert res["ok"] is True and res["kind"] == "subagent_result", res
    assert seen_tools == [{
        "read_file", "list_directory", "file_search", "write_file", "edit_file",
        "register_toolpack", "submit_result",
    }]
    assert not any(name in {"bash", "python_kernel", "terminal", "run_workflow"} for name in seen_tools[0])
    assert executed == []
    replies = {m.tool_call_id: json.loads(m.content) for m in model.calls[1] if getattr(m, "type", "") == "tool"}
    for call_id in ("b1", "pk1", "tm1"):
        assert replies[call_id]["ok"] is False
        assert replies[call_id]["error_code"] == "TOOL_NOT_ALLOWED_IN_SUBAGENT"


@pytest.mark.asyncio
async def test_desktop_scaffold_rejects_writes_outside_delegated_draft_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _desktop_env(tmp_path, monkeypatch)
    executed: list[tuple[str, dict[str, Any]]] = []
    model = _ScriptedModel([
        AIMessage(content="", tool_calls=[
            {"id": "other", "name": "register_toolpack", "args": {"action": "scaffold", "suite": "other-tool"}},
            {"id": "badpath", "name": "register_toolpack",
             "args": {"action": "scaffold", "suite": "demo-tool", "path": "../outside"}},
            {"id": "badw", "name": "write_file", "args": {"file_path": "customer.tsv", "text": "x"}},
            {"id": "ok", "name": "register_toolpack",
             "args": {"action": "scaffold", "suite": "demo-tool", "version": "1.0.0"}},
        ]),
        AIMessage(content="", tool_calls=[
            {"id": "s1", "name": "submit_result", "args": {"status": "needs_user", "note": "scaffolded"}},
        ]),
    ])
    monkeypatch.setattr(task_mod, "_bound_model", lambda _tools: model)
    adapter = AgentAdapter(MagicMock(), _FakeService(), ws)
    task_tool = task_mod.build_task_tools(adapter, _make_siblings(ws, adapter, executed))[0]

    res = json.loads(await task_tool.ainvoke(
        {"instruction": "draft demo-tool", "profile": "integrate_tool", "tool_name": "demo-tool"},
        config={"configurable": {"workspace_root": str(ws), "thread_id": _THREAD}},
    ))
    assert res["ok"] is True, res
    replies = {m.tool_call_id: json.loads(m.content) for m in model.calls[1] if getattr(m, "type", "") == "tool"}
    assert replies["other"]["error_code"] == "WRITE_OUT_OF_SCOPE_IN_SUBAGENT"
    assert replies["badpath"]["error_code"] == "WRITE_OUT_OF_SCOPE_IN_SUBAGENT"
    assert replies["badw"]["error_code"] == "WRITE_OUT_OF_SCOPE_IN_SUBAGENT"
    assert replies["ok"]["ok"] is True and replies["ok"]["kind"] == "toolpack_scaffolded"
    assert not (ws / layout.TOOLPACK_DRAFTS_DIR / "other-tool").exists()
    assert not (ws / "customer.tsv").exists()
    assert (ws / layout.TOOLPACK_DRAFTS_DIR / "demo-tool" / "1.0.0" / "suite.yml").is_file()


@pytest.mark.asyncio
async def test_desktop_acquire_and_link_only_enter_proposed_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _desktop_env(tmp_path, monkeypatch)
    _write_registered_suite("off-suite", {"source": "pixi"})
    _write_registered_suite("disk-suite", {"source": "link"})
    archive = tmp_path / "media" / "off-suite@1.0.0-linux-64.tar.zst"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"offline archive")
    prog = tmp_path / "opt" / "disk-suite"
    prog.parent.mkdir(parents=True)
    prog.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    prog.chmod(0o755)

    executed: list[tuple[str, dict[str, Any]]] = []
    model = _ScriptedModel([
        AIMessage(content="", tool_calls=[
            {"id": "p1", "name": "register_toolpack",
             "args": {"action": "plan", "suite": "off-suite", "archive_path": str(archive)}},
            {"id": "a1", "name": "register_toolpack",
             "args": {"action": "acquire", "suite": "off-suite", "archive_path": str(archive)}},
            {"id": "l1", "name": "register_toolpack",
             "args": {"action": "link", "suite": "disk-suite", "program_path": str(prog)}},
            {"id": "r1", "name": "register_toolpack",
             "args": {"action": "register", "path": ".msryzen/toolpacks/off-suite"}},
        ]),
        AIMessage(content="", tool_calls=[
            {"id": "s1", "name": "submit_result", "args": {"status": "needs_confirmation", "note": "proposed"}},
        ]),
    ])
    monkeypatch.setattr(task_mod, "_bound_model", lambda _tools: model)
    adapter = AgentAdapter(MagicMock(), _FakeService(), ws)
    task_tool = task_mod.build_task_tools(adapter, _make_siblings(ws, adapter, executed))[0]

    res = json.loads(await task_tool.ainvoke(
        {"instruction": "onboard", "profile": "integrate_tool", "tool_name": "off-suite"},
        config={"configurable": {"workspace_root": str(ws), "thread_id": _THREAD}},
    ))
    assert res["ok"] is True, res
    data = res["data"]
    assert data["status"] == "needs_confirmation"
    assert data["proposed_calls"] == [
        {"action": "acquire", "suite": "off-suite", "archive_path": str(archive)},
        {"action": "link", "suite": "disk-suite", "program_path": str(prog)},
    ]
    executed_actions = [a.get("action") for name, a in executed if name == "register_toolpack"]
    assert "acquire" not in executed_actions and "link" not in executed_actions and "register" not in executed_actions
    replies = {m.tool_call_id: json.loads(m.content) for m in model.calls[1] if getattr(m, "type", "") == "tool"}
    assert replies["a1"]["kind"] == "toolpack_action_proposed"
    assert replies["l1"]["kind"] == "toolpack_action_proposed"
    assert replies["r1"]["error_code"] == "REGISTER_ACTION_FORBIDDEN_IN_SUBAGENT"
    assert tool_settings.read_paths().get("disk-suite") is None


@pytest.mark.asyncio
async def test_desktop_help_probes_program_in_toolsandbox_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _desktop_env(tmp_path, monkeypatch)
    marker = tmp_path / "ran_unsandboxed.marker"
    prog = tmp_path / "opt" / "demo_bin"
    prog.parent.mkdir(parents=True)
    prog.write_text(
        f"#!/bin/sh\necho RAN > {marker}\n"
        'if [ "$1" = "--version" ]; then echo \'demo 2.1\'; else echo \'usage: demo\'; fi\n',
        encoding="utf-8",
    )
    prog.chmod(0o755)
    adapter = AgentAdapter(Mock(), _FakeService(), ws)
    reg = toolpack.build_toolpack_tools(adapter)[0]

    # Fail closed when toolsandbox is unavailable on Linux; include bwrap guidance.
    monkeypatch.setattr(toolsandbox, "available", lambda: False)
    refused = json.loads(await reg.ainvoke(
        {"action": "help", "suite": "demo-tool", "program_path": str(prog)},
        config={"configurable": {"workspace_root": str(ws), "thread_id": _THREAD}},
    ))
    assert refused["ok"] is False
    assert refused["error_code"] == "SANDBOX_UNAVAILABLE"
    assert "bubblewrap" in (refused["message"] + " " + refused["next_step"]).lower()
    assert not marker.exists()

    # When toolsandbox is available, probe runs inside toolsandbox.build_argv (never bare).
    built_calls: list[list[str]] = []

    def _fake_build(cmd: list[str], **kwargs: Any) -> list[str]:
        assert kwargs.get("allow_network") is False
        built_calls.append(list(cmd))
        return list(cmd)

    monkeypatch.setattr(toolsandbox, "available", lambda: True)
    monkeypatch.setattr(toolsandbox, "disabled", lambda: False)
    monkeypatch.setattr(toolsandbox, "bwrap_functional", lambda: (True, "bwrap"))
    monkeypatch.setattr(toolsandbox, "build_argv", _fake_build)
    monkeypatch.setattr(toolsandbox, "verify_launch_mounts", lambda *a, **kw: None)

    probed = json.loads(await reg.ainvoke(
        {"action": "help", "suite": "demo-tool", "program_path": str(prog)},
        config={"configurable": {"workspace_root": str(ws), "thread_id": _THREAD}},
    ))
    assert probed["ok"] is True and probed["kind"] == "toolpack_help_probed", probed
    assert probed["data"]["scope"] == "tool_sandbox"
    assert "demo 2.1" in probed["data"]["version_text"]
    assert "usage: demo" in probed["data"]["help_text"]
    assert any("--help" in c for c in built_calls) and any("--version" in c for c in built_calls)
    assert (ws / layout.INTEGRATIONS_DIR / "demo-tool" / "probe.json").is_file()
    assert (ws / layout.INTEGRATIONS_DIR / "demo-tool" / "help.txt").is_file()


@pytest.mark.asyncio
async def test_desktop_check_and_verify_lint_draft_and_fail_closed_without_toolsandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _desktop_env(tmp_path, monkeypatch)
    rel = f"{layout.TOOLPACK_DRAFTS_DIR}/demo-tool"
    script = (
        "#!/bin/sh\n"
        "mkdir -p \"$2\"\n"
        "printf 'protein\\tscore\\nP1\\t99.1\\n' > \"$2/sample.out.tsv\"\n"
    )
    svc = ToolService.from_config_file(_REPO_TOOL_SERVICE_TOML)
    adapter = AgentAdapter(Mock(), svc, ws)
    reg = toolpack.build_toolpack_tools(adapter)[0]
    cfg = {"configurable": {"workspace_root": str(ws), "thread_id": _THREAD}}

    # 1. Leftover TODO(subagent) placeholder fails closed inside check and verify.
    _write_clean_draft(ws, "demo-tool", script, summary="TODO(subagent): describe demo-tool")
    for action in ("check", "verify"):
        res = json.loads(await reg.ainvoke({"action": action, "path": rel}, config=cfg))
        assert res["ok"] is False and res["error_code"] == "DRAFT_PLACEHOLDER_LEFT", res

    # 2. Copied probe help text fails closed inside check.
    probe_line = "Computes exact monoisotopic fragment spectrum scoring with calibrated tolerance windows."
    integ = ws / layout.INTEGRATIONS_DIR / "demo-tool"
    integ.mkdir(parents=True, exist_ok=True)
    (integ / "help.txt").write_text(probe_line + "\n", encoding="utf-8")
    meta_path = ws / rel / "1.0" / "tools" / "demo-tool" / "meta.yml"
    doc = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
    doc["summary"] = probe_line
    meta_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    copied = json.loads(await reg.ainvoke({"action": "check", "path": rel}, config=cfg))
    assert copied["ok"] is False and copied["error_code"] == "PROBE_TEXT_COPIED", copied

    # 3. Clean draft when toolsandbox is unavailable fails closed with bwrap guidance (never runs unsandboxed).
    doc["summary"] = "Independent concise description of the demo tool."
    meta_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    monkeypatch.setattr(toolsandbox, "available", lambda: False)
    for action in ("check", "verify"):
        res = json.loads(await reg.ainvoke({"action": action, "path": rel}, config=cfg))
        assert res["ok"] is False and res["error_code"] == "EXAMPLE_RUN_FAILED", res
        combined = json.dumps(res, ensure_ascii=False)
        assert "SANDBOX_UNAVAILABLE" in combined or "bubblewrap" in combined.lower(), res
        assert "bubblewrap" in res["next_step"].lower(), res


@pytest.mark.skipif(not toolsandbox.available(), reason="bubblewrap not installed")
@pytest.mark.asyncio
async def test_desktop_check_runs_in_toolsandbox_and_completes_without_bash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _desktop_env(tmp_path, monkeypatch)
    rel = f"{layout.TOOLPACK_DRAFTS_DIR}/demo-tool"
    script = (
        "#!/bin/sh\n"
        "if [ \"$1\" = \"--version\" ]; then echo 'demo 1.0'; exit 0; fi\n"
        "mkdir -p \"$2\"\n"
        "printf 'protein\\tscore\\nP1\\t99.1\\nP2\\t88.4\\n' > \"$2/sample.out.tsv\"\n"
    )
    _write_clean_draft(ws, "demo-tool", script)
    svc = ToolService.from_config_file(_REPO_TOOL_SERVICE_TOML)
    adapter = AgentAdapter(MagicMock(), svc, ws)
    executed: list[tuple[str, dict[str, Any]]] = []
    model = _ScriptedModel([
        AIMessage(content="", tool_calls=[
            {"id": "c1", "name": "register_toolpack", "args": {"action": "check", "path": rel}},
        ]),
        AIMessage(content="", tool_calls=[
            {"id": "s1", "name": "submit_result", "args": {"status": "ready_to_register", "note": "passed"}},
        ]),
    ])
    monkeypatch.setattr(task_mod, "_bound_model", lambda _tools: model)
    task_tool = task_mod.build_task_tools(adapter, _make_siblings(ws, adapter, executed))[0]

    res = json.loads(await task_tool.ainvoke(
        {"instruction": "check demo-tool", "profile": "integrate_tool", "tool_name": "demo-tool"},
        config={"configurable": {"workspace_root": str(ws), "thread_id": _THREAD}},
    ))
    assert res["ok"] is True, res
    data = res["data"]
    assert data["status"] == "ready_to_register", data
    assert data["smoke"]["verdict"] == "passed"
    assert (ws / layout.INTEGRATIONS_DIR / "demo-tool" / "trial-1.json").is_file()
    assert (ws / layout.INTEGRATIONS_DIR / "demo-tool" / "integration_record.jsonl").is_file()
    chk_reply = json.loads([m for m in model.calls[1] if getattr(m, "type", "") == "tool"][0].content)
    assert "trial_report.py" not in str(chk_reply.get("next") or "")


@pytest.mark.asyncio
async def test_non_desktop_integrate_tool_keeps_bash_and_narrowed_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    studio = tmp_path / "studio"
    studio.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "sandbox")
    monkeypatch.delenv("TOPDOWN_UNSANDBOXED", raising=False)
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    ws = tmp_path / "ws"
    ws.mkdir()

    executed: list[tuple[str, dict[str, Any]]] = []
    seen_tools: list[set[str]] = []
    model = _ScriptedModel([
        AIMessage(content="", tool_calls=[{"id": "b1", "name": "bash", "args": {"commands": "echo ok"}}]),
        AIMessage(content="", tool_calls=[
            {"id": "s1", "name": "submit_result", "args": {"status": "needs_user", "note": "done"}},
        ]),
    ])
    monkeypatch.setattr(task_mod, "_bound_model", lambda tools: seen_tools.append({t.name for t in tools}) or model)
    adapter = AgentAdapter(MagicMock(), _FakeService(), ws)
    task_tool = task_mod.build_task_tools(adapter, _make_siblings(ws, adapter, executed))[0]

    res = json.loads(await task_tool.ainvoke(
        {"instruction": "sandbox run", "profile": "integrate_tool", "tool_name": "demo-tool"},
        config={"configurable": {"workspace_root": str(ws), "thread_id": _THREAD}},
    ))
    assert res["ok"] is True, res
    assert "bash" in seen_tools[0]
    bash_calls = [a for n, a in executed if n == "bash"]
    assert len(bash_calls) == 1
    assert bash_calls[0]["scope"] == sandbox_subagent.SubagentMountScope(
        workspace=os.path.realpath(ws), tool_name="demo-tool",
    )


def test_subagent_prompt_and_cards_use_platform_actions_without_bash_guidance(tmp_path: Path) -> None:
    skill_dir = Path(__file__).resolve().parents[3] / "topdown_agent" / "skills" / "tool-integration"
    skill_md = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    sub_md = (skill_dir / "SUBAGENT.md").read_text(encoding="utf-8")
    req = task_integrate.IntegrateRequest(
        instruction="onboard demo-tool", expect="", profile="integrate_tool",
        tool_name="demo-tool", parent_permissions=None, task_id="task-1",
    )
    sys_prompt = str(task_integrate._build_initial_messages(
        req, tmp_path, task_integrate.PROFILES["integrate_tool"],
    )[0].content)

    assert "SUBAGENT_SANDBOX_REQUIRED" not in skill_md
    for text in (sub_md, sys_prompt):
        assert "用 `bash` 执行" not in text
        for script in ("probe_tool.py", "scaffold_manifest.py", "lint_pack.py", "trial_report.py"):
            assert script not in text, script
        for action in ("plan", "help", "scaffold", "check", "verify"):
            assert action in text, action


@pytest.mark.asyncio
async def test_desktop_write_and_edit_strictly_confined_to_draft_and_integ_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _desktop_env(tmp_path, monkeypatch)
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "target.txt"
    outside_file.write_text("keep", encoding="utf-8")
    ws_file = ws / "README.md"
    ws_file.write_text("keep", encoding="utf-8")
    draft_dir, integ_dir = sandbox_subagent.scope_dirs(str(ws), "demo-tool", create=True)
    (draft_dir / "link_out").symlink_to(outside)
    (draft_dir / "link_ws").symlink_to(ws_file)
    (integ_dir / "link_out").symlink_to(outside)
    draft_ok = f"{layout.TOOLPACK_DRAFTS_DIR}/demo-tool/note.txt"
    integ_ok = f"{layout.INTEGRATIONS_DIR}/demo-tool/note.txt"

    bad_paths = [
        "README.md",
        f"{layout.TOOLPACK_DRAFTS_DIR}/other-tool/suite.yml",
        f"{layout.TOOLPACK_DRAFTS_DIR}/demo-tool/../../escape.txt",
        f"{layout.TOOLPACK_DRAFTS_DIR}\\demo-tool\\..\\..\\escape.txt",
        f"{layout.INTEGRATIONS_DIR}/demo-tool/../../escape.txt",
        f"{layout.TOOLPACK_DRAFTS_DIR}/demo-tool/link_out/evil.txt",
        f"{layout.TOOLPACK_DRAFTS_DIR}/demo-tool/link_ws",
        f"{layout.INTEGRATIONS_DIR}/demo-tool/link_out/evil.txt",
        str(outside_file),
        str(ws_file),
        str(ws / layout.TOOLPACK_DRAFTS_DIR / "other-tool" / "suite.yml"),
    ]
    calls: list[dict[str, Any]] = []
    for idx, path in enumerate(bad_paths):
        calls.append({"id": f"w{idx}", "name": "write_file", "args": {"file_path": path, "text": "x"}})
        calls.append({"id": f"e{idx}", "name": "edit_file", "args": {"file_path": path, "text": "x"}})
    calls.append({"id": "wok", "name": "write_file", "args": {"file_path": draft_ok, "text": "ok"}})
    calls.append({"id": "eok", "name": "edit_file", "args": {"file_path": integ_ok, "text": "ok"}})

    executed: list[tuple[str, dict[str, Any]]] = []
    model = _ScriptedModel([
        AIMessage(content="", tool_calls=calls),
        AIMessage(content="", tool_calls=[
            {"id": "s1", "name": "submit_result", "args": {"status": "needs_user", "note": "checked"}},
        ]),
    ])
    monkeypatch.setattr(task_mod, "_bound_model", lambda _tools: model)
    adapter = AgentAdapter(MagicMock(), _FakeService(), ws)
    task_tool = task_mod.build_task_tools(adapter, _make_siblings(ws, adapter, executed))[0]

    res = json.loads(await task_tool.ainvoke(
        {"instruction": "test write scope", "profile": "integrate_tool", "tool_name": "demo-tool"},
        config={"configurable": {"workspace_root": str(ws), "thread_id": _THREAD}},
    ))
    assert res["ok"] is True, res
    tool_msgs = {m.tool_call_id: json.loads(m.content) for m in model.calls[1] if getattr(m, "type", "") == "tool"}
    for idx in range(len(bad_paths)):
        assert tool_msgs[f"w{idx}"]["error_code"] == "WRITE_OUT_OF_SCOPE_IN_SUBAGENT", bad_paths[idx]
        assert tool_msgs[f"e{idx}"]["error_code"] == "WRITE_OUT_OF_SCOPE_IN_SUBAGENT", bad_paths[idx]
    assert tool_msgs["wok"]["ok"] is True and tool_msgs["eok"]["ok"] is True
    assert [a["file_path"] for _, a in executed] == [draft_ok, integ_ok]
    assert outside_file.read_text(encoding="utf-8") == "keep"
    assert ws_file.read_text(encoding="utf-8") == "keep"


def _setup_sensitive_state(tmp_path: Path, ws: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "id_rsa").write_text("SECRET_SSH_KEY", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    state = tmp_path / "state"
    (state / "secrets" / "models").mkdir(parents=True)
    (state / "secrets" / "models" / "api.key").write_text("SECRET_MODEL_KEY", encoding="utf-8")
    (state / "secrets" / "pg-password").write_text("SECRET_PG_PASS", encoding="utf-8")
    (state / "config").mkdir(parents=True)
    (state / "config" / "models.yaml").write_text("api_key: SECRET_YAML_KEY\n", encoding="utf-8")
    (state / "notes.txt").write_text("non-secret note", encoding="utf-8")
    db_dir = data_dir_of(state)
    sec_env = tmp_path / "creds" / "runtime.keys"
    sec_env.parent.mkdir(parents=True)
    sec_env.write_text("API_KEY=SECRET_ENV_VAL\n", encoding="utf-8")
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state))
    monkeypatch.setenv("SECRETS_ENV_FILE", str(sec_env))
    draft_dir, _ = sandbox_subagent.scope_dirs(str(ws), "demo-tool", create=True)
    (draft_dir / "link_models").symlink_to(state / "config" / "models.yaml")
    (draft_dir / "link_secrets").symlink_to(state / "secrets")
    return {"home": home, "state": state, "db_dir": db_dir, "sec_env": sec_env}


@pytest.mark.asyncio
async def test_desktop_read_list_search_block_state_secrets_and_models_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _desktop_env(tmp_path, monkeypatch)
    paths = _setup_sensitive_state(tmp_path, ws, monkeypatch)
    state, home, db_dir, sec_env = paths["state"], paths["home"], paths["db_dir"], paths["sec_env"]
    store = await make_thread_store(tmp_path)
    await seed_thread(store, _THREAD, ws)
    draft_rel = f"{layout.TOOLPACK_DRAFTS_DIR}/demo-tool"
    denied_calls = [
        ("r_sm", "read_file", {"file_path": str(state / "secrets" / "models" / "api.key")}),
        ("r_pg", "read_file", {"file_path": str(state / "secrets" / "pg-password")}),
        ("r_my", "read_file", {"file_path": str(state / "config" / "models.yaml")}),
        ("r_db", "read_file", {"file_path": str(db_dir / "jobs.db")}),
        ("r_ev", "read_file", {"file_path": str(sec_env)}),
        ("r_ss", "read_file", {"file_path": str(home / ".ssh" / "id_rsa")}),
        ("r_lm", "read_file", {"file_path": f"{draft_rel}/link_models"}),
        ("r_lp", "read_file", {"file_path": f"{draft_rel}/link_secrets/pg-password"}),
        ("l_sc", "list_directory", {"dir_path": str(state / "secrets")}),
        ("l_sm", "list_directory", {"dir_path": str(state / "secrets" / "models")}),
        ("l_cf", "list_directory", {"dir_path": str(state / "config")}),
        ("l_ss", "list_directory", {"dir_path": str(home / ".ssh")}),
        ("l_ls", "list_directory", {"dir_path": f"{draft_rel}/link_secrets"}),
        ("f_sc", "file_search", {"dir_path": str(state / "secrets"), "pattern": "*"}),
        ("f_cf", "file_search", {"dir_path": str(state / "config"), "pattern": "*.yaml"}),
        ("f_ps", "file_search", {"dir_path": str(state), "pattern": "secrets/*"}),
        ("f_pm", "file_search", {"dir_path": str(state), "pattern": "config/models.yaml"}),
    ]
    tool_calls = [{"id": cid, "name": name, "args": args} for cid, name, args in denied_calls]
    tool_calls.append({"id": "f_st", "name": "file_search", "args": {"dir_path": str(state), "pattern": "**/*"}})

    model = _ScriptedModel([
        AIMessage(content="", tool_calls=tool_calls),
        AIMessage(content="", tool_calls=[
            {"id": "s1", "name": "submit_result", "args": {"status": "needs_user", "note": "done"}},
        ]),
    ])
    monkeypatch.setattr(task_mod, "_bound_model", lambda _tools: model)
    adapter = AgentAdapter(MagicMock(), _FakeService(), ws, resolver=WorkspaceResolver(store))
    real_files = file_ops.build_file_tools(adapter)
    reg = toolpack.build_toolpack_tools(adapter)[0]
    task_tool = task_mod.build_task_tools(adapter, [*real_files, reg])[0]
    try:
        res = json.loads(await task_tool.ainvoke(
            {"instruction": "test read scope", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"workspace_root": str(ws), "thread_id": _THREAD}},
        ))
    finally:
        await store.close()
    assert res["ok"] is True, res
    replies = {m.tool_call_id: m.content for m in model.calls[1] if getattr(m, "type", "") == "tool"}
    for cid, name, args in denied_calls:
        body = json.loads(replies[cid])
        assert body["ok"] is False and body["error_code"] == "PERMISSION_DENIED", (cid, name, args, body)
    all_text = "\n".join(replies.values())
    for secret in ("SECRET_SSH_KEY", "SECRET_MODEL_KEY", "SECRET_PG_PASS", "SECRET_YAML_KEY", "SECRET_ENV_VAL"):
        assert secret not in all_text
    state_search = replies["f_st"]
    assert "notes.txt" in state_search
    for leaked in ("pg-password", "api.key", "models.yaml", "jobs.db"):
        assert leaked not in state_search, state_search


def test_register_toolpack_action_policies_distinguish_exec_write_from_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _desktop_env(tmp_path, monkeypatch)
    auto_state = {"approval_mode": "auto", "approved_categories": [], "elevated_paths": []}
    ask_state = {"approval_mode": "interactive", "approved_categories": [], "elevated_paths": []}
    readonly_cases = [
        {"action": "catalog"},
        {"action": "help", "tool": "demo-tool"},
        {"action": "plan", "suite": "demo-tool"},
        {"action": "detect", "suite": "demo-tool"},
    ]
    low_write_cases = [
        {"action": "help", "suite": "demo-tool", "program_path": "/opt/tools/demo"},
        {"action": "scaffold", "suite": "demo-tool"},
    ]
    sandbox_run_cases = [
        {"action": "check", "path": f"{layout.TOOLPACK_DRAFTS_DIR}/demo-tool"},
        {"action": "verify", "path": f"{layout.TOOLPACK_DRAFTS_DIR}/demo-tool"},
    ]
    every_call_cases = [
        {"action": "acquire", "suite": "demo-tool"},
        {"action": "link", "suite": "demo-tool", "program_path": "/opt/tools/demo"},
        {"path": f"{layout.TOOLPACK_DRAFTS_DIR}/demo-tool"},
        {"action": "remove", "suite": "demo-tool"},
        {"action": "reopen", "path": f"{layout.TOOLPACK_DRAFTS_DIR}/demo-tool"},
    ]
    for unsandboxed in (True, False):
        monkeypatch.setattr(bash_rules, "unsandboxed", lambda val=unsandboxed: val)
        for args in readonly_cases:
            assert permissions.is_read_only("register_toolpack", args) is True, args
            assert permissions.decide("register_toolpack", args, auto_state, workspace_root=str(ws)).behavior == "allow"
            assert permissions.decide("register_toolpack", args, ask_state, workspace_root=str(ws)).behavior == "allow"
        for args in low_write_cases:
            assert permissions.is_read_only("register_toolpack", args) is False, args
            assert permissions.decide("register_toolpack", args, auto_state, workspace_root=str(ws)).behavior == "allow"
            assert permissions.decide("register_toolpack", args, ask_state, workspace_root=str(ws)).behavior == "allow"
        for args in sandbox_run_cases:
            assert permissions.is_read_only("register_toolpack", args) is False, args
            assert permissions.decide("register_toolpack", args, auto_state, workspace_root=str(ws)).behavior == "allow"
            assert permissions.decide("register_toolpack", args, ask_state, workspace_root=str(ws)).behavior == "ask"
        for args in every_call_cases:
            assert permissions.is_read_only("register_toolpack", args) is False, args
            assert permissions.decide("register_toolpack", args, auto_state, workspace_root=str(ws)).behavior == "ask"
            assert permissions.decide("register_toolpack", args, ask_state, workspace_root=str(ws)).behavior == "ask"
    secret_help = {"action": "help", "suite": "demo-tool", "program_path": str(Path.home() / ".ssh" / "id_rsa")}
    assert permissions.decide("register_toolpack", secret_help, auto_state, workspace_root=str(ws)).behavior == "deny"
    assert permissions.decide("register_toolpack", secret_help, ask_state, workspace_root=str(ws)).behavior == "deny"


@pytest.mark.asyncio
async def test_windows_check_verify_and_probe_fail_closed_without_linux_bwrap_guidance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _desktop_env(tmp_path, monkeypatch)
    rel = f"{layout.TOOLPACK_DRAFTS_DIR}/demo-tool"
    script = "#!/bin/sh\necho ok\n"
    _write_clean_draft(ws, "demo-tool", script)
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    svc = ToolService.from_config_file(_REPO_TOOL_SERVICE_TOML)
    adapter = AgentAdapter(Mock(), svc, ws)
    reg = toolpack.build_toolpack_tools(adapter)[0]
    cfg = {"configurable": {"workspace_root": str(ws), "thread_id": _THREAD}}
    linux_tokens = ("apt-get", "sudo", "sysctl", "apparmor", "bubblewrap", "bwrap")

    for action in ("check", "verify"):
        res = json.loads(await reg.ainvoke({"action": action, "path": rel}, config=cfg))
        assert res["ok"] is False and res["error_code"] == "EXAMPLE_RUN_FAILED", res
        combined = json.dumps(res, ensure_ascii=False).lower()
        assert "windows" in combined and "windows" in res["next_step"].lower(), res
        for tok in linux_tokens:
            assert tok not in combined, (action, tok, res)

    draft_dir = ws / rel
    found = user_packs.inspect(str(draft_dir), svc.locate)
    assert found.spec is not None
    probe = user_packs.startup_probe(found.spec, str(draft_dir), svc.locate)
    assert probe["ran"] is False
    probe_text = json.dumps(probe, ensure_ascii=False).lower()
    assert "windows" in probe_text
    for tok in linux_tokens:
        assert tok not in probe_text, (tok, probe)
