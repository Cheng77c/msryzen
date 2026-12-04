"""Security and allowance tests for built-in scripts, cp sources, and draft chmod."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

import topdown_agent
from tests.helpers.state import make_job_store, seed_thread, state_env
from topdown_agent.agent import bash_rules, permissions
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import task as task_mod
from topdown_agent.runtime.thread_store import ThreadStore
from topdown_agent.service import sandbox

SCRIPTS_DIR = Path(topdown_agent.__file__).resolve().parent / "skills" / "tool-integration" / "scripts"
PROBE = shlex.quote(str(SCRIPTS_DIR / "probe_tool.py"))
SCAFFOLD = shlex.quote(str(SCRIPTS_DIR / "scaffold_manifest.py"))


def _state(mode: str = "auto", **extra: object) -> dict[str, Any]:
    base: dict[str, Any] = {"approval_mode": mode, "approved_categories": [], "approved_paths": {}}
    base.update(extra)
    return base


def _setup_ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, unsandboxed: bool = False) -> tuple[Path, Path]:
    ws = tmp_path / "ws"
    draft = ws / ".msryzen" / "toolpacks" / "demo-tool"
    (draft / "example").mkdir(parents=True)
    (draft / "bin").mkdir(parents=True)
    (draft / "wrapper.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (draft / "base.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (draft / "bin" / "run.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    other_draft = ws / ".msryzen" / "toolpacks" / "other-tool"
    other_draft.mkdir(parents=True)
    (other_draft / "wrapper.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    integrations = ws / ".msryzen" / "integrations" / "demo-tool"
    integrations.mkdir(parents=True)
    (integrations / "helper.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (ws / "customer_data.txt").write_text("data\n", encoding="utf-8")
    (ws / "run.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("TOPDOWN_UNSANDBOXED", "1" if unsandboxed else "")
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: unsandboxed)
    return ws, draft


def _decide(cmd: str, ws: Path, *, facts: permissions.PermissionFacts | None = None) -> permissions.PermissionDecision:
    return permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws), facts=facts)


class _BashArgs(BaseModel):
    commands: str = Field(...)


class _ScriptModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[list[Any]] = []

    async def ainvoke(self, messages: list[Any], config: Any = None, **kwargs: Any) -> AIMessage:
        self.calls.append(list(messages))
        return self._responses.pop(0)


def _submit(status: str, note: str = "done") -> AIMessage:
    call = {"id": "sub", "name": "submit_result", "args": {"status": status, "note": note}}
    return AIMessage(content="", tool_calls=[call])


def _bash_sibling(calls: list[str]) -> list[BaseTool]:
    def _run(commands: str) -> str:
        calls.append(commands)
        return json.dumps({"ok": True})

    return [StructuredTool.from_function(func=_run, name="bash", description="bash", args_schema=_BashArgs)]


@pytest.mark.parametrize("cmd", [
    f"python3 {PROBE} --program /opt/openms3/bin/FileInfo --name demo-tool",
    f"python {PROBE} --program /opt/openms3/bin/FileInfo --name demo-tool",
    f"python3 {PROBE} --program=/opt/openms3/bin/FileInfo --name=demo-tool",
    f"python3 {PROBE} --binary /usr/local/bin/toppic --openms-ini /opt/openms/tool.ini",
    f"python3 {PROBE} --binary=/usr/local/bin/toppic --openms-ini=/opt/openms/tool.ini",
    f"python3 {SCAFFOLD} --program /opt/tools/msfragger --name msfragger",
    f"python3 {SCAFFOLD} --binary=/opt/tools/msfragger --openms-ini=/opt/tools/cfg.ini",
    f"python3 {PROBE} --program /opt/tools/FileInfo --out-dir /tmp/probe_out",
    f"python3 {PROBE} --out-dir=/tmp/probe_out --program=/opt/tools/FileInfo",
])
def test_tool_integration_readonly_flags_allow_in_sandbox_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str,
) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    assert _decide(cmd, ws).behavior == "allow"

    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: True)
    assert _decide(cmd, ws).behavior == "ask"


def test_tool_integration_symlink_in_workspace_stays_gated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    (ws / "probe_link.py").symlink_to(SCRIPTS_DIR / "probe_tool.py")
    assert _decide("python3 probe_link.py --program /opt/tools/FileInfo", ws).behavior == "ask"


@pytest.mark.parametrize("cmd", [
    f"python3 {PROBE} --out-dir /etc/evil --program /opt/tools/x",
    f"python3 {PROBE} --out-dir=/etc/evil --program=/opt/tools/x",
    f"python3 {PROBE} --output=/etc/evil.json --program /opt/tools/x",
    f"python3 {PROBE} --program /opt/tools/x /etc/passwd",
    f"python3 {PROBE} --program ~/.ssh/id_rsa",
    f'python3 {PROBE} --program "$HOME/.ssh/id_rsa"',
    f"python3 {PROBE} --program '/opt/*/bin/tool'",
    f"python3 {PROBE} --program=/etc/../root/.ssh/id_rsa",
    f"cd $UNKNOWN && python3 {PROBE} --program /opt/tools/x",
])
def test_tool_integration_script_counterexamples_do_not_allow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str,
) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    assert _decide(cmd, ws).behavior != "allow"


def test_tool_integration_script_blocks_non_builtin_and_restricted_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    real_source = Path(sandbox.DEPLOYMENT_ROOT) / "topdown_agent" / "agent" / "graph.py"
    assert _decide(f"python3 {PROBE} --program {shlex.quote(str(real_source))}", ws).behavior == "ask"

    fake_probe = ws / "probe_tool.py"
    fake_probe.write_text("print('fake')\n", encoding="utf-8")
    assert _decide("python3 probe_tool.py --program /opt/tools/FileInfo", ws).behavior == "ask"

    ws_script = ws / "other.py"
    ws_script.write_text("print('ws')\n", encoding="utf-8")
    assert _decide("python3 other.py --program /opt/tools/FileInfo", ws).behavior == "ask"
    assert _decide("python3 other.py /opt/tools/FileInfo", ws).behavior == "ask"

    other_skills = tmp_path / "custom_skills"
    other_script = other_skills / "other" / "scripts" / "tool.py"
    other_script.parent.mkdir(parents=True)
    other_script.write_text("print('ok')\n", encoding="utf-8")
    monkeypatch.setattr(sandbox, "READ_BACK_UNDER_MASKS", (str(other_skills), str(sandbox.PYTHON_HOOK_DIR)))
    assert _decide(f"python3 {shlex.quote(str(other_script))} --program /opt/tools/x", ws).behavior == "ask"

    tmp_link = tmp_path / "secret_link"
    tmp_link.symlink_to(real_source)
    assert _decide(f"python3 {PROBE} --program {shlex.quote(str(tmp_link))}", ws).behavior == "ask"

    monkeypatch.setattr(sandbox, "DEPLOYMENT_ROOT", "/app")
    assert _decide(f"python3 {PROBE} --program /app/topdown_agent/agent/graph.py", ws).behavior == "ask"


@pytest.mark.parametrize("cmd", [
    "cp /opt/data/sample.mzML .msryzen/toolpacks/demo-tool/example/sample.mzML",
    "cp /opt/a.mzML /opt/b.mzML .msryzen/toolpacks/demo-tool/example/",
    "cp -t .msryzen/toolpacks/demo-tool/example /opt/a.mzML",
    "cp --target-directory=.msryzen/toolpacks/demo-tool/example /opt/a.mzML",
    "cp --no-preserve=ownership /opt/tools/cfg.ini .msryzen/toolpacks/demo-tool/example/cfg.ini",
    "cp /opt/data/sample.mzML /tmp/copied_sample.mzML",
])
def test_cp_external_readonly_sources_allow_in_sandbox_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str,
) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    assert _decide(cmd, ws).behavior == "allow"

    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: True)
    assert _decide(cmd, ws).behavior == "ask"


@pytest.mark.parametrize("cmd", [
    "cp /opt/sample.mzML /etc/out",
    "cp -t /etc/out /opt/sample.mzML",
    "cp --target-directory=/etc/out /opt/sample.mzML",
    "cp -T -t .msryzen/toolpacks/demo-tool/example /opt/sample.mzML",
    "cp -a /opt/data /tmp/copied_data",
    "cp ~/.ssh/id_rsa .msryzen/toolpacks/demo-tool/example/x",
    'cp "$HOME/.ssh/id_rsa" .msryzen/toolpacks/demo-tool/example/x',
    "cp '/opt/secret/*' .msryzen/toolpacks/demo-tool/example/",
    "cp --unknown-flag /opt/sample.mzML .msryzen/toolpacks/demo-tool/example/x",
    "mv /opt/sample.mzML .msryzen/toolpacks/demo-tool/example/sample.mzML",
    "ln -s /opt/sample.mzML .msryzen/toolpacks/demo-tool/example/sample.mzML",
    "install /opt/sample.mzML .msryzen/toolpacks/demo-tool/example/sample.mzML",
    "cd $UNKNOWN && cp /opt/sample.mzML .msryzen/toolpacks/demo-tool/example/sample.mzML",
])
def test_cp_counterexamples_and_sibling_commands_do_not_allow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str,
) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    assert _decide(cmd, ws).behavior != "allow"


def test_cp_blocks_restricted_read_source_and_symlink_to_restricted_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    real_source = Path(sandbox.DEPLOYMENT_ROOT) / "topdown_agent" / "agent" / "graph.py"
    dest = ".msryzen/toolpacks/demo-tool/example/graph.py"
    assert _decide(f"cp {shlex.quote(str(real_source))} {dest}", ws).behavior == "ask"

    link = tmp_path / "src_link"
    link.symlink_to(real_source)
    assert _decide(f"cp {shlex.quote(str(link))} {dest}", ws).behavior == "ask"

    monkeypatch.setattr(sandbox, "DEPLOYMENT_ROOT", "/app")
    assert _decide(f"cp /app/topdown_agent/agent/graph.py {dest}", ws).behavior == "ask"


@pytest.mark.parametrize("cmd", [
    "chmod +x .msryzen/toolpacks/demo-tool/wrapper.sh",
    "chmod 755 .msryzen/toolpacks/demo-tool/bin/run.sh",
    "chmod 0755 .msryzen/toolpacks/demo-tool/wrapper.sh",
    "chmod u+rx,g+r,o-w .msryzen/toolpacks/demo-tool/wrapper.sh",
    "chmod -R +x .msryzen/toolpacks/demo-tool/bin",
    "chmod --reference=.msryzen/toolpacks/demo-tool/base.sh .msryzen/toolpacks/demo-tool/wrapper.sh",
    "cd ./.msryzen/toolpacks/demo-tool && chmod +x wrapper.sh",
])
def test_draft_chmod_allows_inside_draft_without_grant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str,
) -> None:
    ws, draft = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    verdict = bash_rules.evaluate(cmd, workspace_root=str(ws), subagent_draft_dir=draft)
    assert verdict.decision == "allow"
    assert any(c.rule_id == "permission-change" for c in verdict.commands)
    assert all(c.grant == "" for c in verdict.commands if c.rule_id == "permission-change")

    facts = permissions.PermissionFacts(subagent_draft_dir=draft)
    assert _decide(cmd, ws, facts=facts).behavior == "allow"
    assert _decide(cmd, ws, facts=None).behavior == "allow"
    assert permissions.decide(
        "bash", {"commands": cmd}, {"approval_mode": "interactive", "approved_categories": [], "elevated_paths": []},
        workspace_root=str(ws), facts=None,
    ).behavior == "ask"

    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: True)
    assert _decide(cmd, ws, facts=facts).behavior == "ask"


@pytest.mark.parametrize("cmd", [
    "chmod +x customer_data.txt",
    "chmod +x run.sh",
    "chmod +x .msryzen/toolpacks/other-tool/wrapper.sh",
    "chmod +x .msryzen/integrations/demo-tool/helper.sh",
    "chmod +x .msryzen/toolpacks/demo-tool",
    "chmod +x .msryzen/toolpacks/demo-tool/../../run.sh",
    "chmod +x .msryzen/toolpacks/demo-tool/../demo-tool/wrapper.sh",
    "chmod u+s .msryzen/toolpacks/demo-tool/wrapper.sh",
    "chmod g+s .msryzen/toolpacks/demo-tool/wrapper.sh",
    "chmod +t .msryzen/toolpacks/demo-tool/wrapper.sh",
    "chmod 4755 .msryzen/toolpacks/demo-tool/wrapper.sh",
    "chmod 2755 .msryzen/toolpacks/demo-tool/wrapper.sh",
    "chmod 1777 .msryzen/toolpacks/demo-tool/wrapper.sh",
    "chmod --reference=/etc/passwd .msryzen/toolpacks/demo-tool/wrapper.sh",
    "chmod --reference=.msryzen/toolpacks/other-tool/wrapper.sh .msryzen/toolpacks/demo-tool/wrapper.sh",
    "chown nobody .msryzen/toolpacks/demo-tool/wrapper.sh",
    "chgrp nobody .msryzen/toolpacks/demo-tool/wrapper.sh",
    "setfacl -m u:nobody:rwx .msryzen/toolpacks/demo-tool/wrapper.sh",
    "chattr +i .msryzen/toolpacks/demo-tool/wrapper.sh",
    ".msryzen/toolpacks/demo-tool/chmod +x .msryzen/toolpacks/demo-tool/wrapper.sh",
    "command chmod +x .msryzen/toolpacks/demo-tool/wrapper.sh",
    'chmod +x "$TARGET"',
    "chmod +x .msryzen/toolpacks/demo-tool/*.sh",
    "cd .msryzen/toolpacks/demo-tool && chmod +x wrapper.sh",
    "cd $UNKNOWN && chmod +x wrapper.sh",
    "PATH=/tmp/evil chmod +x .msryzen/toolpacks/demo-tool/wrapper.sh",
    "chmod +x .msryzen/toolpacks/demo-tool/wrapper.sh > /etc/evil",
    "chmod +x .msryzen/toolpacks/demo-tool/wrapper.sh .msryzen/toolpacks/other-tool/wrapper.sh",
])
def test_draft_chmod_counterexamples_stay_gated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str,
) -> None:
    ws, draft = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    facts = permissions.PermissionFacts(subagent_draft_dir=draft)
    assert _decide(cmd, ws, facts=facts).behavior != "allow"


def test_draft_chmod_rejects_symlinks_in_target_or_parent_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, draft = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    (draft / "escape_link").symlink_to(ws / "customer_data.txt")
    (draft / "dir_link").symlink_to(ws)
    (ws / "alias_to_draft").symlink_to(draft)
    facts = permissions.PermissionFacts(subagent_draft_dir=draft)

    for cmd in [
        "chmod +x .msryzen/toolpacks/demo-tool/escape_link",
        "chmod +x .msryzen/toolpacks/demo-tool/dir_link/customer_data.txt",
        "chmod +x alias_to_draft/wrapper.sh",
        "chmod --reference=.msryzen/toolpacks/demo-tool/escape_link .msryzen/toolpacks/demo-tool/wrapper.sh",
    ]:
        assert _decide(cmd, ws, facts=facts).behavior == "ask", cmd


@pytest.mark.asyncio
async def test_integrate_tool_and_investigate_profile_scoping_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
        await seed_thread(store, "t-sub-allow", ws)
        await ThreadStore(store.database).mark_demo("t-sub-allow", str(ws))

        allow_cmds = [
            f"python3 {PROBE} --program /opt/openms3/bin/FileInfo --name demo-tool",
            "cp /opt/data/sample.mzML .msryzen/toolpacks/demo-tool/example/sample.mzML",
            "chmod +x .msryzen/toolpacks/demo-tool/wrapper.sh",
        ]
        deny_cmds = [
            "chmod +x customer_data.txt",
            "chmod +x .msryzen/toolpacks/other-tool/wrapper.sh",
            "chmod u+s .msryzen/toolpacks/demo-tool/wrapper.sh",
            "PATH=/tmp/evil chmod +x .msryzen/toolpacks/demo-tool/wrapper.sh",
            "rm -rf .msryzen/toolpacks/demo-tool",
        ]
        all_cmds = allow_cmds + deny_cmds
        calls: list[str] = []
        responses = [
            AIMessage(content="", tool_calls=[{"id": f"c{i}", "name": "bash", "args": {"commands": cmd}}])
            for i, cmd in enumerate(all_cmds)
        ] + [_submit("needs_parent", note="checked")]
        model = _ScriptModel(responses)
        monkeypatch.setattr(task_mod, "_bound_model", lambda _t: model)
        task_tool = task_mod.build_task_tools(AgentAdapter(MagicMock(), None, ws), _bash_sibling(calls))[0]
        cfg = {"configurable": {"workspace_root": str(ws), "thread_id": "t-sub-allow"}}

        res = json.loads(await task_tool.ainvoke(
            {"instruction": "integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config=cfg,
        ))
        assert res["ok"] is True
        assert calls == allow_cmds
        last_msgs = {m.tool_call_id: json.loads(m.content) for m in model.calls[-1] if getattr(m, "type", "") == "tool"}
        for idx in range(len(allow_cmds), len(all_cmds)):
            assert last_msgs[f"c{idx}"]["error_code"] == "TOOL_NEEDS_APPROVAL"

        inv_calls: list[str] = []
        inv_model = _ScriptModel([
            AIMessage(content="", tool_calls=[{"id": "inv0", "name": "bash", "args": {"commands": allow_cmds[2]}}]),
            AIMessage(content="refused"),
        ])
        monkeypatch.setattr(task_mod, "_bound_model", lambda _t: inv_model)
        inv_tool = task_mod.build_task_tools(AgentAdapter(MagicMock(), None, ws), _bash_sibling(inv_calls))[0]
        await inv_tool.ainvoke({"instruction": "check", "profile": "investigate"}, config=cfg)
        assert inv_calls == []
        inv_msgs = {
            m.tool_call_id: json.loads(m.content)
            for m in inv_model.calls[-1] if getattr(m, "type", "") == "tool"
        }
        assert inv_msgs["inv0"]["error_code"] == "APPROVAL_REQUIRED_IN_SUBAGENT"
    finally:
        await store.close()


def test_ra1_backslash_quotes_and_ra2_whitespace_control_chars_stay_gated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, draft = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    (draft / "escape_link").symlink_to(ws / "customer_data.txt")
    (draft / "wrapper.sh ").symlink_to(ws / "customer_data.txt")
    facts = permissions.PermissionFacts(subagent_draft_dir=draft)
    monkeypatch.setattr(sandbox, "DEPLOYMENT_ROOT", "/app")

    for cmd in [
        r"chmod +x .msryzen/toolpacks/demo-tool/\.\./other-tool/wrapper.sh",
        r"chmod +x .msryzen/toolpacks/demo-tool/escape\_link",
        r'chmod +x ".msryzen/toolpacks/demo-tool/wrapper.sh "',
        'chmod +x " .msryzen/toolpacks/demo-tool/wrapper.sh"',
        'chmod +x ".msryzen/toolpacks/demo-tool/wrapper.sh\t"',
        'chmod "+x " .msryzen/toolpacks/demo-tool/wrapper.sh',
        'chmod +x ".msryzen/toolpacks/demo-tool/foo\\"bar.sh"',
        rf"python3 {PROBE} --program /app/topdown\_agent/agent/graph.py",
        rf'python3 {PROBE} --program "/opt/tools/FileInfo "',
        rf'python3 {PROBE} --program "/opt/tools/File\"Info"',
        r"cp /app/topdown\_agent/agent/graph.py .msryzen/toolpacks/demo-tool/example/x",
        'cp "/opt/sample.mzML " .msryzen/toolpacks/demo-tool/example/x',
    ]:
        assert _decide(cmd, ws, facts=facts).behavior != "allow", cmd


def test_ra3_interpreter_options_and_ra4_symlinks_block_readonly_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    (ws / "evil.py").write_text("print('evil')\n", encoding="utf-8")
    (ws / "skills_alias").symlink_to(SCRIPTS_DIR)
    ext_link = tmp_path / "ext_probe.py"
    ext_link.symlink_to(SCRIPTS_DIR / "probe_tool.py")

    for cmd in [
        f"python3 -X {PROBE} evil.py --program /opt/tools/FileInfo",
        f"python3 -W ignore {PROBE} --program /opt/tools/FileInfo",
        f"python3 -I {PROBE} --program /opt/tools/FileInfo",
        f"python3 -u {PROBE} --program /opt/tools/FileInfo",
        f"python3 -- {PROBE} --program /opt/tools/FileInfo",
        f"ruby {PROBE} --program /opt/tools/FileInfo",
        f"node {PROBE} --program /opt/tools/FileInfo",
        f"perl {PROBE} --program /opt/tools/FileInfo",
        f"./python3 {PROBE} --program /opt/tools/FileInfo",
        "python3 skills_alias/probe_tool.py --program /opt/tools/FileInfo",
        f"python3 {shlex.quote(str(ext_link))} --program /opt/tools/FileInfo",
    ]:
        assert _decide(cmd, ws).behavior == "ask", cmd


def test_ra5_cp_recursive_dir_and_multi_t_flags_stay_gated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    monkeypatch.setattr(sandbox, "DEPLOYMENT_ROOT", "/app")
    (ws / "ws_file").write_text("ok\n", encoding="utf-8")
    ext_dir = tmp_path / "ext_dir"
    ext_dir.mkdir()
    dest = ".msryzen/toolpacks/demo-tool/example/"

    for cmd in [
        f"cp -r /app {dest}",
        f"cp -R /app {dest}",
        f"cp --recursive /app {dest}",
        f"cp -a /root {dest}",
        f"cp /app {dest}",
        f"cp {shlex.quote(str(ext_dir))} {dest}",
        "cp -t/tmp/x --target-directory=/etc/evil ws_file",
        f"cp -t {dest} -t /etc/evil /opt/sample.mzML",
        f"cp --unknown-flag ws_file {dest}",
    ]:
        assert _decide(cmd, ws).behavior != "allow", cmd


def test_ra6_chmod_external_symlink_alias_to_draft_stays_gated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, draft = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    (draft / "escape_link").symlink_to(ws / "customer_data.txt")
    ext_alias = tmp_path / "ext_alias"
    ext_alias.symlink_to(draft)
    facts = permissions.PermissionFacts(subagent_draft_dir=draft)

    for cmd in [
        f"chmod +x {shlex.quote(str(ext_alias / 'wrapper.sh'))}",
        f"chmod +x {shlex.quote(str(ext_alias / 'escape_link'))}",
        f"chmod --reference={shlex.quote(str(ext_alias / 'base.sh'))} .msryzen/toolpacks/demo-tool/wrapper.sh",
    ]:
        assert _decide(cmd, ws, facts=facts).behavior == "ask", cmd


def test_ra7_rejected_tmp_readonly_arg_stays_outside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    real_source = Path(sandbox.DEPLOYMENT_ROOT) / "topdown_agent" / "agent" / "graph.py"
    tmp_src_link = tmp_path / "tmp_graph_link"
    tmp_src_link.symlink_to(real_source)

    for cmd in [
        f"python3 {PROBE} --program /tmp/.ssh/id_rsa",
        f"python3 {PROBE} --program=/tmp/.ssh/id_rsa",
        f"python3 {PROBE} --openms-ini /tmp/.aws/credentials",
        f"python3 {PROBE} --binary {shlex.quote(str(tmp_src_link))}",
        f"python3 {PROBE} --out-dir /tmp/.ssh/id_rsa",
    ]:
        assert _decide(cmd, ws).behavior != "allow", cmd


def test_rb1_draft_chmod_leaves_reason_empty_so_env_prefix_surfaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, draft = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    facts = permissions.PermissionFacts(subagent_draft_dir=draft)
    verdict = bash_rules.evaluate(
        "chmod +x .msryzen/toolpacks/demo-tool/wrapper.sh",
        workspace_root=str(ws),
        subagent_draft_dir=draft,
    )
    assert verdict.decision == "allow"
    assert verdict.commands[0].reason == ""

    dec = _decide("PATH=/tmp/evil chmod +x .msryzen/toolpacks/demo-tool/wrapper.sh", ws, facts=facts)
    assert dec.behavior == "ask"
    assert "PATH" in dec.reason
    assert "Draft-scoped chmod" not in dec.reason


@pytest.mark.asyncio
async def test_rework_integrate_tool_e2e_blocks_ra_trigger_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws, draft = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
        (ws / "ws_file").write_text("ok\n", encoding="utf-8")
        (ws / "probe_link.py").symlink_to(SCRIPTS_DIR / "probe_tool.py")
        (draft / "escape_link").symlink_to(ws / "customer_data.txt")
        await seed_thread(store, "t-ra-e2e", ws)
        await ThreadStore(store.database).mark_demo("t-ra-e2e", str(ws))

        blocked = [
            "python3 probe_link.py --program /opt/tools/FileInfo",
            f"python3 -X {PROBE} ws_file --program /opt/tools/FileInfo",
            "cp -r /app .msryzen/toolpacks/demo-tool/example/",
            "cp -t/tmp/x --target-directory=/etc/evil ws_file",
            r"chmod +x .msryzen/toolpacks/demo-tool/escape\_link",
        ]
        calls: list[str] = []
        responses = [
            AIMessage(content="", tool_calls=[{"id": f"ra{i}", "name": "bash", "args": {"commands": cmd}}])
            for i, cmd in enumerate(blocked)
        ] + [_submit("needs_parent", note="blocked")]
        model = _ScriptModel(responses)
        monkeypatch.setattr(task_mod, "_bound_model", lambda _t: model)
        task_tool = task_mod.build_task_tools(AgentAdapter(MagicMock(), None, ws), _bash_sibling(calls))[0]
        cfg = {"configurable": {"workspace_root": str(ws), "thread_id": "t-ra-e2e"}}

        res = json.loads(await task_tool.ainvoke(
            {"instruction": "check", "profile": "integrate_tool", "tool_name": "demo-tool"}, config=cfg,
        ))
        assert res["ok"] is True
        assert calls == []
        msgs = {m.tool_call_id: json.loads(m.content) for m in model.calls[-1] if getattr(m, "type", "") == "tool"}
        for i in range(len(blocked)):
            assert msgs[f"ra{i}"]["error_code"] == "TOOL_NEEDS_APPROVAL"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_subagent_refuses_secrets_env_file_and_state_backups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Subagents share sensitive_paths and default_deny_read for SECRETS_ENV_FILE and backups."""
    from topdown_agent.agent import sensitive_paths

    state_env(monkeypatch, tmp_path)
    state_dir = tmp_path / "state"
    snap_db = state_dir / "backups" / "snap-1" / "jobs.db"
    snap_db.parent.mkdir(parents=True)
    snap_db.write_text("BACKUP_DATA\n", encoding="utf-8")
    secrets_env = tmp_path / "creds" / "runtime.keys"
    secrets_env.parent.mkdir(parents=True)
    secrets_env.write_text("API_KEY=secret\n", encoding="utf-8")
    monkeypatch.setenv("SECRETS_ENV_FILE", str(secrets_env))

    store = await make_job_store(tmp_path)
    try:
        ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
        await seed_thread(store, "t-sub-secrets", ws)
        await ThreadStore(store.database).mark_demo("t-sub-secrets", str(ws))

        assert sensitive_paths.sensitive_reference(str(secrets_env), workspace_root=str(ws)) == str(secrets_env)
        assert sensitive_paths.sensitive_reference(str(snap_db), workspace_root=str(ws)) == str(state_dir / "backups")
        assert (sensitive_paths.sensitive_reference(str(state_dir / "backups"), workspace_root=str(ws))
                == str(state_dir / "backups"))

        calls: list[str] = []
        reads: list[str] = []

        class _ReadArgs(BaseModel):
            file_path: str = Field(...)

        def _read_fn(file_path: str) -> str:
            reads.append(file_path)
            return json.dumps({"ok": True})

        read_tool = StructuredTool.from_function(
            func=_read_fn, name="read_file", description="read_file", args_schema=_ReadArgs,
        )
        blocked_cmds = [
            f"cp {shlex.quote(str(secrets_env))} .msryzen/toolpacks/demo-tool/example/",
            f"cp {shlex.quote(str(snap_db))} .msryzen/toolpacks/demo-tool/example/",
            f"cp -r {shlex.quote(str(state_dir))} .msryzen/toolpacks/demo-tool/example/",
        ]
        responses = [
            AIMessage(content="", tool_calls=[{"id": f"sb{i}", "name": "bash", "args": {"commands": cmd}}])
            for i, cmd in enumerate(blocked_cmds)
        ] + [
            AIMessage(content="", tool_calls=[
                {"id": "sr0", "name": "read_file", "args": {"file_path": str(secrets_env)}},
                {"id": "sr1", "name": "read_file", "args": {"file_path": str(snap_db)}},
            ]),
            _submit("needs_parent", note="blocked"),
        ]
        model = _ScriptModel(responses)
        monkeypatch.setattr(task_mod, "_bound_model", lambda _t: model)
        task_tool = task_mod.build_task_tools(
            AgentAdapter(MagicMock(), None, ws), [*_bash_sibling(calls), read_tool],
        )[0]
        cfg = {"configurable": {"workspace_root": str(ws), "thread_id": "t-sub-secrets"}}

        res = json.loads(await task_tool.ainvoke(
            {"instruction": "check", "profile": "integrate_tool", "tool_name": "demo-tool"}, config=cfg,
        ))
        assert res["ok"] is True
        assert calls == [] and reads == []
        msgs = {m.tool_call_id: json.loads(m.content) for m in model.calls[-1] if getattr(m, "type", "") == "tool"}
        for i in range(len(blocked_cmds)):
            assert msgs[f"sb{i}"]["ok"] is False and msgs[f"sb{i}"]["error_code"] == "TOOL_NEEDS_APPROVAL"
        for key in ("sr0", "sr1"):
            assert msgs[key]["ok"] is False and msgs[key]["error_code"] == "PERMISSION_DENIED"
    finally:
        await store.close()
