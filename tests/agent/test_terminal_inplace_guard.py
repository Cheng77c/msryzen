"""Tests for terminal.write gating, CLI in-place rules, and interpreter customer-file notices."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from pydantic import ValidationError

from tests.agent import test_continuation_review_a2 as _cr
from tests.agent.test_continuation_review_a2 import ScriptedModel, call, decision, state
from tests.helpers.request_scope import compile_test_graph
from tests.helpers.state import state_env
from topdown_agent.agent import bash_rules, bash_targets, goal, inplace_guard, permissions, tool_result_storage
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools import bash_ops, find_tools, python_kernel, terminal
from topdown_agent.service import bounded_walk, kernel_host
from topdown_agent.workspace import Workspace
from topdown_agent.workspace.ledger import record_write

globals()["setup_graph"] = _cr.setup_graph

_HAS_PARSER = bash_rules._parser_available()
_NEEDS_PARSER = pytest.mark.skipif(not _HAS_PARSER, reason="requires tree_sitter and tree_sitter_bash")
_NEEDS_BWRAP = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")


def _auto_state(*grants: str) -> dict:
    return {"approval_mode": "auto", "approved_categories": list(grants), "elevated_paths": []}


def _make_bash_tool(ws_root: Path):
    adapter = SimpleNamespace(
        _workspace_root=str(ws_root),
        get_workspace_for_thread=AsyncMock(return_value=Workspace(str(ws_root))),
    )
    return bash_ops.build_bash_tools(adapter)[0]


def _make_kernel_tool(ws_root: Path, monkeypatch: pytest.MonkeyPatch):
    ws = Workspace(workspace_root=str(ws_root))

    async def _resolve(_adapter, _config):
        return ws

    monkeypatch.setattr(python_kernel, "_resolve_workspace", _resolve)
    return python_kernel.build_python_kernel_tools(MagicMock())[0]


@pytest.fixture(autouse=True)
async def _cleanup_runtimes():
    yield
    await kernel_host.shutdown_all()
    await terminal.shutdown_all()


@_NEEDS_PARSER
def test_terminal_write_sandbox_auto_gates_commands_and_allows_blank(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    monkeypatch.setattr(goal, "is_demo", lambda _tid: False)
    (tmp_path / "existing.tsv").write_text("col\n1\n", encoding="utf-8")
    ws = str(tmp_path)

    open_dec = permissions.decide(
        "terminal", {"action": "open", "command": "bash"}, _auto_state(), workspace_root=ws, thread_id="t1",
    )
    assert open_dec.behavior == "allow"

    rm_dec = permissions.decide(
        "terminal", {"action": "write", "session_id": "s1", "text": "rm a.txt"},
        _auto_state("op:terminal.write"), workspace_root=ws, thread_id="t1",
    )
    assert rm_dec.behavior == "ask" and rm_dec.code == "bash_command"
    assert "rm" in (rm_dec.code_args or {}).get("rules", [])

    ow_dec = permissions.decide(
        "terminal", {"action": "write", "session_id": "s1", "text": "echo x > existing.tsv"},
        _auto_state("op:terminal.write"), workspace_root=ws, thread_id="t1",
    )
    assert ow_dec.behavior == "ask" and ow_dec.code == "bash_overwrite"
    assert (ow_dec.code_args or {}).get("path") == "existing.tsv"

    deny_dec = permissions.decide(
        "terminal", {"action": "write", "session_id": "s1", "text": "sudo ls"},
        _auto_state(), workspace_root=ws, thread_id="t1",
    )
    assert deny_dec.behavior == "deny"

    for safe_text in ("\n", "", "   ", "ls", "ls\n"):
        dec = permissions.decide(
            "terminal", {"action": "write", "session_id": "s1", "text": safe_text},
            _auto_state(), workspace_root=ws, thread_id="t1",
        )
        assert dec.behavior == "allow", (safe_text, dec)

    for bad_text in (None, 123):
        dec = permissions.decide(
            "terminal", {"action": "write", "session_id": "s1", "text": bad_text},
            _auto_state(), workspace_root=ws, thread_id="t1",
        )
        assert dec.behavior == "allow", (bad_text, dec)


@pytest.mark.asyncio
async def test_terminal_write_invalid_text_and_desktop_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    monkeypatch.setattr(goal, "is_demo", lambda _tid: False)
    ws = Workspace(str(tmp_path))
    monkeypatch.setattr(terminal, "_resolve_workspace", AsyncMock(return_value=ws))
    session = SimpleNamespace(session_id="s1", running=True, master_fd=-1, last_used=0.0, buffer=MagicMock())
    monkeypatch.setitem(terminal._sessions, "t1", {"s1": session})
    tool = terminal.build_terminal_tools(MagicMock())[0]

    none_out = await tool.ainvoke({"action": "write", "session_id": "s1"}, {"configurable": {"thread_id": "t1"}})
    assert json.loads(none_out)["error_code"] == "INVALID_ARGUMENT"

    with pytest.raises(ValidationError):
        await tool.ainvoke(
            {"action": "write", "session_id": "s1", "text": 123},
            {"configurable": {"thread_id": "t1"}},
        )

    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: True)
    desk_out = await tool.ainvoke(
        {"action": "write", "session_id": "s1", "text": "ls"},
        {"configurable": {"thread_id": "t1"}},
    )
    assert json.loads(desk_out)["error_code"] == "TOOL_DISABLED"


def test_terminal_write_demo_stays_manual_every_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    monkeypatch.setattr(goal, "is_demo", lambda _tid: True)
    for text in ("\n", "ls", "rm a.txt"):
        args = {"action": "write", "session_id": "s1", "text": text}
        dec = permissions.decide("terminal", args, _auto_state(), workspace_root=str(tmp_path), thread_id="demo-1")
        assert (dec.behavior, dec.code, dec.category) == ("ask", "every_call", None)
        assert goal.review_ask("demo-1", dec.code, unsandboxed=False, tool="terminal", args=args) is None


@_NEEDS_PARSER
@pytest.mark.parametrize("cmd", [
    "perl -pi -e 's/a/b/' existing.fasta",
    "perl -i -e 's/a/b/' existing.fasta",
    "perl -i.bak -pe 's/a/b/' existing.fasta",
    "ruby -pi -e 'gsub(/a/, \"b\")' existing.fasta",
    "ruby -i -e 'gsub(/a/, \"b\")' existing.fasta",
    "gawk -i inplace '{print $1}' existing.fasta",
    "gawk -iinplace '{print $1}' existing.fasta",
    "awk -i inplace '{print $1}' existing.fasta",
])
def test_cli_inplace_commands_ask_and_trigger_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str):
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    monkeypatch.setattr(goal, "is_demo", lambda _tid: False)
    target = tmp_path / "existing.fasta"
    target.write_text(">seq1\nAAAA\n", encoding="utf-8")
    ws = str(tmp_path)

    verdict = bash_rules.evaluate(cmd, workspace_root=ws)
    assert verdict.decision == "ask" and verdict.read_only is False
    assert permissions.is_read_only("bash", {"commands": cmd}) is False

    calls = (("bash", {"commands": cmd}), ("terminal", {"action": "write", "session_id": "s1", "text": cmd}))
    for tool_name, args in calls:
        dec = permissions.decide(tool_name, args, _auto_state(), workspace_root=ws, thread_id="t-ow")
        assert (dec.behavior, dec.code) == ("ask", "bash_overwrite"), (tool_name, cmd, dec)
        assert (dec.code_args or {}).get("path") == "existing.fasta"

    record_write(tmp_path, "t-led", target, "write_file")
    inter_st = {"approval_mode": "interactive", "approved_categories": [], "elevated_paths": []}
    for tool_name, args in calls:
        dec = permissions.decide(tool_name, args, _auto_state(), workspace_root=ws, thread_id="t-led")
        assert dec.behavior == "allow"
        inter = permissions.decide(tool_name, args, inter_st, workspace_root=ws, thread_id="t-led")
        assert (inter.behavior, inter.code) == ("ask", "bash_command"), (tool_name, cmd, inter)


@_NEEDS_PARSER
@pytest.mark.parametrize("cmd", [
    "perl -pi -e 's/a/b/' /etc/passwd",
    "ruby -pi -e 'gsub(/a/, \"b\")' /etc/passwd",
    "gawk -i inplace '{print $1}' /etc/passwd",
])
def test_cli_inplace_outside_workspace_denies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str):
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    monkeypatch.setattr(goal, "is_demo", lambda _tid: False)
    for tool_name, args in (
        ("bash", {"commands": cmd}),
        ("terminal", {"action": "write", "session_id": "s1", "text": cmd}),
    ):
        assert permissions.decide(
            tool_name, args, _auto_state(), workspace_root=str(tmp_path), thread_id="t1",
        ).behavior == "deny"


@_NEEDS_PARSER
def test_non_inplace_perl_ruby_gawk_stay_allowed_and_gawk_stays_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    monkeypatch.setattr(goal, "is_demo", lambda _tid: False)
    ws = str(tmp_path)

    for cmd in ("perl -e 'print 1'", "perl -I/tmp/inc -Mstrict -e 'print 1'", "perl script.pl -i", "ruby -e 'puts 1'"):
        assert permissions.decide(
            "bash", {"commands": cmd}, _auto_state(), workspace_root=ws, thread_id="t1",
        ).behavior == "allow"
        assert permissions.decide(
            "terminal", {"action": "write", "session_id": "s1", "text": cmd},
            _auto_state(), workspace_root=ws, thread_id="t1",
        ).behavior == "allow"

    for cmd in ("gawk '{print $1}' f", "awk '{print $1}' f"):
        verdict = bash_rules.evaluate(cmd, workspace_root=ws)
        assert verdict.decision == "allow" and verdict.read_only is True
        assert permissions.is_read_only("bash", {"commands": cmd}) is True
        assert permissions.decide(
            "bash", {"commands": cmd}, _auto_state(), workspace_root=ws, thread_id="t1",
        ).behavior == "allow"
        assert permissions.decide(
            "terminal", {"action": "write", "session_id": "s1", "text": cmd},
            _auto_state(), workspace_root=ws, thread_id="t1",
        ).behavior == "allow"


@_NEEDS_PARSER
@pytest.mark.asyncio
async def test_goal_mode_declines_terminal_write_rm_and_cli_inplace_and_allows_safe(
    setup_graph, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    state_env(monkeypatch, tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "existing.tsv").write_text("k\tv\n1\t2\n", encoding="utf-8")
    await asyncio.to_thread(goal.create, "g-l2f5", "test goal")

    rm_args = {"action": "write", "session_id": "s1", "text": "rm existing.tsv"}
    rm_dec = permissions.decide("terminal", rm_args, _auto_state(), workspace_root=str(ws), thread_id="g-l2f5")
    assert rm_dec.behavior == "ask"
    assert goal.review_ask(
        "g-l2f5", rm_dec.code, unsandboxed=False, code_args=rm_dec.code_args,
        tool="terminal", args=rm_args, workspace_root=str(ws),
    ) == "decline"

    inter_st = {"approval_mode": "interactive", "approved_categories": [], "elevated_paths": []}
    for cmd, mode in (
        ("perl -pi -e 's/a/b/' existing.tsv", "auto"),
        ("perl -pi -e 's/a/b/' fresh.tsv", "interactive"),
        ("ruby -pi -e 'gsub(/a/, \"b\")' fresh.tsv", "interactive"),
        ("gawk -i inplace '{print $1}' fresh.tsv", "interactive"),
        ("sed -i 's/a/b/' fresh.tsv", "interactive"),
    ):
        st = _auto_state() if mode == "auto" else inter_st
        dec = permissions.decide("bash", {"commands": cmd}, st, workspace_root=str(ws), thread_id="g-l2f5")
        assert dec.behavior == "ask"
        assert goal.review_ask(
            "g-l2f5", dec.code, unsandboxed=False, code_args=dec.code_args,
            tool="bash", args={"commands": cmd}, workspace_root=str(ws),
        ) == "decline", cmd

    safe_dec = permissions.decide(
        "terminal", {"action": "write", "session_id": "s1", "text": "echo ok"},
        _auto_state(), workspace_root=str(ws), thread_id="g-l2f5",
    )
    assert safe_dec.behavior == "allow"

    monkeypatch.setattr(find_tools, "_search", lambda *a, **k: ([], 0))
    setup_graph.adapter.get_workspace_for_thread = AsyncMock(return_value=Workspace(str(ws)))
    read_fd, write_fd = os.pipe()
    session = SimpleNamespace(session_id="s1", running=True, master_fd=write_fd, last_used=0.0, buffer=MagicMock())
    monkeypatch.setitem(terminal._sessions, "g-l2f5", {"s1": session})
    monkeypatch.setattr(terminal, "_settle", AsyncMock())
    monkeypatch.setattr(terminal, "_render", lambda *_a: "[terminal s1]\nok")
    try:
        model = ScriptedModel(
            [
                call("terminal", rm_args, "c-rm"),
                call("bash", {"commands": "perl -pi -e 's/a/b/' existing.tsv"}, "c-perl"),
                call("terminal", {"action": "write", "session_id": "s1", "text": "echo ok"}, "c-ok"),
                AIMessage(content="Done."),
            ],
            decision("complete", remaining=[], next_step=""),
        )
        compiled = compile_test_graph(
            build_agent_graph(
                model,
                [*terminal.build_terminal_tools(setup_graph.adapter), *bash_ops.build_bash_tools(setup_graph.adapter)],
                setup_graph.adapter,
            ),
            checkpointer=MemorySaver(),
        )
        out_state = await compiled.ainvoke(state(), {"configurable": {"thread_id": "g-l2f5"}, "recursion_limit": 50})
        tmsgs = [m for m in out_state["messages"] if isinstance(m, ToolMessage)]
        assert json.loads(tmsgs[0].content)["error_code"] == "GOAL_DECLINED"
        assert json.loads(tmsgs[1].content)["error_code"] == "GOAL_DECLINED"
        assert "[terminal s1]" in str(tmsgs[2].content)
    finally:
        os.close(read_fd)
        os.close(write_fd)


@_NEEDS_BWRAP
@pytest.mark.integration
@pytest.mark.asyncio
async def test_python_kernel_and_bash_python_ignore_new_and_ledger_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    (tmp_path / "ledgered.tsv").write_text("a\tb\n1\t2\n", encoding="utf-8")
    record_write(tmp_path, "tid-led", tmp_path / "ledgered.tsv", "write_file")
    cfg = {"configurable": {"thread_id": "tid-led"}}

    ktool = _make_kernel_tool(tmp_path, monkeypatch)
    k_new = await ktool.ainvoke({"action": "exec", "code": "open('out.png', 'wb').write(b'PNG'); print('knew')"}, cfg)
    assert "knew" in k_new and "out.png" not in k_new and "Customer" not in k_new and "改写" not in k_new

    k_led = await ktool.ainvoke(
        {"action": "exec", "code": "open('ledgered.tsv', 'w').write('x\\n'); print('kled')"}, cfg,
    )
    assert "kled" in k_led and "ledgered.tsv" not in k_led and "Customer" not in k_led and "改写" not in k_led

    btool = _make_bash_tool(tmp_path)
    b_new = await btool.ainvoke({"commands": "python3 -c \"open('out2.png','wb').write(b'PNG'); print('bnew')\""}, cfg)
    assert "bnew" in b_new and "out2.png" not in b_new and "Customer" not in b_new and "改写" not in b_new
    assert tool_result_storage.final_receipt(b_new) == "[Command succeeded with exit code 0]"

    b_led = await btool.ainvoke(
        {"commands": "python3 -c \"open('ledgered.tsv','w').write('y\\n'); print('bled')\""}, cfg,
    )
    assert "bled" in b_led and "ledgered.tsv" not in b_led and "Customer" not in b_led and "改写" not in b_led
    assert tool_result_storage.final_receipt(b_led) == "[Command succeeded with exit code 0]"


@_NEEDS_BWRAP
@pytest.mark.integration
@pytest.mark.asyncio
async def test_python_kernel_and_bash_python_report_modified_and_deleted_customer_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    raw = tmp_path / "raw.tsv"
    sub = tmp_path / "sub"
    sub.mkdir()
    sub_raw = sub / "raw.tsv"
    cfg = {"configurable": {"thread_id": "tid-cust"}}

    ktool = _make_kernel_tool(tmp_path, monkeypatch)
    raw.write_text("a\tb\n1\t2\n", encoding="utf-8")
    k_mod = await ktool.ainvoke({"action": "exec", "code": "open('raw.tsv', 'w').write('changed\\n')"}, cfg)
    assert "raw.tsv" in k_mod and ("Customer" in k_mod or "改写" in k_mod)

    sub_raw.write_text("a\tb\n1\t2\n", encoding="utf-8")
    k_del = await ktool.ainvoke({"action": "exec", "code": "import os; os.unlink('sub/raw.tsv')"}, cfg)
    assert "sub/raw.tsv" in k_del and ("Customer" in k_del or "改写" in k_del or "删除" in k_del)

    btool = _make_bash_tool(tmp_path)
    raw.write_text("a\tb\n1\t2\n", encoding="utf-8")
    b_mod = await btool.ainvoke({"commands": "python3 -c \"open('raw.tsv','w').write('changed2\\n')\""}, cfg)
    assert "raw.tsv" in b_mod and ("Customer" in b_mod or "改写" in b_mod)
    assert tool_result_storage.final_receipt(b_mod) == "[Command succeeded with exit code 0]"

    raw.write_text("a\tb\n1\t2\n", encoding="utf-8")
    b_del = await btool.ainvoke({"commands": "python3 -c \"import os; os.unlink('raw.tsv')\""}, cfg)
    assert "raw.tsv" in b_del and ("Customer" in b_del or "改写" in b_del or "删除" in b_del)
    assert tool_result_storage.final_receipt(b_del) == "[Command succeeded with exit code 0]"

    if shutil.which("perl"):
        raw.write_text("a\tb\n1\t2\n", encoding="utf-8")
        p_mod = await btool.ainvoke(
            {"commands": "perl -e \"open(my \\$fh, '>', 'raw.tsv'); print \\$fh 'perl\\n';\""}, cfg,
        )
        assert "raw.tsv" in p_mod and ("Customer" in p_mod or "改写" in p_mod)
        assert tool_result_storage.final_receipt(p_mod) == "[Command succeeded with exit code 0]"


@_NEEDS_BWRAP
@pytest.mark.integration
@pytest.mark.asyncio
async def test_bash_python_timeout_and_nonzero_still_report_changed_customer_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    raw = tmp_path / "raw.tsv"
    btool = _make_bash_tool(tmp_path)
    cfg = {"configurable": {"thread_id": "tid-edge"}}

    raw.write_text("k\tv\n1\t2\n", encoding="utf-8")
    b_fail = await btool.ainvoke(
        {"commands": "python3 -c \"open('raw.tsv','w').write('x'); import sys; sys.exit(1)\""}, cfg,
    )
    assert "raw.tsv" in b_fail
    assert tool_result_storage.final_receipt(b_fail) == "[Command failed with exit code 1]"

    raw.write_text("k\tv\n1\t2\n", encoding="utf-8")
    b_to = await btool.ainvoke(
        {
            "commands": (
                "python3 -c \"import time; f=open('raw.tsv','w'); f.write('x'); f.close(); time.sleep(15)\""
            ),
            "max_runtime_s": 3,
        },
        cfg,
    )
    body = json.loads(b_to)
    assert body["error_code"] == "TIMEOUT"
    assert "raw.tsv" in body["data"]["customer_files_changed"]
    assert "raw.tsv" in body["data"]["notes"]


@_NEEDS_BWRAP
@pytest.mark.integration
@pytest.mark.asyncio
async def test_snapshot_limit_marks_incomplete_without_blocking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    for idx in range(5):
        (tmp_path / f"f{idx}.tsv").write_text(f"{idx}\n", encoding="utf-8")
    orig_limits = bounded_walk.WalkLimits
    monkeypatch.setattr(
        bounded_walk, "WalkLimits",
        lambda *a, **kw: orig_limits(max_entries=2, max_seconds=10.0) if not a and not kw else orig_limits(*a, **kw),
    )
    cfg = {"configurable": {"thread_id": "tid-lim"}}

    ktool = _make_kernel_tool(tmp_path, monkeypatch)
    k_out = await ktool.ainvoke({"action": "exec", "code": "print('still-ran')"}, cfg)
    assert "still-ran" in k_out and "检测不完整" in k_out and "incomplete" in k_out.lower()

    btool = _make_bash_tool(tmp_path)
    b_out = await btool.ainvoke({"commands": "python3 -c \"print('bash-still-ran')\""}, cfg)
    assert "bash-still-ran" in b_out and "检测不完整" in b_out and "incomplete" in b_out.lower()
    assert tool_result_storage.final_receipt(b_out) == "[Command succeeded with exit code 0]"


def test_terminal_tool_documents_line_by_line_write_limitation():
    tool = terminal.build_terminal_tools(MagicMock())[0]
    desc = tool.description.lower()
    assert "line by line" in desc and "alias" in desc and "cd" in desc


@_NEEDS_PARSER
@pytest.mark.parametrize("payload", [
    "echo \x15rm a.txt",
    "echo \x17rm a.txt",
    "ls\x7f\x7frm a.txt",
    "ls\x08\x08rm a.txt",
    "sleep 1\x03",
    "echo \x1b[A",
    "\x0c",
    "r\tm a.txt",
])
@pytest.mark.asyncio
async def test_terminal_write_control_chars_ask_no_grant_and_decline_in_goal_and_keep_demo_every_call(
    setup_graph, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: str,
):
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    state_env(monkeypatch, tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    args = {"action": "write", "session_id": "s1", "text": payload}

    monkeypatch.setattr(goal, "is_demo", lambda _tid: False)
    granted = _auto_state("op:terminal.write", "tool:bash")
    dec = permissions.decide("terminal", args, granted, workspace_root=str(ws), thread_id="t-ctl")
    assert dec.behavior == "ask" and dec.category is None

    await asyncio.to_thread(goal.create, "g-ctl", "test control chars")
    assert goal.review_ask(
        "g-ctl", dec.code, unsandboxed=False, code_args=dec.code_args,
        tool="terminal", args=args, workspace_root=str(ws),
    ) == "decline"

    monkeypatch.setattr(goal, "is_demo", lambda _tid: True)
    demo_dec = permissions.decide("terminal", args, _auto_state(), workspace_root=str(ws), thread_id="demo-ctl")
    assert (demo_dec.behavior, demo_dec.code, demo_dec.category) == ("ask", "every_call", None)


@_NEEDS_PARSER
@pytest.mark.asyncio
async def test_terminal_write_cr_treated_as_newline_and_control_declines_in_graph(
    setup_graph, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    state_env(monkeypatch, tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "existing.tsv").write_text("k\tv\n1\t2\n", encoding="utf-8")
    await asyncio.to_thread(goal.create, "g-cr", "test cr")

    for safe_cr in ("\r", "\r\n", "ls\r", "echo ok\rpwd"):
        assert permissions.decide(
            "terminal", {"action": "write", "session_id": "s1", "text": safe_cr},
            _auto_state(), workspace_root=str(ws), thread_id="g-cr",
        ).behavior == "allow"

    assert permissions.decide(
        "terminal", {"action": "write", "session_id": "s1", "text": "echo ok\rsudo ls"},
        _auto_state(), workspace_root=str(ws), thread_id="g-cr",
    ).behavior == "deny"

    cr_rm = {"action": "write", "session_id": "s1", "text": "echo ok\rrm existing.tsv"}
    cr_dec = permissions.decide("terminal", cr_rm, _auto_state(), workspace_root=str(ws), thread_id="g-cr")
    assert cr_dec.behavior == "ask" and "rm" in (cr_dec.code_args or {}).get("rules", [])
    assert goal.review_ask(
        "g-cr", cr_dec.code, unsandboxed=False, code_args=cr_dec.code_args,
        tool="terminal", args=cr_rm, workspace_root=str(ws),
    ) == "decline"

    cr_ow = permissions.decide(
        "terminal", {"action": "write", "session_id": "s1", "text": "echo ok\r\necho x > existing.tsv"},
        _auto_state(), workspace_root=str(ws), thread_id="g-cr",
    )
    assert (cr_ow.behavior, cr_ow.code) == ("ask", "bash_overwrite")

    monkeypatch.setattr(find_tools, "_search", lambda *a, **k: ([], 0))
    setup_graph.adapter.get_workspace_for_thread = AsyncMock(return_value=Workspace(str(ws)))
    model = ScriptedModel(
        [
            call("terminal", {"action": "write", "session_id": "s1", "text": "echo \x15rm x"}, "c-ctl"),
            AIMessage(content="Done."),
        ],
        decision("complete", remaining=[], next_step=""),
    )
    compiled = compile_test_graph(
        build_agent_graph(model, terminal.build_terminal_tools(setup_graph.adapter), setup_graph.adapter),
        checkpointer=MemorySaver(),
    )
    out_state = await compiled.ainvoke(state(), {"configurable": {"thread_id": "g-cr"}, "recursion_limit": 50})
    tmsgs = [m for m in out_state["messages"] if isinstance(m, ToolMessage)]
    assert json.loads(tmsgs[0].content)["error_code"] == "GOAL_DECLINED"


@_NEEDS_PARSER
@pytest.mark.parametrize("cmd,expected_rel", [
    ("gawk --include=inplace '{print $1}' existing.fasta", "existing.fasta"),
    ("gawk --include inplace '{print $1}' existing.fasta", "existing.fasta"),
    ("gawk -i inplace.awk '{print $1}' existing.fasta", "existing.fasta"),
    ("gawk -bi inplace '{print $1}' existing.fasta", "existing.fasta"),
    ("gawk -biinplace '{print $1}' existing.fasta", "existing.fasta"),
    ("gawk -i inplace -e'{print $1}' existing.fasta", "existing.fasta"),
    ("ruby -C ./dir -pi -e 'gsub(/a/, \"b\")' existing.fasta", "dir/existing.fasta"),
    ("ruby --encoding utf-8 -pi -e 'gsub(/a/, \"b\")' existing.fasta", "existing.fasta"),
    ("perl -a -F, -pi -e 's/a/b/' existing.fasta", "existing.fasta"),
    ("perl -pi -e's/a/b/' existing.fasta", "existing.fasta"),
    ("perl -i.bak -pe's/a/b/' existing.fasta", "existing.fasta"),
    ("sed -i -e's/a/b/' existing.fasta", "existing.fasta"),
])
def test_cli_inplace_flag_variants_and_glued_script_detect_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str, expected_rel: str,
):
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    monkeypatch.setattr(goal, "is_demo", lambda _tid: False)
    (tmp_path / "existing.fasta").write_text(">s1\nAAAA\n", encoding="utf-8")
    (tmp_path / "dir").mkdir()
    (tmp_path / "dir" / "existing.fasta").write_text(">s1\nAAAA\n", encoding="utf-8")
    ws = str(tmp_path)

    verdict = bash_rules.evaluate(cmd, workspace_root=ws)
    assert verdict.decision == "ask" and verdict.read_only is False
    assert permissions.is_read_only("bash", {"commands": cmd}) is False

    for tool_name, args in (
        ("bash", {"commands": cmd}),
        ("terminal", {"action": "write", "session_id": "s1", "text": cmd}),
    ):
        dec = permissions.decide(tool_name, args, _auto_state(), workspace_root=ws, thread_id="t-var")
        assert (dec.behavior, dec.code) == ("ask", "bash_overwrite"), (tool_name, cmd, dec)
        assert (dec.code_args or {}).get("path") == expected_rel


@_NEEDS_PARSER
@pytest.mark.parametrize("cmd", [
    "gawk --unknown-flag '{print $1}' existing.fasta",
    "gawk -i $MOD '{print $1}' existing.fasta",
    "perl --unknown-flag -e 'print 1' existing.fasta",
    "ruby --unknown-flag -e 'puts 1' existing.fasta",
])
def test_cli_inplace_uncertain_flags_fail_closed_ask(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str):
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    monkeypatch.setattr(goal, "is_demo", lambda _tid: False)
    (tmp_path / "existing.fasta").write_text(">s1\nAAAA\n", encoding="utf-8")
    ws = str(tmp_path)

    verdict = bash_rules.evaluate(cmd, workspace_root=ws)
    assert verdict.decision == "ask" and verdict.read_only is False
    assert bash_targets.analyze_write_targets(cmd, tmp_path).uncertain is True
    dec = permissions.decide("bash", {"commands": cmd}, _auto_state(), workspace_root=ws, thread_id="t-fc")
    assert dec.behavior == "ask"


@_NEEDS_PARSER
@pytest.mark.parametrize("cmd,expect_ro", [
    ("perl -e 'print 1' data.tsv -i", False),
    ("perl -V:incpath -e 'print 1'", False),
    ("perl -d:Simple -e 'print 1'", False),
    ("ruby -C ./dir -e 'puts 1' f", False),
    ("ruby --encoding utf-8 -e 'puts 1' f", False),
    ("gawk '{print $1}' f", True),
    ("gawk '{print $1}' f -i inplace", True),
])
def test_perl_ruby_gawk_non_inplace_flags_do_not_false_positive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str, expect_ro: bool,
):
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    monkeypatch.setattr(goal, "is_demo", lambda _tid: False)
    (tmp_path / "data.tsv").write_text("a\n1\n", encoding="utf-8")
    (tmp_path / "f").write_text("a\n", encoding="utf-8")
    (tmp_path / "dir").mkdir()
    ws = str(tmp_path)

    verdict = bash_rules.evaluate(cmd, workspace_root=ws)
    assert verdict.decision == "allow" and verdict.read_only is expect_ro
    dec = permissions.decide("bash", {"commands": cmd}, _auto_state(), workspace_root=ws, thread_id="t-ok")
    assert dec.behavior == "allow"


def test_snapshot_defaults_tightened_and_detect_timeout_marks_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    assert getattr(inplace_guard, "SNAPSHOT_MAX_ENTRIES", 20_000) <= 5_000
    assert getattr(inplace_guard, "SNAPSHOT_MAX_SECONDS", 10.0) <= 2.0
    assert getattr(inplace_guard, "DETECT_MAX_SECONDS", 10.0) <= 2.0

    (tmp_path / "a.tsv").write_text("1\n", encoding="utf-8")
    (tmp_path / "b.tsv").write_text("2\n", encoding="utf-8")
    snap = inplace_guard.snapshot_customer_files(tmp_path)

    ticks = [0]

    def _fake_monotonic() -> float:
        ticks[0] += 1
        return 0.0 if ticks[0] <= 1 else 100.0

    monkeypatch.setattr(time, "monotonic", _fake_monotonic)
    report = inplace_guard.detect_customer_changes(snap, "tid-to")
    assert report.incomplete is True
    note = inplace_guard.format_customer_change_note(report)
    assert "检测不完整" in note and "incomplete" in note.lower()


@_NEEDS_BWRAP
@pytest.mark.integration
@pytest.mark.asyncio
async def test_rscript_and_r_inline_and_session_redrawn_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    cfg = {"configurable": {"thread_id": "tid-r-redraw"}}
    raw = tmp_path / "raw.tsv"
    btool = _make_bash_tool(tmp_path)

    if shutil.which("Rscript"):
        raw.write_text("a\n1\n", encoding="utf-8")
        r_out = await btool.ainvoke(
            {"commands": "Rscript -e \"writeLines('rscript', 'raw.tsv')\""}, cfg,
        )
        assert "raw.tsv" in r_out and ("Customer" in r_out or "改写" in r_out)
    if shutil.which("R"):
        raw.write_text("a\n1\n", encoding="utf-8")
        r_bin_out = await btool.ainvoke(
            {"commands": "R --vanilla -q -e \"writeLines('rbin', 'raw.tsv')\""}, cfg,
        )
        assert "raw.tsv" in r_bin_out and ("Customer" in r_bin_out or "改写" in r_bin_out)

    ktool = _make_kernel_tool(tmp_path, monkeypatch)
    first = await ktool.ainvoke({"action": "exec", "code": "open('fig.png', 'wb').write(b'PNG1'); print('f1')"}, cfg)
    assert "f1" in first and "fig.png" not in first
    redraw = await ktool.ainvoke({"action": "exec", "code": "open('fig.png', 'wb').write(b'PNG2'); print('f2')"}, cfg)
    assert "f2" in redraw and "fig.png" not in redraw and "Customer" not in redraw and "改写" not in redraw


@_NEEDS_BWRAP
@pytest.mark.integration
@pytest.mark.asyncio
async def test_terminal_interactive_interpreter_skips_bash_rules_and_annotates_customer_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    monkeypatch.setattr(goal, "is_demo", lambda _tid: False)
    (tmp_path / "raw.tsv").write_text("a\tb\n1\t2\n", encoding="utf-8")
    ws = Workspace(str(tmp_path))
    monkeypatch.setattr(terminal, "_resolve_workspace", AsyncMock(return_value=ws))
    ttool = terminal.build_terminal_tools(MagicMock())[0]
    cfg = {"configurable": {"thread_id": "tid-py-repl"}}

    opened = await ttool.ainvoke({"action": "open", "command": "python3 -i"}, cfg)
    sid = opened.split("[terminal ", 1)[1].split(" ", 1)[0]
    for cmd, snippet in (
        ("python3 -i", "df[df['a']>1]"),
        ("sqlite3 x.db", "SELECT * FROM t WHERE a > 5;"),
        ("R", "x <- df[df$a > 1, ]"),
        ("Rscript -", "cat(1 > 0)"),
        ("ipython", "res = a > 1"),
    ):
        monkeypatch.setitem(terminal._sessions, "tid-repl-chk", {"sx": SimpleNamespace(command=cmd, running=True)})
        dec = permissions.decide(
            "terminal", {"action": "write", "session_id": "sx", "text": snippet},
            _auto_state(), workspace_root=str(tmp_path), thread_id="tid-repl-chk",
        )
        assert dec.behavior == "allow", (cmd, snippet, dec)

    bash_df = permissions.decide(
        "terminal", {"action": "write", "session_id": "sb", "text": "df[df['a']>1]"},
        _auto_state(), workspace_root=str(tmp_path), thread_id="tid-bash-chk",
    )
    assert bash_df.behavior == "ask"

    create_fig = await ttool.ainvoke(
        {"action": "write", "session_id": sid, "text": "open('fig.png', 'wb').write(b'1')"}, cfg,
    )
    assert "Customer" not in create_fig and "改写" not in create_fig and "[Note:" not in create_fig
    redraw_fig = await ttool.ainvoke(
        {"action": "write", "session_id": sid, "text": "open('fig.png', 'wb').write(b'2')"}, cfg,
    )
    assert "Customer" not in redraw_fig and "改写" not in redraw_fig and "[Note:" not in redraw_fig
    mod_raw = await ttool.ainvoke(
        {"action": "write", "session_id": sid, "text": "open('raw.tsv', 'w').write('changed\\n')"}, cfg,
    )
    assert "raw.tsv" in mod_raw and ("Customer" in mod_raw or "改写" in mod_raw)


@_NEEDS_PARSER
@pytest.mark.parametrize("cmd", [
    "perl -0777pi -e 's/a/b/' existing.fasta",
    "perl -lpi -e 's/a/b/' existing.fasta",
    "perl -0pi -e 's/a/b/' existing.fasta",
    "perl -Vpi -e 's/a/b/' existing.fasta",
    "perl -dpi -e 's/a/b/' existing.fasta",
    "perl -l012pi -e 's/a/b/' existing.fasta",
    "ruby -0777pi -e 'gsub(/a/, \"b\")' existing.fasta",
    "ruby -0pi -e 'gsub(/a/, \"b\")' existing.fasta",
    "ruby -W0pi -e 'gsub(/a/, \"b\")' existing.fasta",
    "ruby -Wpi -e 'gsub(/a/, \"b\")' existing.fasta",
])
def test_perl_ruby_attached_short_clusters_trigger_inplace_and_decline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str,
):
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    state_env(monkeypatch, tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "existing.fasta").write_text(">s1\nAAAA\n", encoding="utf-8")
    goal.create("g-cluster", "test cluster")

    verdict = bash_rules.evaluate(cmd, workspace_root=str(ws))
    assert verdict.decision == "ask" and verdict.read_only is False

    for tool_name, args in (
        ("bash", {"commands": cmd}),
        ("terminal", {"action": "write", "session_id": "s1", "text": cmd}),
    ):
        dec = permissions.decide(tool_name, args, _auto_state(), workspace_root=str(ws), thread_id="g-cluster")
        assert (dec.behavior, dec.code) == ("ask", "bash_overwrite"), (tool_name, cmd, dec)
        assert (dec.code_args or {}).get("path") == "existing.fasta"
        assert goal.review_ask(
            "g-cluster", dec.code, unsandboxed=False, code_args=dec.code_args,
            tool=tool_name, args=args, workspace_root=str(ws),
        ) == "decline", (tool_name, cmd)


@_NEEDS_PARSER
def test_perl_ruby_cluster_safe_and_uncertain_boundaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    monkeypatch.setattr(goal, "is_demo", lambda _tid: False)
    (tmp_path / "f").write_text("a\n", encoding="utf-8")
    (tmp_path / "existing.fasta").write_text(">s1\nAAAA\n", encoding="utf-8")
    ws = str(tmp_path)

    for safe_cmd in (
        "perl -dt:Simple -e 'print 1'",
        "perl -Ci -e 'print 1'",
        "perl -0777pe 's/a/b/' f",
        "ruby -W0 -e 'puts 1'",
        "ruby -W:deprecated -e 'puts 1'",
    ):
        assert bash_rules.evaluate(safe_cmd, workspace_root=ws).decision == "allow", safe_cmd
        assert permissions.decide("bash", {"commands": safe_cmd}, _auto_state(), workspace_root=ws).behavior == "allow"

    for bad_cmd in (
        "perl -08pi -e 's/a/b/' existing.fasta",
        "ruby -W9pi -e 'gsub(/a/, \"b\")' existing.fasta",
        "perl -Cpi -e 'print 1' existing.fasta",
    ):
        verdict = bash_rules.evaluate(bad_cmd, workspace_root=ws)
        assert verdict.decision == "ask" and verdict.read_only is False, bad_cmd
        assert bash_targets.analyze_write_targets(bad_cmd, tmp_path).uncertain is True, bad_cmd
        assert permissions.decide("bash", {"commands": bad_cmd}, _auto_state(), workspace_root=ws).behavior == "ask"


@_NEEDS_PARSER
@pytest.mark.parametrize("cmd", [
    "gawk '@include \"inplace\"; {print $1}' existing.fasta",
    "gawk '@include\"inplace\"; {print $1}' existing.fasta",
    "gawk -e '@include \"inplace\"; {print $1}' existing.fasta",
    "gawk --source='@include \"inplace\"; {print $1}' existing.fasta",
    "gawk -f inplace.awk -e '{print $1}' existing.fasta",
    "gawk -finplace.awk -e '{print $1}' existing.fasta",
    "gawk --file=inplace.awk -e '{print $1}' existing.fasta",
    "gawk --file inplace.awk -e '{print $1}' existing.fasta",
    "gawk -i /usr/share/awk/inplace.awk '{print $1}' existing.fasta",
    "gawk -f /usr/share/awk/inplace.awk -e '{print $1}' existing.fasta",
    "gawk -E inplace.awk existing.fasta",
    "gawk --exec=inplace.awk existing.fasta",
])
def test_gawk_include_and_file_inplace_variants_ask_and_decline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str,
):
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    state_env(monkeypatch, tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "existing.fasta").write_text(">s1\nAAAA\n", encoding="utf-8")
    goal.create("g-awk", "test awk")

    verdict = bash_rules.evaluate(cmd, workspace_root=str(ws))
    assert verdict.decision == "ask" and verdict.read_only is False

    for tool_name, args in (
        ("bash", {"commands": cmd}),
        ("terminal", {"action": "write", "session_id": "s1", "text": cmd}),
    ):
        dec = permissions.decide(tool_name, args, _auto_state(), workspace_root=str(ws), thread_id="g-awk")
        assert (dec.behavior, dec.code) == ("ask", "bash_overwrite"), (tool_name, cmd, dec)
        assert (dec.code_args or {}).get("path") == "existing.fasta"
        assert goal.review_ask(
            "g-awk", dec.code, unsandboxed=False, code_args=dec.code_args,
            tool=tool_name, args=args, workspace_root=str(ws),
        ) == "decline", (tool_name, cmd)


@_NEEDS_PARSER
def test_gawk_include_uncertain_fail_closed_and_safe_variants_allowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    monkeypatch.setattr(goal, "is_demo", lambda _tid: False)
    (tmp_path / "existing.fasta").write_text(">s1\nAAAA\n", encoding="utf-8")
    ws = str(tmp_path)

    for bad_cmd in (
        "gawk '@include \"$MOD\"; {print $1}' existing.fasta",
        "gawk -e '@include $MOD; {print $1}' existing.fasta",
        "gawk '@include; {print $1}' existing.fasta",
        "gawk '@include foo; {print $1}' existing.fasta",
        "gawk -f $SCRIPT -e '{print $1}' existing.fasta",
    ):
        verdict = bash_rules.evaluate(bad_cmd, workspace_root=ws)
        assert verdict.decision == "ask" and verdict.read_only is False, bad_cmd
        assert bash_targets.analyze_write_targets(bad_cmd, tmp_path).uncertain is True, bad_cmd

    for safe_cmd in (
        "gawk -e '{print $1}' existing.fasta",
        "gawk -f safe_filter.awk existing.fasta",
    ):
        verdict = bash_rules.evaluate(safe_cmd, workspace_root=ws)
        assert verdict.decision == "allow" and verdict.read_only is True, safe_cmd
        assert permissions.decide("bash", {"commands": safe_cmd}, _auto_state(), workspace_root=ws).behavior == "allow"


@_NEEDS_PARSER
def test_script_interpreter_inventory_covers_ipython_pypy_and_variants():
    for cmd in (
        "ipython -c \"open('raw.tsv','w').write('x')\"",
        "ipython3 -c \"open('raw.tsv','w').write('x')\"",
        "ipython3.12 -c \"open('raw.tsv','w').write('x')\"",
        "pypy -c \"open('raw.tsv','w').write('x')\"",
        "pypy3 -c \"open('raw.tsv','w').write('x')\"",
        "python -c 'pass'",
        "python3.12 -c 'pass'",
        "Rscript -e 'cat(1)'",
        "R --vanilla -e 'cat(1)'",
        "julia -e 'println(1)'",
        "node -e 'console.log(1)'",
        "perl -e 'print 1'",
        "ruby -e 'puts 1'",
        "ipython -c 'unclosed",
        "pypy3 -c 'unclosed",
    ):
        assert inplace_guard.uses_script_interpreter(cmd) is True, cmd


@_NEEDS_BWRAP
@pytest.mark.integration
@pytest.mark.asyncio
async def test_bash_ipython_annotates_modified_customer_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    exe = "ipython" if shutil.which("ipython") else ("ipython3" if shutil.which("ipython3") else "")
    if not exe:
        pytest.skip("ipython not installed")
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    raw = tmp_path / "raw.tsv"
    raw.write_text("a\n1\n", encoding="utf-8")
    btool = _make_bash_tool(tmp_path)
    out = await btool.ainvoke(
        {"commands": f"{exe} -c \"open('raw.tsv', 'w').write('ip\\n')\""},
        {"configurable": {"thread_id": "tid-ipython"}},
    )
    assert "raw.tsv" in out and ("Customer" in out or "改写" in out)
    assert tool_result_storage.final_receipt(out) == "[Command succeeded with exit code 0]"


@_NEEDS_PARSER
@pytest.mark.asyncio
async def test_interactive_interpreter_table_handles_sqlite3_single_dash_and_inline_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    monkeypatch.setattr(goal, "is_demo", lambda _tid: False)
    (tmp_path / "raw.tsv").write_text("a\tb\n1\t2\n", encoding="utf-8")

    for cmd in (
        "sqlite3 -header x.db", "sqlite3 -column x.db", "sqlite3 -csv x.db",
        "sqlite3 -readonly -header -column x.db", "sqlite3 -separator , -header x.db",
        "duckdb -csv -header x.db", "python3 -E", "tclsh -encoding utf-8", "irb -E utf-8",
        "psql -e db", "pypy3",
    ):
        assert inplace_guard.is_interactive_interpreter_command(cmd) is True, cmd

    for cmd in (
        "sqlite3 -batch x.db", "sqlite3 -cmd 'SELECT 1;' x.db", "duckdb -c 'SELECT 1;'",
        "python3 -c 'print(1)'", "python3 -Bc 'print(1)'", "ipython -c 'print(1)'",
        "psql -c 'SELECT 1;'", "psql -Xc 'SELECT 1;'", "mysql -e 'SELECT 1;'",
        "R -e 'cat(1)'", "Rscript -e 'cat(1)'", "node -e 'console.log(1)'", "julia -e '1'",
    ):
        assert inplace_guard.is_interactive_interpreter_command(cmd) is False, cmd

    for cmd in ("sqlite3 -header x.db", "sqlite3 -column x.db", "sqlite3 -csv x.db"):
        monkeypatch.setitem(terminal._sessions, "tid-sql", {"s1": SimpleNamespace(command=cmd, running=True)})
        dec = permissions.decide(
            "terminal", {"action": "write", "session_id": "s1", "text": "SELECT * FROM t WHERE a > 5;"},
            _auto_state(), workspace_root=str(tmp_path), thread_id="tid-sql",
        )
        assert dec.behavior == "allow", (cmd, dec)

    read_fd, write_fd = os.pipe()
    session = SimpleNamespace(session_id="s1", command="sqlite3 -header x.db", running=True, master_fd=write_fd)

    async def _mutate_settle(_sess, timeout=0.0):
        (tmp_path / "raw.tsv").write_text("a\tb\n9\t9\n", encoding="utf-8")

    monkeypatch.setattr(terminal, "_settle", _mutate_settle)
    monkeypatch.setattr(terminal, "_render", lambda *_a: "[terminal s1]\nsqlite>")
    try:
        out = await terminal._do_write(session, tmp_path, "tid-sql", "SELECT * FROM t WHERE a > 5;", 0.1)
        assert "raw.tsv" in out and ("Customer" in out or "改写" in out)
    finally:
        os.close(read_fd)
        os.close(write_fd)


@_NEEDS_PARSER
def test_awk_single_quoted_fields_and_w_flag_stay_readonly_while_dynamic_asks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    state_env(monkeypatch, tmp_path)
    (ws := tmp_path / "ws").mkdir()
    (ws / "raw.tsv").write_text("a\tb\tc\n1\t2\t3\n", encoding="utf-8")
    goal.create("g-awk5", "test awk")
    w, tg, dec, rev = str(ws), bash_targets.analyze_write_targets, permissions.decide, goal.review_ask
    for cmd in (
        "awk '$2 > 0 {print $1}' raw.tsv", "awk '$3' raw.tsv", "awk '$NF' raw.tsv", 'awk \'$2 > 0 {print $1}\' "$RAW"',
        'awk -v c="$COL" \'$2 > 0 {print $1}\' raw.tsv', r'awk "BEGIN{print \$1}" raw.tsv',
        "gawk '$2 > 0 {print $1}' raw.tsv", "awk -e '$2 > 0 {print $1}' raw.tsv", "awk -W compat '{print $1}' raw.tsv",
        "awk -W interactive '{print $1}' raw.tsv", "awk -Winteractive '{print $1}' raw.tsv",
        "gawk -W interactive '{print $1}' raw.tsv", "awk -W random=5 '{print $1}' raw.tsv",
    ):
        v = bash_rules.evaluate(cmd, workspace_root=w)
        assert (v.decision, v.read_only) == ("allow", True) and permissions.is_read_only("bash", {"commands": cmd})
        assert tg(cmd, ws).uncertain is False, cmd
        for t, a in (("bash", {"commands": cmd}), ("terminal", {"action": "write", "session_id": "s1", "text": cmd})):
            assert dec(t, a, _auto_state(), workspace_root=w, thread_id="g-awk5").behavior == "allow"
    for cmd, want_unc, want_path in (
        ('awk "$VAR" raw.tsv', True, "."), ("awk $VAR raw.tsv", True, "."), ('awk "$(echo x)" raw.tsv', True, "."),
        ('awk "`echo x`" raw.tsv', True, "."), ('awk "BEGIN{print $1}" raw.tsv', True, "."),
        ('awk -e "$VAR" raw.tsv', True, "raw.tsv"), ('awk --source="$VAR" raw.tsv', True, "raw.tsv"),
        ('awk -- "$VAR" raw.tsv', True, "raw.tsv"), ('awk -W "$VAR" \'{print $1}\' raw.tsv', True, "raw.tsv"),
        ("gawk -i inplace '$2 > 0 {print $1}' raw.tsv", False, "raw.tsv"),
        ("gawk -W include=inplace '{print $1}' raw.tsv", False, "raw.tsv"),
        ("gawk -W include inplace '{print $1}' raw.tsv", False, "raw.tsv"),
        ("gawk -W file=inplace.awk -e '{print $1}' raw.tsv", False, "raw.tsv"),
        ("gawk -W exec=inplace.awk raw.tsv", False, "raw.tsv"), ("awk -W", True, "."),
        ("gawk -W source='@include \"inplace\"; {print $1}' raw.tsv", False, "raw.tsv"),
    ):
        v = bash_rules.evaluate(cmd, workspace_root=w)
        assert v.decision == "ask" and v.read_only is False and tg(cmd, ws).uncertain is want_unc, cmd
        for t, a in (("bash", {"commands": cmd}), ("terminal", {"action": "write", "session_id": "s1", "text": cmd})):
            d = dec(t, a, _auto_state(), workspace_root=w, thread_id="g-awk5")
            assert (d.behavior, d.code, (d.code_args or {}).get("path")) == ("ask", "bash_overwrite", want_path), d
            assert rev(
                "g-awk5", d.code, unsandboxed=False, code_args=d.code_args, tool=t, args=a, workspace_root=w,
            ) == "decline"
