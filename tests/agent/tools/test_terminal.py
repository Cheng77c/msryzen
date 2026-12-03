"""The `terminal` tool: a real PTY, inside a real bwrap sandbox."""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from topdown_agent.agent.tools import terminal as term

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed"),
]

_ID = re.compile(r"\bt-[0-9a-f]{8}\b")


@pytest.fixture(autouse=True)
async def _no_leaked_sessions():
    yield
    await term.shutdown_all()


@pytest.fixture
def tool(tmp_path: Path, monkeypatch):
    from topdown_agent import workspace as workspace_mod

    # Built here, not inside _resolve: Workspace.__init__ does synchronous
    # filesystem work, and the blockbuster test below runs _resolve on the
    # event loop. Production wraps the same call in asyncio.to_thread.
    ws = workspace_mod.Workspace(workspace_root=str(tmp_path))

    async def _resolve(_adapter, config):
        return ws

    monkeypatch.setattr(term, "_resolve_workspace", _resolve)
    built = term.build_terminal_tools(MagicMock())
    assert len(built) == 1
    return built[0]


def _config(thread_id: str = "t1"):
    return {"configurable": {"thread_id": thread_id}}


def _session_id(text: str) -> str:
    found = _ID.search(text)
    assert found, f"no session id in: {text[:300]}"
    return found.group(0)


async def _open(tool, command="bash", thread="t1") -> tuple[str, str]:
    out = await tool.ainvoke({"action": "open", "command": command}, _config(thread))
    return _session_id(out), out


async def test_it_is_one_tool_named_terminal(tool):
    assert tool.name == "terminal"


async def test_open_write_read_round_trip(tool):
    session_id, _ = await _open(tool)
    out = await tool.ainvoke(
        {"action": "write", "session_id": session_id, "text": "echo marker-9021"},
        _config())
    assert "marker-9021" in out


async def test_the_shell_keeps_its_state_between_writes(tool):
    session_id, _ = await _open(tool)
    await tool.ainvoke(
        {"action": "write", "session_id": session_id, "text": "COLOUR=teal"}, _config())
    out = await tool.ainvoke(
        {"action": "write", "session_id": session_id, "text": "echo $COLOUR"}, _config())
    assert "teal" in out


async def test_read_returns_what_a_slow_command_produced(tool):
    session_id, _ = await _open(tool)
    await tool.ainvoke(
        {"action": "write", "session_id": session_id,
         "text": "(sleep 1; echo late-line) &"}, _config())
    out = await tool.ainvoke(
        {"action": "read", "session_id": session_id, "timeout_s": 5}, _config())
    assert "late-line" in out


async def test_a_python_repl_is_usable(tool):
    session_id, _ = await _open(tool, command="python3 -i")
    out = await tool.ainvoke(
        {"action": "write", "session_id": session_id, "text": "sum(range(10))"},
        _config())
    assert "45" in out


async def test_close_reports_the_exit_code_and_forgets_the_session(tool):
    session_id, _ = await _open(tool)
    closed = await tool.ainvoke(
        {"action": "close", "session_id": session_id}, _config())
    assert "已关闭" in closed
    again = await tool.ainvoke(
        {"action": "write", "session_id": session_id, "text": "echo x"}, _config())
    assert json.loads(again)["error_code"] == "SESSION_NOT_FOUND"


async def test_an_unknown_session_is_an_error_not_a_crash(tool):
    out = await tool.ainvoke(
        {"action": "read", "session_id": "t-deadbeef"}, _config())
    body = json.loads(out)
    assert body["error_code"] == "SESSION_NOT_FOUND" and body["field"] == "session_id"
    assert "t-deadbeef" in body["message"] and body["next_step"]


async def test_one_thread_cannot_touch_another_threads_session(tool):
    session_id, _ = await _open(tool, thread="owner")
    out = await tool.ainvoke(
        {"action": "read", "session_id": session_id}, _config("intruder"))
    assert json.loads(out)["error_code"] == "SESSION_NOT_FOUND"


async def test_a_thread_may_not_open_more_than_the_limit(tool, monkeypatch):
    monkeypatch.setattr(term, "MAX_SESSIONS_PER_THREAD", 2)
    await _open(tool)
    await _open(tool)
    refused = await tool.ainvoke({"action": "open", "command": "bash"}, _config())
    body = json.loads(refused)
    assert body["error_code"] == "SESSION_LIMIT" and "2" in body["message"]


async def test_closing_takes_the_whole_process_tree_with_it(tool):
    marker = "118.913"
    assert not _hosts_running(marker)
    session_id, _ = await _open(tool)
    await tool.ainvoke(
        {"action": "write", "session_id": session_id,
         "text": f"sleep {marker} &"}, _config())
    assert _hosts_running(marker), "the background sleeper never reached the host"

    await tool.ainvoke({"action": "close", "session_id": session_id}, _config())
    await asyncio.sleep(1)
    assert not _hosts_running(marker), "the sleeper survived the close"


def _hosts_running(marker: str) -> list[str]:
    found = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or pid == str(os.getpid()):
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                raw = fh.read().decode("utf-8", "replace")
        except OSError:
            continue
        if marker in raw:
            found.append(pid)
    return found


async def test_an_idle_session_is_reclaimed(tool, monkeypatch):
    session_id, _ = await _open(tool)
    monkeypatch.setattr(term, "SESSION_IDLE_SECONDS", 0)
    await _open(tool, thread="somebody-else")        # any open sweeps the idle ones
    out = await tool.ainvoke(
        {"action": "read", "session_id": session_id}, _config())
    assert json.loads(out)["error_code"] == "SESSION_NOT_FOUND"


async def test_a_command_the_bash_rules_deny_is_refused_before_it_starts(tool):
    out = await tool.ainvoke(
        {"action": "open", "command": "sudo bash"}, _config())
    body = json.loads(out)
    assert body["error_code"] == "PERMISSION_DENIED" and body["field"] == "command"
    assert "privilege-escalation" in body["message"]
    assert not _ID.search(out)


async def test_the_session_is_sandboxed_like_bash(tool):
    probe = Path.home() / ".td-terminal-escape-probe"
    session_id, _ = await _open(tool)
    try:
        out = await tool.ainvoke(
            {"action": "write", "session_id": session_id,
             "text": f"echo pwned > {probe}; echo rc=$?"}, _config())
        assert "rc=1" in out
        assert not probe.exists()
    finally:
        if probe.exists():
            probe.unlink()


async def test_a_flood_of_output_is_kept_head_and_tail(tool):
    session_id, _ = await _open(tool)
    out = await tool.ainvoke(
        {"action": "write", "session_id": session_id,
         "text": "echo HEADMARK; for i in $(seq 1 3000); do echo "
                 "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa; done; echo TAILMARK",
         "timeout_s": 20},
        _config())
    assert "HEADMARK" in out
    assert "TAILMARK" in out
    assert len(out) < 12_000
    assert "省略" in out


async def test_a_session_whose_command_exited_says_so(tool):
    opened = await tool.ainvoke(
        {"action": "open", "command": "bash -c 'echo bye; exit 5'"}, _config())
    assert "bye" in opened                       # the output is not lost on exit
    session_id = _session_id(opened)
    note = opened if "退出码" in opened else await tool.ainvoke(
        {"action": "read", "session_id": session_id, "timeout_s": 5}, _config())
    assert "退出码 5" in note


async def test_open_without_a_command_is_refused(tool):
    out = await tool.ainvoke({"action": "open"}, _config())
    body = json.loads(out)
    assert body["error_code"] == "INVALID_ARGUMENT" and body["field"] == "command" and body["example"]


async def test_it_works_on_the_langgraph_dev_event_loop(tool):
    """langgraph dev installs blockbuster; a PTY session is all raw fd work."""
    queue = pytest.importorskip("langgraph_runtime_inmem.queue")
    bb = queue._enable_blockbuster()
    try:
        session_id, _ = await _open(tool)
        out = await tool.ainvoke(
            {"action": "write", "session_id": session_id, "text": "echo blocked-none"},
            _config())
        assert "blocked-none" in out
    finally:
        bb.deactivate()


async def test_the_description_tells_the_model_when_not_to_use_it(tool):
    assert "run_workflow" in tool.description


async def test_missing_or_invalid_thread_id_is_rejected_without_default_fallback(tool):
    for cfg in ({}, {"configurable": {}}, {"configurable": {"thread_id": ""}}):
        out = await tool.ainvoke({"action": "open", "command": "bash"}, cfg)
        body = json.loads(out)
        assert body["error_code"] == "WORKSPACE_NOT_SELECTED"
    bad = await tool.ainvoke(
        {"action": "open", "command": "bash"},
        {"configurable": {"thread_id": "../escape"}},
    )
    assert json.loads(bad)["error_code"] == "INVALID_ARGUMENT"


async def test_terminal_binds_session_scratch_at_tmp(tool, tmp_path):
    session_id, _ = await _open(tool, thread="term-1")
    out = await tool.ainvoke(
        {"action": "write", "session_id": session_id, "text": "echo hi > /tmp/from_term.txt"},
        _config("term-1"),
    )
    assert "echo hi" in out or "[terminal " in out
    assert (tmp_path / ".msryzen/scratch/term-1/from_term.txt").read_text().strip() == "hi"
