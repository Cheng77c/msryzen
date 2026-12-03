"""Combined regressions for review, late notices, and workspace writes."""
import json
import os
import shutil
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.agent.test_continuation_review_a2 import CFG, call, decision, setup_graph, state  # noqa: F401
from tests.agent.test_run_wake import _Client
from topdown_agent.agent import goal, run_wake, tool_result_storage
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools.bash_ops import run_sandboxed
from topdown_agent.agent.tools.file_ops import build_file_tools


class HistoryClient(_Client):
    def __init__(self, messages):
        super().__init__()
        self.messages = [m.model_dump() for m in messages]
        self.updates = []

        async def get_state(thread_id):
            return {"values": {"messages": self.messages}, "tasks": []}

        async def update_state(thread_id, values, **kwargs):
            self.updates.append(values)
            self.messages.extend(values["messages"])

        self.threads.get_state = get_state
        self.threads.update_state = update_state


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
async def test_selected_readonly_file_and_atomic_hardlink_write(tmp_path, monkeypatch, file_workspace):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    peer = tmp_path / "peer.txt"
    peer.write_text("original")
    target = workspace / "linked.txt"
    os.link(peer, target)
    monkeypatch.setenv("STUDIO_SANDBOX_READONLY_EXTRA", json.dumps([str(target)]))
    command = "if printf bad > linked.txt; then echo WRITTEN; else echo BLOCKED; fi"
    first = await run_sandboxed(command, workspace=str(workspace), timeout_s=30)
    assert "BLOCKED" in first and "WRITTEN" not in first, first
    assert target.read_text() == peer.read_text() == "original"

    adapter = AgentAdapter(Mock(), Mock(), workspace)
    config = await file_workspace(adapter)
    tools = {tool.name: tool.with_config(config) for tool in build_file_tools(adapter)}
    receipt = await tools["write_file"].ainvoke({"file_path": "linked.txt", "text": "updated"})
    assert not receipt.startswith("{"), receipt
    assert target.read_text() == "updated" and peer.read_text() == "original"
    assert target.stat().st_ino != peer.stat().st_ino
    second = await run_sandboxed(command, workspace=str(workspace), timeout_s=30)
    assert "BLOCKED" in second and "WRITTEN" not in second, second
    assert target.read_text() == "updated" and peer.read_text() == "original"
