"""Regression cases from demo tool discovery and completion-review retries."""
from __future__ import annotations

from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage

from topdown_agent.agent import goal
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools.file_ops import build_file_tools
from tests.agent.test_continuation_review_a2 import CFG, setup_graph, state


def _tool(adapter, name):
    return next(tool for tool in build_file_tools(adapter) if tool.name == name)


@pytest.mark.asyncio
async def test_missing_demo_toolpack_directory_points_to_creation(tmp_path, monkeypatch, file_workspace):
    monkeypatch.setattr(goal, "is_demo", lambda thread_id: thread_id == "demo")
    adapter = AgentAdapter(Mock(), Mock(), tmp_path)
    await file_workspace(adapter, "demo")
    await file_workspace(adapter, "ordinary")
    listing = _tool(adapter, "list_directory")
    demo = await listing.ainvoke({"dir_path": ".msryzen/toolpacks"},
                                 config={"configurable": {"thread_id": "demo"}})
    ordinary = await listing.ainvoke({"dir_path": ".msryzen/toolpacks"},
                                     config={"configurable": {"thread_id": "ordinary"}})
    assert "does not exist" in demo
    assert "write_file" in demo and "suite.yml" in demo and "meta.yml" in demo
    assert "tool.yaml" not in demo
    assert "write_file" not in ordinary
    assert not (tmp_path / ".msryzen" / "toolpacks").exists()


