import json
from unittest.mock import Mock

import pytest

from topdown_agent.agent import goal
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools.file_ops import build_file_tools


@pytest.mark.asyncio
async def test_equivalent_missing_directories_get_demo_hint_within_workspace(tmp_path, monkeypatch, file_workspace):
    monkeypatch.setattr(goal, "is_demo", lambda thread_id: thread_id == "demo")
    (tmp_path / "sub").mkdir()
    adapter = AgentAdapter(Mock(), Mock(), tmp_path)
    await file_workspace(adapter, "demo")
    await file_workspace(adapter, "ordinary")
    tools = build_file_tools(adapter)
    listing = next(tool for tool in tools if tool.name == "list_directory")
    demo = {"configurable": {"thread_id": "demo"}}
    ordinary = {"configurable": {"thread_id": "ordinary"}}
    for path in (".msryzen/toolpacks", "./.msryzen/toolpacks", "sub/../.msryzen/toolpacks",
                 str(tmp_path / ".msryzen" / "toolpacks")):
        hint = json.loads(await listing.ainvoke({"dir_path": path}, config=demo))
        assert "does not exist" in hint["message"] and "write_file" in hint["next_step"], hint
        plain = await listing.ainvoke({"dir_path": path}, config=ordinary)
        assert "write_file" not in plain
    outside = tmp_path.parent / "other-workspace" / ".msryzen" / "toolpacks"
    result = await listing.ainvoke({"dir_path": str(outside)}, config=demo)
    assert "write_file" not in result


@pytest.mark.asyncio
async def test_suggested_draft_is_created_in_session_workspace(tmp_path, monkeypatch, file_workspace):
    monkeypatch.setattr(goal, "is_demo", lambda thread_id: True)
    workspace = tmp_path / "session"
    workspace.mkdir()
    adapter = AgentAdapter(Mock(), Mock(), workspace)
    await file_workspace(adapter, "demo")
    tools = build_file_tools(adapter)
    listing = next(tool for tool in tools if tool.name == "list_directory")
    writer = next(tool for tool in tools if tool.name == "write_file")
    config = {"configurable": {"thread_id": "demo"}}
    hint = await listing.ainvoke({"dir_path": "./.msryzen/toolpacks"}, config=config)
    assert ".msryzen/toolpacks/<suite>/<version>/suite.yml" in hint
    assert ".msryzen/toolpacks/<suite>/<version>/tools/<tool>/meta.yml" in hint
    await writer.ainvoke({"file_path": ".msryzen/toolpacks/example/1.0/suite.yml", "text": "id: example\n"},
                         config=config)
    draft = workspace / ".msryzen" / "toolpacks" / "example" / "1.0" / "suite.yml"
    assert draft.read_text() == "id: example\n"
    assert draft.resolve().is_relative_to(workspace.resolve())
