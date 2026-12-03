"""Tool discovery: a tool hidden by input type stays reachable through its official route,
and route templates accompany searches for the tools they end in."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools.find_tools import build_find_tools
from topdown_agent.workspace import Workspace

CFG = {"configurable": {"thread_id": "t-route"}}


def _adapter(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    real = AgentAdapter(job_manager=None, tool_service=None, workspace_root=ws)
    return SimpleNamespace(
        _workspace_root=ws,
        _svc=SimpleNamespace(locate=lambda spec: ("/bin/true", None)),
        get_workspace_for_thread=AsyncMock(return_value=Workspace(workspace_root=str(ws))),
        list_workflow_templates=real.list_workflow_templates,
    )


async def _search(adapter, **kw) -> dict:
    (tool,) = build_find_tools(adapter)
    return json.loads(await tool.ainvoke({"op": "search", **kw}, CFG))


@pytest.mark.asyncio
async def test_hidden_tool_shows_route_from_given_input(tmp_path: Path) -> None:
    out = await _search(_adapter(tmp_path), query="top-down search engine",
                        input_extension=".mzML", family="top-down")
    data = out["data"]
    assert "toppic" in data["filtered_out"]
    via = {r["tool"]: r for r in data["reachable_via"]}
    assert via["toppic"]["template"] == "topdown-topfd"
    assert via["toppic"]["prerequisite_steps"] == ["msconvert", "topfd"]
    assert "topdown-topfd" in out["message"] and "topfd" in out["message"]


@pytest.mark.asyncio
async def test_both_top_down_routes_always_attached(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path)
    for kw in (dict(query="top-down search engine", input_extension=".mzML", family="top-down"),
               dict(query="top-down database search")):
        ids = [t["id"] for t in (await _search(adapter, **kw))["data"]["matching_templates"]]
        assert "topdown-topfd" in ids and "topdown-informed" in ids, kw


@pytest.mark.asyncio
async def test_named_tool_search_unchanged_apart_from_template_note(tmp_path: Path) -> None:
    out = await _search(_adapter(tmp_path), query="mspathfindert")
    assert [t["name"] for t in out["data"]["tools"]][0] == "mspathfindert"


@pytest.mark.asyncio
async def test_unrelated_searches_get_no_route_fields(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path)
    for kw in (dict(query="msconvert", input_extension=".mzML"),
               dict(query="toppic", family="bottom-up"),
               dict(query="toppic", input_extension=".unknownext"),
               dict(family="top-down")):
        data = (await _search(adapter, **kw))["data"]
        assert "reachable_via" not in data and "matching_templates" not in data, kw
