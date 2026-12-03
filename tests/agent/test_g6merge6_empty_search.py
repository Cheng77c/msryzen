"""An empty find_tools search is called a repeat only for the same normalized query (rvQ1 P2-3)."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.helpers.state import state_env
from topdown_agent.agent.tools import find_tools as ft


def _tool(tmp_path: Path):
    adapter = MagicMock()
    adapter.get_workspace_for_thread = AsyncMock(return_value=SimpleNamespace(root=tmp_path))
    return ft.build_find_tools(adapter)[0]


async def _msg(tool, query: str, thread: str = "m6-ft") -> str:
    cfg = {"configurable": {"thread_id": thread}}
    return json.loads(await tool.ainvoke({"op": "search", "query": query}, cfg))["message"]


@pytest.mark.asyncio
async def test_a_different_need_gets_the_full_explanation(tmp_path, monkeypatch) -> None:
    state_env(monkeypatch, tmp_path / "s")
    ft._EMPTY_SEARCHES.clear()
    monkeypatch.setattr(ft, "_search", lambda *a, **k: ([], 0))
    monkeypatch.setattr(ft, "_filtered_out", lambda *a, **k: [])
    tool = _tool(tmp_path)
    first = await _msg(tool, "zzz alpha")
    other = await _msg(tool, "completely different need")
    again = await _msg(tool, "  Completely   DIFFERENT need ")
    assert "换说法重搜不会改变结果" in first
    assert "换说法重搜不会改变结果" in other and "不要再搜" not in other
    assert "不要再搜" in again and len(again) < len(other)
