"""Isolated review reproductions for 8e1bb836; all data are generated under tmp_path.
Run from the reviewed checkout with PYTHONPATH pointing to it. No live services are used.
"""
import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from topdown_agent.api import thread_gate, visualize as api_visualize
from topdown_agent.runtime import deletion_gate
from topdown_agent.service import viewer_client as vc, viewer_stage as vs



def test_tool_adapt_refuses_other_session_directory(tmp_path, monkeypatch):
    from topdown_agent.agent.tools import visualize as agent_visualize
    workspace = tmp_path / "session-a"
    outside = tmp_path / "session-b" / "results"
    workspace.mkdir()
    outside.mkdir(parents=True)
    (outside / "result.tsv").write_text("other session", encoding="utf-8")
    sent = []
    monkeypatch.setattr(vc, "start_format_adaptation", lambda **kwargs: (sent.append(kwargs) or {
        "case_id": "stub", "url": "http://viewer.invalid:7000/agent-import-cases/stub"}))
    tool = agent_visualize.build_visualize_tools(NS())[0]
    result = asyncio.run(tool.ainvoke(
        {"action": "adapt", "path": str(outside)},
        config={"configurable": {"thread_id": "thread-a", "workspace_root": str(workspace)}},
    ))
    assert not sent, f"other-session path sent to viewer: {sent}; result={result}"



def test_prepare_path_refuses_other_session(tmp_path, monkeypatch):
    from topdown_agent.agent.tools import visualize as agent_visualize
    workspace = tmp_path / 'session-a'
    outside = tmp_path / 'session-b' / 'results'
    workspace.mkdir()
    outside.mkdir(parents=True)
    sent = []
    monkeypatch.setattr(vc, 'prepare', lambda **kwargs: (sent.append(kwargs) or {'url': 'http://viewer.invalid/'}))
    tool = agent_visualize.build_visualize_tools(NS())[0]
    asyncio.run(tool.ainvoke({'action': 'prepare', 'path': str(outside), 'import_type': 'MZML_ONLY'},
                             config={'configurable': {'thread_id': 'a', 'workspace_root': str(workspace)}}))
    assert not sent


def test_adapt_path_without_session_is_rejected(tmp_path, monkeypatch):
    from topdown_agent.agent.tools import visualize as agent_visualize
    sent = []
    monkeypatch.setattr(vc, 'start_format_adaptation', lambda **kwargs: (sent.append(kwargs) or {'case_id': 'x', 'url': 'http://viewer.invalid/'}))
    tool = agent_visualize.build_visualize_tools(NS())[0]
    asyncio.run(tool.ainvoke({'action': 'adapt', 'path': str(tmp_path)}))
    assert not sent


def test_empty_explicit_recipe_id_is_a_parameter_error(tmp_path, monkeypatch):
    from topdown_agent.agent.tools import visualize as agent_visualize
    sent = []
    monkeypatch.setattr(vc, 'prepare', lambda **kwargs: (sent.append(kwargs) or {'url': 'http://viewer.invalid/native'}))
    tool = agent_visualize.build_visualize_tools(NS())[0]
    response = asyncio.run(tool.ainvoke({'action': 'prepare', 'path': str(tmp_path),
                                       'import_type': 'MZML_ONLY', 'recipe_id': ''},
                                      config={'configurable': {'thread_id': 't', 'workspace_root': str(tmp_path)}}))
    assert not sent, response
