"""rvH follow-ups: a stop's direct causes are keyed by step, not by tool (P1-1), and a single-tab
first run over a bound sample list carries the sizing note like the batch path does (P1-2)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver

from topdown_agent.agent import tool_registry
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools.file_ops import build_file_tools
from topdown_agent.runtime import sample_manifest as sm
from tests.agent.test_continuation_review_a2 import CFG, ScriptedModel, call, decision, setup_graph, state  # noqa: F401
from tests.agent.test_g5ap_guidance import HEAD, TAIL
from tests.agent.test_run_workflow import CFG as RCFG, _capture_submit, _run, _tool, adapter  # noqa: F401

MARK = "one representative input"


def _turn(*pairs):
    msgs = []
    for i, (name, args, receipt) in enumerate(pairs):
        msgs.append(AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"c{i}"}]))
        msgs.append(ToolMessage(content=receipt, name=name, tool_call_id=f"c{i}"))
    return msgs


def _search_tool():
    async def submit_search(target: str = "") -> str:
        if target == "a":
            return json.dumps({"ok": False, "error_code": "SUBMIT_FAILED",
                               "message": "input a: required parameter missing for this search"})
        return json.dumps({"ok": True, "message": f"input {target} accepted"})
    return StructuredTool.from_function(coroutine=submit_search, name="submit_search",
                                        description="synthetic search submission")


@pytest.mark.asyncio
async def test_a_sample_list_bound_tab_with_several_samples_gets_the_note(adapter, monkeypatch, tmp_path) -> None:
    """The shape the sample-manifest skill describes: three samples bound through a confirmed
    list, datasets omitted, first submission of the tab."""
    from topdown_agent.path_bounds import path_key
    for n in "ABC":
        (tmp_path / f"{n}.mzML").write_bytes(HEAD + TAIL)
    rec = await sm.propose(adapter._jm._store, project_key=path_key(Path(adapter._workspace_root).resolve()),
                           name="cohort", rows=[{"sample_key": k, "file": f"{k}.mzML"} for k in "ABC"])
    await sm.decide(adapter._jm._store, rec["manifest_id"], rec["version"], to=sm.CONFIRMED, actor="user")
    env = json.loads(await _tool(adapter, "edit_workflow").ainvoke({"ops": [
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"},
        {"op": "set_samples", "manifest_id": rec["manifest_id"], "version": rec["version"]}]}, RCFG))
    assert env["ok"] is True, env
    tab_id = env["data"]["tab_id"]
    seen = _capture_submit(adapter, monkeypatch)
    env = await _run(adapter, action="start", tab_id=tab_id, scope="all")
    assert env["ok"] is True and env["status"] == "background", env
    assert seen["raw_paths"] == [], "the submission was changed"
    assert MARK in env["message"], "three samples through a sample list: no sizing note on the first submission"
