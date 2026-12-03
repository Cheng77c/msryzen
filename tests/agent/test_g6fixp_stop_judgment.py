"""Stop judgment of the completion check (DEC-355 P): a spilled command result is judged by
its original receipt, a reported blocker needs a failed receipt of this turn, and the check's
material separates this turn's calls from records already in the workspace."""
from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver

from topdown_agent.agent import continuation, tool_registry
from topdown_agent.agent.compaction_config import TOOL_RESULT_PREVIEW_CHARS
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tool_result_storage import _build_handle, is_handle, spill_tool_result
from topdown_agent.agent.tools.file_ops import build_file_tools
from tests.agent.test_continuation_review_a2 import CFG, ScriptedModel, call, decision, setup_graph, state  # noqa: F401

OK = "[Command succeeded with exit code 0]"
FAILED = "[Command failed with exit code 2]"
#: Length of the completion check's instructions before DEC-355 P.
REVIEW_PROMPT_BEFORE = 2285


def _large_output(receipt: str) -> str:
    row = "sample_id\tfile\tcondition\treplicate\n"
    body = row * (34_000 // len(row))
    return body + receipt


def _spilled_turn(tmp_path, receipt: str) -> list:
    content = spill_tool_result(_large_output(receipt), tool_name="bash", tool_call_id="c0",
                                workspace_root=tmp_path, thread_id=CFG["configurable"]["thread_id"],
                                tool_args={"commands": "cat table.tsv"})
    assert is_handle(content)
    return [HumanMessage(content="Summarize the table.", id="request"),
            AIMessage(content="", tool_calls=[{"name": "bash", "args": {"commands": "cat table.tsv"}, "id": "c0"}]),
            ToolMessage(content=content, name="bash", tool_call_id="c0")]


# ── 1. a spilled result keeps its receipt ────────────────────────────────────


def test_the_handle_only_adds_the_receipt_line(tmp_path):
    handle = _spilled_turn(tmp_path, OK)[-1].content
    preview = _large_output(OK)[:TOOL_RESULT_PREVIEW_CHARS]
    thread_id = CFG["configurable"]["thread_id"]
    plain = _build_handle("bash", "c0", len(_large_output(OK).encode()), preview,
                          path=f".msryzen/state/threads/{thread_id}/tool-results/c0.txt")
    assert handle.replace(OK + "\n", "", 1) == plain
    assert handle.splitlines()[-2] == OK


# ── 2. a reported blocker needs a failed receipt of this turn ────────────────

def _failing_tool():
    async def run_step(target: str = "") -> str:
        return json.dumps({"ok": False, "error_code": "STEP_FAILED", "message": f"step {target}: input could not be opened"})
    return StructuredTool.from_function(coroutine=run_step, name="run_step", description="synthetic step")


def _blocked(**kw):
    return decision("blocked", blocker="The earlier run in the workspace timed out.",
                    next_step="run the comparison on the held-out input", attempted=["ran the search"], **kw)


# ── 3. this turn's calls are told apart from workspace records ───────────────


