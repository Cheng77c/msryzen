"""Fix 4: align convert_library wake next_action and deduplicate waiting receipts by task_id."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.agent.test_g6merge7_conversion_wake import THREAD, _cfg, _start, _tool, _until, wake  # noqa: F401
from topdown_agent.agent import continuation, run_wake
from topdown_agent.agent.tools import build_agent_tools

FIXTURE = Path(__file__).resolve().parents[1] / "data" / "g6_conversion_waiting_trace.json"


def _load_trace_observed() -> list[tuple[str, dict, dict]]:
    entries = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return [("convert_library", item["args"], item["result"]) for item in entries]


def _build_turn_messages(entries: list[dict]) -> list:
    msgs: list = [HumanMessage(content="Convert library and run workflow.", id="u-req")]
    tool_calls = []
    tool_msgs = []
    for i, item in enumerate(entries):
        tc_id = f"call_{i}"
        tool_calls.append({"id": tc_id, "name": "convert_library", "args": item["args"]})
        tool_msgs.append(ToolMessage(name="convert_library", tool_call_id=tc_id, content=json.dumps(item["result"])))
    msgs.append(AIMessage(content="", tool_calls=tool_calls))
    msgs.extend(tool_msgs)
    return msgs


async def test_non_woken_conversion_retains_wait_s_guidance(tmp_path, monkeypatch, file_workspace) -> None:
    from tests.service.test_transition_streaming import source_table

    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.02")
    monkeypatch.setattr(run_wake, "available", lambda: False)
    source = source_table(tmp_path)
    adapter = SimpleNamespace(_workspace_root=tmp_path)
    config = await file_workspace(adapter)
    tool = next(t for t in build_agent_tools(adapter) if t.name == "convert_library").with_config(config)
    submitted = json.loads(await tool.ainvoke({"source_path": str(source), "output_path": "out/lib.tsv"}))
    try:
        assert submitted["status"] == "background" and submitted["wake"] is False
        assert submitted["next"]["action"] == "check_log"
        dup = json.loads(await tool.ainvoke({"source_path": str(source), "output_path": "out/lib.tsv"}))
        polled = json.loads(await tool.ainvoke({"action": "status", "output_path": "out/lib.tsv", "wait_s": 0}))
        assert "end_notice_registered" not in dup
        assert "end_notice_registered" not in polled
        assert dup["next_action"].startswith("Wait with convert_library(action='status', output_path=..., wait_s=600)")
    finally:
        await tool.ainvoke({"action": "cancel", "output_path": "out/lib.tsv"})


WAKE_FIXTURE = Path(__file__).resolve().parents[1] / "data" / "g6_conversion_wake_waiting_trace.json"


def _build_wake_trace_messages(events: list[dict], user_request: str) -> list:
    msgs: list = [HumanMessage(content=user_request, id="u-wake-req")]
    for item in events:
        if item["kind"] == "tool":
            tc_id = item["tool_call_id"]
            msgs.append(AIMessage(content="", tool_calls=[{"id": tc_id, "name": item["name"], "args": item["args"]}]))
            msgs.append(ToolMessage(name=item["name"], tool_call_id=tc_id, content=json.dumps(item["result"])))
        elif item["kind"] == "wake_notice":
            msgs.append(HumanMessage(
                id=item["id"],
                content=f"{item['prefix']}\n{json.dumps(item['payload'], ensure_ascii=False)}",
            ))
    return msgs


