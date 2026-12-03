"""Ordinary-turn rounds beyond 60 and 300 are not braked and record shadow anomaly flags."""
from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.agent.test_continuation_review_a2 import CFG, call, decision, setup_graph, state  # noqa: F401
from tests.helpers import request_scope as test_request_scope
from tests.helpers.state import state_env
from topdown_agent.agent import tool_result_storage


def _turn(root, events):
    messages = [HumanMessage(content="Update `result.txt`.", id="request")]
    for i, (name, args, body, archived) in enumerate(events):
        ident = f"receipt-{i}"
        messages.append(call(name, args, ident))
        if archived:
            body = tool_result_storage._persist(body, tool_name=name, tool_call_id=ident,
                                                workspace_root=root, thread_id=CFG["configurable"]["thread_id"])
        messages.append(ToolMessage(content=body, name=name, tool_call_id=ident))
    return messages


def _read(i):
    return "read_file", {"file_path": f"input-{i}.txt"}, "input", False


def _rounds(messages):
    return sum(isinstance(m, AIMessage) and bool(m.tool_calls) for m in messages)


@pytest.fixture(autouse=True)
def _isolated_goals(monkeypatch, tmp_path):
    state_env(monkeypatch, tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["file", "workflow"])
async def test_archived_actual_effect_resets_a_sixty_round_sequence(setup_graph, tmp_path, kind):
    events = [_read(i) for i in range(60)]
    events[40] = ("write_file", {"file_path": "draft.txt", "text": "same"},
                  "File written successfully to draft.txt.", True)
    events[48] = ("write_file", {"file_path": "draft.txt", "text": "changed"}, "Error: disk full", True)
    events[50] = ("write_file", {"file_path": "draft.txt", "text": "same"},
                  "File written successfully to draft.txt.", True)
    if kind == "file":
        events[55] = ("edit_file", {"file_path": "draft.txt", "old_string": "a", "new_string": "b"},
                      "Edited draft.txt.", True)
    else:
        events[55] = ("edit_workflow", {"workflow_id": "w"},
                      json.dumps({"ok": True, "kind": "workflow_edit", "data": {"no_change": False}}), True)
    events[58] = ("edit_workflow", {"workflow_id": "w"},
                  json.dumps({"ok": False, "kind": "workflow_edit", "data": {}}), True)
    graph, _ = setup_graph([call("write_file", {"file_path": "result.txt", "text": "done"}, "final-write"),
                            AIMessage(content="done")],
                           decision("complete", remaining=[], deliverables=[]))
    result = await graph.ainvoke(state(messages=_turn(tmp_path, events)), {**CFG, "recursion_limit": 400})
    assert (tmp_path / "result.txt").read_text() == "done"
    assert _rounds(result["messages"]) == 61


@pytest.mark.asyncio
async def test_ordinary_thread_past_sixty_rounds_without_progress_runs_with_shadow_flag(setup_graph, tmp_path):
    events = [_read(i) for i in range(61)]
    repeats = [call("write_file", {"file_path": "draft.txt", "text": "same"}, f"rep-{i}") for i in range(4)]
    final = [call("write_file", {"file_path": "result.txt", "text": "done"}, "done-w"), AIMessage(content="done")]
    graph, _ = setup_graph([*repeats, *final], decision("complete", remaining=[], deliverables=[]))
    result = await graph.ainvoke(state(messages=_turn(tmp_path, events)), {**CFG, "recursion_limit": 400})
    assert (tmp_path / "result.txt").read_text() == "done"
    assert "reason_code" not in (result["messages"][-1].response_metadata or {})
    assert _rounds(result["messages"]) == 66
    db = test_request_scope.database_for(graph.checkpointer)
    async with db.read() as conn, conn.execute("SELECT anomaly_flags_json FROM agent_segment") as cur:
        (row,) = await cur.fetchall()
    assert "repeated_call" in json.loads(row["anomaly_flags_json"])


@pytest.mark.asyncio
async def test_ordinary_thread_past_three_hundred_rounds_not_braked_with_shadow_flag(setup_graph, tmp_path):
    events = [("write_file", {"file_path": "draft.txt", "text": str(i)},
               "File written successfully to draft.txt.", False) for i in range(300)]
    repeats = [call("write_file", {"file_path": "draft.txt", "text": "same"}, f"rep-{i}") for i in range(4)]
    final = [call("write_file", {"file_path": "result.txt", "text": "done"}, "extra"), AIMessage(content="done")]
    graph, _ = setup_graph([*repeats, *final], decision("complete", remaining=[], deliverables=[]))
    result = await graph.ainvoke(state(messages=_turn(tmp_path, events)), {**CFG, "recursion_limit": 400})
    assert (tmp_path / "result.txt").read_text() == "done"
    assert "reason_code" not in (result["messages"][-1].response_metadata or {})
    assert _rounds(result["messages"]) == 305
    db = test_request_scope.database_for(graph.checkpointer)
    async with db.read() as conn, conn.execute("SELECT anomaly_flags_json FROM agent_segment") as cur:
        (row,) = await cur.fetchall()
    assert "repeated_call" in json.loads(row["anomaly_flags_json"])
