"""The completion check and an AutoSearch that completed unverified (DEC-369 V1).

A run that completed with verification.decision=unverified cannot be verified by any
tool any more (finish and resume refuse a completed run). A check that still asks for
the verification spends the continuation allowance on a step nobody can take. The run's
state is read from the receipts' structured fields. The check also gets the earlier
successful executions of the turn, so verification done early is not taken for a note.
"""
from __future__ import annotations

import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool

from topdown_agent.agent import continuation
from topdown_agent.agent.tools.file_ops import build_file_tools
from tests.agent.test_continuation_review_a2 import CFG, ScriptedModel, call, decision, setup_graph  # noqa: F401
from tests.helpers.request_scope import build_test_graph

OK = "[Command succeeded with exit code 0]"


def _report(decision_value: str, state: str = "COMPLETED", run_id: str = "autosearch-r1") -> str:
    return json.dumps({"ok": True, "kind": "autosearch_report", "message": "ready", "allowed_actions": [],
                       "data": {"run_id": run_id, "state": state, "finalized": state == "COMPLETED",
                                "results": {"verification": {"decision": decision_value}}}})


def _inspect_tool(decision_value: str):
    async def inspect_autosearch(view: str = "report", run_id: str = "") -> str:
        return _report(decision_value)
    return StructuredTool.from_function(coroutine=inspect_autosearch, name="inspect_autosearch",
                                        description="synthetic report")


def _state():
    return {"messages": [HumanMessage(content="Optimize the search parameters and confirm the gain on held-out data.",
                                      id="request")], "approval_mode": "auto"}


def _review():
    return decision("continue", remaining=["verify the candidate on the held-out half"],
                    next_step="run the held-out verification of the candidate", unverifiable_only=True)


async def _run(setup_graph, decision_value):
    model = ScriptedModel([call("inspect_autosearch", {"view": "report", "run_id": "autosearch-r1"}, "i1"),
                           AIMessage(content="The run ended unverified; the defaults are kept.")], _review())
    tools = [*build_file_tools(setup_graph.adapter), _inspect_tool(decision_value)]
    graph = build_test_graph(model, tools, setup_graph.adapter)
    return await graph.ainvoke(_state(), CFG), model


async def test_an_unverified_completed_run_is_not_sent_back_for_verification(setup_graph):
    result, model = await _run(setup_graph, "unverified")
    assert len(model.calls) == 2
    assert result["messages"][-1].content == "The run ended unverified; the defaults are kept."


def _tool_turn(*pairs):
    msgs = []
    for i, (name, args, content) in enumerate(pairs):
        msgs.append(AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"c{i}"}]))
        msgs.append(ToolMessage(content=content, name=name, tool_call_id=f"c{i}"))
    return msgs


