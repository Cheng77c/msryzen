"""Stop text separates current evidence from unresolved earlier attempts."""
from __future__ import annotations

import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from topdown_agent.agent import continuation
from tests.agent.test_continuation_review_a2 import setup_graph  # noqa: F401


def _turn(*events):
    messages = [HumanMessage(content="Inspect the requested output.", id="request")]
    for index, (name, args, receipt) in enumerate(events):
        ident = f"call-{index}"
        messages.extend([
            AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": ident}]),
            ToolMessage(name=name, tool_call_id=ident,
                        content=json.dumps(receipt) if isinstance(receipt, dict) else receipt),
        ])
    return messages


def _reply(messages, **overrides):
    rec = {"request": "Inspect the result", "remaining": ["Verify results/report.xml"],
           "blocker": "The output results/report.xml is empty.",
           "attempted": ["Visualize the results; run_workflow() returned a failure."]}
    rec.update(overrides)
    return continuation.stopped(rec, "no_progress", messages, "en")


