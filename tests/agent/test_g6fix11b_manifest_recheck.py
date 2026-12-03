"""Review the current sample-list state across a resumed conversation."""
from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.agent.test_continuation_review_a2 import CFG, decision, setup_graph, state
from tests.agent.test_edit_workflow import _edit, adapter
from tests.agent.test_g6fixw12_delivery_and_manifest import ROWS, _proposal
from topdown_agent.agent import continuation, run_wake
from topdown_agent.runtime import sample_manifest as sm


async def _conversation(adapter, *, confirmed=True):
    entry, proposal = await _proposal(adapter, ROWS, "samples", "propose")
    original = await sm.get_version(adapter._jm._store, entry["manifest_id"], entry["version"])
    request = HumanMessage(id="request", content=(
        "Propose a sample list, then use it after confirmation. "
        "Finish with one line containing the list ID and the sample count."))
    waiting = continuation.skipped_reply(AIMessage(content=""), [request, *proposal], "en",
                                         denied=False, background=True, approval=False)
    waiting.response_metadata.update(reason_code="waiting_background", phase="background")
    messages = [request, *proposal, waiting]
    if confirmed:
        await sm.decide(adapter._jm._store, entry["manifest_id"], entry["version"],
                        to=sm.CONFIRMED, actor="user")
        ident = f"samples_{entry['manifest_id']}_v{entry['version']}"
        messages.append(HumanMessage(id=run_wake.notice_id(ident), content=(
            f"[Automatic notice, not written by the user] Sample manifest {entry['manifest_id']} "
            f"v{entry['version']} has been confirmed by the user ({len(ROWS)} samples).")))
    op = {"op": "set_samples", "manifest_id": entry["manifest_id"], "version": entry["version"]}
    envelope = await _edit(adapter, [op], json.loads(proposal[-1].content)["data"]["tab_id"])
    messages.extend([
        AIMessage(content="", tool_calls=[{"id": "set", "name": "edit_workflow", "args": {"ops": [op]}}]),
        ToolMessage(name="edit_workflow", tool_call_id="set", content=json.dumps(envelope)),
    ])
    return entry, original["content_hash"], messages


def _needs_confirmation(entry, **extra):
    reason = (f"User confirmation of sample manifest {entry['manifest_id']} "
              f"version {entry['version']} is still required before completion.")
    return decision("needs_user", remaining=[reason],
                    blocker="No user confirmation notification is present, and the tool receipts conflict "
                            "between proposed and confirmed manifest status.",
                    remaining_inputs=[f"User confirmation of manifest {entry['manifest_id']} "
                                      f"version {entry['version']} in the sample list interface"],
                    next_step="Ask the user to confirm the submitted sample manifest in the sample list "
                              "interface; after confirmation notification, verify/set_samples and reply.",
                    independent_actions=[], **extra)


async def _run(setup_graph, adapter, messages, entry, responses):
    candidate = f"MANIFEST-CONFIRMED {entry['manifest_id']} {len(ROWS)}"
    graph, model = setup_graph([], decision())
    setup_graph.adapter._jm._store = adapter._jm._store
    reviews = []
    answers = iter(responses)

    async def respond(model_messages, config=None, **kwargs):
        if any("Ordinary task completion review" in str(m.content) for m in model_messages):
            reviews.append(json.loads(model_messages[-1].content))
            answer = next(answers)
            return AIMessage(content=json.dumps(answer)) if isinstance(answer, dict) else AIMessage(content=answer)
        return AIMessage(content=candidate)

    model.ainvoke = respond
    result = await graph.ainvoke(state(messages=messages), CFG)
    return result, reviews, candidate


