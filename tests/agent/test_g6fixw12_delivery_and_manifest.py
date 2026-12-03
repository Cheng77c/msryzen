from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.agent.test_continuation_review_a2 import CFG, decision, setup_graph, state
from tests.agent.test_edit_workflow import _edit, adapter
from tests.agent.test_run_wake import _Client
from topdown_agent.agent import hooks, run_wake
from topdown_agent.runtime import sample_manifest as sm


JOB_ID = "c27460d75c94"
TAB_ID = "tab_9cc736b7"
SEQUENCE = [
    {"type": "tool", "name": "run_workflow", "content": json.dumps({
        "kind": "submission", "status": "PENDING", "data": {"job_group_id": JOB_ID, "tab_id": TAB_ID}})},
    {"type": "tool", "name": "bash", "content": json.dumps({
        "job_group_id": JOB_ID, "steps": [{"step_id": "search", "status": "COMPLETED"}],
        "finished_at": "2026-11-09T11:14:33.263023+00:00", "failed_at": None})
        + "\n\n[Command succeeded with exit code 0]"},
    {"type": "ai", "content": f"Completed steps: run_workflow: {JOB_ID}. Background work is pending.",
     "tool_calls": [], "response_metadata": {
         "task_continuation_stopped": "unverified", "reason_code": "waiting_background", "phase": "background"}},
]
ROWS = [{"file": "sample_a.mzML"}, {"file": "sample_b.mzML"}]
_PENDING_FOR = run_wake.pending_for


def _obligation() -> dict:
    return {"job_id": JOB_ID, "thread_id": "t1", "assistant_id": "agent", "config": {},
            "message_id": run_wake.notice_id(JOB_ID), "terminal": "COMPLETED", "report": "run ended"}


async def _deliver_outbox_job(tmp_path, monkeypatch, client, ob: dict | None = None) -> bool:
    from tests.helpers.state import make_job_store, state_env
    from topdown_agent.agent import wake_delivery
    from topdown_agent.repos import wake_outbox

    state_env(monkeypatch, tmp_path)
    ob = ob or _obligation()
    store = await make_job_store(tmp_path)
    try:
        async with store.database.write() as tx:
            await wake_outbox.enqueue(
                tx, notice_id=ob["job_id"], thread_id=ob["thread_id"], event="final",
                facts_json=json.dumps({
                    "event": "final", "job_id": ob["job_id"], "job_kind": "workflow",
                    "status": ob["terminal"], "is_last": True, "report": ob["report"],
                }),
            )
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        return not run_wake.pending_for(ob["thread_id"])
    finally:
        await store.close()


@pytest.mark.parametrize("metadata", [
    {"task_continuation_stopped": "unverified", "reason_code": "waiting_approval"},
    {"reason_code": "waiting_approval"},
    {"task_continuation_stopped": "unverified"},
    {"task_continuation_stopped": "needs_user"},
    {"llm_error": "RuntimeError"},
    {"system_generated": True},
    {"reason_code": "user_stopped"},
])
async def test_system_waiting_or_stop_does_not_discharge_delivery(tmp_path, monkeypatch, metadata):
    client = _Client()
    client.messages = copy.deepcopy(SEQUENCE)
    client.messages[-1]["response_metadata"] = metadata
    assert await _deliver_outbox_job(tmp_path, monkeypatch, client)
    assert len(client.created) == 1
    assert await _deliver_outbox_job(tmp_path, monkeypatch, client)
    assert len(client.created) == 1


async def test_a_model_written_terminal_summary_still_deduplicates(tmp_path, monkeypatch):
    client = _Client()
    client.messages = copy.deepcopy(SEQUENCE)
    client.messages.append({"type": "ai", "content": f"Run {JOB_ID} completed successfully.",
                            "tool_calls": [], "response_metadata": {"finish_reason": "stop"}})
    assert await _deliver_outbox_job(tmp_path, monkeypatch, client)
    assert client.created == []


async def test_a_model_fallback_notice_does_not_discharge_delivery(tmp_path, monkeypatch):
    client = _Client()
    client.messages = copy.deepcopy(SEQUENCE)
    client.messages[-1]["id"] = "model-fallback-request"
    client.messages[-1]["response_metadata"] = {}
    assert await _deliver_outbox_job(tmp_path, monkeypatch, client)
    assert len(client.created) == 1


async def test_a_user_hook_stop_is_marked_as_system_text(setup_graph, monkeypatch):
    async def dispatch(event, *args, **kwargs):
        return SimpleNamespace(block=event == hooks.USER_PROMPT_SUBMIT, reason=f"Wait for {JOB_ID}",
                               additional_context="", system_message="")

    monkeypatch.setattr(hooks, "dispatch_gate", dispatch)
    graph, _ = setup_graph([], decision())
    result = await graph.ainvoke(state(messages=[HumanMessage(id="request", content="Report the result.")]), CFG)
    stopped = result["messages"][-1]
    message = {"type": "ai", "content": stopped.content, "tool_calls": [],
               "response_metadata": stopped.response_metadata}
    assert not run_wake._already_reported([*SEQUENCE[:2], message], JOB_ID, "COMPLETED")


def test_a_system_reply_does_not_discharge_a_finished_search():
    run_id = "search-0123456789"
    finished_at = "2026-11-09T11:14:33+00:00"
    messages = [{"type": "tool", "name": "inspect_autosearch", "content": json.dumps({
        "ok": True, "kind": "autosearch_report", "data": {"run_id": run_id, "state": "COMPLETED",
        "finished_at": finished_at, "finalized": True, "results": {"result": "ready"}}})},
        {"type": "ai", "content": f"Waiting for {run_id}", "tool_calls": [],
         "response_metadata": {"task_continuation_stopped": "unverified"}}]
    assert not run_wake._autosearch_already_reported(messages, run_id, finished_at)
    messages.append({"type": "ai", "content": f"Search {run_id} completed.", "tool_calls": []})
    assert run_wake._autosearch_already_reported(messages, run_id, finished_at)


async def test_terminal_notice_leads_to_the_model_summary(setup_graph):
    candidate = f"Run {JOB_ID} completed successfully; the output is ready."
    graph, _ = setup_graph([AIMessage(content=candidate)],
                           decision("complete", remaining=[], next_step="", deliverables=[]))
    receipt, terminal, waiting = SEQUENCE
    messages = [
        HumanMessage(id="request", content="Run the job and report its result."),
        ToolMessage(name=receipt["name"], tool_call_id="submit", content=receipt["content"]),
        ToolMessage(name=terminal["name"], tool_call_id="read", content=terminal["content"]),
        AIMessage(content=waiting["content"], response_metadata=waiting["response_metadata"]),
        HumanMessage(id=run_wake.notice_id(JOB_ID), content="Automatic notice: the run has completed."),
    ]
    result = await graph.ainvoke(state(messages=messages), CFG)
    assert result["messages"][-1].content == candidate
    assert not result["messages"][-1].response_metadata.get("task_continuation_stopped")


async def _proposal(real_adapter, rows, name, call_id):
    ops = [{"op": "propose_samples", "name": name, "rows": rows}]
    envelope = await _edit(real_adapter, ops)
    assert envelope["ok"]
    entry = envelope["data"]["applied"][0]
    assert entry["status"] == "proposed"
    return entry, [AIMessage(content="", tool_calls=[{"id": call_id, "name": "edit_workflow",
                                                       "args": {"ops": ops}}]),
                   ToolMessage(name="edit_workflow", tool_call_id=call_id,
                               content=json.dumps(envelope, ensure_ascii=False))]


async def _review(setup_graph, real_adapter, messages, target, content_hash):
    seen = []
    candidate = f"Manifest {target['manifest_id']} version {target['version']} is confirmed."
    graph, model = setup_graph([], decision())
    setup_graph.adapter._jm._store = real_adapter._jm._store

    async def respond(model_messages, config=None, **kwargs):
        if any("Ordinary task completion review" in str(message.content) for message in model_messages):
            facts = json.loads(model_messages[-1].content)
            seen.append(facts)
            matches = [item for item in facts.get("sample_manifest_states", [])
                       if item.get("manifest_id") == target["manifest_id"]
                       and item.get("version") == target["version"]
                       and item.get("content_hash") == content_hash]
            confirmed = len(matches) == 1 and matches[0]["status"] == "confirmed"
            result = (decision("complete", remaining=[], next_step="", deliverables=[]) if confirmed
                      else decision("needs_user", remaining=["confirm the sample manifest"], next_step="",
                                    blocker="The sample manifest needs confirmation.", independent_actions=[]))
            return AIMessage(content=json.dumps(result))
        return AIMessage(content=candidate)

    model.ainvoke = respond
    result = await graph.ainvoke(state(messages=messages), CFG)
    return result, seen, candidate


def _notice(entry):
    ident = f"samples_{entry['manifest_id']}_v{entry['version']}"
    return HumanMessage(id=run_wake.notice_id(ident), content="Automatic notice: the sample list was confirmed.")


