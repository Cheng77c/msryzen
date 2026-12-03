"""Late notices retain the request for review without hiding new outcomes."""
import asyncio
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.agent.test_continuation_review_a2 import CFG, decision, setup_graph, state  # noqa: F401
from tests.agent.test_run_wake import _Client
from topdown_agent.agent import run_wake


def conversion(task, target, status, start, end):
    return {"task_id": task, "output_path": target, "status": status,
            "submitted_at": f"2026-01-01T00:00:{start:02}+00:00",
            "completed_at": f"2026-01-01T00:00:{end:02}+00:00"}


def obligation(result):
    return {"source": "conversion", "thread_id": "t1", "assistant_id": "agent", "config": {},
            "job_id": result["task_id"], "message_id": run_wake.notice_id(result["task_id"]),
            "terminal": result["status"], "data": result, "conversion_result": {"data": result},
            "report": "finished"}


def tool(result):
    return {"type": "tool", "name": "convert_library", "content": json.dumps(result)}


class HistoryClient(_Client):
    def __init__(self):
        super().__init__()
        self.updates = []

        async def get_state(thread_id):
            return {"values": {"messages": self.messages}, "tasks": []}

        async def update_state(thread_id, values, **kwargs):
            self.updates.append(values)
            self.messages.extend(values["messages"])

        self.threads.update_state = update_state
        self.threads.get_state = get_state


def workflow(job):
    return {"job_id": job, "thread_id": "t1", "assistant_id": "agent", "config": {},
            "message_id": run_wake.notice_id(job), "report": f"{job} ended.", "terminal": "COMPLETED"}


def reported_workflow(job):
    return [
        {"type": "tool", "name": "run_workflow", "content": json.dumps({"data": {"job_group_id": job}})},
        {"type": "tool", "name": "bash", "content": json.dumps({"job_group_id": job, "status": "COMPLETED"})},
        {"type": "ai", "content": f"{job} completed and was delivered.", "tool_calls": []},
    ]


async def _deliver_conv_or_job(tmp_path, client, ob: dict, *, monkeypatch) -> bool:
    from tests.helpers.state import make_job_store, state_env
    from topdown_agent.agent import wake_delivery
    from topdown_agent.repos import wake_outbox

    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        nid = ob["job_id"]
        facts = {
            "event": "final", "job_id": nid, "job_kind": ob.get("source") or "workflow",
            "status": ob.get("terminal") or "COMPLETED", "is_last": True,
            **({"source": ob["source"]} if ob.get("source") else {}),
            **({"data": ob["data"]} if ob.get("data") is not None else {}),
            **({"conversion_result": ob["conversion_result"]} if ob.get("conversion_result") else {}),
            **({"report": ob["report"]} if ob.get("report") else {}),
        }
        async with store.database.write() as tx:
            await wake_outbox.enqueue(
                tx, notice_id=nid, thread_id=ob["thread_id"], event="final",
                facts_json=json.dumps(facts),
            )
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        return not run_wake.pending_for(ob["thread_id"])
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_superseded_and_reported_notice_is_only_added_to_history(monkeypatch, tmp_path):
    old = conversion("conversion-old", "out/result.tsv", "failed", 1, 2)
    newer = conversion("conversion-new", "out/result.tsv", "converted", 3, 4)
    client = HistoryClient()
    client.messages = [tool(old), tool(newer),
                       {"type": "ai", "content": "out/result.tsv converted; report and package delivered.", "tool_calls": []}]
    assert await _deliver_conv_or_job(tmp_path, client, obligation(old), monkeypatch=monkeypatch)
    assert client.created == []
    [update] = client.updates
    [notice] = update["messages"]
    assert notice["id"] == run_wake.notice_id(old["task_id"])
    assert "Historical result" in notice["content"]


@pytest.mark.asyncio
async def test_unrelated_reply_does_not_cover_the_conversion(monkeypatch, tmp_path):
    old = conversion("conversion-old", "out/result.tsv", "failed", 1, 2)
    newer = conversion("conversion-new", "out/result.tsv", "converted", 3, 4)
    client = HistoryClient()
    client.messages = [tool(old), tool(newer),
                       {"type": "ai", "content": "The unrelated chart is ready.", "tool_calls": []}]
    assert await _deliver_conv_or_job(tmp_path, client, obligation(old), monkeypatch=monkeypatch)
    assert len(client.created) == 1 and not client.updates


@pytest.mark.asyncio
async def test_own_conversion_result_already_covered_is_only_history(monkeypatch, tmp_path):
    done = conversion("conversion-done", "out/result.tsv", "converted", 1, 2)
    client = HistoryClient()
    client.messages = [tool(done),
                       {"type": "ai", "content": "Converted out/result.tsv and delivered it.", "tool_calls": []}]
    assert await _deliver_conv_or_job(tmp_path, client, obligation(done), monkeypatch=monkeypatch)
    assert not client.created and client.messages[-1]["id"] == run_wake.notice_id(done["task_id"])


@pytest.mark.asyncio
async def test_already_reported_workflow_is_added_to_history(monkeypatch, tmp_path):
    job = "workflow-1234"
    client = HistoryClient()
    client.messages = reported_workflow(job)
    assert await _deliver_conv_or_job(tmp_path, client, workflow(job), monkeypatch=monkeypatch)
    assert client.created == []
    assert client.messages[-1]["id"] == run_wake.notice_id(job)


@pytest.mark.asyncio
@pytest.mark.parametrize("new_result", [
    conversion("conversion-failed", "out/result.tsv", "failed", 5, 6),
    conversion("conversion-other", "out/other.tsv", "converted", 5, 6),
])
async def test_new_failure_or_different_target_still_wakes(monkeypatch, tmp_path, new_result):
    previous = conversion("conversion-reported", "out/result.tsv", "converted", 1, 2)
    client = HistoryClient()
    client.messages = [tool(previous),
                       {"type": "ai", "content": "The report and package are delivered.", "tool_calls": []}]
    assert await _deliver_conv_or_job(tmp_path, client, obligation(new_result), monkeypatch=monkeypatch)
    assert len(client.created) == 1 and client.updates == []
    [notice] = client.created[0]["input"]["messages"]
    assert new_result["task_id"] in notice["content"]
    assert "Report this task's outcome" not in notice["content"]


@pytest.mark.asyncio
async def test_direct_user_followup_is_a_normal_turn(setup_graph):
    graph, model = setup_graph([AIMessage(content="Here is the requested update.")],
                               decision("complete", remaining=[], next_step="", deliverables=[]))
    result = await graph.ainvoke(state(messages=[
        HumanMessage(id="first", content="Prepare the report."),
        AIMessage(content="The report was delivered."),
        HumanMessage(id="followup", content="Please explain the report's conclusion."),
    ]), CFG)
    assert model.calls
    assert result["request_id"] == "req-followup"
