"""Conversion receipts and delayed notices retain their task identity and order."""
import json

from langchain_core.messages import ToolMessage

from tests.agent.test_continuation_review_a2 import CFG, decision, setup_graph, state  # noqa: F401
from tests.agent.test_g6merge7_conversion_wake import (  # noqa: F401
    THREAD, _cfg, _notices, _start, _tool, _until, wake,
)
from tests.agent.test_run_wake import _Client
from topdown_agent.agent import run_wake
from topdown_agent.agent.compaction_config import TOOL_RESULT_SPILL_CHARS
from topdown_agent.agent.graph import _apply_l0_to_tool_messages
from tests.helpers.state import state_env


def _tool_message(result):
    return {"type": "tool", "name": "convert_library", "content": json.dumps(result)}


async def test_late_failed_notice_keeps_the_newer_success_as_the_current_result(wake, tmp_path, file_workspace):
    tool = await _tool(tmp_path, file_workspace)
    wake.client.runs_on_thread.append({"run_id": "busy", "status": "running"})
    first = await _start(tool, wake)
    wake.fail.touch()
    wake.gate.touch()
    failed = json.loads(await tool.ainvoke(
        {"action": "status", "output_path": "out/lib.tsv", "wait_s": 20}, _cfg()))
    assert failed["status"] == "failed"
    wake.fail.unlink()
    succeeded = await _start(tool, wake, wait=True)
    assert succeeded["status"] == "converted"

    final_answer = f"Conversion of {succeeded['output_path']} succeeded; report and package were delivered."
    wake.client.messages = [_tool_message(first), _tool_message(failed), _tool_message(succeeded),
                            {"type": "ai", "content": final_answer, "tool_calls": []}]
    wake.client.runs_on_thread.clear()
    assert await _until(lambda: len(wake.client.state_updates) == 1)
    assert not wake.client.created
    [delivered] = wake.client.state_updates[0]["messages"]
    notice = delivered["content"]
    assert "Historical result" in notice, notice
    assert "do not describe it as the latest result" not in notice.lower(), notice
    assert first["job_ref"]["id"] == failed["task_id"] != succeeded["task_id"]
    assert failed["completed_at"] < succeeded["completed_at"]
    assert failed["task_id"] in notice and succeeded["task_id"] in notice
    assert failed["submitted_at"] in notice and succeeded["completed_at"] in notice
    assert '"status": "converted"' in notice
    assert "Reply in the language" not in notice
    assert wake.client.messages[-2]["content"] == final_answer
    assert await _until(lambda: not run_wake.pending_for(THREAD))


async def test_two_unreported_tasks_each_deliver_their_own_notice(wake, tmp_path, file_workspace):
    tool = await _tool(tmp_path, file_workspace)
    first = await _start(tool, wake)
    second = json.loads(await tool.ainvoke(
        {"source_path": str(wake.source), "output_path": "out/other.tsv"}, _cfg()))
    wake.gate.touch()
    assert await _until(lambda: len(wake.client.created) == 2)
    notices = _notices(wake.client)
    first_id, second_id = first["job_ref"]["id"], second["job_ref"]["id"]
    assert first_id and second_id and first_id != second_id
    assert len({notice["id"] for notice in notices}) == 2
    s1 = json.loads(await tool.ainvoke({"action": "status", "output_path": "out/lib.tsv"}, _cfg()))
    s2 = json.loads(await tool.ainvoke({"action": "status", "output_path": "out/other.tsv"}, _cfg()))
    for tid, sub_at in ((first_id, s1["submitted_at"]), (second_id, s2["submitted_at"])):
        [notice] = [n for n in notices if tid in n["content"]]
        assert sub_at in notice["content"]
        assert "Historical result" not in notice["content"]
        assert "Reply in the language" not in notice["content"]
    assert await _until(lambda: not run_wake.pending_for(THREAD))


async def test_status_keeps_identity_after_the_adapter_is_rebuilt(wake, tmp_path, file_workspace):
    wake.gate.touch()
    completed = await _start(await _tool(tmp_path, file_workspace), wake, wait=True)
    status = json.loads(await (await _tool(tmp_path, file_workspace)).ainvoke(
        {"action": "status", "output_path": "out/lib.tsv"}, _cfg()))
    assert status["status"] == "converted"
    for key in ("task_id", "submitted_at", "completed_at", "output_path"):
        assert status[key] == completed[key]


async def _deliver_conv(tmp_path, monkeypatch, client, ob: dict) -> bool:
    from tests.helpers.state import make_job_store, state_env
    from topdown_agent.agent import wake_delivery
    from topdown_agent.repos import wake_outbox

    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        nid = ob["job_id"]
        facts = {
            "event": "final", "job_id": nid, "job_kind": "conversion", "source": "conversion",
            "status": ob["terminal"], "data": ob["data"],
            "conversion_result": ob["conversion_result"], "report": ob["report"], "is_last": True,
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


async def test_a_newer_result_for_another_target_does_not_supersede_this_task(tmp_path, monkeypatch):
    client = _Client()
    original = {"task_id": "conversion_first", "output_path": "/workspace/first.tsv",
                "submitted_at": "2026-01-01T00:00:01+00:00",
                "completed_at": "2026-01-01T00:00:02+00:00", "status": "failed"}
    other = {"task_id": "conversion_second", "output_path": "/workspace/second.tsv",
             "submitted_at": "2026-01-01T00:00:03+00:00",
             "completed_at": "2026-01-01T00:00:04+00:00", "status": "converted"}
    client.messages = [_tool_message(other), {"type": "ai", "content": "Second task completed.", "tool_calls": []}]
    ob = {"source": "conversion", "thread_id": "t1", "assistant_id": "agent", "config": {},
          "job_id": original["task_id"], "message_id": run_wake.notice_id(original["task_id"]),
          "terminal": "failed", "data": original, "conversion_result": {"data": original}, "report": "finished"}
    assert await _deliver_conv(tmp_path, monkeypatch, client, ob)
    [notice] = _notices(client)
    assert "Task ID: conversion_first" in notice["content"]
    assert "Historical result" not in notice["content"]


async def test_an_empty_reply_does_not_archive_an_unreported_notice(tmp_path, monkeypatch):
    client = _Client()
    original = {"task_id": "conversion_first", "output_path": "/workspace/result.tsv",
                "submitted_at": "2026-01-01T00:00:01+00:00",
                "completed_at": "2026-01-01T00:00:02+00:00", "status": "failed"}
    newer = {**original, "task_id": "conversion_second", "status": "converted",
             "submitted_at": "2026-01-01T00:00:03+00:00",
             "completed_at": "2026-01-01T00:00:04+00:00"}
    client.messages = [_tool_message(newer), {"type": "ai", "content": "", "tool_calls": []}]
    ob = {"source": "conversion", "thread_id": "t1", "assistant_id": "agent", "config": {},
          "job_id": original["task_id"], "message_id": run_wake.notice_id(original["task_id"]),
          "terminal": "failed", "data": original, "conversion_result": {"data": original}, "report": "finished"}
    assert await _deliver_conv(tmp_path, monkeypatch, client, ob)
    [notice] = _notices(client)
    assert "Historical result" in notice["content"]


async def test_spilled_status_still_places_the_older_notice_in_history(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    original = {"task_id": "conversion_first", "output_path": "/workspace/result.tsv",
                "submitted_at": "2026-01-01T00:00:01+00:00",
                "completed_at": "2026-01-01T00:00:02+00:00", "status": "failed"}
    newer = {**original, "task_id": "conversion_second", "status": "converted",
             "submitted_at": "2026-01-01T00:00:03+00:00",
             "completed_at": "2026-01-01T00:00:04+00:00",
             "detail": "x" * (TOOL_RESULT_SPILL_CHARS + 1)}
    result = ToolMessage(content=json.dumps(newer), name="convert_library", tool_call_id="call-new")
    [spilled] = _apply_l0_to_tool_messages([result], workspace_root=str(tmp_path), thread_id="t")
    assert spilled.content.startswith("<persisted-tool-result")
    client = _Client()
    client.messages = [{"type": "tool", "name": spilled.name, "content": spilled.content,
                        "response_metadata": spilled.response_metadata},
                       {"type": "ai", "content": "conversion_second completed.", "tool_calls": []}]
    ob = {"source": "conversion", "thread_id": "t1", "assistant_id": "agent", "config": {},
          "job_id": original["task_id"], "message_id": run_wake.notice_id(original["task_id"]),
          "terminal": "failed", "data": original, "conversion_result": {"data": original}, "report": "finished"}
    assert await _deliver_conv(tmp_path, monkeypatch, client, ob)
    assert not client.created
    [notice] = client.state_updates[0]["messages"]
    assert "Historical result" in notice["content"]


async def test_same_scoped_step_is_historical_but_another_tab_is_not(tmp_path, monkeypatch):
    original = {"task_id": "conversion_first", "output_path": "/workspace/first.tsv",
                "tab_id": "tab-a", "step_id": "step-1", "status": "failed",
                "submitted_at": "2026-01-01T00:00:01+00:00", "completed_at": "2026-01-01T00:00:02+00:00"}
    for tab, historical in (("tab-a", True), ("tab-b", False)):
        case_dir = tmp_path / tab
        state_env(monkeypatch, case_dir)
        newer = {**original, "task_id": "conversion_second", "output_path": "/workspace/second.tsv",
                 "tab_id": tab, "status": "converted", "submitted_at": "2026-01-01T00:00:03+00:00",
                 "completed_at": "2026-01-01T00:00:04+00:00", "detail": "x" * (TOOL_RESULT_SPILL_CHARS + 1)}
        result = ToolMessage(content=json.dumps(newer), name="convert_library", tool_call_id=f"call-{tab}")
        [spilled] = _apply_l0_to_tool_messages([result], workspace_root=str(case_dir), thread_id="t")
        client = _Client()
        client.messages = [{"type": "tool", "name": spilled.name, "content": spilled.content,
                            "response_metadata": spilled.response_metadata},
                           {"type": "ai", "content": "conversion_second completed.", "tool_calls": []}]
        ob = {"source": "conversion", "thread_id": "t1", "assistant_id": "agent", "config": {},
              "job_id": original["task_id"], "message_id": run_wake.notice_id(original["task_id"]),
              "terminal": "failed", "data": original, "conversion_result": {"data": original}, "report": "finished"}
        assert await _deliver_conv(case_dir, monkeypatch, client, ob)
        [notice] = (client.state_updates[0]["messages"] if historical else _notices(client))
        assert bool(client.state_updates) is historical
        assert bool(client.created) is not historical
        assert ("Historical result" in notice["content"]) is historical
