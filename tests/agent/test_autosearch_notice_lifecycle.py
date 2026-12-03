"""End notices follow the current search execution and the conversation's replies."""
import asyncio
import json

from tests.agent.test_autosearch_wake import search, _start, _end, TID  # noqa: F401
from tests.agent.test_run_workflow import adapter  # noqa: F401
from tests.agent.test_run_wake import _until
import pytest
from topdown_agent.agent import run_wake
from topdown_agent.runtime.experimentalist import agent_bridge as bridge


def _pending_notices(s) -> list[dict]:
    import sqlite3
    from pathlib import Path

    db = Path(s.adapter._jm._store._db_path)
    if not db.is_file():
        return []
    with sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute("SELECT * FROM wake_outbox WHERE delivered_at IS NULL").fetchall()
        except sqlite3.OperationalError:
            return []
        return [dict(r) | json.loads(r["facts_json"] or "{}") for r in rows]


async def test_reported_autosearch_does_not_reopen_after_a_new_message(search):
    search.client.runs_on_thread = [{"run_id": "user-turn", "status": "running"}]
    started = await _start(search)
    await _end(search, "COMPLETED", "cycle_cap_hit")
    await _until(lambda: any(ob.get("job_id") == "neutral-search" for ob in _pending_notices(search)))
    inspected = json.loads(await search.tools["inspect_autosearch"].ainvoke(
        {"run_id": "neutral-search", "view": "report"}, {"configurable": {"thread_id": TID}}))
    search.client.messages = [
        {"type": "tool", "name": "start_autosearch", "content": json.dumps(started)},
        {"type": "tool", "name": "inspect_autosearch", "content": json.dumps(inspected)},
        {"type": "ai", "content": "neutral-search completed with cycle_cap_hit; its recorded results are reported.",
         "tool_calls": []},
        {"type": "human", "content": "Now help me with a separate table.", "id": "new-user-message"},
        {"type": "ai", "content": "I will work on the separate table.", "tool_calls": []},
    ]
    search.client.runs_on_thread = []
    await _until(lambda: not run_wake.pending_for(TID))
    assert not run_wake.pending_for(TID)
    assert not search.client.created, "A reported AutoSearch outcome must not reopen after a newer user request"


async def test_resume_does_not_deliver_an_earlier_interrupted_snapshot(search, monkeypatch):
    # the test process holds the state directory: the runner would call back to it
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:9")
    search.client.card = True
    await _start(search)
    await _end(search, "INTERRUPTED", "interrupted-attempt")
    await _until(lambda: any(ob.get("job_id") == "neutral-search" for ob in _pending_notices(search)))
    assert any(ob.get("job_id") == "neutral-search" for ob in _pending_notices(search))
    (search.output / "config.yaml").write_text("run_id: neutral-search\n")

    async def fake_process_launch(**kwargs):
        (search.output / "runner.done").unlink()
        await search.store.mark_started("neutral-search")
        return 4242

    monkeypatch.setattr(bridge, "_respawn_runner", fake_process_launch)
    resumed = json.loads(await search.tools["control_autosearch"].ainvoke(
        {"run_id": "neutral-search", "action": "resume"}, {"configurable": {"thread_id": TID}}))
    assert resumed["ok"], resumed
    search.client.messages = [{"type": "human", "content": "Resume the interrupted search.",
                               "id": "new-resume-message"}]
    search.client.card = False
    await asyncio.sleep(0.08)
    row = await search.store.get_run("neutral-search")
    run_row = await search.adapter._jm._store.get_run(run_id="neutral-search")
    assert row["state"] == "RUNNING"
    assert not search.client.created, "An interrupted snapshot must not be delivered for the resumed RUNNING search"
    assert run_row is not None and run_row["notify"] == 1 and not run_wake.pending_for(TID)
    await _end(search, "COMPLETED", "cycle_cap_hit")
    await _until(lambda: not run_wake.pending_for(TID))
    assert len(search.client.created) == 1
    content = search.client.created[0]["input"]["messages"][0]["content"]
    assert "cycle_cap_hit" in content and "interrupted-attempt" not in content


async def test_delivery_rechecks_a_persisted_snapshot_after_resume(search):
    search.client.card = True
    await _start(search)
    await _end(search, "INTERRUPTED", "interrupted-attempt")
    await _until(lambda: any(ob.get("job_id") == "neutral-search" for ob in _pending_notices(search)))
    assert any(ob.get("job_id") == "neutral-search" for ob in _pending_notices(search))
    await run_wake.shutdown()
    await search.store.update_run_state("neutral-search", "RUNNING", expected_state="INTERRUPTED")
    (search.output / "runner.done").unlink()
    search.client.card = False
    await run_wake.resume(lambda: search.adapter._jm._store)
    await asyncio.sleep(0.08)
    assert not search.client.created, "A persisted report must be checked against the current execution"
    await _end(search, "COMPLETED", "cycle_cap_hit")
    await _until(lambda: not run_wake.pending_for(TID))
    assert len(search.client.created) == 1
    content = search.client.created[0]["input"]["messages"][0]["content"]
    assert "cycle_cap_hit" in content and "interrupted-attempt" not in content


@pytest.mark.parametrize("case", ["receipt_only", "different_run", "live", "no_reply", "unnamed_reply"])
async def test_unreported_autosearch_still_gets_its_notice(search, case):
    search.client.card = True
    started = await _start(search)
    await _end(search, "COMPLETED", "cycle_cap_hit")
    inspected = json.loads(await search.tools["inspect_autosearch"].ainvoke(
        {"run_id": "neutral-search", "view": "report"}, {"configurable": {"thread_id": TID}}))
    if case == "different_run":
        inspected["data"]["run_id"] = "another-search"
    if case == "live":
        inspected["data"]["state"] = "RUNNING"
    messages = [{"type": "tool", "name": "start_autosearch", "content": json.dumps(started)}]
    if case != "receipt_only":
        messages.append({"type": "tool", "name": "inspect_autosearch", "content": json.dumps(inspected)})
    if case != "no_reply":
        messages.append({"type": "ai", "content": "Done." if case == "unnamed_reply" else "neutral-search is done.",
                         "tool_calls": []})
    search.client.messages = messages
    search.client.card = False
    await _until(lambda: not run_wake.pending_for(TID))
    assert len(search.client.created) == 1


async def test_report_before_resume_does_not_suppress_the_new_execution(search, monkeypatch):
    # the test process holds the state directory: the runner would call back to it
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:9")
    search.client.card = True
    started = await _start(search)
    await _end(search, "INTERRUPTED", "interrupted-attempt")
    inspected = json.loads(await search.tools["inspect_autosearch"].ainvoke(
        {"run_id": "neutral-search", "view": "report"}, {"configurable": {"thread_id": TID}}))
    search.client.messages = [
        {"type": "tool", "name": "start_autosearch", "content": json.dumps(started)},
        {"type": "tool", "name": "inspect_autosearch", "content": json.dumps(inspected)},
        {"type": "ai", "content": "neutral-search was interrupted; its recorded results are reported.",
         "tool_calls": []},
    ]
    (search.output / "config.yaml").write_text("run_id: neutral-search\n")

    async def fake_process_launch(**kwargs):
        (search.output / "runner.done").unlink()
        (search.output / "queue.json").write_text('{"queued": true}')
        return 4242

    monkeypatch.setattr(bridge, "_respawn_runner", fake_process_launch)
    resumed = json.loads(await search.tools["control_autosearch"].ainvoke(
        {"run_id": "neutral-search", "action": "resume"}, {"configurable": {"thread_id": TID}}))
    assert resumed["ok"], resumed
    search.client.messages.append({"type": "tool", "name": "control_autosearch", "content": json.dumps(resumed)})
    search.client.card = False
    await _end(search, "INTERRUPTED", "second-interruption")
    await _until(lambda: not run_wake.pending_for(TID))
    assert len(search.client.created) == 1
    assert "second-interruption" in search.client.created[0]["input"]["messages"][0]["content"]
