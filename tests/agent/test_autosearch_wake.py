"""A detached search owes its owning conversation one durable end notice."""
import asyncio
import json
from types import SimpleNamespace

import pytest
import pytest_asyncio

from tests.agent.test_run_wake import _Client, _until
from tests.agent.test_run_workflow import adapter  # noqa: F401
from tests.helpers.state import seed_thread
from topdown_agent.agent import goal, run_wake
from topdown_agent.agent.tools.sweep import build_sweep_tools
from topdown_agent.repos import agent_requests
from topdown_agent.runtime.experimentalist import agent_bridge as bridge
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

TID = "neutral-conversation"


@pytest_asyncio.fixture
async def search(adapter, tmp_path, monkeypatch):  # noqa: F811
    from topdown_agent.agent import wake_delivery

    client = _Client()
    monkeypatch.setattr(run_wake, "available", lambda: True)
    monkeypatch.setattr(run_wake, "_client", lambda: client)
    monkeypatch.setattr(run_wake, "AUTOSEARCH_POLL_SECONDS", 0.01)
    monkeypatch.setattr(wake_delivery, "MAX_POLL_SECONDS", 0.02)
    monkeypatch.setattr(run_wake, "get_job_store", lambda: adapter._jm._store)
    monkeypatch.setattr(goal, "load", lambda _: None)
    store = ExperimentalistStore(adapter._jm._store)
    await seed_thread(adapter._jm._store, TID, adapter._workspace_root)
    async with adapter._jm._store.transaction() as tx:
        await agent_requests.insert(tx, {
            "thread_id": TID, "request_id": "req-approval", "state": "waiting_approval",
            "opened_by": "user", "user_message_id": "approval",
        })
    for name in ("synthetic.fasta", "synthetic.mzML"):
        (tmp_path / name).touch()
    output = tmp_path / "runs" / "neutral-search"
    output.mkdir(parents=True)
    monkeypatch.setattr(bridge, "_runner_pid_state", lambda _: "dead" if (output / "runner.done").exists() else "alive")
    starts = []

    async def start(self, **kw):
        starts.append(kw)
        await store.insert_run("neutral-search", "{}", state="RUNNING",
                               thread_id=kw["thread_id"], outputs_dir=str(output))
        return SimpleNamespace(run_id="neutral-search", pid=4242, outputs_dir=output,
                               log_path=output / "runner.log", config_path=output / "config.yaml")

    monkeypatch.setattr(bridge.SweepManager, "start_run", start)
    tools = {t.name: t for t in build_sweep_tools(adapter)}
    yield SimpleNamespace(client=client, store=store, output=output, tools=tools,
                          adapter=adapter, starts=starts)
    await run_wake.shutdown()


async def _start(search):
    return json.loads(await search.tools["start_autosearch"].ainvoke(
        {"fasta_path": "synthetic.fasta", "mzml_path": "synthetic.mzML", "goal_value": 10},
        {"configurable": {"thread_id": TID, "ui_lang": "en"}}))


async def _end(search, state, reason):
    (search.output / "results.json").write_text(json.dumps({
        "stop_reason": reason,
        "verification": {"decision": "error", "reason": "topfd: timeout after 1800 seconds"}
        if reason == "baseline_failed" else {"decision": "default"},
    }))
    cur = await search.store.get_run("neutral-search")
    assert cur is not None
    await search.store.update_run_state(
        "neutral-search", state, finished_at=True, expected_state=cur["state"],
    )
    (search.output / "runner.done").touch()


@pytest.mark.parametrize("verification,expected", [
    ({"validation": "holdout", "decision": "default",
      "reason": "no configuration beat the baseline during selection",
      "baseline_config": {"toppic": {}}, "incumbent_config": {"toppic": {"num_shift": 1}}},
     "default_no_candidate"),
    ({"validation": "holdout", "decision": "tuned", "reason": "held-out comparison",
      "baseline_config": {"toppic": {}}, "incumbent_config": {"toppic": {"num_shift": 2}},
      "baseline_heldout": 8, "incumbent_heldout": 10,
      "heldout_paired": {"gained": 2, "lost": 0, "delta": 2, "p_gain": 0.25}}, "paired"),
    (None, "unverified"),
    ({"validation": "holdout", "decision": "unverified", "reason": "synthetic verification failed",
      "baseline_config": {"toppic": {}}, "incumbent_config": {"toppic": {"num_shift": 2}},
      "baseline_heldout": 8, "incumbent_heldout": None}, "unverified"),
    ({"validation": "holdout", "decision": "default", "reason": "pair incomplete",
      "baseline_config": {"toppic": {}}, "incumbent_config": {"toppic": {"num_shift": 2}},
      "baseline_heldout": 8, "incumbent_heldout": 10,
      "heldout_paired": {"gained": 2, "lost": None, "delta": 2, "p_gain": 0.25}}, "unverified"),
])
async def test_report_distinguishes_default_pair_and_missing_verification(search, verification, expected):
    search.client.card = True
    await _start(search)
    best_config = ((verification or {}).get("incumbent_config")
                   or {"toppic": {"num_shift": 2}})
    (search.output / "results.json").write_text(json.dumps({
        "stop_reason": "degraded_limit", "best_config": best_config,
        "verification": verification,
    }))
    await search.store.update_run_state("neutral-search", "ABORTED", finished_at=True, expected_state="RUNNING")
    (search.output / "runner.done").touch()
    env = json.loads(await search.tools["inspect_autosearch"].ainvoke(
        {"run_id": "neutral-search", "view": "report"}, {"configurable": {"thread_id": TID}}))
    assert env["data"]["finalized"] is True
    summary = env["data"]["verification_summary"]
    assert summary["status"] == expected
    if expected == "default_no_candidate":
        assert "保留默认" in summary["reason"] and "无需" in summary["reason"]
        assert "配对完成" not in summary["reason"]
    elif expected == "paired":
        assert "配对完成" in summary["reason"]
    else:
        assert "未完成" in summary["reason"]
        assert "另起" in summary["next_action"] and "finish" not in summary["next_action"]
        if verification:
            assert verification["reason"] in summary["reason"]
        else:
            assert "degraded_limit" in summary["reason"]


async def test_terminal_report_waits_for_writer_without_calling_run_active(search):
    search.client.card = True
    await _start(search)
    await search.store.update_run_state("neutral-search", "ABORTED", finished_at=True, expected_state="RUNNING")
    env = json.loads(await search.tools["inspect_autosearch"].ainvoke(
        {"run_id": "neutral-search", "view": "report"}, {"configurable": {"thread_id": TID}}))
    assert env["data"]["finalized"] is False
    assert "尚未结束" not in env["message"]
    assert "等待" in env["data"]["verification_summary"]["next_action"]
    assert "收尾" not in env["data"]["verification_summary"]["next_action"]


@pytest.mark.parametrize("state,reason", [("COMPLETED", "cycle_cap_hit"),
                                          ("ABORTED", "baseline_failed"),
                                          ("ABORTED", "user_requested")])
async def test_idle_conversation_and_empty_jobs_wait_for_actual_search_end(search, state, reason):
    env = await _start(search)
    assert env["ok"], env
    run_row = await search.adapter._jm._store.get_run(run_id="neutral-search")
    assert run_row is not None and run_row["kind"] == "autosearch" and run_row["notify"] == 1
    assert await search.adapter._jm._store.list_nodes_by_job_group("neutral-search") == []
    await asyncio.sleep(0.05)
    assert search.client.created == []
    await search.store.update_run_state("neutral-search", "PAUSED", expected_state="RUNNING")
    await asyncio.sleep(0.05)
    assert search.client.created == [], "pause is resumable, not an ended search"
    await search.store.update_run_state("neutral-search", "RUNNING", expected_state="PAUSED")
    await _end(search, state, reason)
    await _until(lambda: bool(search.client.created))
    assert len(search.client.created) == 1
    notice = search.client.created[0]
    assert notice["thread_id"] == TID
    text = notice["input"]["messages"][0]["content"]
    assert state in text and reason in text
    if reason == "baseline_failed":
        assert "topfd: timeout" in text and '"ok":false' in text.replace(" ", "")
    assert len(search.starts) == 1


async def test_restart_and_lost_delivery_answer_do_not_resubmit_or_duplicate(search):
    await _start(search)
    run_row = await search.adapter._jm._store.get_run(run_id="neutral-search")
    assert run_row is not None and run_row["notify"] == 1, "no durable obligation to recover"
    await run_wake.shutdown()
    search.client.lose_answers = 1
    assert await run_wake.resume(lambda: search.adapter._jm._store) == 0
    await asyncio.sleep(0.02)
    await _end(search, "ABORTED", "baseline_failed")
    await _until(lambda: bool(search.client.created) and not run_wake.pending_for(TID))
    assert len(search.client.created) == 1 and len(search.starts) == 1


async def test_terminal_search_does_not_displace_an_approval_card(search):
    search.client.card = True
    await _start(search)
    run_row = await search.adapter._jm._store.get_run(run_id="neutral-search")
    assert run_row is not None and run_row["notify"] == 1
    await _end(search, "COMPLETED", "cycle_cap_hit")
    await asyncio.sleep(0.08)
    assert search.client.created == []
    assert run_wake.pending_for(TID)
    search.client.card = False
    await _until(lambda: bool(search.client.created))
    assert len(search.client.created) == 1


async def test_report_exposes_failure_reason_and_diagnostic_paths(search):
    await _start(search)
    await _end(search, "ABORTED", "baseline_failed")
    env = json.loads(await search.tools["inspect_autosearch"].ainvoke(
        {"run_id": "neutral-search", "view": "report", "response_format": "detailed"},
        {"configurable": {"thread_id": TID}}))
    assert env["data"].get("failure_reason") == "topfd: timeout after 1800 seconds"
    assert "stage_diagnostics" in env["data"]


async def test_terminal_state_waits_for_writer_instead_of_reporting_old_results(search, monkeypatch):
    seen = []
    original = bridge.SweepManager.get_status

    async def observed(self, run_id):
        status = await original(self, run_id)
        if status and status["state"] == "COMPLETED":
            seen.append(status)
        return status

    monkeypatch.setattr(bridge.SweepManager, "get_status", observed)
    await _start(search)
    (search.output / "results.json").write_text(json.dumps({"stop_reason": "old-attempt"}))
    await search.store.update_run_state("neutral-search", "COMPLETED", finished_at=True, expected_state="RUNNING")
    await _until(lambda: len(seen) >= 3 or bool(search.client.created))
    assert seen, "the observer must actually see the terminal row before this assertion"
    assert search.client.created == [], "a terminal row can precede the result writer"
    await _end(search, "COMPLETED", "cycle_cap_hit")
    await _until(lambda: bool(search.client.created))
    assert "old-attempt" not in str(search.client.created)


async def test_explicit_resume_after_report_keeps_a_new_delivery_obligation(search, monkeypatch):
    await _start(search)
    await _end(search, "INTERRUPTED", "runner_exited")
    await _until(lambda: bool(search.client.created) and not run_wake.pending_for(TID))

    async def resume(self, run_id, **kw):
        (search.output / "runner.done").unlink()
        (search.output / "results.json").unlink()
        await search.store.update_run_state(run_id, "RUNNING", expected_state="INTERRUPTED")
        return SimpleNamespace(run_id=run_id, pid=4242, outputs_dir=search.output)

    monkeypatch.setattr(bridge.SweepManager, "resume", resume)
    env = json.loads(await search.tools["control_autosearch"].ainvoke(
        {"run_id": "neutral-search", "action": "resume"},
        {"configurable": {"thread_id": TID}}))
    assert env["ok"], env
    run_row = await search.adapter._jm._store.get_run(run_id="neutral-search")
    assert run_row is not None and run_row["notify"] == 1, "the resumed execution also owes an outcome"
    await _end(search, "COMPLETED", "cycle_cap_hit")
    await _until(lambda: len(search.client.created) == 2)
    assert len(search.client.created) == 2
    ids = [r["input"]["messages"][0]["id"] for r in search.client.created]
    assert len(set(ids)) == 2


async def test_final_notice_refreshes_snapshot_after_the_writer_exits(search, monkeypatch):
    original_status = bridge.SweepManager.get_status
    probe = {"finalize": False}

    async def observed(self, run_id):
        status = await original_status(self, run_id)
        if status and status["state"] == "COMPLETED" and status.get("stop_reason") == "old-attempt":
            probe["finalize"] = True
        return status

    def runner_state(_):
        if probe["finalize"]:
            (search.output / "results.json").write_text(json.dumps({
                "stop_reason": "cycle_cap_hit", "verification": {"decision": "default"}}))
            (search.output / "runner.done").touch()
            probe["finalize"] = False
        return "dead" if (search.output / "runner.done").exists() else "alive"

    monkeypatch.setattr(bridge.SweepManager, "get_status", observed)
    monkeypatch.setattr(bridge, "_runner_pid_state", runner_state)
    await _start(search)
    (search.output / "results.json").write_text(json.dumps({
        "stop_reason": "old-attempt", "verification": {"decision": "error", "reason": "old-failure"}}))
    await search.store.update_run_state("neutral-search", "COMPLETED", finished_at=True, expected_state="RUNNING")
    await _until(lambda: bool(search.client.created))
    text = search.client.created[0]["input"]["messages"][0]["content"]
    assert "old-attempt" not in text and "old-failure" not in text
    assert "cycle_cap_hit" in text and '"ok":true' in text.replace(" ", "")
