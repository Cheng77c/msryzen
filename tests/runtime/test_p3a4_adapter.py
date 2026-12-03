"""P3-A4: the glue between the runner's facts, the run's state and the second pass (adapter, REST).

The runner is a stub that records what it was given (the real runner's second pass is covered by
test_p3a4_second_pass.py); everything else — store, state machine, tasks, REST — is real."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.runtime import run_table
from topdown_agent.runtime.dag_runner import StepRun, WorkflowRef
from tests.runtime.test_group_cancel_and_tables import _until, env  # noqa: F401
from tests.helpers.state import seed_thread

FAIL = {"step_id": "convert", "label": "convert[B]", "shard": "B", "sample_key": "B",
        "node_id": None, "status": "FAILED", "error_code": "EXIT", "error_message": "boom"}


def _ref(group: str, *, fail: bool) -> WorkflowRef:
    steps = [StepRun("convert[A]", "msconvert", "n-a", "COMPLETED", "/o")]
    if fail:
        steps.append(StepRun("convert[B]", "msconvert", "n-b", "FAILED", "/o", error="boom"))
    return WorkflowRef(
        job_group_id=group, template_id="t", output_dir="/o", head_node_id=None, tail_node_id=None,
        steps=steps, failed_at="convert[B]" if fail else None,
        shard_failures=[FAIL] if fail else [], sharded_ok={"convert": 1})


async def _running(env, group: str = "g-ad"):
    store = env["store"]
    run_id = f"run-{group}"
    await seed_thread(store, "th")
    await store.create_run(
        run_id=run_id, thread_id="th", panel="bottom-up", tab_id="tab", job_group_id=group,
        plan={"samples": {"enabled": ["A", "B", "C"]}},
        metadata={"output_dir": str(env["tmp"] / "o"), "oneshot_id": "oneshot-x"})
    await store.transition_run(run_id=run_id, to=run_table.RUNNING)
    return run_id


def _stub_second_pass(env, monkeypatch, behaviour):
    seen: list = []

    async def fake_graph(self, run, plan, meta):
        return SimpleNamespace(template=SimpleNamespace(), abs_raws=[], abs_fasta=None,
                               view=SimpleNamespace(tools={}), ws_root=None, reused={}, samples=None)

    async def fake_submit(jm, **kw):
        seen.append(kw)
        return await behaviour(kw)

    monkeypatch.setattr(env["AgentAdapter"], "_graph_from_snapshot", fake_graph)
    monkeypatch.setattr("topdown_agent.runtime.dag_runner.submit_workflow", fake_submit)
    return seen


@pytest.mark.asyncio
async def test_the_runners_facts_stop_the_run_for_a_decision(env) -> None:
    run_id = await _running(env)
    ok = await env["adapter"]._stop_for_decision(run_id, _ref("g-ad", fail=True), True)
    assert ok is True
    row = await env["store"].get_run(run_id=run_id)
    assert row["state"] == "NEEDS_DECISION"
    (offer,) = [r for r in await env["store"].get_decisions(run_id) if r["kind"] == "offered"]
    assert offer["payload"]["options"] == ["retry_failed", "exclude_and_continue"]


@pytest.mark.asyncio
async def test_no_manifest_or_no_fact_or_an_unbookable_offer_ends_as_it_always_did(env, monkeypatch) -> None:
    run_id = await _running(env)
    a = env["adapter"]
    assert await a._stop_for_decision(run_id, _ref("g-ad", fail=True), False) is False   # no manifest
    assert await a._stop_for_decision(run_id, _ref("g-ad", fail=False), True) is False   # nothing failed

    async def boom(*a, **k):
        raise RuntimeError("locked")
    monkeypatch.setattr(env["store"], "enter_decision", boom)
    assert await a._stop_for_decision(run_id, _ref("g-ad", fail=True), True) is False
    assert (await env["store"].get_run(run_id=run_id))["state"] == "RUNNING"           # never limbo


@pytest.mark.asyncio
async def test_exclude_starts_the_second_pass_of_the_same_run_and_completes_it(env, monkeypatch) -> None:
    run_id = await _running(env)
    await env["adapter"]._stop_for_decision(run_id, _ref("g-ad", fail=True), True)

    async def ok(kw):
        return _ref("g-ad", fail=False)
    seen = _stub_second_pass(env, monkeypatch, ok)
    out = await env["adapter"].decide_run("g-ad", "exclude_and_continue", exclude=["B"], expect_pass=1)
    assert (out["state"], out["pass"]) == ("RUNNING", 2)
    await _until(lambda: not env["adapter"]._tables.tasks["g-ad"].done() is False, "pass 2")
    row = await _final(env["store"], "g-ad")
    assert row["state"] == "COMPLETED", row
    (kw,) = seen
    assert kw["job_group_id"] == "g-ad" and kw["resume"] is not None   # same group, a seed
    rows = await env["store"].get_decisions(run_id)
    assert [r["kind"] for r in rows] == ["offered", "decided"]
    assert rows[1]["pass_started_at"], "the runner marks the pass as started"
    assert env["adapter"]._tables.preparing == set(), "the registration is dropped when it ends"


async def _final(store, group):
    async def done():
        r = await store.get_run(job_group_id=group)
        return r["state"] in run_table.FINAL_STATES
    await _until(done, "a final state")
    return await store.get_run(job_group_id=group)


@pytest.mark.asyncio
async def test_a_second_pass_that_fails_again_waits_again_with_the_next_pass(env, monkeypatch) -> None:
    run_id = await _running(env)
    await env["adapter"]._stop_for_decision(run_id, _ref("g-ad", fail=True), True)

    async def again(kw):
        return _ref("g-ad", fail=True)
    _stub_second_pass(env, monkeypatch, again)
    await env["adapter"].decide_run("g-ad", "retry_failed", expect_pass=1)

    async def waiting():
        return (await env["store"].get_run(run_id=run_id))["state"] == "NEEDS_DECISION"
    await _until(waiting, "waiting again")
    rows = await env["store"].get_decisions(run_id)
    assert run_table.current_pass(rows) == 2 and run_table.pending_offer(rows) is not None
    # and the history row of the old table is still open
    hist = await env["store"].get_tab_run_by_group("g-ad")
    assert hist["finished_at"] is None


@pytest.mark.asyncio
async def test_a_crash_of_the_second_pass_ends_the_run_it_does_not_leave_it_running(env, monkeypatch) -> None:
    run_id = await _running(env)
    await env["adapter"]._stop_for_decision(run_id, _ref("g-ad", fail=True), True)

    async def crash(kw):
        raise RuntimeError("runner died")
    _stub_second_pass(env, monkeypatch, crash)
    await env["adapter"].decide_run("g-ad", "retry_failed", expect_pass=1)
    assert (await _final(env["store"], "g-ad"))["state"] == "FAILED"


@pytest.mark.asyncio
async def test_a_cancel_during_the_second_pass_ends_it_cancelled(env, monkeypatch) -> None:
    run_id = await _running(env)
    await env["adapter"]._stop_for_decision(run_id, _ref("g-ad", fail=True), True)

    async def hang(kw):
        await asyncio.sleep(300)
    _stub_second_pass(env, monkeypatch, hang)
    await env["adapter"].decide_run("g-ad", "retry_failed", expect_pass=1)
    await asyncio.sleep(0.2)
    await env["jm"].cancel_group("g-ad", "user")
    assert (await _final(env["store"], "g-ad"))["state"] == "CANCELLED"


@pytest.mark.asyncio
async def test_a_failure_while_preparing_leaves_the_run_waiting_not_limbo(env, monkeypatch) -> None:
    run_id = await _running(env)
    await env["adapter"]._stop_for_decision(run_id, _ref("g-ad", fail=True), True)

    async def broken(self, run, plan, meta):
        raise ValueError("the plan snapshot is unreadable")
    monkeypatch.setattr(env["AgentAdapter"], "_graph_from_snapshot", broken)
    with pytest.raises(ValueError):
        await env["adapter"].decide_run("g-ad", "retry_failed", expect_pass=1)
    assert (await env["store"].get_run(run_id=run_id))["state"] == "NEEDS_DECISION"
    assert env["adapter"]._tables.preparing == set()


# ── REST ─────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_rest_get_and_post_decision(env, monkeypatch) -> None:
    monkeypatch.setattr("topdown_agent.api.dag._get_adapter", lambda: env["adapter"])
    run_id = await _running(env)
    c = env["client"]
    r = await c.get("/dag/runs/g-ad/decision")
    assert r.status_code == 200 and r.json()["state"] == "RUNNING" and r.json()["offered"] is None
    assert (await c.get("/dag/runs/nope/decision")).status_code == 404
    await env["adapter"]._stop_for_decision(run_id, _ref("g-ad", fail=True), True)
    body = (await c.get("/dag/runs/g-ad/decision")).json()
    assert body["state"] == "NEEDS_DECISION" and body["pass"] == 1
    assert body["offered"]["failed"][0]["sample_key"] == "B"
    for payload, code, status in (
            ({"action": "exclude_and_continue", "exclude": ["A"], "expect_pass": 1}, "DECISION_INCOMPLETE", 400),
            ({"action": "exclude_and_continue", "exclude": ["B", "Z"], "expect_pass": 1}, "DECISION_INVALID", 400),
            ({"action": "exclude_and_continue", "exclude": ["A", "B", "C"], "expect_pass": 1}, "DECISION_EMPTY", 400),
            ({"action": "retry_failed", "expect_pass": 9}, "DECISION_ALREADY_TAKEN", 409)):
        resp = await c.post("/dag/runs/g-ad/decision", json=payload)
        assert (resp.status_code, resp.json()["detail"]["code"]) == (status, code), payload

    async def ok(kw):
        return _ref("g-ad", fail=False)
    _stub_second_pass(env, monkeypatch, ok)
    resp = await c.post("/dag/runs/g-ad/decision",
                        json={"action": "exclude_and_continue", "exclude": ["B"], "expect_pass": 1})
    assert resp.status_code == 200 and resp.json()["pass"] == 2, resp.text
    assert (await _final(env["store"], "g-ad"))["state"] == "COMPLETED"
    late = await c.post("/dag/runs/g-ad/decision", json={"action": "retry_failed", "expect_pass": 2})
    assert (late.status_code, late.json()["detail"]["code"]) == (409, "DECISION_NOT_PENDING")


@pytest.mark.asyncio
async def test_the_same_decision_posted_twice_while_the_pass_runs_starts_one_pass(env, monkeypatch) -> None:
    monkeypatch.setattr("topdown_agent.api.dag._get_adapter", lambda: env["adapter"])
    run_id = await _running(env)
    await env["adapter"]._stop_for_decision(run_id, _ref("g-ad", fail=True), True)

    async def hang(kw):
        await asyncio.sleep(300)
    seen = _stub_second_pass(env, monkeypatch, hang)
    payload = {"action": "exclude_and_continue", "exclude": ["B"], "expect_pass": 1}
    first = await env["client"].post("/dag/runs/g-ad/decision", json=payload)
    again = await env["client"].post("/dag/runs/g-ad/decision", json=payload)
    assert (first.status_code, first.json()["repeat"], again.status_code, again.json()["repeat"]) == (
        200, False, 200, True)
    await asyncio.sleep(0.2)
    assert len(seen) == 1
    await env["jm"].cancel_group("g-ad", "user")
    await _final(env["store"], "g-ad")
