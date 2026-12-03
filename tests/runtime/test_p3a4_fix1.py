"""P3-A4 fix1: the five blockers of cx's first round (CX-1.txt) and what was asked with them.

N4 recovery after a retry, exclusions accumulated over passes, N3 on a same-key replay, the second
pass's Windows trust, the cancel/decide race, the decision trail, the event loop."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.helpers.state import make_job_store, seed_thread
from tests.runtime.test_closeout import _node, manager, store, svc  # noqa: F401
from tests.runtime.test_group_cancel_and_tables import _until, env  # noqa: F401
from tests.runtime.test_p04_followups import _finish_node, _manifest
from tests.runtime.test_p2m1_fix3 import _own
from tests.runtime.test_p3a4_adapter import FAIL, _final, _ref, _running, _stub_second_pass
from tests.runtime.test_p3a4_decision_table import _state, _waiting
from tests.runtime.test_samples_pairing import TH
from topdown_agent.runtime import run_table
from topdown_agent.runtime.dag_runner import StepRun, WorkflowRef

DEAD = 2 ** 22 + 12345


# ── 1. N4: a node a retry replaced is not a failure of the run ──────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("manifest_names", ["the_replacement", "the_old_failure"])
async def test_n4_a_retry_that_succeeded_but_died_before_booking_is_completed(
    manager, store, tmp_path, manifest_names,
) -> None:
    group = "g-f1-n4"
    run_id = await _waiting(store, group)
    await store.decide_run(run_id, "retry_failed", expect_pass=1)
    await store.mark_pass_started(run_id)
    base = tmp_path / "wf-f1"
    from topdown_agent.service.models import ToolResult
    await _node(store, "n-a", base / "s1__A", group=group, step="s1[A]")
    await _finish_node(store, "n-a", base / "s1__A")
    await _node(store, "n-b1", base / "s1__B1", group=group, step="s1[B]")
    await store.finalize_node("n-b1", ToolResult(
        tool="toppic", run_id="run-n-b1", status="failed", output_dir=str(base / "s1__B1"),
        output_files=(), params_used={}, exit_code=1, started_at="2026-01-01T00:00:00Z",
        finished_at="2026-01-01T00:01:00Z", duration_seconds=1.0, error_message="boom"))
    await _node(store, "n-b2", base / "s1__B2", group=group, step="s1[B]")      # the retry
    await _finish_node(store, "n-b2", base / "s1__B2")
    pointing = "n-b2" if manifest_names == "the_replacement" else "n-b1"
    _manifest(base, group, {"job_group_id": group, "template_id": "t", "steps": [
        {"step_id": "s1[A]", "tool": "toppic", "status": "COMPLETED", "node_id": "n-a"},
        {"step_id": "s1[B]", "tool": "toppic",
         "status": "COMPLETED" if pointing == "n-b2" else "FAILED", "node_id": pointing}]})
    await _own(store, run_id, DEAD, 1.0)
    await manager.recover_tab_runs()
    assert (await _state(store, run_id))["state"] == "COMPLETED"
    steps = json.loads((base / ".run" / "run.json").read_text())["steps"]
    assert [(e["step_id"], e["node_id"]) for e in steps] == [("s1[A]", "n-a"), ("s1[B]", "n-b2")]


# ── 2. exclusions accumulate over the passes ───────────────────────────────────────────────────

FAIL_C = {**FAIL, "label": "convert[C]", "shard": "C", "sample_key": "C"}


def _ref_c(group: str) -> WorkflowRef:
    return WorkflowRef(
        job_group_id=group, template_id="t", output_dir="/o", head_node_id=None, tail_node_id=None,
        steps=[StepRun("convert[A]", "msconvert", "n-a", "COMPLETED", "/o"),
               StepRun("convert[C]", "msconvert", "n-c", "FAILED", "/o", error="boom")],
        failed_at="convert[C]", shard_failures=[FAIL_C], sharded_ok={"convert": 1})


@pytest.mark.asyncio
async def test_an_excluded_sample_stays_out_of_every_later_pass(env, monkeypatch) -> None:
    run_id = await _running(env)
    a = env["adapter"]

    async def _waits_again() -> bool:
        return (await env["store"].get_run(job_group_id="g-ad"))["state"] == run_table.NEEDS_DECISION
    await a._stop_for_decision(run_id, _ref("g-ad", fail=True), True)         # B fails

    async def c_fails(kw):
        return _ref_c("g-ad")
    seen = _stub_second_pass(env, monkeypatch, c_fails)
    await a.decide_run("g-ad", "exclude_and_continue", exclude=["B"], expect_pass=1)
    await _until(lambda: (a._tables.tasks["g-ad"].done()), "pass 2")
    await _until(_waits_again, "waiting again")
    assert tuple(seen[0]["resume"].excluded) == ("B",)

    async def ok(kw):
        return _ref("g-ad", fail=False)
    seen2 = _stub_second_pass(env, monkeypatch, ok)
    await a.decide_run("g-ad", "retry_failed", expect_pass=2)                 # retry C, B stays out
    await _final(env["store"], "g-ad")
    assert tuple(seen2[0]["resume"].excluded) == ("B",), seen2[0]["resume"].excluded




@pytest.mark.asyncio
async def test_the_exclusions_of_all_passes_leave_a_sample_or_the_run_is_empty(store) -> None:
    run_id = await _waiting(store, "g-f1-empty")
    await store.decide_run(run_id, "exclude_and_continue", exclude=["B"], expect_pass=1,
                           valid_keys={"A", "B", "C"})
    await store.enter_decision(run_id, {**{"failed": [{"step_id": "s1", "label": "s1[C]",
                                                       "sample_key": "C"}],
                                           "options": ["retry_failed", "exclude_and_continue"]}})
    with pytest.raises(run_table.DecisionError) as e:
        await store.decide_run(run_id, "exclude_and_continue", exclude=["A", "C"], expect_pass=2,
                               valid_keys={"A", "B", "C"})        # A + C + the earlier B = all
    assert e.value.code == "DECISION_EMPTY"


# ── 4. N3 on a same-key replay ─────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_n3_a_replay_of_a_decided_run_whose_pass_never_started_waits_again(env) -> None:
    run_id = await _running(env)
    await env["adapter"]._stop_for_decision(run_id, _ref("g-ad", fail=True), True)
    await env["store"].decide_run(run_id, "retry_failed", expect_pass=1)     # RUNNING, no pass started
    await _own(env["store"], run_id, DEAD, 1.0)                              # the executor died
    row = await env["store"].get_run(run_id=run_id)
    await env["adapter"]._replayed_run(row)
    assert (await env["store"].get_run(run_id=run_id))["state"] == run_table.NEEDS_DECISION
    kinds = [r["kind"] for r in await env["store"].get_decisions(run_id)]
    assert kinds == ["offered", "reverted"]


@pytest.mark.asyncio
async def test_n3_two_concurrent_replays_of_the_same_key_both_leave_it_waiting(env) -> None:
    run_id = await _running(env)
    await env["adapter"]._stop_for_decision(run_id, _ref("g-ad", fail=True), True)
    await env["store"].decide_run(run_id, "retry_failed", expect_pass=1)
    await _own(env["store"], run_id, DEAD, 1.0)
    row = await env["store"].get_run(run_id=run_id)
    await asyncio.gather(env["adapter"]._close_if_orphaned(row), env["adapter"]._close_if_orphaned(row))
    assert (await env["store"].get_run(run_id=run_id))["state"] == run_table.NEEDS_DECISION


# ── cancel and decide race ─────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_decision_landing_between_the_cancels_read_and_write_does_not_lose_the_cancel(
    env, monkeypatch,
) -> None:
    run_id = await _running(env)
    a, store, jm = env["adapter"], env["store"], env["jm"]
    await a._stop_for_decision(run_id, _ref("g-ad", fail=True), True)

    async def hang(kw):
        await asyncio.sleep(300)
    _stub_second_pass(env, monkeypatch, hang)
    real, fired = store.transition_run, []

    async def barrier(*args, **kw):
        # the cancel has read NEEDS_DECISION; the decision commits and starts its pass right now
        if not fired and kw.get("to") in (run_table.CANCELLED, run_table.CANCEL_REQUESTED):
            fired.append(1)
            await a.decide_run("g-ad", "retry_failed", expect_pass=1)
        return await real(*args, **kw)
    monkeypatch.setattr(store, "transition_run", barrier)
    out = await jm.cancel_group("g-ad", "user")
    assert fired and out["found"]
    task = a._tables.tasks.get("g-ad")
    try:
        await _until(lambda: task is None or task.done(), "the second pass to be stopped", timeout=10)
        assert (await _final(store, "g-ad"))["state"] == "CANCELLED"
    finally:
        if task is not None and not task.done():
            task.cancel()


# ── the decision trail ─────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_decision_keeps_who_and_through_which_door_and_goes_to_recent_user_ops(
    env, monkeypatch,
) -> None:
    run_id = await _running(env)
    a = env["adapter"]
    await a._stop_for_decision(run_id, _ref("g-ad", fail=True), True)

    async def ok(kw):
        return _ref("g-ad", fail=False)
    _stub_second_pass(env, monkeypatch, ok)
    await a.decide_run("g-ad", "exclude_and_continue", exclude=["B"], expect_pass=1,
                       actor="agent", entry="agent_tool")
    await _final(env["store"], "g-ad")
    decided = [r for r in await env["store"].get_decisions(run_id) if r["kind"] == "decided"][0]
    assert decided["payload"]["actor"] == "agent" and decided["payload"]["entry"] == "agent_tool"
    from topdown_agent.runtime.user_ops_log import UserOpsLog
    ops = await UserOpsLog(env["store"]).recent("th", limit=5)
    (op,) = [o for o in ops if o["op"] == "run_decision"]
    assert op["detail"]["actor"] == "agent" and op["detail"]["exclude"] == ["B"]


# ── the event loop ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
async def jstore(tmp_path: Path):
    s = await make_job_store(tmp_path)
    await seed_thread(s, TH)
    yield s
    await s.close()


@pytest.mark.asyncio
async def test_the_second_pass_computes_the_manifest_and_sample_set_off_the_event_loop(
    tmp_path, jstore, monkeypatch,
) -> None:
    """Deterministic (no wall clock): the real second pass of submit_workflow must run the two heavy
    helpers on a worker thread. Putting a call back on the loop thread (sync call, or the to_thread
    dropped) makes the recorded thread the loop's own."""
    import threading

    from tests.runtime.test_p3a4_second_pass import GROUP, _agg_template, _offer, _second, _setup
    from tests.runtime.test_samples_pairing import Rig, _run
    from topdown_agent.runtime import dag_runner

    rig = Rig(tmp_path, monkeypatch)
    bad = {"S007", "S015"}
    _, _, samples = _setup(tmp_path, 20, bad)
    first = await _run(tmp_path, jstore, _agg_template(), samples, list(samples.files.values()),
                       job_group_id=GROUP)
    offer = _offer(first)
    assert offer is not None

    loop_thread = threading.get_ident()
    seen: dict[str, int] = {}
    for name in ("_continue_manifest", "_without_excluded"):
        real = getattr(dag_runner, name)

        def spy(*a, _real=real, _name=name, **kw):
            seen[_name] = threading.get_ident()
            return _real(*a, **kw)
        monkeypatch.setattr(dag_runner, name, spy)

    second, _ = await _second(tmp_path, jstore, _agg_template(), samples,
                              "exclude_and_continue", sorted(bad), offer)
    assert second.ok and rig.of("msfragger-closed")
    assert set(seen) == {"_continue_manifest", "_without_excluded"}, "both helpers must be reached"
    assert all(t != loop_thread for t in seen.values()), "a heavy helper ran on the event-loop thread"


def test_a_step_the_first_pass_skipped_gets_its_slot_back_in_the_second() -> None:
    from topdown_agent.runtime import dag_runner
    prior = {"job_group_id": "g", "finished_at": "x", "steps": [
        {"step_id": "convert[B]", "status": "FAILED", "node_id": "n-b"},
        {"step_id": "perc", "status": "SKIPPED", "error": "not run: upstream step search did not complete"}]}
    resume = SimpleNamespace(prior_manifest=prior, pass_no=2, action="exclude_and_continue",
                             excluded=("B",), excluded_labels=("convert[B]",))
    m = dag_runner._continue_manifest(resume, "now")
    assert [(e["step_id"], e["status"], e.get("excluded")) for e in m["steps"]] == [
        ("convert[B]", "FAILED", True), ("perc", "PENDING", None)]
    assert "error" not in m["steps"][1] and "finished_at" not in m
    assert prior["steps"][1]["status"] == "SKIPPED", "the first pass's copy is not touched"
