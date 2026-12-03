"""P3-A4 / DEC-072 table rows N1-N7 (design 5.3): a run waiting for a decision has no executor, so
no restart, cancel or replay may treat it as a dead run. The first test of the card is
``test_n1_a_restart_does_not_fail_a_run_waiting_for_a_decision``."""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from topdown_agent.runtime import run_table
from tests.runtime.test_closeout import _node, manager, store, svc  # noqa: F401
from tests.runtime.test_group_cancel_and_tables import env  # noqa: F401
from tests.runtime.test_p04_followups import _finish_node, _manifest
from tests.runtime.test_p2m1_fix1 import _history, _runs, _sql
from tests.runtime.test_p2m1_fix3 import _Foreign, _own
from tests.helpers.state import seed_thread

OFFER = {"failed": [{"step_id": "s1", "label": "s1[B]", "sample_key": "B", "node_id": "n-b",
                     "error_code": "EXIT", "error_message": "boom"}],
         "skipped_steps": ["agg"], "options": ["retry_failed", "exclude_and_continue"]}


async def _waiting(store, group: str, *, offer: dict | None = OFFER, tab: str | None = "tab") -> str:
    """A run an earlier backend left waiting for a decision (state, offer row, history row open)."""
    run_id = f"run-{group}"
    await seed_thread(store, "th")
    await store.create_run(run_id=run_id, thread_id="th", panel="bottom-up", tab_id=tab,
                           job_group_id=group, plan={"samples": {"enabled": ["A", "B", "C"]}})
    await store.transition_run(run_id=run_id, to=run_table.RUNNING)
    if offer is not None:
        assert await store.enter_decision(run_id, offer)
    else:
        await store.transition_run(run_id=run_id, to=run_table.NEEDS_DECISION)
    return run_id


async def _state(store, run_id: str) -> dict:
    return next(r for r in await _runs(store) if r["run_id"] == run_id)


# ── N1 ───────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_n1_a_restart_does_not_fail_a_run_waiting_for_a_decision(manager, store) -> None:
    run_id = await _waiting(store, "g-n1")
    await _own(store, run_id, 2 ** 22 + 12345, 1.0)                  # its owner is dead (R3)
    assert await manager.recover_tab_runs() == []
    row = await _state(store, run_id)
    assert row["state"] == "NEEDS_DECISION", row
    assert (await _history(store))[0]["finished_at"] is None         # still open in the old table


@pytest.mark.asyncio
async def test_n1_the_same_when_this_process_left_it_from_an_earlier_start(manager, store) -> None:
    run_id = await _waiting(store, "g-n1b")                          # owner = this process, not registered
    assert await manager.recover_tab_runs() == []
    assert (await _state(store, run_id))["state"] == "NEEDS_DECISION"


@pytest.mark.asyncio
async def test_n1_cancel_books_cancelled(manager, store) -> None:
    run_id = await _waiting(store, "g-n1c")
    res = await manager.cancel_group("g-n1c", "user")
    assert res["found"] is True
    row = await _state(store, run_id)
    assert row["state"] == "CANCELLED", row
    assert (await _history(store))[0]["finished_at"]


@pytest.mark.asyncio
async def test_n1_a_replay_answers_as_it_is_and_closes_nothing(env) -> None:
    store, adapter = env["store"], env["adapter"]
    run_id = await _waiting(store, "g-n1d")
    row = await store.get_run(run_id=run_id)
    await adapter._replayed_run(row)
    assert (await _state(store, run_id))["state"] == "NEEDS_DECISION"


@pytest.mark.asyncio
async def test_n1_decide_is_allowed_and_a_new_submission_to_the_tab_is_refused(store) -> None:
    run_id = await _waiting(store, "g-n1e")
    with pytest.raises(run_table.RunActive) as ei:
        await seed_thread(store, "th")
        await store.create_run(run_id="run-other", thread_id="th", panel="bottom-up", tab_id="tab",
                               job_group_id="g-other", plan={})
    assert "待决策" in str(ei.value)
    out = await store.decide_run(run_id, "retry_failed", expect_pass=1)
    assert out["pass"] == 2
    assert (await _state(store, run_id))["state"] == "RUNNING"


# ── N2 ───────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_n2_no_offer_row_is_closed_failed_decision_lost_and_start_up_goes_on(manager, store) -> None:
    bad = await _waiting(store, "g-n2", offer=None, tab="t-bad")
    good = await _waiting(store, "g-n2ok", tab="t-good")
    assert await manager.recover_tab_runs() == [bad]
    row = await _state(store, bad)
    assert (row["state"], row["error_code"]) == ("FAILED", "DECISION_LOST"), row
    assert (await _state(store, good))["state"] == "NEEDS_DECISION"


@pytest.mark.asyncio
async def test_n2_replay_answers_as_it_is_and_decide_is_invalid(env) -> None:
    store, adapter = env["store"], env["adapter"]
    run_id = await _waiting(store, "g-n2b", offer=None)
    await adapter._replayed_run(await store.get_run(run_id=run_id))
    assert (await _state(store, run_id))["state"] == "NEEDS_DECISION"
    with pytest.raises(run_table.DecisionError) as ei:
        await store.decide_run(run_id, "retry_failed", expect_pass=1)
    assert (ei.value.code, ei.value.status) == ("DECISION_INVALID", 400)


@pytest.mark.asyncio
async def test_n2_a_damaged_offer_payload_is_no_offer(manager, store) -> None:
    run_id = await _waiting(store, "g-n2c")
    # the schema admits only valid JSON there; JSON that is no offer is the damage left
    await _sql(store, "UPDATE run_decisions SET payload_json = '[1, 2]' WHERE run_id = ?", (run_id,))
    assert await manager.recover_tab_runs() == [run_id]
    assert (await _state(store, run_id))["error_code"] == "DECISION_LOST"


# ── N3 / N4 ──────────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_n3_a_decision_without_a_second_pass_goes_back_to_waiting(manager, store) -> None:
    run_id = await _waiting(store, "g-n3")
    await store.decide_run(run_id, "retry_failed", expect_pass=1)    # RUNNING, no pass started
    await _own(store, run_id, 2 ** 22 + 12345, 1.0)                  # the backend died right after
    assert await manager.recover_tab_runs() == []
    assert (await _state(store, run_id))["state"] == "NEEDS_DECISION"
    rows = await store.get_decisions(run_id)
    assert [r["kind"] for r in rows] == ["offered", "reverted"]
    out = await store.decide_run(run_id, "retry_failed", expect_pass=1)   # and may be taken again
    assert out["pass"] == 2


async def _group_with_a_failed_shard(store, tmp_path: Path, group: str, *, excluded: bool) -> None:
    base = tmp_path / f"wf-{group}"
    await _node(store, "n-a", base / "s1__A", group=group, step="s1[A]")
    await _finish_node(store, "n-a", base / "s1__A")
    await _node(store, "n-b", base / "s1__B", group=group, step="s1[B]")
    from topdown_agent.service.models import ToolResult
    await store.finalize_node("n-b", ToolResult(
        tool="toppic", run_id="run-n-b", status="failed", output_dir=str(base / "s1__B"),
        output_files=(), params_used={}, exit_code=1, started_at="2026-01-01T00:00:00Z",
        finished_at="2026-01-01T00:01:00Z", duration_seconds=1.0, error_message="boom"))
    _manifest(base, group, {"job_group_id": group, "template_id": "t", "steps": [
        {"step_id": "s1[A]", "tool": "toppic", "status": "COMPLETED", "node_id": "n-a"},
        {"step_id": "s1[B]", "tool": "toppic", "status": "FAILED", "node_id": "n-b",
         **({"excluded": True} if excluded else {})}]})


@pytest.mark.asyncio
@pytest.mark.parametrize("excluded, want", [(True, "COMPLETED"), (False, "FAILED")])
async def test_n4_a_second_pass_that_died_is_judged_without_the_excluded_entries(
    manager, store, tmp_path, excluded, want,
) -> None:
    run_id = await _waiting(store, "g-n4")
    await store.decide_run(run_id, "exclude_and_continue", exclude=["B"], expect_pass=1)
    await store.mark_pass_started(run_id)
    await _group_with_a_failed_shard(store, tmp_path, "g-n4", excluded=excluded)
    await _own(store, run_id, 2 ** 22 + 12345, 1.0)
    await manager.recover_tab_runs()
    assert (await _state(store, run_id))["state"] == want


# ── N5 / N6 / N7 ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("to", ["cancelled", "cancel_requested"])
async def test_n5_a_decision_for_a_run_that_is_not_waiting_is_409(store, to) -> None:
    run_id = await _waiting(store, "g-n5")
    if to == "cancelled":
        await store.transition_run(run_id=run_id, to=run_table.CANCELLED)
    else:       # RUNNING -> CANCEL_REQUESTED needs a running run: take one decision first
        await store.decide_run(run_id, "retry_failed", expect_pass=1)
        await store.transition_run(run_id=run_id, to=run_table.CANCEL_REQUESTED)
    with pytest.raises(run_table.DecisionError) as ei:
        await store.decide_run(run_id, "retry_failed", expect_pass=2)
    assert (ei.value.code, ei.value.status) == ("DECISION_NOT_PENDING", 409)


@pytest.mark.asyncio
async def test_n6_two_concurrent_decisions_one_wins_the_other_is_409(store) -> None:
    import asyncio
    run_id = await _waiting(store, "g-n6")
    res = await asyncio.gather(
        store.decide_run(run_id, "retry_failed", expect_pass=1),
        store.decide_run(run_id, "exclude_and_continue", exclude=["B"], expect_pass=1),
        return_exceptions=True)
    ok = [r for r in res if isinstance(r, dict)]
    bad = [r for r in res if isinstance(r, run_table.DecisionError)]
    assert len(ok) == 1 and len(bad) == 1, res
    assert bad[0].code in ("DECISION_ALREADY_TAKEN", "DECISION_NOT_PENDING") and bad[0].status == 409
    assert [r["kind"] for r in await store.get_decisions(run_id)].count("decided") == 1


@pytest.mark.asyncio
async def test_n6_the_same_decision_twice_is_idempotent(store) -> None:
    run_id = await _waiting(store, "g-n6b")
    first = await store.decide_run(run_id, "retry_failed", expect_pass=1)
    again = await store.decide_run(run_id, "retry_failed", expect_pass=1)
    assert (first["pass"], again["pass"], again["repeat"]) == (2, 2, True)
    assert [r["kind"] for r in await store.get_decisions(run_id)].count("decided") == 1


@pytest.mark.asyncio
async def test_n7_another_live_backends_run_waits_too_and_a_decision_takes_it_over(manager, store) -> None:
    run_id = await _waiting(store, "g-n7")
    with _Foreign() as other:
        await _own(store, run_id, other.p.pid, other.ctime)
        assert await manager.recover_tab_runs() == []                  # skipped, not closed
        assert (await _state(store, run_id))["state"] == "NEEDS_DECISION"
        res = await manager.cancel_group("g-n7", "user")               # no executor: cancelled at once
        assert (await _state(store, run_id))["state"] == "CANCELLED", res
    run2 = await _waiting(store, "g-n7b", tab="t2")
    with _Foreign() as other:
        await _own(store, run2, other.p.pid, other.ctime)
        await store.decide_run(run2, "retry_failed", expect_pass=1)
        import os
        (row,) = await _sql(store, "SELECT owner_pid FROM runs WHERE run_id = ?", (run2,))
        assert row["owner_pid"] == os.getpid()


# ── decide's own rules (P15, design 5.4) ─────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_p15_exclude_must_contain_every_failed_sample_and_may_not_empty_the_run(store) -> None:
    run_id = await _waiting(store, "g-p15")
    keys = {"A", "B", "C"}
    for exclude, code in ((["A"], "DECISION_INCOMPLETE"), (["B", "Z"], "DECISION_INVALID"),
                          (["A", "B", "C"], "DECISION_EMPTY")):
        with pytest.raises(run_table.DecisionError) as ei:
            await store.decide_run(run_id, "exclude_and_continue", exclude=exclude, expect_pass=1,
                                   valid_keys=keys)
        assert (ei.value.code, ei.value.status) == (code, 400), exclude
    assert (await _state(store, run_id))["state"] == "NEEDS_DECISION"       # nothing was taken
    out = await store.decide_run(run_id, "exclude_and_continue", exclude=["B", "A"], expect_pass=1,
                                 valid_keys=keys)
    assert out["excluded"] == ["A", "B"]


@pytest.mark.asyncio
async def test_a_stale_expect_pass_is_409(store) -> None:
    run_id = await _waiting(store, "g-stale")
    with pytest.raises(run_table.DecisionError) as ei:
        await store.decide_run(run_id, "retry_failed", expect_pass=7)
    assert (ei.value.code, ei.value.status) == ("DECISION_ALREADY_TAKEN", 409)
