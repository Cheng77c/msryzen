"""g6merge7: rvR1 P2-6 and P2-7.

P2-6: after a cancel, results give the same stop reason as status, also when the runner wrote its
own results.json (stop_reason=user_requested) in the stop grace period. P2-7: the outcome note tells
a baseline that did not finish from one that finished while the remaining budget could not cover the
verification."""
from __future__ import annotations

import json

from tests.runtime.experimentalist.test_g6fixr1_budget_abort import _BaselineThenOverBudget, _run, setup  # noqa: F401
from topdown_agent.runtime.experimentalist.controller import CycleStop
from topdown_agent.runtime.experimentalist.trials import Trial

SWEEP_THREAD = "t-sweep"


async def test_results_and_status_give_the_same_cancel_reason(setup) -> None:  # noqa: F811
    sm, store, outputs = setup
    await store.insert_run("r", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
    assert (await sm.abort("r", reason="用户在界面点了取消"))["ok"]
    d = await sm._run_dir("r")
    (d / "results.json").write_text(json.dumps({"run_id": "r", "stop_reason": "user_requested",
                                                "final": {"pfm": 3}}), encoding="utf-8")
    status = await sm.get_status("r")
    results = await sm.get_results("r")
    assert status["stop_reason"] == "用户在界面点了取消"
    assert results["stop_reason"] == status["stop_reason"], results
    assert results["final"] == {"pfm": 3}


async def test_results_keep_the_controllers_own_reason(setup) -> None:  # noqa: F811
    sm, store, outputs = setup
    await store.insert_run("r", "{}", state="COMPLETED", thread_id=SWEEP_THREAD)
    d = await sm._run_dir("r")
    d.mkdir(parents=True, exist_ok=True)
    (d / "results.json").write_text(json.dumps({"run_id": "r", "stop_reason": "budget_exhausted"}), encoding="utf-8")
    assert (await sm.get_results("r"))["stop_reason"] == "budget_exhausted"


async def test_a_finished_baseline_over_budget_says_verification_did_not_fit(tmp_path) -> None:
    reason, results, ctl = await _run(tmp_path, baseline_seconds=2 * 3600)
    assert ctl.cycle_id == 0 and reason == CycleStop.BUDGET_EXHAUSTED
    note = results["outcome_note"]
    assert "基线已完成" in note and "不够做验证" in note, note
    assert "不足以完成基线" not in note, note
    assert "2.00 h" in note and "1.00 h" in note


class _UnfinishedBaseline(_BaselineThenOverBudget):
    async def bootstrap(self, state):
        self._clock[0] += self._seconds
        trial = Trial(trial_id="t0", cycle_id=0, config={}, split="A", pfm=None, status="timeout",
                      role="baseline", cost_seconds={"topfd": 600.0})
        state.trials.append(trial.to_dict())
        state.baseline_id = "t0"
        return {}


async def test_an_unfinished_baseline_says_the_budget_did_not_cover_it(tmp_path, monkeypatch) -> None:
    import tests.runtime.experimentalist.test_g6fixr1_budget_abort as base
    monkeypatch.setattr(base, "_BaselineThenOverBudget", _UnfinishedBaseline)
    reason, results, ctl = await _run(tmp_path, baseline_seconds=2 * 3600)
    assert ctl.cycle_id == 0, reason
    note = results.get("outcome_note") or ""
    assert "预算不足以完成基线" in note and "topfd" in note, (reason, note)
    assert "基线已完成，" not in note
