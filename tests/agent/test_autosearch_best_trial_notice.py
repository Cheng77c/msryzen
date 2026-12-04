"""The AutoSearch completion notice names the highest-scoring explored trial apart from the adopted config."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from topdown_agent.agent import continuation, run_wake
from tests.agent.test_td7_autosearch_wake_and_stages import _run_real_pipeline


async def _notice(tmp_path: Path, target: str, candidate_n: int):
    js, _, out, rid = await _run_real_pipeline(tmp_path, target, candidate_n)
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    env = await run_wake._autosearch_envelope(
        lambda: js, {"thread_id": "t-real", "data": {"run_id": rid, "outputs_dir": str(out)}})
    return js, out, res, env


@pytest.mark.asyncio
async def test_unrecorded_reason_is_stated_not_invented(tmp_path):
    from topdown_agent.runtime.experimentalist.notifications import (
        autosearch_comparison_paths, autosearch_comparison_sentence)
    tsv = tmp_path / "t.tsv"
    tsv.write_text("x\n", encoding="utf-8")
    payload = {"results": {"verification": {"decision": "default"}, "best_scoring_trial": {
        "trial_id": "t9", "score": 9, "config": {"a": {"b": 1}}, "result_tsv": str(tsv), "adopted": False}}}
    paths = autosearch_comparison_paths(payload)
    assert "原因未记录" in paths["best_scoring_trial"]["not_adopted_reason"]
    assert "原因未记录" in autosearch_comparison_sentence(paths)


# ---- rework: baseline-is-best, long paths, metric / NaN / failed / ties ----


def _t(tid, pfm, cfg, role="candidate", status="ok", split="A", ptm=None):
    from topdown_agent.runtime.experimentalist.trials import Trial
    return Trial(trial_id=tid, cycle_id=0, config=cfg, split=split, status=status, pfm=pfm,
                 ptm_masses_recovered=ptm, role=role).to_dict()


def _rec(trials, inc, adopted, decision="default"):
    from topdown_agent.runtime.experimentalist.controller import best_scoring_trial_record
    return best_scoring_trial_record(trials, inc, adopted, {"decision": decision})


A = {"toppic": {"zz_param": 1}}
B = {"toppic": {"zz_param": 2}}


def test_adoption_is_by_config_identity_not_decision_value():
    trials = [_t("b", 50, {}, "baseline"), _t("c", 40, A)]
    rec = _rec(trials, "b", {}, "default")
    assert rec["trial_id"] == "b" and rec["adopted"] is True


def test_best_scoring_trial_respects_objective():
    from topdown_agent.runtime.experimentalist.controller import best_scoring_trial_record

    base = _t("b", 50, {}, "baseline")
    base["named_ptm_count"] = 0
    cand = _t("c", 49, A)
    cand["named_ptm_count"] = 7
    rec_ann = best_scoring_trial_record([base, cand], "b", {}, {"decision": "default"}, objective="annotation")
    assert rec_ann["trial_id"] == "c" and rec_ann["named_ptm_proteoform_count"] == 7 and rec_ann["adopted"] is False
    rec_dep = best_scoring_trial_record([base, cand], "b", {}, {"decision": "default"}, objective="depth")
    assert rec_dep["trial_id"] == "b" and rec_dep["adopted"] is True


def test_nan_missing_and_failed_trials_never_win():
    nan = float("nan")
    trials = [_t("b", 50, {}, "baseline"), _t("n", nan, A), _t("f", 99, B, status="failed"),
              _t("m", None, {"toppic": {"zz_other": 1}})]
    rec = _rec(trials, "b", {}, "default")
    assert rec["trial_id"] == "b" and rec["adopted"] is True
    trials = [_t("n", nan, A), _t("b", 50, {}, "baseline")]
    assert _rec(trials, "b", {}, "default")["trial_id"] == "b"


def test_tie_including_adopted_config_counts_as_adopted():
    trials = [_t("c", 60, A), _t("b", 50, {}, "baseline"), _t("d", 60, B)]
    rec = _rec(trials, "d", B, "tuned")
    assert rec["adopted"] is True and rec["trial_id"] == "d"
    rec2 = _rec(trials, "b", {}, "default")  # tie between non-adopted candidates: deterministic first
    assert rec2["trial_id"] == "c" and rec2["adopted"] is False
