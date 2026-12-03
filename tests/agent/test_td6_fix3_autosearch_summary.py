from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.agent.test_review_patches import _G64_RUN_ID, _g64_report_envelope, _g64_wake_notice, _tool_turn
from tests.helpers.state import make_job_store
from tests.runtime.experimentalist.test_audit_fixes import (
    FakeTopfd,
    ScoringToppic,
    _flag,
    _joint_stage,
    _prop,
)
from tests.runtime.experimentalist.test_controller import _config
from topdown_agent.agent import continuation, run_wake
from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager, RunState
from topdown_agent.runtime.experimentalist.controller import RunController, StageOutput, StubStage
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.experimentalist.trials import Trial


async def test_fix3_finalize_default_and_tuned_record_verified_tsv_paths(tmp_path):
    def score_unresolved(cmd, n, cwd):
        tol = _flag(cmd, "--mass-error-tolerance", "10")
        held_out = "verify" in cwd.parts or "final" in cwd.parts
        return 20 + ((1 if held_out else 6) if tol == "5" else 0)

    (tmp_path / "default_case").mkdir()
    stage = _joint_stage(
        tmp_path / "default_case",
        ScoringToppic(score_unresolved),
        FakeTopfd(n=60),
        validation="holdout",
        split_salt="s1",
    )
    st = RunState(run_id="r-default", cycle_id=0)
    await stage.bootstrap(st)
    st.cycle_id = 1
    await stage.run(st, StageOutput(proposals=[_prop("p", {"toppic": {"mass_error_tolerance": 5}})]))
    d = await stage.finalize(st)
    assert d["decision"] == "default"
    assert Path(d["final_full_result_tsv"]).is_file()
    assert d["default_full_result_tsv"] == d["final_full_result_tsv"]
    assert Path(d["baseline_heldout_result_tsv"]).is_file()
    assert Path(d["incumbent_heldout_result_tsv"]).is_file()
    assert "p_two_sided" in d["heldout_paired"]

    # Tuned decision (significant held-out gain): default_full_result_tsv must remain None.
    def score_significant(cmd, n, cwd):
        tol = _flag(cmd, "--mass-error-tolerance", "10")
        return 20 + (8 if tol == "5" else 0)

    (tmp_path / "tuned_case").mkdir()
    stage_t = _joint_stage(
        tmp_path / "tuned_case",
        ScoringToppic(score_significant),
        FakeTopfd(n=60),
        validation="holdout",
        split_salt="s2",
    )
    st_t = RunState(run_id="r-tuned", cycle_id=0)
    await stage_t.bootstrap(st_t)
    st_t.cycle_id = 1
    await stage_t.run(st_t, StageOutput(proposals=[_prop("p", {"toppic": {"mass_error_tolerance": 5}})]))
    d_t = await stage_t.finalize(st_t)
    assert d_t["decision"] == "tuned"
    assert Path(d_t["final_full_result_tsv"]).is_file()
    assert d_t["default_full_result_tsv"] is None
    assert Path(d_t["baseline_heldout_result_tsv"]).is_file()
    assert Path(d_t["incumbent_heldout_result_tsv"]).is_file()


async def test_fix3_controller_write_results_checks_real_tsv_existence(tmp_path):
    js = await make_job_store(tmp_path)
    try:
        store = ExperimentalistStore(js)
        out_dir = tmp_path / "run_out"
        out_dir.mkdir(parents=True)
        real_tsv = out_dir / "final_proteoform.tsv"
        real_tsv.write_text("col1\tcol2\n1\t2\n", encoding="utf-8")

        cfg = _config(tmp_path)
        ctl = RunController(
            config=cfg,
            store=store,
            checkpoint_mgr=CheckpointManager(out_dir),
            stages=[StubStage("s") for _ in range(6)],
            output_dir=out_dir,
        )
        final_trial = Trial(
            trial_id="t-fin",
            cycle_id=1,
            config={"topfd": {}, "toppic": {}},
            split="full",
            status="ok",
            pfm=169.0,
            role="final",
            work_dir=str(out_dir / "final"),
            result_tsv=str(real_tsv),
        )
        ctl._state.trials = [final_trial.to_dict()]
        ctl._state.verification = {"decision": "default", "final_trial_id": "t-fin"}
        ctl._write_results("converged")
        res_present = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
        assert res_present["final"]["result_tsv"] == str(real_tsv)

        # Deleted / nonexistent TSV path must produce None, not a stale path.
        real_tsv.unlink()
        ctl._write_results("converged")
        res_missing = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
        assert res_missing["final"]["result_tsv"] is None
    finally:
        await js.close()


def test_fix3_autosearch_skill_states_generic_final_default_contract():
    skill_path = (
        Path(__file__).resolve().parents[2]
        / "topdown_agent"
        / "skills"
        / "autosearch"
        / "SKILL.md"
    )
    text = skill_path.read_text(encoding="utf-8")
    assert "final.result_tsv" in text or "final_full_result_tsv" in text
    assert "adopted_config" in text
    assert "result_tsv" in text
