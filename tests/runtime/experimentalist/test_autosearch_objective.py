"""Tests for user-selectable AutoSearch objective (balanced / depth / annotation)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ValidationError

from tests.helpers.state import make_job_store, seed_thread
from tests.runtime.experimentalist.test_annotation_gain_adoption import (
    AnnRow,
    _AnnotationToppic,
    _rows_with_ann,
    _write_annotation_tsv,
)
from tests.runtime.experimentalist.test_joint_pipeline import FakeTopfd, _flag
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.runtime.experimentalist import trials as T
from topdown_agent.runtime.experimentalist.bridge_views import _run_overview
from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager, RunState
from topdown_agent.runtime.experimentalist.config import RunConfig, verify_resume_config_json
from topdown_agent.runtime.experimentalist.controller import RunController, StageOutput, StubStage
from topdown_agent.runtime.experimentalist.objective import Objective
from topdown_agent.runtime.experimentalist.stages.execute import ExecuteStage
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

SWEEP_THREAD = "t-objective"
_BASE_CFG: dict[str, Any] = {
    "dataset_path": "/data/sample_ms2.msalign",
    "fasta_path": "/data/db.fasta",
    "goal": {"threshold": {"metric": "proteoform_pass_count", "op": ">=", "value": 100}},
    "budget": {"max_cpu_hours": 1, "max_wall_clock_hours": 1, "max_disk_gb": 1},
}


def _make_trial(
    tmp_path: Path,
    tag: str,
    *,
    total: int,
    named: int = 0,
    unknown: int = 0,
    config: dict[str, dict[str, Any]] | None = None,
    role: str = "candidate",
    start_idx: int = 0,
) -> T.Trial:
    rows: list[AnnRow] = []
    for k in range(total):
        idx = start_idx + k
        acc = f"P{idx:04d}"
        mass = 10000.0 + idx * 15.0
        if k < named:
            rows.append((acc, mass, "M.ABCD.E", 0, "", 1, "Acetyl", "-", 0.002, "NONE"))
        elif k < named + unknown:
            rows.append((acc, mass, "M.ABCD.E", 1, "+15.9949:[3]", 0, "", "-", 0.002, "NONE"))
        else:
            rows.append((acc, mass, "M.ABCD.E", 0, "", 0, "", "-", 0.002, "NONE"))
    tsv = _write_annotation_tsv(tmp_path / f"{tag}.tsv", rows)
    return T.Trial(
        trial_id=tag,
        cycle_id=0 if role == "baseline" else 1,
        config=config if config is not None else {"toppic": {}},
        split="A",
        pfm=float(total),
        result_tsv=str(tsv),
        role=role,
        named_ptm_count=named,
        unknown_shift_count=unknown,
        diagnostics={
            "named_ptm_proteoform_count": float(named),
            "unknown_shift_proteoform_count": float(unknown),
        },
    )


def _selection_case_trials(tmp_path: Path, case: str) -> tuple[T.Trial, T.Trial, T.Trial]:
    """Return (baseline, incumbent, challenger) for one selection scenario."""
    base = _make_trial(tmp_path, "base", total=50, named=0, unknown=8, config={"toppic": {}}, role="baseline")
    if case == "depth_win":
        cand = _make_trial(tmp_path, "cand", total=56, named=0, unknown=8, config={"toppic": {"num_shift": 2}})
        return base, base, cand
    if case == "annotation_win":
        cand = _make_trial(
            tmp_path, "cand", total=50, named=7, unknown=1, config={"toppic": {"variable_ptms": "acetyl"}},
        )
        return base, base, cand
    if case == "tie_fewer_knobs":
        inc = _make_trial(
            tmp_path, "inc", total=50, named=0, unknown=8,
            config={"toppic": {"num_shift": 2, "mass_error_tolerance": 5}},
        )
        cand = _make_trial(tmp_path, "cand", total=50, named=0, unknown=8, config={"toppic": {"num_shift": 2}})
        return base, inc, cand
    if case == "slight_depth_loss_within_tolerance":
        # Floor for base=50 is 50 - max(1, ceil(0.02 * 50)) = 49.
        cand = _make_trial(
            tmp_path, "cand", total=49, named=7, unknown=0, config={"toppic": {"variable_ptms": "acetyl"}},
        )
        return base, base, cand
    if case == "depth_loss_beyond_tolerance":
        # 48 < floor 49 for base=50.
        cand = _make_trial(
            tmp_path, "cand", total=48, named=7, unknown=0, config={"toppic": {"variable_ptms": "acetyl"}},
        )
        return base, base, cand
    if case == "depth_win_with_annotation_loss":
        inc = _make_trial(
            tmp_path, "inc", total=50, named=7, unknown=1, config={"toppic": {"variable_ptms": "acetyl"}},
        )
        cand = _make_trial(tmp_path, "cand", total=56, named=0, unknown=8, config={"toppic": {"num_shift": 2}})
        return base, inc, cand
    raise AssertionError(f"Unknown case: {case}")


@pytest.mark.parametrize(
    ("objective", "case", "expected"),
    [
        ("depth", "depth_win", True),
        ("depth", "annotation_win", False),
        ("depth", "tie_fewer_knobs", True),
        ("depth", "slight_depth_loss_within_tolerance", False),
        ("depth", "depth_loss_beyond_tolerance", False),
        ("depth", "depth_win_with_annotation_loss", True),
        ("balanced", "depth_win", True),
        ("balanced", "annotation_win", True),
        ("balanced", "tie_fewer_knobs", True),
        ("balanced", "slight_depth_loss_within_tolerance", False),
        ("balanced", "depth_loss_beyond_tolerance", False),
        ("balanced", "depth_win_with_annotation_loss", True),
        ("annotation", "depth_win", True),
        ("annotation", "annotation_win", True),
        ("annotation", "tie_fewer_knobs", True),
        ("annotation", "slight_depth_loss_within_tolerance", True),
        ("annotation", "depth_loss_beyond_tolerance", False),
        ("annotation", "depth_win_with_annotation_loss", False),
    ],
)
def test_selection_replaces_incumbent_by_objective(
    tmp_path: Path, objective: Objective, case: str, expected: bool,
) -> None:
    base, inc, cand = _selection_case_trials(tmp_path, case)
    state = RunState(run_id="r-sel-obj", cycle_id=1, baseline_id=base.trial_id, incumbent_id=inc.trial_id)
    led = T.Ledger(state.trials)
    led.add(base)
    if inc.trial_id != base.trial_id:
        led.add(inc)
    stage = ExecuteStage(
        fasta_path=tmp_path / "f.fa",
        msalign_path=None,
        work_root=tmp_path,
        runner=_AnnotationToppic(lambda _c, _p: ([], False)),
        objective=objective,
    )
    assert stage._replaces_incumbent(state, cand) is expected


async def _run_holdout_case(
    tmp_path: Path,
    objective: Objective,
    spec_fn: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    js = await make_job_store(tmp_path)
    try:
        await seed_thread(js, SWEEP_THREAD)
        store = ExperimentalistStore(js)
        mzml = tmp_path / "sample.mzML"
        mzml.write_text("<mzML/>", encoding="utf-8")
        fasta = tmp_path / "db.fasta"
        fasta.write_text(">P\nMABCDE\n", encoding="utf-8")
        cfg = RunConfig.from_dict({
            "thread_id": SWEEP_THREAD,
            "fasta_path": str(fasta),
            "mzml_path": str(mzml),
            "run_id": f"r-{objective}",
            "mode": "joint",
            "objective": objective,
            "validation": "holdout",
            "split_salt": "obj-salt",
            "depth_gate": 5,
            "goal": {"threshold": {"metric": "proteoform_pass_count", "op": ">=", "value": 999}},
            "budget": {"max_cpu_hours": 1, "max_wall_clock_hours": 1, "max_disk_gb": 1},
        })
        stage = ExecuteStage(
            fasta_path=fasta,
            msalign_path=None,
            work_root=tmp_path / "run",
            mzml_path=mzml,
            runner=_AnnotationToppic(spec_fn),
            topfd_runner=FakeTopfd(n=60),
            mode="joint",
            objective=objective,
            validation="holdout",
            split_salt="obj-salt",
            depth_gate=5,
        )

        class _AcquireOne(StubStage):
            async def run(self, state: RunState, prior_output: Any) -> StageOutput:
                if state.cycle_id == 1:
                    return StageOutput(proposals=[{
                        "proposal_id": "p-obj",
                        "op_type": "submit_trial",
                        "config": {"toppic": {"num_shift": 2}},
                    }])
                return StageOutput(proposals=[])

        stubs = [
            StubStage(name="gap"),
            StubStage(name="hypothesize"),
            StubStage(name="design"),
            _AcquireOne(name="acquire"),
            stage,
            StubStage(name="reflect"),
        ]
        out_dir = tmp_path / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.yaml").write_text(f"mode: joint\nobjective: {objective}\n", encoding="utf-8")
        ctl = RunController(cfg, store, CheckpointManager(out_dir), stubs, output_dir=out_dir)
        await ctl.create()
        await ctl.start(max_cycles=1)
        results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
        overview = _run_overview(out_dir, ctl.run_state)
        return results, overview
    finally:
        await js.database.close()


def _make_holdout_spec(case: str) -> Any:
    def spec(cmd: list[str], cwd: Path) -> tuple[list[AnnRow], bool]:
        is_b = "verify" in cwd.parts or "final" in cwd.parts
        tuned = _flag(cmd, "--num-shift", "1") == "2"
        if case == "depth_win":
            return _rows_with_ann((56 if tuned else 50) if is_b else (56 if tuned else 50)), False
        if case == "annotation_win":
            # +6/-0 named PTMs on both halves: one-sided p = 0.0156 <= 0.05.
            return (_rows_with_ann(50, named_count=6) if tuned else _rows_with_ann(50, unknown_count=6)), False
        if case == "annotation_borderline_p_00625":
            # +4/-0 named PTMs on holdout B: one-sided p = 0.0625 (<= 0.10, > 0.05 -> rejected).
            if not is_b:
                return (_rows_with_ann(50, named_count=6) if tuned else _rows_with_ann(50, unknown_count=6)), False
            rows_b = (
                _rows_with_ann(50, named_count=4, unknown_count=2)
                if tuned
                else _rows_with_ann(50, unknown_count=6)
            )
            return rows_b, False
        if case == "tie":
            # Selection wins on depth (+6), held-out is an exact tie (50 vs 50, 0 vs 0 named PTMs).
            if not is_b:
                return _rows_with_ann(56 if tuned else 50), False
            return _rows_with_ann(50), False
        if case == "slight_depth_loss_within_tolerance":
            # Base=50, floor=49; tuned has 49 (-1, p_loss=0.50 > 0.05) and +6 named PTMs (p_gain=0.0156 <= 0.05).
            return (_rows_with_ann(49, named_count=6) if tuned else _rows_with_ann(50, unknown_count=6)), False
        if case == "depth_loss_beyond_tolerance":
            # Selection passes (50 -> 50, +6 named), held-out drops 50 -> 48 (< floor 49).
            if not is_b:
                return (_rows_with_ann(50, named_count=6) if tuned else _rows_with_ann(50, unknown_count=6)), False
            return (_rows_with_ann(48, named_count=6) if tuned else _rows_with_ann(50, unknown_count=6)), False
        if case == "significant_heldout_loss":
            # Base=300, floor=294 (2% drop = 6); held-out drops 300 -> 295 (+0/-5 has p_loss=0.0312 <= 0.05).
            if not is_b:
                return (_rows_with_ann(300, named_count=8) if tuned else _rows_with_ann(300, unknown_count=8)), False
            return (_rows_with_ann(295, named_count=8) if tuned else _rows_with_ann(300, unknown_count=8)), False
        raise AssertionError(f"Unknown holdout case: {case}")

    return spec


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("objective", "case", "expected_decision", "expected_adopted_by"),
    [
        ("depth", "depth_win", "tuned", "depth"),
        ("depth", "annotation_win", "default", None),
        ("depth", "annotation_borderline_p_00625", "default", None),
        ("depth", "tie", "default", None),
        ("depth", "slight_depth_loss_within_tolerance", "default", None),
        ("depth", "depth_loss_beyond_tolerance", "default", None),
        ("depth", "significant_heldout_loss", "default", None),
        ("balanced", "depth_win", "tuned", "depth"),
        ("balanced", "annotation_win", "tuned", "annotation"),
        ("balanced", "annotation_borderline_p_00625", "default", None),
        ("balanced", "tie", "default", None),
        ("balanced", "slight_depth_loss_within_tolerance", "default", None),
        ("balanced", "depth_loss_beyond_tolerance", "default", None),
        ("balanced", "significant_heldout_loss", "default", None),
        ("annotation", "depth_win", "tuned", "depth"),
        ("annotation", "annotation_win", "tuned", "annotation"),
        ("annotation", "annotation_borderline_p_00625", "default", None),
        ("annotation", "tie", "default", None),
        ("annotation", "slight_depth_loss_within_tolerance", "tuned", "annotation"),
        ("annotation", "depth_loss_beyond_tolerance", "default", None),
        ("annotation", "significant_heldout_loss", "default", None),
    ],
)
async def test_heldout_adoption_by_objective(
    tmp_path: Path,
    objective: Objective,
    case: str,
    expected_decision: str,
    expected_adopted_by: str | None,
) -> None:
    results, overview = await _run_holdout_case(tmp_path, objective, _make_holdout_spec(case))
    ver = results["verification"]
    assert results["objective"] == objective
    assert overview["objective"] == objective
    assert ver["objective"] == objective
    assert ver["decision"] == expected_decision
    assert ver["adopted_by"] == expected_adopted_by
    assert overview["adopted_by"] == expected_adopted_by
    if expected_adopted_by == "annotation":
        assert ver["adopt_annotation_p"] == 0.05
    elif expected_adopted_by == "depth":
        assert ver["adopt_p"] == 0.10


@pytest.mark.parametrize(
    ("stored_obj", "cfg_obj", "should_pass"),
    [
        ("balanced", "balanced", True),
        ("depth", "depth", True),
        ("annotation", "annotation", True),
        (None, "balanced", True),
        ("balanced", "depth", False),
        ("depth", "annotation", False),
        ("annotation", "balanced", False),
    ],
)
def test_resume_refuses_different_objective(
    tmp_path: Path, stored_obj: Objective | None, cfg_obj: Objective, should_pass: bool,
) -> None:
    cfg = RunConfig.from_dict({**_BASE_CFG, "run_id": "r-res-obj", "objective": cfg_obj})
    stored_dict = {**_BASE_CFG, "run_id": "r-res-obj", "mode": "toppic"}
    if stored_obj is not None:
        stored_dict["objective"] = stored_obj
    if should_pass:
        verify_resume_config_json(cfg, json.dumps(stored_dict))
    else:
        with pytest.raises(ValueError, match="objective"):
            verify_resume_config_json(cfg, json.dumps(stored_dict))

    fasta = tmp_path / "db.fasta"
    fasta.write_text(">P1\nMAK\n", encoding="utf-8")
    msalign = tmp_path / "sample_ms2.msalign"
    msalign.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    work = tmp_path / "id_work"
    eff_stored: Objective = stored_obj if stored_obj is not None else "balanced"
    st_a = ExecuteStage(
        fasta_path=fasta, msalign_path=msalign, work_root=work,
        objective=eff_stored,
    )
    st_b = ExecuteStage(
        fasta_path=fasta, msalign_path=msalign, work_root=work,
        objective=cfg_obj,
    )
    with st_a._exec_scope():
        assert st_a.run_identity()["objective"] == (stored_obj or "balanced")
        st_a._check_identity()
    with st_b._exec_scope():
        if should_pass:
            st_b._check_identity(require_existing=True)
        else:
            with pytest.raises(RuntimeError, match="objective"):
                st_b._check_identity(require_existing=True)


def test_start_autosearch_schema_accepts_three_objectives_and_rejects_others() -> None:
    tools = {t.name: t for t in build_agent_tools(SimpleNamespace(_workspace_root="/tmp"))}
    tool = tools["start_autosearch"]
    props = convert_to_openai_tool(tool)["function"]["parameters"]["properties"]
    assert "objective" in props
    assert props["objective"].get("enum") == ["balanced", "depth", "annotation", "sav_disambiguation"]
    assert "default" not in props["objective"]
    assert tool.args_schema.model_validate({"fasta_path": "/tmp/a.fasta"}).objective is None
    assert tool.args_schema.model_validate({"fasta_path": "/tmp/a.fasta", "objective": ""}).objective is None
    for val in ("balanced", "depth", "annotation", "sav_disambiguation"):
        parsed = tool.args_schema.model_validate({"fasta_path": "/tmp/a.fasta", "objective": val})
        assert parsed.objective == val
    for bad in ("speed", "pfm", "ptm_masses_recovered"):
        with pytest.raises(ValidationError):
            tool.args_schema.model_validate({"fasta_path": "/tmp/a.fasta", "objective": bad})


def test_optimize_metric_env_switch_removed() -> None:
    assert importlib.util.find_spec("topdown_agent.runtime.experimentalist.stages.llm._metric") is None


def _paired(gained: int, lost: int, p_gain: float) -> dict[str, Any]:
    return {"gained": gained, "lost": lost, "delta": gained - lost, "p_gain": p_gain, "p_loss": 1.0}


@pytest.mark.parametrize(
    ("objective", "expected"),
    [
        ("balanced", "held-out annotation gain not resolved (+4/−0"),
        ("annotation", "held-out annotation gain not resolved (+4/−0"),
        ("depth", "(selection bias)"),
    ],
)
def test_unresolved_annotation_gain_is_the_default_reason_unless_depth_only(
    objective: Objective, expected: str
) -> None:
    from topdown_agent.runtime.experimentalist.objective import HoldoutInput, evaluate_heldout_adoption

    decision = evaluate_heldout_adoption(
        HoldoutInput(
            objective=objective,
            base_sel_pfm=31.0,
            inc_sel_pfm=31.0,
            base_held_pfm=31.0,
            inc_held_pfm=31.0,
            pfm_paired=_paired(1, 1, 0.75),
            ann_paired=_paired(4, 0, 0.0625),
        )
    )
    assert decision.decision == "default"
    assert expected in decision.reason


def test_start_autosearch_schema_has_no_goal_metric_field() -> None:
    """The threshold only ever applies to the 1% FDR proteoform count; a metric field misleads."""
    from topdown_agent.agent.tools.sweep import StartSweepRunSchema

    assert "goal_metric" not in StartSweepRunSchema.model_json_schema()["properties"]
