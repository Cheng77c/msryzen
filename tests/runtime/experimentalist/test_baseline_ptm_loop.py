"""TDD regression tests for baseline shift-evidence c1/c2 loop and -B/-H binding."""
from __future__ import annotations

import dataclasses
import json
import shlex
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.experimentalist import ptm_evidence, ptm_prior
from topdown_agent.runtime.experimentalist import trials as T
from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager, RunState
from topdown_agent.runtime.experimentalist.config import RunConfig
from topdown_agent.runtime.experimentalist.controller import RunController, StageOutput
from topdown_agent.runtime.experimentalist.factory import make_stages
from topdown_agent.runtime.experimentalist.scratch import ScratchPad
from topdown_agent.runtime.experimentalist.search_space import SearchSpace
from topdown_agent.runtime.experimentalist.stages.acquire import (
    AcquireStage,
    _c1_ptm_stepdown_reason,
    classic_candidates,
)
from topdown_agent.runtime.experimentalist.stages.execute import (
    ExecuteStage,
    ToppicResult,
    ToppicRunResult,
)
from topdown_agent.runtime.experimentalist.stages.execute_io import _build_args
from topdown_agent.runtime.experimentalist.stages.llm._ctx import SweepContext
from topdown_agent.runtime.experimentalist.stages.llm.reflect import (
    compute_verdicts,
    factual_notes,
    hypothesis_verdict,
)
from topdown_agent.runtime.experimentalist.stages.llm.schemas import Verdict
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.ptm_format import parse_modifications

_TSV_HEADER = (
    "# proteoform_cutoff_type\tFDR\n"
    "# proteoform_cutoff_value\t0.01\n"
    "Data file name\tPrSM ID\tSpectrum ID\tFragmentation\tScans\t"
    "Retention time\t#peaks\tCharge\tPrecursor mass\tAdjusted precursor mass\t"
    "Proteoform ID\tFeature intensity\tFeature score\tFeature apex time\t"
    "#Protein hits\tProtein accession\tProtein description\tFirst residue\t"
    "Last residue\tSpecial amino acids\tDatabase protein sequence\tProteoform\t"
    "Proteoform mass\t#unexpected modifications\tUnexpected modifications\tMIScore\t"
    "#variable PTMs\t#matched peaks\t#matched fragment ions\tE-value\t"
    "Spectrum-level Q-value\tProteoform-level Q-value\n"
)


def _write_shift_tsv(path: Path, shifts: list[str], *, precursor_adj: float = 1004.0) -> None:
    rows: list[str] = []
    # Unmodified reference rows so mass_error_evidence computes a clean prior (~4 ppm).
    for i in range(6):
        rows.append(
            f"d\t{i}\t{i}\tCID\t{i}\t10\t100\t10\t1000.0\t{precursor_adj}\t"
            f"u{i}\t\t\t\t1\tACC{i}\tx\t1\t10\t\tS\tM.ABCDEF.G\t1000\t0\t\t-\t"
            "0\t10\t10\t0.001\t0.005\t0.005\n"
        )
    offset = 100
    for i, shift in enumerate(shifts):
        idx = offset + i
        n_sh = 1 if shift else 0
        rows.append(
            f"d\t{idx}\t{idx}\tCID\t{idx}\t10\t100\t10\t1000.0\t1000.0\t"
            f"p{idx}\t\t\t\t1\tACC{idx}\tx\t1\t10\t\tS\tM.ABC({shift})DEF.G\t1000\t"
            f"{n_sh}\t{shift}\t0.9\t0\t10\t10\t0.001\t0.005\t0.005\n"
        )
    path.write_text(_TSV_HEADER + "".join(rows), encoding="utf-8")


@dataclass
class _StubRunner:
    """Writes a synthetic proteoform TSV per trial and records invoked commands."""

    shift_provider: dict[str, list[str]] = field(default_factory=dict)
    default_shifts: list[str] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)

    def run(self, cmd, cwd, timeout):
        cwd_p = Path(cwd)
        self.calls.append({"cmd": list(cmd), "cwd": cwd_p})
        msalign_name = cmd[-1]
        stem = Path(msalign_name).stem
        shifts = self.shift_provider.get(cwd_p.name, self.default_shifts)
        _write_shift_tsv(cwd_p / f"{stem}_toppic_proteoform.tsv", shifts)
        return ToppicRunResult(returncode=0, stdout="ok", stderr="")


def _make_inputs(tmp_path: Path) -> tuple[Path, Path]:
    fasta = tmp_path / "db.fasta"
    fasta.write_text(">P1\nMAKDEFGHIK\n", encoding="utf-8")
    msalign = tmp_path / "sample_ms2.msalign"
    msalign.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    (tmp_path / "sample_ms2.feature").write_text("", encoding="utf-8")
    return fasta, msalign


@pytest.mark.asyncio
async def test_baseline_shift_evidence_dedup_by_trial_and_drives_c1_variable_ptms(tmp_path: Path):
    """Case 1: bootstrap reads baseline shifts, deduplicates by trial_id, and puts variable_ptms in c1."""
    fasta, msalign = _make_inputs(tmp_path)
    work = tmp_path / "work"
    runner = _StubRunner(default_shifts=["+42.0106:[3]"] * 4 + ["+79.9663:[4]"] * 3)
    stage = ExecuteStage(
        fasta_path=fasta,
        msalign_path=msalign,
        work_root=work,
        runner=runner,
        timeout_seconds=10,
        validation="none",
    )
    state = RunState(run_id="r-case1", cycle_id=0)
    await stage.bootstrap(state)

    recs = state.metric_history.get("_shift_ptm_candidates") or []
    assert "acetyl" in recs and "phospho" in recs
    assert len(recs) <= 3

    # Reading the same trial_id twice or another trial searching identical spectra must not sum counts.
    dup_dir = work / "cycle_00001" / "dup_a"
    dup_dir2 = work / "cycle_00001" / "dup_b"
    dup_dir.mkdir(parents=True)
    dup_dir2.mkdir(parents=True)
    tsv_a = dup_dir / "sample_ms2_toppic_proteoform.tsv"
    tsv_b = dup_dir2 / "sample_ms2_toppic_proteoform.tsv"
    _write_shift_tsv(tsv_a, ["+14.0157:[2]"] * 2)
    _write_shift_tsv(tsv_b, ["+14.0157:[2]"] * 2)

    sub_state = RunState(run_id="r-sub", cycle_id=1)
    with stage._exec_scope():
        stage._read_shift_evidence(
            sub_state,
            [
                ToppicResult(
                    proposal_id="pa", cycle_id=1, returncode=0, stderr="",
                    proteoform_pass_count=8, work_dir=dup_dir, trial_id="t-1", result_tsv=str(tsv_a),
                ),
                ToppicResult(
                    proposal_id="pb", cycle_id=1, returncode=0, stderr="",
                    proteoform_pass_count=8, work_dir=dup_dir2, trial_id="t-2", result_tsv=str(tsv_b),
                ),
                # Repeat same trial_id t-1 to check trial_id deduplication.
                ToppicResult(
                    proposal_id="pa-dup", cycle_id=1, returncode=0, stderr="",
                    proteoform_pass_count=8, work_dir=dup_dir, trial_id="t-1", result_tsv=str(tsv_a),
                ),
            ],
        )
    assert (sub_state.metric_history.get("_shift_ptm_candidates") or []) == []

    # Same repeated shift (+42.0106 x4) reported across two trials stays count 4, never 8.
    ev_two = ptm_evidence.summarize_by_trial({
        "t-base": [42.010565] * 4,
        "t-next": [42.010565] * 4,
    })
    assert ev_two.matched["acetyl"] == 4
    assert ev_two.total == 4

    # Top-K cap (K <= 3) when 4 distinct PTMs meet threshold.
    many_ev = ptm_evidence.summarize(
        [15.994915] * 10 + [79.966331] * 8 + [14.01565] * 6 + [28.0313] * 4,
    )
    assert ptm_evidence.recommend(many_ev) == ["oxidation", "phospho", "methyl"]

    # Equal-mass site-subset (nterm_acetyl under acetyl) and near-isobaric neighbors must not crowd out distinct PTMs.
    acet_ev = ptm_evidence.summarize([42.010565] * 5 + [79.966331] * 4 + [15.994915] * 3)
    assert ptm_evidence.recommend(acet_ev) == ["acetyl", "phospho", "oxidation"]
    assert ptm_evidence.recommend(acet_ev, max_candidates=4) == [
        "acetyl", "phospho", "oxidation", "trimethyl",
    ]

    # c1 selects data-driven variable_ptms cleanly ahead of approximate_spectra/truncation.
    state.cycle_id = 1
    out = await AcquireStage(top_n=2).run(state, StageOutput(metadata={"plans": []}))
    assert out.proposals
    c1_ptms = [p["config"]["toppic"].get("variable_ptms") for p in out.proposals]
    assert any(v and "acetyl" in v and "phospho" in v for v in c1_ptms), c1_ptms


@pytest.mark.asyncio
async def test_no_shift_evidence_selects_paired_shift_bounds_and_never_unpaired(tmp_path: Path):
    """Case 2: without shift evidence, c1 tries paired +-2000 bounds; min_shift/max_shift never appear singly."""
    fasta, msalign = _make_inputs(tmp_path)
    runner = _StubRunner(default_shifts=[])
    stage = ExecuteStage(
        fasta_path=fasta,
        msalign_path=msalign,
        work_root=tmp_path / "work",
        runner=runner,
        timeout_seconds=10,
        validation="none",
    )
    state = RunState(run_id="r-case2", cycle_id=0)
    await stage.bootstrap(state)
    assert not (state.metric_history.get("_shift_ptm_candidates") or [])

    state.cycle_id = 1
    ctx = SweepContext()

    inc_trial = T.Ledger(state.trials).get(state.incumbent_id)
    assert inc_trial is not None
    cands = classic_candidates(state, ctx, "toppic", inc_trial)
    for c in cands:
        touches_min = "toppic.min_shift" in c.changes
        touches_max = "toppic.max_shift" in c.changes
        assert touches_min == touches_max, f"unpaired shift candidate emitted: {c.changes}"

    # Clear measured tolerance difference so +-2000 takes c1 even at top_n=1, and verify pairing at top_n=2.
    state.evidence.pop("mass_error", None)
    out = await AcquireStage(top_n=2, ctx=ctx).run(state, StageOutput(metadata={"plans": []}))
    paired_proposals = [
        p["config"]["toppic"] for p in out.proposals
        if p["config"]["toppic"].get("min_shift") == -2000.0
        and p["config"]["toppic"].get("max_shift") == 2000.0
    ]
    assert paired_proposals, f"expected paired +-2000 in c1 proposals: {out.proposals}"

    # Unpaired LLM shift proposals are rejected as invalid when num_shift >= 1.
    screen_out = await AcquireStage(top_n=3, ctx=ctx).run(
        state,
        StageOutput(metadata={"plans": [
            {"changes": {"toppic.min_shift": -2000.0}, "plan_kind": "explore", "justification": "unpaired"},
            {"changes": {"toppic.max_shift": 2000.0}, "plan_kind": "explore", "justification": "unpaired"},
            {
                "changes": {"toppic.min_shift": -2000.0, "toppic.max_shift": 2000.0},
                "plan_kind": "explore",
                "justification": "paired",
            },
        ]}),
    )
    llm_pool = [c for c in screen_out.metadata["pool"] if c["source"] == "llm"]
    unpaired_statuses = [c["status"] for c in llm_pool[:2]]
    assert unpaired_statuses == ["invalid", "invalid"]


def test_toppic_cmdline_binds_local_ptm_file_with_miscore_threshold(tmp_path: Path):
    """Case 3: miscore_threshold emits both -B/--local-ptm-file-name and -H/--miscore-threshold."""
    d_plain = tmp_path / "plain"
    d_plain.mkdir()
    args_plain = _build_args({"num_shift": 2, "miscore_threshold": 0.4}, work_dir=d_plain)
    assert "-B" in args_plain or "--local-ptm-file-name" in args_plain
    assert "-H" in args_plain or "--miscore-threshold" in args_plain
    b_flag = "--local-ptm-file-name" if "--local-ptm-file-name" in args_plain else "-B"
    local_file = d_plain / args_plain[args_plain.index(b_flag) + 1]
    assert local_file.exists()
    assert parse_modifications(local_file.read_text(encoding="utf-8"))

    # With -b and -H, -B passes full local_ptm_mod.txt instead of reusing ptm_mod.txt.
    d_var = tmp_path / "var"
    d_var.mkdir()
    args_var = _build_args({"num_shift": 1, "variable_ptms": "acetyl", "miscore_threshold": 0.3}, work_dir=d_var)
    assert "--variable-ptm-file-name" in args_var
    assert "--local-ptm-file-name" in args_var
    assert "--miscore-threshold" in args_var
    assert args_var[args_var.index("--variable-ptm-file-name") + 1] == "ptm_mod.txt"
    assert args_var[args_var.index("--local-ptm-file-name") + 1] == "local_ptm_mod.txt"
    assert (d_var / "local_ptm_mod.txt").is_file()

    # With num_shift=0 and no variable_ptms/-H, neither localization flag appears.
    d_zero = tmp_path / "zero"
    d_zero.mkdir()
    for zero_op in ({"num_shift": 0}, {"num_shift": 0, "ptm_strategy": "unknown_only"}):
        args_zero = _build_args(zero_op, work_dir=d_zero)
        assert "-B" not in args_zero and "--local-ptm-file-name" not in args_zero
        assert "-H" not in args_zero and "--miscore-threshold" not in args_zero

    # Unknown-shift or -b searches with num_shift >= 1 bind -B local_ptm_mod.txt paired with -H.
    for op_cfg in (
        {"num_shift": 2},
        {"num_shift": 2, "ptm_strategy": "unknown_only"},
        {"num_shift": 2, "variable_ptms": "acetyl"},
        {"ptm_strategy": "histone_hybrid"},
    ):
        args_paired = _build_args(op_cfg, work_dir=d_var)
        assert "--local-ptm-file-name" in args_paired
        assert args_paired[args_paired.index("--local-ptm-file-name") + 1] == "local_ptm_mod.txt"
        assert "--miscore-threshold" in args_paired
        assert args_paired[args_paired.index("--miscore-threshold") + 1] == "0.15"

    cond_text = SearchSpace.condition_text("toppic", "miscore_threshold")
    assert "local-ptm-file-name" in cond_text or "-B" in cond_text


@pytest.mark.asyncio
async def test_classic_proposer_simulation_c1_c2_order_and_ptm_prior(tmp_path: Path, monkeypatch):
    """Case 4: proposer='classic' simulation verifies c1 (PTM/num_shift=2) -> c2 (tol + combo) without LLM."""
    fasta, msalign = _make_inputs(tmp_path)
    cfg_path = tmp_path / "sweep.yaml"
    cfg_path.write_text(
        f"""
run_id: sim-classic
dataset_path: {msalign}
fasta_path: {fasta}
proposer: classic
validation: none
goal:
  threshold: {{ metric: proteoform_pass_count, op: ">=", value: 9999 }}
budget:
  max_cpu_hours: 100
  max_wall_clock_hours: 100
  max_disk_gb: 100
""",
        encoding="utf-8",
    )
    outputs = tmp_path / "out" / "sim-classic"
    jobs_root = outputs / "jobs"
    jobs_root.mkdir(parents=True)
    # Seed a UniProt PTM prior snapshot on disk to confirm offline loading without live HTTP calls.
    ptm_prior.PtmPriorSnapshot.build(
        query="organism_id:9606",
        snapshot_path=jobs_root / "uniprot_ptm_prior.json",
        search_fn=lambda q: {"results": [{"features": [{"description": "Phosphoserine"}]}]},
    )

    js = await make_job_store(tmp_path)
    await seed_thread(js, "t-classic")
    store = ExperimentalistStore(js)
    ckpt = CheckpointManager(outputs)
    scratch = ScratchPad(outputs, "sim-classic")
    runner = _StubRunner(default_shifts=["+42.0106:[3]"] * 4 + ["+79.9663:[4]"] * 3)

    stages = make_stages(
        fasta_path=fasta,
        msalign_path=msalign,
        work_root=jobs_root,
        scratch=scratch,
        top_n_per_cycle=2,
        toppic_runner=runner,
        proposer="classic",
    )
    cfg = dataclasses.replace(RunConfig.from_yaml(cfg_path), thread_id="t-classic")
    ctl = RunController(cfg, store, ckpt, stages)
    await ctl.create()
    try:
        await ctl.start(max_cycles=2)
    finally:
        await js.close()

    assert ctl.run_state.evidence.get("ptm_prior") == ["phospho"]
    loaded_prior = ptm_prior.PtmPriorSnapshot.load_if_present(jobs_root)
    assert loaded_prior is not None and loaded_prior.variable_ptm_ids() == ["phospho"]
    by_cycle: dict[int, list[dict]] = {}
    for t in ctl.run_state.trials:
        by_cycle.setdefault(t["cycle_id"], []).append(t["config"]["toppic"])

    c1_configs = by_cycle[1]
    assert any("variable_ptms" in c for c in c1_configs), c1_configs
    assert any(c.get("num_shift") == 2 and "variable_ptms" not in c for c in c1_configs), c1_configs

    c2_configs = by_cycle[2]
    assert any("mass_error_tolerance" in c for c in c2_configs), c2_configs
    assert any(c.get("num_shift") == 2 and "variable_ptms" in c for c in c2_configs), c2_configs


def test_isotope_error_shifts_are_excluded_from_ptm_matching(tmp_path: Path):
    """Isotope multiples (+-1..3 x 1.00235 Da) and >1% FDR rows must not trigger PTM matches."""
    ev_iso = ptm_evidence.summarize([1.00235] * 5)
    assert "deamidation" not in ev_iso.matched
    assert ev_iso.explained == 0
    assert ev_iso.unexplained_top == ()
    assert ptm_evidence.recommend(ev_iso) == []

    for mult_shift in (-1.00235, 2.0047, -2.0047, 3.00705, -3.00705):
        ev_m = ptm_evidence.summarize([mult_shift] * 4)
        assert ev_m.matched == {}
        assert ev_m.unexplained_top == ()

    ev_mixed = ptm_evidence.summarize([1.00235] * 5 + [42.010565] * 4)
    assert ptm_evidence.recommend(ev_mixed) == ["acetyl", "trimethyl"]

    tsv = tmp_path / "fdr_filter_toppic_proteoform.tsv"
    rows = [
        f"d\t{i}\t{i}\tCID\t{i}\t10\t100\t10\t1000.0\t1000.0\tp{i}\t\t\t\t1\tACC{i}\tx\t1\t10\t"
        f"\tS\tM.ABC(+79.9663)DEF.G\t1000\t1\t+79.9663:[3]\t0.9\t0\t10\t10\t0.001\t0.005\t0.25\n"
        for i in range(5)
    ] + [
        "d\t99\t99\tCID\t99\t10\t100\t10\t1000.0\t1000.0\tp99\t\t\t\t1\tACC99\tx\t1\t10\t"
        "\tS\tM.ABC(+42.0106)DEF.G\t1000\t1\t+42.0106:[3]\t0.9\t0\t10\t10\t0.001\t0.005\t0.005\n"
    ]
    tsv.write_text(_TSV_HEADER + "".join(rows), encoding="utf-8")
    assert ptm_evidence.parse_proteoform_tsv(tsv, roots=(tmp_path,)) == [42.0106]


def test_failed_and_fdr_anomaly_trials_do_not_enter_shift_evidence(tmp_path: Path):
    """Failed (rc != 0) or FDR-anomalous trials must not enter shift evidence or pollute max counts."""
    fasta, msalign = _make_inputs(tmp_path)
    work = tmp_path / "work"
    stage = ExecuteStage(
        fasta_path=fasta, msalign_path=msalign, work_root=work,
        runner=_StubRunner(), timeout_seconds=10, validation="none",
    )
    fail_dir = work / "cycle_00001" / "p_fail"
    anom_dir = work / "cycle_00001" / "p_anom"
    ok_dir = work / "cycle_00001" / "p_ok"
    for d in (fail_dir, anom_dir, ok_dir):
        d.mkdir(parents=True)
    _write_shift_tsv(fail_dir / "sample_ms2_toppic_proteoform.tsv", ["+42.0106:[3]"] * 5)
    anom_tsv = anom_dir / "sample_ms2_toppic_proteoform.tsv"
    _write_shift_tsv(anom_tsv, ["+79.9663:[4]"] * 6 + ["+15.9949:[2]"] * 5)
    ok_tsv = ok_dir / "sample_ms2_toppic_proteoform.tsv"
    _write_shift_tsv(ok_tsv, ["+15.9949:[2]"] * 2)

    state = RunState(run_id="r-ev-filter", cycle_id=1)
    with stage._exec_scope():
        stage._read_shift_evidence(
            state,
            [
                ToppicResult(
                    proposal_id="p_fail", cycle_id=1, returncode=1, stderr="boom",
                    proteoform_pass_count=None, work_dir=fail_dir, trial_id="t-fail", result_tsv="",
                ),
                ToppicResult(
                    proposal_id="p_anom", cycle_id=1, returncode=0, stderr="",
                    proteoform_pass_count=8, work_dir=anom_dir, trial_id="t-anom",
                    result_tsv=str(anom_tsv), fdr_anomaly=True,
                    diagnostic_metrics={"effective_fdr": 0.25},
                ),
                ToppicResult(
                    proposal_id="p_ok", cycle_id=1, returncode=0, stderr="",
                    proteoform_pass_count=8, work_dir=ok_dir, trial_id="t-ok",
                    result_tsv=str(ok_tsv), fdr_anomaly=False,
                ),
            ],
        )
    by_trial = state.metric_history.get("_shift_masses_by_trial") or {}
    assert set(by_trial) == {"t-ok"}
    assert (state.metric_history.get("_shift_ptm_candidates") or []) == []

    trial_state = RunState(run_id="r-trial-filter", cycle_id=0)
    with stage._exec_scope():
        stage._read_shift_evidence(
            trial_state,
            [
                T.Trial(trial_id="t-bad-status", cycle_id=0, config={"toppic": {}}, split="A",
                        status="failed", pfm=None, work_dir=str(fail_dir),
                        result_tsv=str(fail_dir / "sample_ms2_toppic_proteoform.tsv")),
                T.Trial(trial_id="t-bad-fdr", cycle_id=0, config={"toppic": {}}, split="A",
                        status="ok", pfm=8.0, effective_fdr=0.05, work_dir=str(anom_dir),
                        result_tsv=str(anom_tsv)),
            ],
        )
    assert not (trial_state.metric_history.get("_shift_masses_by_trial") or {})


def _make_c1_state(
    c1_trials: list[T.Trial],
    recs: list[str],
    *,
    split: str = "A",
    base_pfm: float = 49.0,
) -> RunState:
    state = RunState(run_id="r-stepdown", cycle_id=2)
    led = T.Ledger(state.trials)
    led.add(T.Trial(trial_id="t-base", cycle_id=0, config={"toppic": {}}, split=split, pfm=base_pfm))
    state.baseline_id = state.incumbent_id = "t-base"
    state.metric_history["_shift_ptm_candidates"] = list(recs)
    for t in c1_trials:
        led.add(t)
    return state


@pytest.mark.asyncio
async def test_c1_ptm_drop_or_failure_steps_down_c2_instead_of_pushing_combo():
    """When c1 Top-K PTM loses PFM or fails, c2 must step down and record the reason."""
    ctx = SweepContext(validation="holdout")

    # Subcase A: Top-3 dropped 24 PFM in c1 -> c2 steps down to Top-1 (never num_shift=2 + Top-3).
    st_drop = _make_c1_state(
        [
            T.Trial(
                trial_id="t-c1-ptm", cycle_id=1,
                config={"toppic": {"variable_ptms": "acetyl+phospho+oxidation"}},
                split="A", status="ok", pfm=25.0, parent_id="t-base",
                paired={"gained": 1, "lost": 25, "delta": -24, "p_gain": 1.0, "p_loss": 0.0001},
            ),
            T.Trial(
                trial_id="t-c1-ns", cycle_id=1,
                config={"toppic": {"num_shift": 2}},
                split="A", status="ok", pfm=49.0, parent_id="t-base",
                paired={"gained": 0, "lost": 0, "delta": 0, "p_gain": 1.0, "p_loss": 1.0},
            ),
        ],
        ["acetyl", "phospho", "oxidation"],
    )
    out_drop = await AcquireStage(top_n=2, ctx=ctx).run(st_drop, StageOutput(metadata={"plans": []}))
    c2_cfgs = [p["config"]["toppic"] for p in out_drop.proposals]
    assert not any(c.get("variable_ptms") == "acetyl+phospho+oxidation" for c in c2_cfgs), c2_cfgs
    assert any(c.get("variable_ptms") == "acetyl" and c.get("num_shift", 1) == 1 for c in c2_cfgs), c2_cfgs
    step_props = [p for p in out_drop.proposals if p["config"]["toppic"].get("variable_ptms") == "acetyl"]
    assert "step-down" in step_props[0]["rationale"].lower()
    assert "ptm_stepdown" in st_drop.evidence and st_drop.evidence["ptm_stepdown"]["to"] == "acetyl"

    # Subcase B: Top-2 failed in c1 -> c2 steps down to Top-1 without retrying Top-2.
    st_fail = _make_c1_state(
        [
            T.Trial(
                trial_id="t-c1-fail", cycle_id=1,
                config={"toppic": {"variable_ptms": "acetyl+phospho"}},
                split="A", status="failed", pfm=None, parent_id="t-base",
            ),
        ],
        ["acetyl", "phospho"],
    )
    out_fail = await AcquireStage(top_n=2, ctx=ctx).run(st_fail, StageOutput(metadata={"plans": []}))
    fail_cfgs = [p["config"]["toppic"] for p in out_fail.proposals]
    assert not any(c.get("variable_ptms") == "acetyl+phospho" for c in fail_cfgs), fail_cfgs
    assert any(c.get("variable_ptms") == "acetyl" for c in fail_cfgs), fail_cfgs

    # Subcase C: K=1 dropped in c1 and num_shift=2 untried -> c2 falls back to num_shift=2 only.
    st_k1 = _make_c1_state(
        [
            T.Trial(
                trial_id="t-c1-k1", cycle_id=1,
                config={"toppic": {"variable_ptms": "acetyl"}},
                split="A", status="ok", pfm=30.0, parent_id="t-base",
                paired={"gained": 0, "lost": 19, "delta": -19, "p_gain": 1.0, "p_loss": 0.0001},
            ),
        ],
        ["acetyl"],
    )
    out_k1 = await AcquireStage(top_n=2, ctx=ctx).run(st_k1, StageOutput(metadata={"plans": []}))
    k1_cfgs = [p["config"]["toppic"] for p in out_k1.proposals]
    assert not any("variable_ptms" in c for c in k1_cfgs), k1_cfgs
    assert any(c.get("num_shift") == 2 and "variable_ptms" not in c for c in k1_cfgs), k1_cfgs


@pytest.mark.asyncio
async def test_paired_shift_bounds_validation_and_composite_attribution():
    """One-sided default+changed shift bounds are rejected; paired +-2000 is attributed as one composite knob."""
    st = RunState(run_id="r-pair", cycle_id=1)
    led = T.Ledger(st.trials)
    led.add(T.Trial(trial_id="t-base", cycle_id=0, config={"toppic": {}}, split="A", pfm=40.0))
    st.baseline_id = st.incumbent_id = "t-base"

    ctx = SweepContext(validation="holdout")
    out = await AcquireStage(top_n=3, ctx=ctx).run(
        st,
        StageOutput(metadata={"plans": [
            {"changes": {"toppic.min_shift": -500.0, "toppic.max_shift": 2000.0},
             "plan_kind": "explore", "justification": "default min with widened max"},
            {"changes": {"toppic.min_shift": -2000.0, "toppic.max_shift": 500.0},
             "plan_kind": "explore", "justification": "widened min with default max"},
            {"changes": {"toppic.min_shift": -2000.0, "toppic.max_shift": 2000.0},
             "plan_kind": "explore", "justification": "paired widen"},
        ]}),
    )
    llm_pool = [c for c in out.metadata["pool"] if c["source"] == "llm"]
    assert [c["status"] for c in llm_pool[:2]] == ["invalid", "invalid"]
    assert llm_pool[2]["status"] in ("pending", "selected")

    # Reflect & trials.paired_effects attribute paired min_shift/max_shift as one composite axis.
    paired_gain = {"gained": 8, "lost": 0, "delta": 8, "z": 2.83,
                   "p_gain": 0.0039, "p_loss": 1.0, "p_two_sided": 0.0078}
    led.add(T.Trial(
        trial_id="t-pair", cycle_id=1,
        config={"toppic": {"min_shift": -2000.0, "max_shift": 2000.0}},
        split="A", pfm=48.0, parent_id="t-base", paired=paired_gain,
    ))
    led.add(T.Trial(
        trial_id="t-confounded", cycle_id=2,
        config={"toppic": {"min_shift": -2000.0, "max_shift": 2000.0, "num_shift": 2}},
        split="A", pfm=50.0, parent_id="t-base", paired=paired_gain,
    ))
    verdicts = compute_verdicts(st, ["t-pair", "t-confounded"])
    assert verdicts[0]["verdict"] == "resolved_gain"
    assert verdicts[0]["knob"] == "toppic.min_shift+toppic.max_shift"
    assert factual_notes([verdicts[0]])
    assert hypothesis_verdict(
        {"knob": "toppic.max_shift", "expected_direction": "up"}, verdicts
    ) is Verdict.provisional_confirmed
    assert verdicts[1]["verdict"] == "confounded"

    eff = {e["knob"]: e for e in T.paired_effects(led, "A")}
    assert "toppic.min_shift+toppic.max_shift" in eff
    obs = eff["toppic.min_shift+toppic.max_shift"]["observations"]
    assert len(obs) == 1 and abs(obs[0]["delta"]) == 8.0 and obs[0]["background"] == "toppic[defaults]"


def test_miscore_without_work_dir_raises_and_ptm_prior_is_consumed(tmp_path: Path):
    """miscore_threshold with work_dir=None must raise ValueError; ptm_prior drives variable_ptms fallback."""
    with pytest.raises(ValueError, match="work_dir"):
        _build_args({"num_shift": 2, "miscore_threshold": 0.4}, work_dir=None)

    fasta, msalign = _make_inputs(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    ptm_prior.PtmPriorSnapshot.build(
        query="organism_id:9606",
        snapshot_path=work / "uniprot_ptm_prior.json",
        search_fn=lambda q: {"results": [
            {"features": [{"description": "Phosphoserine"}, {"description": "N-linked glycosylation"}]},
        ]},
    )
    stage = ExecuteStage(
        fasta_path=fasta, msalign_path=msalign, work_root=work,
        runner=_StubRunner(), timeout_seconds=10, validation="none",
    )
    state = RunState(run_id="r-prior", cycle_id=1)
    stage._load_ptm_prior(state)
    # Only dictionary-valid IDs are loaded via variable_ptm_ids(); non-dictionary keywords are excluded.
    assert state.evidence.get("ptm_prior") == ["phospho"]

    led = T.Ledger(state.trials)
    led.add(T.Trial(trial_id="t-base", cycle_id=0, config={"toppic": {}}, split="full", pfm=40.0))
    state.baseline_id = state.incumbent_id = "t-base"
    cands = classic_candidates(state, SweepContext(), "toppic", led.get("t-base"))
    var_cands = [c for c in cands if c.changes.get("toppic.variable_ptms") == "phospho"]
    assert var_cands, cands
    pair_idx = next(i for i, c in enumerate(cands) if "toppic.min_shift" in c.changes)
    var_idx = cands.index(var_cands[0])
    # Cycle-1 promotes UniProt PTM prior ahead of untried shift-bound axes so 4-cycle sweeps test PTMs.
    assert var_idx < pair_idx


@pytest.mark.asyncio
async def test_c1_num_shift_expanding_recs_still_triggers_c2_stepdown():
    """c2 must step down even when c1 num_shift=2 refreshes _shift_ptm_candidates to Top-3."""
    ctx = SweepContext(validation="holdout")

    # Subset expansion: c1 dropped acetyl+phospho, then c1 num_shift=2 expanded recs to Top-3.
    st_expand = _make_c1_state(
        [
            T.Trial(
                trial_id="t-c1-ptm", cycle_id=1,
                config={"toppic": {"variable_ptms": "acetyl+phospho"}},
                split="A", status="ok", pfm=25.0, parent_id="t-base",
                paired={"gained": 1, "lost": 25, "delta": -24, "p_gain": 1.0, "p_loss": 0.0001},
            ),
            T.Trial(
                trial_id="t-c1-ns", cycle_id=1,
                config={"toppic": {"num_shift": 2}},
                split="A", status="ok", pfm=49.0, parent_id="t-base",
                paired={"gained": 0, "lost": 0, "delta": 0, "p_gain": 1.0, "p_loss": 1.0},
            ),
        ],
        ["oxidation", "acetyl", "phospho"],
    )
    out_expand = await AcquireStage(top_n=2, ctx=ctx).run(st_expand, StageOutput(metadata={"plans": []}))
    cfgs_expand = [p["config"]["toppic"] for p in out_expand.proposals]
    assert not any("acetyl" in str(c.get("variable_ptms", "")) for c in cfgs_expand), cfgs_expand
    assert any(c.get("variable_ptms") == "oxidation" and c.get("num_shift", 1) == 1 for c in cfgs_expand), cfgs_expand
    assert st_expand.evidence.get("ptm_stepdown", {}).get("to") == "oxidation"
    assert "acetyl+phospho" in st_expand.evidence["ptm_stepdown"]["reason"]

    # Multi-PTM fallback: a failed/degraded 2+ PTM set still steps down even if recs rotated completely.
    st_rotated = _make_c1_state(
        [
            T.Trial(
                trial_id="t-c1-ptm-rot", cycle_id=1,
                config={"toppic": {"variable_ptms": "acetyl+phospho"}},
                split="A", status="ok", pfm=25.0, parent_id="t-base",
                paired={"gained": 0, "lost": 24, "delta": -24, "p_gain": 1.0, "p_loss": 0.0001},
            ),
            T.Trial(
                trial_id="t-c1-ns-rot", cycle_id=1,
                config={"toppic": {"num_shift": 2}},
                split="A", status="ok", pfm=49.0, parent_id="t-base",
            ),
        ],
        ["oxidation", "methyl", "trimethyl"],
    )
    out_rot = await AcquireStage(top_n=2, ctx=ctx).run(st_rotated, StageOutput(metadata={"plans": []}))
    cfgs_rot = [p["config"]["toppic"] for p in out_rot.proposals]
    assert not any(c.get("variable_ptms") == "oxidation+methyl+trimethyl" for c in cfgs_rot), cfgs_rot
    assert any(c.get("variable_ptms") == "oxidation" for c in cfgs_rot), cfgs_rot

    # Single-PTM subset: c1 failed Top-1 subset of expanded Top-3 must not escalate to num_shift=2 + Top-3.
    st_sub1 = _make_c1_state(
        [
            T.Trial(
                trial_id="t-c1-sub1", cycle_id=1,
                config={"toppic": {"variable_ptms": "acetyl"}},
                split="A", status="failed", pfm=None, parent_id="t-base",
            ),
            T.Trial(
                trial_id="t-c1-ns1", cycle_id=1,
                config={"toppic": {"num_shift": 2}},
                split="A", status="ok", pfm=49.0, parent_id="t-base",
            ),
        ],
        ["oxidation", "acetyl", "phospho"],
    )
    out_sub1 = await AcquireStage(top_n=2, ctx=ctx).run(st_sub1, StageOutput(metadata={"plans": []}))
    cfgs_sub1 = [p["config"]["toppic"] for p in out_sub1.proposals]
    assert not any(c.get("variable_ptms") == "oxidation+acetyl+phospho" for c in cfgs_sub1), cfgs_sub1
    assert any(c.get("variable_ptms") == "oxidation" for c in cfgs_sub1), cfgs_sub1


class _ExpandingShiftRunner:
    """Stub runner simulating c1 PTM drop alongside c1 num_shift=2 expanding shifts to Top-3."""

    def run(self, cmd, cwd, timeout):
        cwd_p = Path(cwd)
        stem = Path(cmd[-1]).stem
        tsv = cwd_p / f"{stem}_toppic_proteoform.tsv"
        mod_text = ""
        if "--variable-ptm-file-name" in cmd:
            mod_name = cmd[cmd.index("--variable-ptm-file-name") + 1]
            mod_text = (cwd_p / mod_name).read_text(encoding="utf-8")
        is_ns2 = "--num-shift" in cmd and cmd[cmd.index("--num-shift") + 1] == "2"
        if "Acetyl" in mod_text and "Phospho" in mod_text:
            # Drop passing PFM below baseline (6 unmodified only vs baseline 13).
            _write_shift_tsv(tsv, [])
        elif is_ns2 and not mod_text:
            # Expand shift evidence with oxidation x5 while keeping PFM equal to baseline (13).
            rows = (
                "d\t0\t0\tCID\t0\t10\t100\t10\t1000.0\t1004.0\tu0\t\t\t\t1\tACC0\tx\t1\t10\t"
                "\tS\tM.ABCDEF.G\t1000\t0\t\t-\t0\t10\t10\t0.001\t0.005\t0.005\n"
            )
            shifts = ["+15.9949:[2]"] * 5 + ["+42.0106:[3]"] * 4 + ["+79.9663:[4]"] * 3
            for i, sh in enumerate(shifts, start=10):
                rows += (
                    f"d\t{i}\t{i}\tCID\t{i}\t10\t100\t10\t1000.0\t1000.0\tp{i}\t\t\t\t1\tACC{i}\tx\t1\t10\t"
                    f"\tS\tM.ABC({sh})DEF.G\t1000\t1\t{sh}\t0.9\t0\t10\t10\t0.001\t0.005\t0.005\n"
                )
            tsv.write_text(_TSV_HEADER + rows, encoding="utf-8")
        else:
            _write_shift_tsv(tsv, ["+42.0106:[3]"] * 4 + ["+79.9663:[4]"] * 3)
        return ToppicRunResult(returncode=0, stdout="ok", stderr="")


@pytest.mark.asyncio
async def test_classic_c1_num_shift_expands_top3_c2_steps_down_end_to_end(tmp_path: Path):
    """End-to-end classic sweep: c1 num_shift=2 refreshes recs to Top-3, c2 still steps down to Top-1."""
    fasta, msalign = _make_inputs(tmp_path)
    cfg_path = tmp_path / "sweep_stepdown.yaml"
    cfg_path.write_text(
        f"""
run_id: sim-stepdown
dataset_path: {msalign}
fasta_path: {fasta}
proposer: classic
validation: none
goal:
  threshold: {{ metric: proteoform_pass_count, op: ">=", value: 9999 }}
budget:
  max_cpu_hours: 100
  max_wall_clock_hours: 100
  max_disk_gb: 100
""",
        encoding="utf-8",
    )
    outputs = tmp_path / "out" / "sim-stepdown"
    jobs_root = outputs / "jobs"
    jobs_root.mkdir(parents=True)

    js = await make_job_store(tmp_path)
    await seed_thread(js, "t-stepdown")
    store = ExperimentalistStore(js)
    stages = make_stages(
        fasta_path=fasta,
        msalign_path=msalign,
        work_root=jobs_root,
        scratch=ScratchPad(outputs, "sim-stepdown"),
        top_n_per_cycle=2,
        toppic_runner=_ExpandingShiftRunner(),
        proposer="classic",
    )
    ctl = RunController(
        dataclasses.replace(RunConfig.from_yaml(cfg_path), thread_id="t-stepdown"),
        store,
        CheckpointManager(outputs),
        stages,
    )
    await ctl.create()
    try:
        await ctl.start(max_cycles=2)
    finally:
        await js.close()

    assert ctl.run_state.metric_history.get("_shift_ptm_candidates") == ["oxidation", "acetyl", "phospho"]
    c2_configs = [t["config"]["toppic"] for t in ctl.run_state.trials if t["cycle_id"] == 2]
    assert not any("+" in str(c.get("variable_ptms", "")) for c in c2_configs), c2_configs
    assert any(c.get("variable_ptms") == "oxidation" and c.get("num_shift", 1) == 1 for c in c2_configs), c2_configs
    assert ctl.run_state.evidence.get("ptm_stepdown", {}).get("to") == "oxidation"


class _HoldoutVarPtmRunner:
    """Stub runner emitting distinct target accessions so variable_ptms wins A and runs B verify."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], Path]] = []

    def run(self, cmd: list[str], cwd: Path, timeout: float) -> ToppicRunResult:
        self.calls.append((list(cmd), Path(cwd)))
        cwd_p = Path(cwd)
        stem = Path(cmd[-1]).stem
        n_rows = 12 if "--variable-ptm-file-name" in cmd else 4
        rows = "".join(
            f"d\t{i}\t{i}\tCID\t{i}\t10\t100\t10\t1000.0\t1000.0\tp{i}\t\t\t\t1\tACC_{i}\tx\t1\t10\t"
            "\tS\tM.ABCDEF.G\t1000\t0\t\t-\t0\t10\t10\t0.001\t0.005\t0.005\n"
            for i in range(n_rows)
        )
        (cwd_p / f"{stem}_toppic_proteoform.tsv").write_text(_TSV_HEADER + rows, encoding="utf-8")
        return ToppicRunResult(returncode=0, stdout="ok", stderr="")


@pytest.mark.asyncio
async def test_variable_ptm_and_holdout_verify_bind_local_ptm_and_record_toppic_args(tmp_path: Path):
    """Trials with -b (including split-B verify) bind -B and record actual TopPIC args."""
    fasta, msalign = _make_inputs(tmp_path)
    runner = _HoldoutVarPtmRunner()
    stage = ExecuteStage(
        fasta_path=fasta,
        msalign_path=msalign,
        work_root=tmp_path / "work",
        runner=runner,
        timeout_seconds=10,
        validation="holdout",
        final_full_run=False,
    )
    state = RunState(run_id="r-holdout-b", cycle_id=0)
    await stage.bootstrap(state)
    state.cycle_id = 1
    await stage.run(
        state,
        StageOutput(proposals=[{
            "proposal_id": "p-var",
            "op_type": "submit_trial",
            "config": {"toppic": {"variable_ptms": "acetyl"}},
        }]),
    )
    decision = await stage.finalize(state)
    assert decision["decision"] == "tuned"

    var_calls = [(cmd, cwd) for cmd, cwd in runner.calls if "--variable-ptm-file-name" in cmd]
    assert len(var_calls) == 2
    assert any(cwd.parent.name == "verify" for _, cwd in var_calls)
    for cmd, cwd in var_calls:
        assert "--local-ptm-file-name" in cmd
        assert cmd[cmd.index("--local-ptm-file-name") + 1] == "local_ptm_mod.txt"
        assert (cwd / "local_ptm_mod.txt").is_file()
        assert "Oxidation" in (cwd / "local_ptm_mod.txt").read_text(encoding="utf-8")

    assert len(state.trials) == 4
    for t in state.trials:
        recorded = shlex.split(t["artifact"]["toppic_args"])
        assert "--decoy" in recorded
        cfg_data = json.loads((Path(t["work_dir"]) / "config.json").read_text(encoding="utf-8"))
        assert cfg_data["toppic_args"] == recorded
        if t["config"].get("toppic", {}).get("variable_ptms"):
            assert "--variable-ptm-file-name" in recorded
            assert "--local-ptm-file-name" in recorded
            assert recorded[recorded.index("--local-ptm-file-name") + 1] == "local_ptm_mod.txt"
    assert stage.last_results[0].to_dict()["toppic_args"] == shlex.split(
        state.trials[1]["artifact"]["toppic_args"],
    )


@pytest.mark.asyncio
async def test_recorded_toppic_args_strip_directory_paths(tmp_path: Path):
    """Trial records capture TopPIC flags and basenames without host directory paths."""
    fasta, msalign = _make_inputs(tmp_path)
    secret_dir = tmp_path / "secret_customer_dir"
    stage = ExecuteStage(
        fasta_path=fasta,
        msalign_path=msalign,
        work_root=tmp_path / "work",
        runner=_StubRunner(),
        extra_args=("--fixed-mod", str(secret_dir / "custom_fixed.txt")),
        timeout_seconds=10,
        validation="none",
    )
    state = RunState(run_id="r-sanitize", cycle_id=0)
    await stage.bootstrap(state)
    t = state.trials[0]
    recorded_str = t["artifact"]["toppic_args"]
    assert "secret_customer_dir" not in recorded_str
    assert str(tmp_path) not in recorded_str
    assert fasta.name not in recorded_str
    assert msalign.name not in recorded_str
    assert shlex.split(recorded_str)[-2:] != [fasta.name, msalign.name]
    assert "custom_fixed.txt" in shlex.split(recorded_str)


@pytest.mark.asyncio
async def test_non_cycle2_num_shift_stepdown_uses_valid_candidate_kind():
    """Step-down to num_shift=2 after cycle 2 must emit a valid Candidate kind without KeyError."""
    ctx = SweepContext(validation="holdout")
    state = _make_c1_state(
        [
            T.Trial(
                trial_id="t-c1-k1", cycle_id=1,
                config={"toppic": {"variable_ptms": "acetyl"}},
                split="A", status="ok", pfm=30.0, parent_id="t-base",
                paired={"gained": 0, "lost": 19, "delta": -19, "p_gain": 1.0, "p_loss": 0.0001},
            ),
            T.Trial(
                trial_id="t-c2-tol", cycle_id=2,
                config={"toppic": {"mass_error_tolerance": 5}},
                split="A", status="ok", pfm=49.0, parent_id="t-base",
            ),
            T.Trial(
                trial_id="t-c2-pair", cycle_id=2,
                config={"toppic": {"min_shift": -2000.0, "max_shift": 2000.0}},
                split="A", status="ok", pfm=49.0, parent_id="t-base",
            ),
        ],
        ["acetyl"],
    )
    state.cycle_id = 3
    out = await AcquireStage(top_n=2, ctx=ctx).run(state, StageOutput(metadata={"plans": []}))
    valid_kinds = {"measured_prior", "llm", "untried_axis", "interaction", "refine"}
    assert all(c["kind"] in valid_kinds for c in out.metadata["pool"])
    assert any(p["config"]["toppic"].get("num_shift") == 2 for p in out.proposals)
    assert any(
        c["kind"] == "untried_axis" and c["changes"] == {"toppic.num_shift": 2}
        for c in out.metadata["pool"]
    )
    assert state.evidence.get("ptm_stepdown", {}).get("to") == "num_shift=2"


def test_c3_inherited_ptm_trial_drop_does_not_trigger_stepdown():
    """A c2 trial that only inherits an improving PTM set from its parent must not step down at c3."""
    state = _make_c1_state(
        [
            T.Trial(
                trial_id="t-c1-ptm", cycle_id=1,
                config={"toppic": {"variable_ptms": "acetyl+phospho"}},
                split="A", status="ok", pfm=70.0, parent_id="t-base",
                paired={"gained": 21, "lost": 0, "delta": 21, "p_gain": 0.001, "p_loss": 1.0},
            ),
            T.Trial(
                trial_id="t-c2-tol", cycle_id=2,
                config={"toppic": {"variable_ptms": "acetyl+phospho", "tolerance": 20}},
                split="A", status="ok", pfm=65.0, parent_id="t-c1-ptm",
                paired={"gained": 0, "lost": 5, "delta": -5, "p_gain": 1.0, "p_loss": 0.03},
            ),
        ],
        ["acetyl", "phospho"],
    )
    state.cycle_id = 3
    assert _c1_ptm_stepdown_reason(state, T.Ledger(state.trials), "A", ["acetyl", "phospho"]) is None
