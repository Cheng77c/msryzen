"""Tests for dictionary named-PTM annotation gain adoption and count recording."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.experimentalist import ptm_evidence
from topdown_agent.runtime.experimentalist import trials as T
from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager, RunState
from topdown_agent.runtime.experimentalist.config import RunConfig
from topdown_agent.runtime.experimentalist.controller import RunController, StageOutput, StubStage
from topdown_agent.runtime.experimentalist.stages.execute import ExecuteStage, ToppicRunResult
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

from .test_joint_pipeline import FakeTopfd, _flag

SWEEP_THREAD = "t-ann-gain"
AnnRow = tuple[str, float, str, int, str, int, str, str, float, str]

_BASE_CFG = {
    "fasta_path": "/f.fa",
    "goal": {"threshold": {"metric": "proteoform_pass_count", "op": ">=", "value": 1}},
    "budget": {"max_cpu_hours": 1, "max_wall_clock_hours": 1, "max_disk_gb": 1},
}


def _write_annotation_tsv(
    path: Path,
    rows: list[AnnRow],
    *,
    miscore_enabled: bool = False,
) -> Path:
    """Write a TopPIC proteoform TSV with annotation, shift, and MIScore columns.

    Each tuple is (acc, mass, proteoform, n_unexp, unexp, n_var, var_ptms, miscore, qval, nterm).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# proteoform_cutoff_type\tFDR\n"
        "# proteoform_cutoff_value\t0.01\n"
        f"# Localization with MIScore:\t{'True' if miscore_enabled else 'False'}\n"
        "Data file name\tPrSM ID\tSpectrum ID\tPrecursor mass\tAdjusted precursor mass\t"
        "Protein accession\tFirst residue\tLast residue\tProteoform\tProteoform mass\t"
        "Protein N-terminal form\t# Unexpected modifications\tUnexpected modifications\t"
        "# Variable PTMs\tVariable PTMs\tMIScore\tE-value\tSpectrum-level Q-value\t"
        "Proteoform-level Q-value\n"
    )
    body = []
    for i, (acc, mass, pf, n_unexp, unexp, n_var, var_ptms, misc, qval, nterm) in enumerate(rows):
        body.append(
            f"d.msalign\t{i}\t{i}\t{mass}\t{mass}\t{acc}\t1\t50\t{pf}\t{mass}\t"
            f"{nterm}\t{n_unexp}\t{unexp}\t{n_var}\t{var_ptms}\t{misc}\t1e-6\t{qval}\t{qval}\n"
        )
    path.write_text(header + "".join(body), encoding="utf-8")
    return path


@dataclass
class _AnnotationToppic:
    """Fake TopPIC runner generating proteoform TSV rows from a per-call spec."""

    spec_fn: Callable[[list[str], Path], tuple[list[AnnRow], bool]]
    calls: list[tuple[list[str], Path]] = field(default_factory=list)

    def run(self, cmd: list[str], cwd: Path, timeout: int) -> ToppicRunResult:
        cwd_path = Path(cwd)
        self.calls.append((list(cmd), cwd_path))
        stem = Path(cmd[-1]).stem
        rows, miscore_enabled = self.spec_fn(list(cmd), cwd_path)
        _write_annotation_tsv(cwd_path / f"{stem}_toppic_proteoform.tsv", rows, miscore_enabled=miscore_enabled)
        return ToppicRunResult(returncode=0, stdout="ok", stderr="")


def _rows_with_ann(
    total: int,
    *,
    named_count: int = 0,
    unknown_count: int = 0,
    local_miscore: bool = False,
) -> list[AnnRow]:
    rows: list[AnnRow] = []
    for i in range(total):
        acc = f"P{i:03d}"
        mass = 10000.0 + i * 15.0
        if i < named_count:
            if local_miscore:
                rows.append((acc, mass, "M.ABCD.E", 0, "", 1, "Oxidation", "Oxidation:[M10:88.5%]", 0.002, "NONE"))
            else:
                rows.append((acc, mass, "M.ABCD.E", 0, "", 1, "Acetyl", "-", 0.002, "NONE"))
        elif i < named_count + unknown_count:
            rows.append((acc, mass, "M.ABCD.E", 1, "+15.9949:[3]", 0, "", "-", 0.002, "NONE"))
        else:
            rows.append((acc, mass, "M.ABCD.E", 0, "", 0, "", "-", 0.002, "NONE"))
    return rows


def test_summarize_proteoform_annotations_counts_named_and_unknown(tmp_path: Path) -> None:
    tsv = _write_annotation_tsv(
        tmp_path / "ann_toppic_proteoform.tsv",
        [
            # NME_ACETYLATION puts [Acetyl]- in Proteoform string; empty Variable PTMs -> not named variable/local PTM.
            ("P0", 10000.0, "M.[Acetyl]-ABCD.E", 0, "", 0, "", "-", 0.002, "NME_ACETYLATION"),
            # Variable PTMs (-b) matched via dictionary without MIScore -> counted as named_ptm.
            ("P1", 10020.0, "M.ABCD.E", 0, "", 1, "Acetyl", "-", 0.002, "NONE"),
            ("P2", 10040.0, "M.ABCD.E", 0, "", 1, "Phospho[S]", "-", 0.002, "NONE"),
            # Localized via -B MIScore -> counted as named_ptm, not unknown_shift.
            ("P3", 10060.0, "M.ABCD.E", 1, "+15.9949:[10]", 0, "", "Oxidation:[M10:91.0%]", 0.002, "NONE"),
            # Unlocalized mass shift near Oxidation -> unknown_shift, NOT named_ptm.
            ("P4", 10080.0, "M.ABCD.E", 1, "+15.9949:[3]", 0, "", "-", 0.002, "NONE"),
            # Non-dictionary custom Variable PTM -> excluded from named_ptm.
            ("P5", 10100.0, "M.ABCD.E", 0, "", 1, "NonDictCustomMod", "-", 0.002, "NONE"),
            # Decoy and >1% FDR rows are ignored.
            ("DECOY_P6", 10120.0, "M.ABCD.E", 0, "", 1, "Acetyl", "-", 0.002, "NONE"),
            ("P7", 10140.0, "M.ABCD.E", 0, "", 1, "Acetyl", "-", 0.05, "NONE"),
        ],
        miscore_enabled=True,
    )
    counts = ptm_evidence.summarize_proteoform_annotations(tsv, roots=(tmp_path,))
    assert counts.named_ptm_proteoform_count == 3
    assert counts.unknown_shift_proteoform_count == 1
    assert len(counts.named_ptm_keys) == 3
    assert len(counts.unknown_shift_keys) == 1


def test_selection_tie_prefers_higher_named_ptms_and_blocks_revert(tmp_path: Path) -> None:
    base_tsv = _write_annotation_tsv(tmp_path / "base.tsv", _rows_with_ann(33, named_count=0, unknown_count=8))
    cand_tsv = _write_annotation_tsv(tmp_path / "cand.tsv", _rows_with_ann(33, named_count=8, unknown_count=0))
    same_tsv = _write_annotation_tsv(tmp_path / "same.tsv", _rows_with_ann(33, named_count=0, unknown_count=8))
    drop_tsv = _write_annotation_tsv(tmp_path / "drop.tsv", _rows_with_ann(31, named_count=8, unknown_count=0))

    st = RunState(run_id="r-sel", cycle_id=1)
    led = T.Ledger(st.trials)
    base = T.Trial(
        trial_id="t0", cycle_id=0, config={"toppic": {}}, split="A", pfm=33.0,
        result_tsv=str(base_tsv), role="baseline", named_ptm_count=0, unknown_shift_count=8,
        diagnostics={
            "named_ptm_proteoform_count": 0.0,
            "unknown_shift_proteoform_count": 8.0,
            "isotope_error_fraction": 0.05,
        },
    )
    cand = T.Trial(
        trial_id="t1", cycle_id=1, config={"toppic": {"num_shift": 2, "mass_error_tolerance": 5}},
        split="A", pfm=33.0, result_tsv=str(cand_tsv), named_ptm_count=8, unknown_shift_count=0,
        diagnostics={"named_ptm_proteoform_count": 8.0, "unknown_shift_proteoform_count": 0.0},
    )
    revert = T.Trial(
        trial_id="t2", cycle_id=2, config={"toppic": {}}, split="A", pfm=33.0,
        result_tsv=str(same_tsv), named_ptm_count=0, unknown_shift_count=8,
        diagnostics={"named_ptm_proteoform_count": 0.0, "unknown_shift_proteoform_count": 8.0},
    )
    lower_pfm = T.Trial(
        trial_id="t3", cycle_id=2, config={"toppic": {"mass_error_tolerance": 5}},
        split="A", pfm=31.0, result_tsv=str(drop_tsv), named_ptm_count=8, unknown_shift_count=0,
        diagnostics={"named_ptm_proteoform_count": 8.0, "unknown_shift_proteoform_count": 0.0},
    )
    suspect_tie = T.Trial(
        trial_id="t4", cycle_id=2, config={"topfd": {"ms_one_sn_ratio": 1.5}, "toppic": {}},
        split="A", pfm=33.0, result_tsv=str(cand_tsv), named_ptm_count=8, unknown_shift_count=0,
        diagnostics={
            "named_ptm_proteoform_count": 8.0,
            "unknown_shift_proteoform_count": 0.0,
            "isotope_error_fraction": 0.45,
        },
    )
    led.add(base)
    led.add(cand)
    led.add(revert)
    assert led.best(split="A").trial_id == "t1"

    stage = ExecuteStage(
        fasta_path=tmp_path / "f.fa", msalign_path=None, work_root=tmp_path,
        mzml_path=None, runner=_AnnotationToppic(lambda c, p: ([], False)),
    )
    st.baseline_id = "t0"
    st.incumbent_id = "t0"
    assert stage._replaces_incumbent(st, cand) is True
    assert stage._replaces_incumbent(st, suspect_tie) is False
    st.incumbent_id = "t1"
    assert stage._replaces_incumbent(st, revert) is False
    assert stage._replaces_incumbent(st, lower_pfm) is False


async def _run_controller_case(
    tmp_path: Path,
    spec_fn: Callable[[list[str], Path], tuple[list[AnnRow], bool]],
    *,
    proposed_cfg: dict | None = None,
) -> dict:
    js = await make_job_store(tmp_path)
    try:
        await seed_thread(js, SWEEP_THREAD)
        store = ExperimentalistStore(js)
        mzml = tmp_path / "sample.mzML"
        mzml.write_text("<mzML/>", encoding="utf-8")
        fasta = tmp_path / "db.fasta"
        fasta.write_text(">P\nMABCDE\n", encoding="utf-8")
        cfg = RunConfig.from_dict({
            "thread_id": SWEEP_THREAD, **_BASE_CFG, "run_id": f"r-{tmp_path.name}",
            "mode": "joint", "mzml_path": str(mzml), "fasta_path": str(fasta),
            "validation": "holdout", "split_salt": "ann-s", "depth_gate": 5,
        })
        stage = ExecuteStage(
            fasta_path=fasta, msalign_path=None, work_root=tmp_path / "run",
            mzml_path=mzml, runner=_AnnotationToppic(spec_fn), topfd_runner=FakeTopfd(n=60),
            mode="joint", validation="holdout", split_salt="ann-s", depth_gate=5,
        )

        class _AcquireOne(StubStage):
            async def run(self, state, prior_output):
                if state.cycle_id == 1:
                    return StageOutput(proposals=[{
                        "proposal_id": "p-ann", "op_type": "submit_trial",
                        "config": proposed_cfg or {"toppic": {"num_shift": 2}},
                    }])
                return StageOutput(proposals=[])

        stubs = [
            StubStage(name="gap"), StubStage(name="hypothesize"), StubStage(name="design"),
            _AcquireOne(name="acquire"), stage, StubStage(name="reflect"),
        ]
        out_dir = tmp_path / "out"
        ctl = RunController(cfg, store, CheckpointManager(out_dir), stubs, output_dir=out_dir)
        await ctl.create()
        await ctl.start(max_cycles=1)
        return json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    finally:
        await js.database.close()


async def test_holdout_annotation_gain_adopts_without_miscore_and_records_counts(tmp_path: Path) -> None:
    def spec(cmd: list[str], cwd: Path):
        is_b_or_final = ("verify" in cwd.parts or "final" in cwd.parts)
        total = 28 if is_b_or_final else 33
        tuned = _flag(cmd, "--num-shift", "1") == "2"
        if tuned:
            return _rows_with_ann(total, named_count=8, unknown_count=0), False
        return _rows_with_ann(total, named_count=0, unknown_count=8), False

    res = await _run_controller_case(tmp_path, spec)
    ver = res["verification"]
    assert ver["decision"] == "tuned"
    assert "annotation gain" in ver["reason"].lower()
    assert ver["baseline_heldout"] == 28
    assert ver["incumbent_heldout"] == 28
    assert ver["baseline_selection_named_ptm"] == 0
    assert ver["incumbent_selection_named_ptm"] == 8
    assert ver["baseline_heldout_named_ptm"] == 0
    assert ver["incumbent_heldout_named_ptm"] == 8
    assert ver["baseline_heldout_unknown_shift"] == 8
    assert ver["incumbent_heldout_unknown_shift"] == 0
    assert ver["heldout_annotation_paired"]["gained"] == 8
    assert ver["heldout_annotation_paired"]["lost"] == 0
    assert res["baseline_trial"]["named_ptm_proteoform_count"] == 0
    assert res["baseline_trial"]["unknown_shift_proteoform_count"] == 8
    assert res["best_scoring_trial"]["named_ptm_proteoform_count"] == 8
    assert res["best_scoring_trial"]["unknown_shift_proteoform_count"] == 0
    assert res["final"]["named_ptm_proteoform_count"] == 8
    assert res["final"]["unknown_shift_proteoform_count"] == 0
    assert res["final"]["diagnostics"]["named_ptm_proteoform_count"] == 8
    assert res["final"]["diagnostics"]["unknown_shift_proteoform_count"] == 0


async def test_holdout_annotation_gain_trivial_delta_rejected_and_local_miscore_adopts(tmp_path: Path) -> None:
    # +2/-0 named PTM gain on holdout B has one-sided p=0.25 > 0.10 -> keep default.
    def trivial_spec(cmd: list[str], cwd: Path):
        is_b = ("verify" in cwd.parts or "final" in cwd.parts)
        tuned = _flag(cmd, "--num-shift", "1") == "2"
        if not is_b:
            return (_rows_with_ann(33, named_count=8) if tuned else _rows_with_ann(33, unknown_count=8)), False
        b_rows = _rows_with_ann(28, named_count=2, unknown_count=6) if tuned else _rows_with_ann(28, unknown_count=8)
        return b_rows, False

    res_trivial = await _run_controller_case(tmp_path / "trivial", trivial_spec)
    assert res_trivial["verification"]["decision"] == "default"

    # +6/-0 via -B MIScore localization on holdout B (p=0.0156 <= 0.10) -> adopt via annotation gain.
    def local_spec(cmd: list[str], cwd: Path):
        is_b = ("verify" in cwd.parts or "final" in cwd.parts)
        tuned = _flag(cmd, "--num-shift", "1") == "2"
        total = 28 if is_b else 33
        if tuned:
            return _rows_with_ann(total, named_count=6, unknown_count=0, local_miscore=True), True
        return _rows_with_ann(total, named_count=0, unknown_count=6), False

    res_local = await _run_controller_case(tmp_path / "local", local_spec)
    assert res_local["verification"]["decision"] == "tuned"
    assert "annotation gain" in res_local["verification"]["reason"].lower()


async def test_holdout_pfm_drop_blocks_annotation_gain_adoption(tmp_path: Path) -> None:
    def drop_spec(cmd: list[str], cwd: Path):
        is_b_or_final = ("verify" in cwd.parts or "final" in cwd.parts)
        tuned = _flag(cmd, "--num-shift", "1") == "2"
        if not is_b_or_final:
            return (_rows_with_ann(33, named_count=8) if tuned else _rows_with_ann(33, unknown_count=8)), False
        if tuned:
            return _rows_with_ann(26, named_count=8, unknown_count=0), False
        return _rows_with_ann(28, named_count=0, unknown_count=8), False

    res = await _run_controller_case(tmp_path, drop_spec)
    assert res["verification"]["decision"] == "default"
    assert res["verification"]["baseline_heldout"] == 28
    assert res["verification"]["incumbent_heldout"] == 26
    assert res["adopted_config"]["toppic"] == {}


async def test_holdout_standard_pfm_gain_unchanged_and_degraded_records_selection_counts(
    tmp_path: Path,
) -> None:
    # Standard PFM gain keeps its original reason (without mentioning annotation gain).
    def pfm_gain_spec(cmd: list[str], cwd: Path):
        is_b = ("verify" in cwd.parts or "final" in cwd.parts)
        tuned = _flag(cmd, "--num-shift", "1") == "2"
        if tuned:
            return _rows_with_ann(34 if is_b else 39), False
        return _rows_with_ann(28 if is_b else 33), False

    res = await _run_controller_case(tmp_path / "pfm_gain", pfm_gain_spec)
    assert res["verification"]["decision"] == "tuned"
    assert "annotation gain" not in res["verification"]["reason"].lower()
    assert "beat the baseline on the held-out half" in res["verification"]["reason"]

    # When no config beats baseline and run ends degraded, selection annotation counts still record in verification.
    js = await make_job_store(tmp_path / "deg")
    try:
        await seed_thread(js, SWEEP_THREAD)
        store = ExperimentalistStore(js)
        mzml = tmp_path / "deg" / "sample.mzML"
        mzml.write_text("<mzML/>", encoding="utf-8")
        fasta = tmp_path / "deg" / "db.fasta"
        fasta.write_text(">P\nMABCDE\n", encoding="utf-8")
        cfg = RunConfig.from_dict({
            "thread_id": SWEEP_THREAD, **_BASE_CFG, "run_id": "r-deg-ann",
            "mode": "joint", "mzml_path": str(mzml), "fasta_path": str(fasta),
            "validation": "holdout", "split_salt": "ann-deg", "depth_gate": 5,
        })
        stage = ExecuteStage(
            fasta_path=fasta, msalign_path=None, work_root=tmp_path / "deg" / "run",
            mzml_path=mzml, runner=_AnnotationToppic(lambda c, p: (_rows_with_ann(20, unknown_count=5), False)),
            topfd_runner=FakeTopfd(n=40), mode="joint", validation="holdout", split_salt="ann-deg", depth_gate=5,
        )
        out_dir = tmp_path / "deg" / "out"
        ctl = RunController(
            cfg, store, CheckpointManager(out_dir),
            [StubStage(name="gap"), StubStage(name="hypothesize"), StubStage(name="design"),
             StubStage(name="acquire"), stage, StubStage(name="reflect")],
            output_dir=out_dir,
        )
        await ctl.create()
        await ctl._bootstrap()
        await ctl._finalize_degraded()
        assert ctl._state.verification["baseline_selection_unknown_shift"] == 5
        assert ctl._state.verification["incumbent_selection_named_ptm"] == 0
    finally:
        await js.database.close()


def test_gains_named_ptms_requires_a_minimum_increment(tmp_path: Path) -> None:
    """One extra named PTM is noise: selection needs at least MIN_NAMED_PTM_GAIN more."""
    from topdown_agent.runtime.experimentalist import ptm_evidence

    def trial(tag: str, named: int) -> T.Trial:
        tsv = _write_annotation_tsv(tmp_path / f"{tag}.tsv", _rows_with_ann(33, named_count=named))
        return T.Trial(trial_id=tag, cycle_id=1, config={"toppic": {}}, split="A", pfm=33.0, result_tsv=str(tsv))

    inc = trial("inc", 4)
    assert not ptm_evidence.gains_named_ptms(inc, trial("plus1", 5), roots=[tmp_path])
    assert ptm_evidence.gains_named_ptms(
        inc, trial("plusmin", 4 + ptm_evidence.MIN_NAMED_PTM_GAIN), roots=[tmp_path],
    )
