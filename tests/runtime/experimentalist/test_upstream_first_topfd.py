"""End-to-end and unit tests for pre-emptive upstream-first TopFD & bounded depth-gate rescue."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.experimentalist import controller as C
from topdown_agent.runtime.experimentalist import scheduler
from topdown_agent.runtime.experimentalist import trials as T
from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager, RunState
from topdown_agent.runtime.experimentalist.config import RunConfig
from topdown_agent.runtime.experimentalist.controller import RunController
from topdown_agent.runtime.experimentalist.stages.acquire import AcquireStage
from topdown_agent.runtime.experimentalist.stages.execute import ExecuteStage, ToppicRunResult
from topdown_agent.runtime.experimentalist.stages.llm._ctx import SweepContext
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

SWEEP_THREAD = "t-sweep-upstream"

_TSV_HEAD = (
    "# proteoform_cutoff_type\tFDR\n# proteoform_cutoff_value\t0.01\n"
    "Data file name\tProtein accession\tProteoform\tPrecursor mass\tAdjusted precursor mass\t"
    "E-value\tSpectrum-level Q-value\tProteoform-level Q-value\t"
    "#unexpected modifications\tUnexpected modifications\tMIScore\tVariable PTMs\n"
)

_BASE_CFG = {
    "fasta_path": "/f.fa",
    "goal": {"threshold": {"metric": "proteoform_pass_count", "op": ">=", "value": 9999}},
    "budget": {"max_cpu_hours": 1, "max_wall_clock_hours": 1, "max_disk_gb": 1},
}


def _flag(cmd: list[str], flag: str, default: str) -> str:
    return cmd[cmd.index(flag) + 1] if flag in cmd else default


def _msalign_with_coverage(total_scans: int, nonempty_scans: int) -> str:
    head = f"#TopFD 1.8.1\n#Number of MS/MS scans:\t{total_scans}\n\n"
    blocks = []
    for i in range(total_scans):
        if i < nonempty_scans:
            blocks.append(
                f"BEGIN IONS\nSPECTRUM_ID={i}\nSCANS={i + 10}\nPRECURSOR_MASS={12000 + i * 10}\n"
                f"100.{i} 5 1 0.9\n200.{i} 6 1 0.9\nEND IONS\n\n"
            )
        else:
            blocks.append(f"BEGIN IONS\nSPECTRUM_ID={i}\nSCANS={i + 10}\nEND IONS\n\n")
    return head + "".join(blocks)


def _feature(total_scans: int) -> str:
    head = "File_name\tFraction_ID\tSpectrum_ID\tScans\tFraction_feature_score\n"
    return head + "".join(f"x.mzML\t0\t{i}\t{i + 10}\t0.9\n" for i in range(total_scans))


class CoverageTopfd:
    """Fake TopFD whose non-empty spectrum ratio depends on rescued TopFD flags."""

    def __init__(self, *, total_scans: int = 80, base_nonempty: int = 16, rescue_fn: Any = None) -> None:
        self.calls: list[list[str]] = []
        self.total_scans = total_scans
        self.base_nonempty = base_nonempty
        self.rescue_fn = rescue_fn

    def run(self, cmd: list[str], cwd: Path, timeout: float) -> ToppicRunResult:
        self.calls.append(list(cmd))
        stem = Path(cmd[-1]).stem
        nonempty = self.rescue_fn(cmd) if self.rescue_fn else self.base_nonempty
        (Path(cwd) / f"{stem}_ms2.msalign").write_text(
            _msalign_with_coverage(self.total_scans, nonempty), encoding="utf-8",
        )
        (Path(cwd) / f"{stem}_ms2.feature").write_text(_feature(self.total_scans), encoding="utf-8")
        return ToppicRunResult(returncode=0)


class ProteoformMockToppic:
    """Writes realistic TopPIC TSV rows driven by non-empty deconvoluted spectra & flags."""

    def __init__(self, count_fn: Any) -> None:
        self.calls: list[tuple[list[str], Path]] = []
        self.count_fn = count_fn

    def run(self, cmd: list[str], cwd: Path, timeout: float) -> ToppicRunResult:
        self.calls.append((list(cmd), Path(cwd)))
        msalign = Path(cwd) / cmd[-1]
        nonempty = msalign.read_text(encoding="utf-8").count("PRECURSOR_MASS=") if msalign.exists() else 0
        ptm_file = _flag(cmd, "-b", "") or _flag(cmd, "--variable-ptm-file-name", "")
        ptm_path = (Path(cwd) / ptm_file) if ptm_file else None
        var_text = ptm_path.read_text(encoding="utf-8").lower() if ptm_path and ptm_path.exists() else ""
        n_rows, named_ptm = self.count_fn(cmd, nonempty, var_text)
        rows = []
        for i in range(n_rows):
            mass = f"{12000.0 + i * 11:.4f}"
            adj = f"{12000.0 + i * 11:.4f}"
            var_cell = named_ptm if (named_ptm and i < 4) else "-"
            rows.append(f"d\tsp|P{i}|H\tARTK{i}\t{mass}\t{adj}\t1e-6\t0.001\t0.001\t0\t\t-\t{var_cell}\n")
        (Path(cwd) / f"{msalign.stem}_toppic_proteoform.tsv").write_text(
            _TSV_HEAD + "".join(rows), encoding="utf-8",
        )
        return ToppicRunResult(returncode=0)


def _write_fasta(path: Path, *, seq_len: int = 136, n_proteins: int = 10) -> Path:
    body = "".join(f">sp|P{i:04d}|PROT_{i}\n{'A' * seq_len}\n" for i in range(n_proteins))
    path.write_text(body, encoding="utf-8")
    return path


def _write_ptm_prior(work_root: Path, keywords: list[str]) -> None:
    work_root.mkdir(parents=True, exist_ok=True)
    (work_root / "uniprot_ptm_prior.json").write_text(
        json.dumps({"query": "histone", "ptm_keywords": keywords, "n_records": 10}),
        encoding="utf-8",
    )


def test_scheduler_configure_initial_order_and_budget_estimate() -> None:
    st = RunState(run_id="r", cycle_id=0, baseline_id="t0")
    st.trials = [
        T.Trial(trial_id="t0", cycle_id=0, config={}, split="A", status="ok", pfm=2.0,
                cost_seconds={"topfd": 120.0, "toppic": 30.0}).to_dict(),
    ]
    s = scheduler.configure_initial_order(st, ("topfd", "toppic"), upstream_first=True, reason="low cov")
    assert s["block"] == "topfd"
    assert s["order"] == ["toppic", "topfd"]
    assert C.next_block_hours(st) == pytest.approx(150.0 / 3600.0)
    # Idempotent on resume once scheduler is initialized.
    s["block"] = "toppic"
    assert scheduler.configure_initial_order(st, ("topfd", "toppic"), upstream_first=True)["block"] == "toppic"


@pytest.mark.asyncio
async def test_upstream_first_topfd_rescues_depth_gate_and_preserves_ptm_prior(tmp_path: Path) -> None:
    mzml = tmp_path / "sample.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")
    fasta = _write_fasta(tmp_path / "histone.fasta", seq_len=136)
    work_root = tmp_path / "run"
    _write_ptm_prior(work_root, ["phospho", "acetyl", "methyl", "dimethyl"])

    def rescue_nonempty(cmd: list[str]) -> int:
        return 80 if _flag(cmd, "--ms-one-sn-ratio", "3.0") == "1.5" else 16

    def count_rows(_cmd: list[str], nonempty: int, var_text: str) -> tuple[int, str]:
        base_n = 2 if nonempty <= 20 else 28
        if "acetyl" in var_text:
            return base_n + 2, "Acetylation;Methylation;Dimethylation"
        return base_n, ""

    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    store = ExperimentalistStore(js)
    cfg = RunConfig.from_dict({
        "thread_id": SWEEP_THREAD, **_BASE_CFG, "fasta_path": str(fasta),
        "run_id": "r-rescue-ok", "mode": "joint", "mzml_path": str(mzml),
    })
    exec_stage = ExecuteStage(
        fasta_path=fasta, msalign_path=None, work_root=work_root, mzml_path=mzml,
        runner=ProteoformMockToppic(count_rows),
        topfd_runner=CoverageTopfd(total_scans=80, rescue_fn=rescue_nonempty),
        mode="joint", validation="holdout", split_salt="s1", depth_gate=10,
    )
    acq_stage = AcquireStage(top_n=2, ctx=SweepContext(mode="joint", validation="holdout", proposer="classic"))
    stubs = [C.StubStage(name=n) for n in ("gap", "hypothesize", "design")]
    ctl = RunController(
        cfg, store, CheckpointManager(tmp_path / "out"),
        [*stubs, acq_stage, exec_stage, C.StubStage(name="reflect")],
        output_dir=tmp_path / "out",
    )
    await ctl.create()
    reason = await ctl.start(max_cycles=6)
    await js.close()

    assert reason in (C.CycleStop.CYCLE_CAP_HIT, C.CycleStop.CONVERGED)
    st = ctl.run_state
    assert st.evidence["topfd_upstream_first"]["enabled"] is True
    assert st.evidence["topfd_depth_rescue"]["resolved"] is True
    assert st.depth_gate_tripped is False
    assert "mass_error" in st.evidence and st.evidence["mass_error"].get("n", 0) > 0

    led = T.Ledger(st.trials)
    c1_blocks = [t.block for t in led.all() if t.cycle_id == 1]
    assert c1_blocks and all(b == "topfd" for b in c1_blocks)
    first_toppic = min((t for t in led.all() if t.block == "toppic"), key=lambda t: t.cycle_id)
    first_toppic_var = [
        t for t in led.all()
        if t.cycle_id == first_toppic.cycle_id and (t.config.get("toppic") or {}).get("variable_ptms")
    ]
    assert first_toppic_var, "TopPIC Cycle 1 after TopFD rescue must still promote UniProt PTM prior"
    c2_pruned = [
        t for t in led.all()
        if t.cycle_id > first_toppic.cycle_id and t.block == "toppic"
        and (t.config.get("toppic") or {}).get("variable_ptms") == "acetyl+methyl+dimethyl"
    ]
    assert c2_pruned, "Cycle 2 PTM-prior 0-hit pruning must still trigger after upstream-first TopFD"

    results = json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))
    assert results["verification"]["decision"] == "tuned"
    assert results["adopted_config"]["topfd"]["ms_one_sn_ratio"] == 1.5


@pytest.mark.asyncio
async def test_heavy_fasta_prioritizes_max_mass_and_max_charge_first(tmp_path: Path) -> None:
    mzml = tmp_path / "heavy.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")
    fasta = _write_fasta(tmp_path / "heavy.fasta", seq_len=600, n_proteins=5)  # ~66.7 kDa median
    work_root = tmp_path / "run"

    def rescue_heavy(cmd: list[str]) -> int:
        return 80 if float(_flag(cmd, "--max-mass", "50000")) >= 70000.0 else 40

    def count_rows(_cmd: list[str], nonempty: int, _var_text: str) -> tuple[int, str]:
        return (4 if nonempty < 30 else 30), ""

    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    store = ExperimentalistStore(js)
    cfg = RunConfig.from_dict({
        "thread_id": SWEEP_THREAD, **_BASE_CFG, "fasta_path": str(fasta),
        "run_id": "r-heavy", "mode": "joint", "mzml_path": str(mzml),
    })
    exec_stage = ExecuteStage(
        fasta_path=fasta, msalign_path=None, work_root=work_root, mzml_path=mzml,
        runner=ProteoformMockToppic(count_rows),
        topfd_runner=CoverageTopfd(total_scans=80, rescue_fn=rescue_heavy),
        mode="joint", validation="holdout", split_salt="s2", depth_gate=10,
    )
    acq_stage = AcquireStage(top_n=2, ctx=SweepContext(mode="joint", validation="holdout", proposer="classic"))
    ctl = RunController(
        cfg, store, CheckpointManager(tmp_path / "out"),
        [C.StubStage("gap"), C.StubStage("hypothesize"), C.StubStage("design"),
         acq_stage, exec_stage, C.StubStage("reflect")],
        output_dir=tmp_path / "out",
    )
    await ctl.create()
    await ctl.start(max_cycles=3)
    await js.close()

    c1_topfd_keys = {
        k
        for t in T.Ledger(ctl.run_state.trials).all()
        if t.cycle_id == 1
        for k in (t.config.get("topfd") or {})
    }
    assert c1_topfd_keys == {"max_mass", "max_charge"}
    results = json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))
    assert results["verification"]["decision"] == "tuned"
    assert results["adopted_config"]["topfd"]["max_mass"] == 70000.0


@pytest.mark.asyncio
async def test_upstream_first_topfd_rescue_failure_stops_at_depth_gate_without_toppic(tmp_path: Path) -> None:
    mzml = tmp_path / "broken.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")
    fasta = _write_fasta(tmp_path / "histone.fasta", seq_len=136)

    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    store = ExperimentalistStore(js)
    cfg = RunConfig.from_dict({
        "thread_id": SWEEP_THREAD, **_BASE_CFG, "fasta_path": str(fasta),
        "run_id": "r-rescue-fail", "mode": "joint", "mzml_path": str(mzml),
    })
    exec_stage = ExecuteStage(
        fasta_path=fasta, msalign_path=None, work_root=tmp_path / "run", mzml_path=mzml,
        runner=ProteoformMockToppic(lambda _cmd, _n, _v: (2, "")),
        topfd_runner=CoverageTopfd(total_scans=80, base_nonempty=16),
        mode="joint", validation="holdout", split_salt="s3", depth_gate=10,
    )
    acq_stage = AcquireStage(top_n=2, ctx=SweepContext(mode="joint", validation="holdout", proposer="classic"))
    ctl = RunController(
        cfg, store, CheckpointManager(tmp_path / "out"),
        [C.StubStage("gap"), C.StubStage("hypothesize"), C.StubStage("design"),
         acq_stage, exec_stage, C.StubStage("reflect")],
        output_dir=tmp_path / "out",
    )
    await ctl.create()
    reason = await ctl.start(max_cycles=6)
    await js.close()

    assert reason == C.CycleStop.DEPTH_GATE
    st = ctl.run_state
    assert st.depth_gate_tripped is True
    assert st.evidence["topfd_depth_rescue"]["failed"] is True
    assert not any(t.block == "toppic" for t in T.Ledger(st.trials).all())
    results = json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))
    assert results["verification"]["decision"] == "default"


@pytest.mark.asyncio
async def test_unresolved_topfd_rescue_at_cycle_cap_trips_depth_gate_in_finalize(tmp_path: Path) -> None:
    mzml = tmp_path / "cap.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")
    fasta = _write_fasta(tmp_path / "histone.fasta", seq_len=136)

    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    store = ExperimentalistStore(js)
    cfg = RunConfig.from_dict({
        "thread_id": SWEEP_THREAD, **_BASE_CFG, "fasta_path": str(fasta),
        "run_id": "r-rescue-cap", "mode": "joint", "mzml_path": str(mzml),
    })
    # Slight gain 2 -> 6 (< depth_gate 10) at Cycle 1, capped at max_cycles=1 before leaving topfd.
    topfd = CoverageTopfd(
        total_scans=80,
        rescue_fn=lambda cmd: 20 if _flag(cmd, "--ms-one-sn-ratio", "3.0") == "1.5" else 16,
    )
    exec_stage = ExecuteStage(
        fasta_path=fasta, msalign_path=None, work_root=tmp_path / "run", mzml_path=mzml,
        runner=ProteoformMockToppic(lambda _cmd, nonempty, _v: (6 if nonempty >= 20 else 2, "")),
        topfd_runner=topfd, mode="joint", validation="holdout", split_salt="s4", depth_gate=10,
    )
    acq_stage = AcquireStage(top_n=2, ctx=SweepContext(mode="joint", validation="holdout", proposer="classic"))
    ctl = RunController(
        cfg, store, CheckpointManager(tmp_path / "out"),
        [C.StubStage("gap"), C.StubStage("hypothesize"), C.StubStage("design"),
         acq_stage, exec_stage, C.StubStage("reflect")],
        output_dir=tmp_path / "out",
    )
    await ctl.create()
    reason = await ctl.start(max_cycles=1)
    await js.close()

    assert reason == C.CycleStop.CYCLE_CAP_HIT
    assert ctl.run_state.depth_gate_tripped is True
    results = json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))
    assert results["verification"]["decision"] == "default"
    assert "depth gate" in results["verification"]["reason"]


@pytest.mark.asyncio
async def test_pinned_topfd_knobs_exhaust_and_trip_depth_gate_immediately(tmp_path: Path) -> None:
    mzml = tmp_path / "pinned.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")
    fasta = _write_fasta(tmp_path / "histone.fasta", seq_len=136)
    fixed = {"topfd": {"ms_one_sn_ratio": 3.0, "ecscore_cutoff": 0.1, "single_scan_noise": False}}

    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    store = ExperimentalistStore(js)
    cfg = RunConfig.from_dict({
        "thread_id": SWEEP_THREAD, **_BASE_CFG, "fasta_path": str(fasta),
        "run_id": "r-rescue-pinned", "mode": "joint", "mzml_path": str(mzml), "fixed_params": fixed,
    })
    exec_stage = ExecuteStage(
        fasta_path=fasta, msalign_path=None, work_root=tmp_path / "run", mzml_path=mzml,
        runner=ProteoformMockToppic(lambda _cmd, _n, _v: (2, "")),
        topfd_runner=CoverageTopfd(total_scans=80, base_nonempty=16),
        mode="joint", validation="holdout", split_salt="s5", depth_gate=10, fixed_params=fixed,
    )
    acq_stage = AcquireStage(
        top_n=2,
        ctx=SweepContext(mode="joint", validation="holdout", proposer="classic", fixed_params=fixed),
    )
    ctl = RunController(
        cfg, store, CheckpointManager(tmp_path / "out"),
        [C.StubStage("gap"), C.StubStage("hypothesize"), C.StubStage("design"),
         acq_stage, exec_stage, C.StubStage("reflect")],
        output_dir=tmp_path / "out",
    )
    await ctl.create()
    reason = await ctl.start(max_cycles=3)
    await js.close()

    assert reason == C.CycleStop.DEPTH_GATE
    assert ctl.run_state.depth_gate_tripped is True
    results = json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))
    assert results["verification"]["decision"] == "default"
