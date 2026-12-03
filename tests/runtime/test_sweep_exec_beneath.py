"""Confinement and symlink attack tests for experimentalist sweep execution."""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.experimentalist import evidence, fdr, ptm_evidence, splits
from topdown_agent.runtime.experimentalist import trials as T
from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager
from topdown_agent.runtime.experimentalist.config import RunConfig
from topdown_agent.runtime.experimentalist.controller import RunController, StageOutput, StubStage
from topdown_agent.runtime.experimentalist.stage_resources import StageResources
from topdown_agent.runtime.experimentalist.stages import execute as execute_mod
from topdown_agent.runtime.experimentalist.stages import execute_io
from topdown_agent.runtime.experimentalist.stages.execute import (
    ExecuteStage,
    ToppicRunResult,
    _newest_mtime,
)
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.service import beneath_io, runner, staging, toolsandbox
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.specs import ToolSpec
from topdown_agent.service.toolsandbox_host import ProgramLocationRefused

needs_bwrap = pytest.mark.skipif(not toolsandbox.available(), reason="bubblewrap not installed")

SWEEP_THREAD = "t-sweep-beneath"

_MINIMAL_YAML = """
dataset_path: /d.msalign
fasta_path: /f.fa
goal:
  threshold: { metric: pfm, op: ">=", value: 1800 }
budget:
  max_cpu_hours: 1000
  max_wall_clock_hours: 1000
  max_disk_gb: 1000
"""


@pytest_asyncio.fixture
async def db_store(tmp_path: Path):
    js = await make_job_store(tmp_path)
    yield js
    await js.close()


def _msalign_text() -> str:
    return (
        "#Number of MS/MS scans: 2\n"
        "BEGIN IONS\nSPECTRUM_ID=1\nID=1\nFEATURE_ID=10\n100.5\t50.0\nEND IONS\n"
        "BEGIN IONS\nSPECTRUM_ID=2\nID=2\nFEATURE_ID=20\n200.5\t60.0\nEND IONS\n"
    )


def _feature_text() -> str:
    return "Spectrum_ID\tFraction_ID\tIntensity\n1\t0\t1000\n2\t0\t2000\n"


def _proteoform_tsv_text() -> str:
    hdr = (
        "# proteoform_cutoff_type\tFDR\n"
        "# proteoform_cutoff_value\t0.01\n"
        "Data file name\tPrSM ID\tSpectrum ID\tPrecursor mass\tAdjusted precursor mass\t"
        "Protein accession\tProteoform\tProteoform mass\t# Unexpected modifications\t"
        "# Variable PTMs\tUnexpected modifications\tE-value\tSpectrum-level Q-value\t"
        "Proteoform-level Q-value\n"
    )
    rows = "".join(
        f"d.mzml\t{i}\t{i}\t1000.001\t1000.000\tPROT{i}\tSEQ\t{1000.0 + i}\t0\t0\t"
        f"+42.0106:[3]\t0.001\t0.005\t0.005\n"
        for i in range(6)
    )
    return hdr + rows


def _make_world(tmp_path: Path, *, symlink_ws: bool = False) -> dict[str, Path]:
    host_dir = tmp_path / "host_victim"
    host_dir.mkdir(parents=True, exist_ok=True)
    host_secret = host_dir / "secret.txt"
    host_secret.write_text("HOST_SECRET_DATA\n", encoding="utf-8")
    host_json = host_dir / "leak.json"
    host_json.write_text(json.dumps({"secret": "LEAKED", "steps": []}), encoding="utf-8")
    host_tsv = host_dir / "host_toppic_proteoform.tsv"
    host_tsv.write_text(_proteoform_tsv_text(), encoding="utf-8")
    real_ws = tmp_path / "real_ws"
    real_ws.mkdir(parents=True, exist_ok=True)
    if symlink_ws:
        w = tmp_path / "w"
        w.mkdir(parents=True, exist_ok=True)
        ws = w / "ws2"
        ws.symlink_to(real_ws)
    else:
        ws = real_ws
    runs = ws / ".msryzen" / "sweeps"
    runs.mkdir(parents=True, exist_ok=True)
    return {
        "host_dir": host_dir, "host_secret": host_secret, "host_json": host_json,
        "host_tsv": host_tsv, "ws": ws, "real_ws": real_ws, "runs": runs,
    }


def _make_ctl(
    tmp_path: Path, js: Any, out_dir: Path, thread_id: str = SWEEP_THREAD, stages: list[Any] | None = None,
) -> RunController:
    cfg_p = tmp_path / f"run_{out_dir.name}.yaml"
    cfg_p.write_text(_MINIMAL_YAML + f"run_id: run_{out_dir.name}\n", encoding="utf-8")
    cfg = dataclasses.replace(RunConfig.from_yaml(cfg_p), thread_id=thread_id)
    stage_list = stages or [
        StubStage(name=n) for n in ("gap", "hypothesize", "design", "acquire", "execute", "reflect")
    ]
    return RunController(cfg, ExperimentalistStore(js), CheckpointManager(out_dir), stage_list, output_dir=out_dir)


def _fake_outcome() -> Any:
    return SimpleNamespace(limit=None, reason="exited", wall_seconds=0.2, peak_memory_bytes=256)


class _FakeRunner:
    def __init__(self, *, mode: str = "toppic") -> None:
        self._mode = mode

    def run(self, cmd: list[str], cwd: Path, timeout: int) -> ToppicRunResult:
        if self._mode == "diag_json":
            (cwd / "stage-diagnostics.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
        elif self._mode == "topfd":
            stem = Path(cmd[-1]).stem
            (cwd / f"{stem}_ms2.msalign").write_text(_msalign_text(), encoding="utf-8")
            (cwd / f"{stem}_ms2.feature").write_text(_feature_text(), encoding="utf-8")
        else:
            stem = Path(cmd[-1]).stem
            (cwd / f"{stem}_toppic_proteoform.tsv").write_text(_proteoform_tsv_text(), encoding="utf-8")
        return ToppicRunResult(returncode=0, stdout="100% finished\n", stderr="")


def _make_stage(base: Path, *, mode: str = "toppic") -> ExecuteStage:
    fasta = base / "inputs_src" / "db.fasta"
    msalign = base / "inputs_src" / "sample_ms2.msalign"
    feature = base / "inputs_src" / "sample_ms2.feature"
    mzml = base / "inputs_src" / "sample.mzML"
    fasta.parent.mkdir(parents=True, exist_ok=True)
    fasta.write_text(">P0\nMEYP\n", encoding="utf-8")
    msalign.write_text(_msalign_text(), encoding="utf-8")
    feature.write_text(_feature_text(), encoding="utf-8")
    mzml.write_text("<mzML/>", encoding="utf-8")
    return ExecuteStage(
        fasta_path=fasta, msalign_path=msalign, feature_path=feature, mzml_path=mzml,
        work_root=base / "work", runner=_FakeRunner(mode="toppic"),
        topfd_runner=_FakeRunner(mode="topfd"), mode=mode, timeout_seconds=30,
    )


@pytest.mark.asyncio
async def test_controller_writes_and_tsv_checks_refuse_symlinks(tmp_path: Path, db_store: Any) -> None:
    env = _make_world(tmp_path)
    sec, tsv, host_dir = env["host_secret"], env["host_tsv"], env["host_dir"]
    sec_mtime = sec.stat().st_mtime_ns
    out_dir = env["runs"] / "ctl_out"
    out_dir.mkdir(parents=True)
    await seed_thread(db_store, SWEEP_THREAD, env["ws"])
    ctl = _make_ctl(tmp_path, db_store, out_dir)
    (t_fin := T.Trial(trial_id="t-fin", cycle_id=1, config={"topfd": {}, "toppic": {}},
                      split="full", status="ok", pfm=6.0, role="final", result_tsv=str(out_dir / "link.tsv")))
    (out_dir / "link.tsv").symlink_to(tsv)
    ctl._state.baseline_id, ctl._state.trials = "t-fin", [t_fin.to_dict()]
    ctl._state.verification = {"decision": "default", "final_trial_id": "t-fin"}
    for fname in ("results.json", "candidate_modifications.json", "trajectory.tsv"):
        (out_dir / fname).symlink_to(sec)
    with pytest.raises(beneath_io.BeneathPathError):
        ctl._write_trajectory()
    ctl._write_results("converged")
    assert sec.read_text(encoding="utf-8") == "HOST_SECRET_DATA\n" and sec.stat().st_mtime_ns == sec_mtime
    for fname in ("results.json", "candidate_modifications.json", "trajectory.tsv"):
        (out_dir / fname).unlink()
    ctl._write_results("converged")
    doc = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert doc["final"]["result_tsv"] is None and doc["baseline_trial"]["result_tsv"] is None
    (link_out := env["runs"] / "ctl_symlink_out").symlink_to(host_dir)
    _make_ctl(tmp_path, db_store, link_out)._write_results("converged")
    assert not (host_dir / "results.json").exists() and not (host_dir / "trajectory.tsv").exists()


def test_stage_resources_and_diagnostics_jsonl_refuse_symlinks(tmp_path: Path) -> None:
    env = _make_world(tmp_path)
    sec, host_dir = env["host_secret"], env["host_dir"]
    sec_mtime = sec.stat().st_mtime_ns
    (work := env["runs"] / "diag_work").mkdir(parents=True)
    (diag_link := work / "stage-diagnostics.json").symlink_to(sec)
    with pytest.raises(beneath_io.BeneathPathError):
        StageResources().write(diag_link, tool="toppic", timeout=10, outcome=_fake_outcome())
    (bad_parent := work / "dir_link").symlink_to(host_dir)
    with pytest.raises(beneath_io.BeneathPathError):
        StageResources().write(
            bad_parent / "stage-diagnostics.json", tool="toppic", timeout=10, outcome=_fake_outcome(),
        )
    stage = _make_stage(env["runs"] / "measured_case")
    (cwd := stage.work_root / "c1").mkdir(parents=True)
    (cwd / "stage-diagnostics.json").symlink_to(sec)
    with pytest.raises(beneath_io.BeneathPathError):
        stage._run_measured(_FakeRunner(mode="diag_json"), ["toppic"], cwd, 10, "toppic")
    (cwd2 := stage.work_root / "c2").mkdir(parents=True)
    (stage.work_root / "stage-diagnostics.jsonl").symlink_to(sec)
    with pytest.raises(beneath_io.BeneathPathError):
        stage._run_measured(_FakeRunner(mode="diag_json"), ["toppic"], cwd2, 10, "toppic")
    assert sec.read_text(encoding="utf-8") == "HOST_SECRET_DATA\n" and sec.stat().st_mtime_ns == sec_mtime


@pytest.mark.asyncio
async def test_execute_stage_host_ops_refuse_symlinks(tmp_path: Path) -> None:
    env = _make_world(tmp_path)
    sec, h_json, h_tsv, host_dir = env["host_secret"], env["host_json"], env["host_tsv"], env["host_dir"]
    sec_mtime, json_mtime = sec.stat().st_mtime_ns, h_json.stat().st_mtime_ns

    stage = _make_stage(env["runs"] / "exec_symlinks")
    stage.work_root.mkdir(parents=True)
    (stage.work_root / "RUN_IDENTITY.json").symlink_to(h_json)
    with pytest.raises(beneath_io.BeneathPathError):
        stage._check_identity()
    (stage.work_root / "split_groups.json").symlink_to(h_json)
    with pytest.raises(beneath_io.BeneathPathError):
        stage._split_groups(stage.msalign_path)
    (stage.work_root / "inputs").symlink_to(host_dir)
    with pytest.raises((staging.RemovalRefused, beneath_io.BeneathPathError)):
        stage._toppic_input()
    (trial_work := stage.work_root / "cycle_00001" / "p1").mkdir(parents=True)
    (trial_work / "config.json").symlink_to(sec)
    with pytest.raises(beneath_io.BeneathPathError):
        stage._run_trial({"topfd": {}, "toppic": {}}, "full", trial_work, 1, "p1", within_run=True)
    (cwd := stage.work_root / "mtime_probe").mkdir(parents=True)
    (cwd / "local.txt").write_text("ok", encoding="utf-8")
    (host_dir / "future.txt").write_text("future", encoding="utf-8")
    future_ts = sec.stat().st_mtime + 100000
    os.utime(host_dir / "future.txt", (future_ts, future_ts))
    (cwd / "jump").symlink_to(host_dir)
    assert _newest_mtime(cwd) < future_ts
    (bad_work := env["runs"] / "bad_work_root").symlink_to(host_dir)
    stage_bad = ExecuteStage(fasta_path=stage.fasta_path, msalign_path=stage.msalign_path, work_root=bad_work)
    prior = SimpleNamespace(proposals=[{"op_type": "submit_trial", "proposal_id": "p1", "params": {}}])
    with pytest.raises(beneath_io.BeneathPathError):
        await stage_bad.run(SimpleNamespace(cycle_id=1, trials=[], metric_history={}), prior)
    (ev_work := stage.work_root / "ev_work").mkdir(parents=True)
    (ev_work / "bad_toppic_proteoform.tsv").symlink_to(h_tsv)
    st_ev = SimpleNamespace(metric_history={})
    stage._read_shift_evidence(st_ev, [SimpleNamespace(work_dir=ev_work)])
    assert "_shift_masses" not in st_ev.metric_history
    assert sec.read_text(encoding="utf-8") == "HOST_SECRET_DATA\n"
    assert sec.stat().st_mtime_ns == sec_mtime and h_json.stat().st_mtime_ns == json_mtime


def test_execute_io_helpers_refuse_symlinks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _make_world(tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(env["ws"]))
    monkeypatch.delenv("STUDIO_THREAD_WORKSPACE_ROOT", raising=False)
    sec, h_json, h_tsv = env["host_secret"], env["host_json"], env["host_tsv"]
    sec_mtime = sec.stat().st_mtime_ns
    (d := env["runs"] / "io_helpers").mkdir(parents=True)
    (evil_ms := d / "evil_ms2.msalign").symlink_to(sec)
    with pytest.raises((beneath_io.BeneathPathError, ProgramLocationRefused)):
        execute_io._spectra_sha(evil_ms)
    with pytest.raises((beneath_io.BeneathPathError, ProgramLocationRefused)):
        execute_io._topfd_output_problem(0, evil_ms)
    (real_ms := d / "real_ms2.msalign").write_text(_msalign_text(), encoding="utf-8")
    (d / "real_ms2.feature").symlink_to(h_tsv)
    with pytest.raises((beneath_io.BeneathPathError, ProgramLocationRefused)):
        execute_io._topfd_output_problem(0, real_ms)
    assert execute_io._topfd_diagnostics(evil_ms) == {}
    (art := d / "art").mkdir()
    (art / "DONE.json").symlink_to(h_json)
    with pytest.raises(beneath_io.BeneathPathError):
        execute_io._read_done(art)
    (dst_link := d / "sub_dst.msalign").symlink_to(sec)
    with pytest.raises((beneath_io.BeneathPathError, ProgramLocationRefused)):
        execute_io._subsample_msalign(evil_ms, d / "ok_sub.msalign", 0.5, 1)
    assert not (d / "ok_sub.msalign").exists()
    with pytest.raises(beneath_io.BeneathPathError):
        execute_io._subsample_msalign(real_ms, dst_link, 0.5, 1)
    (d / "ptm_mod.txt").symlink_to(sec)
    with pytest.raises(beneath_io.BeneathPathError):
        execute_io._build_args({"ptm_strategy": "phospho_var_only"}, work_dir=d)
    (d / "real_ms2_toppic_proteoform.tsv").symlink_to(h_tsv)
    assert execute_io._parse_all_metrics(d, "real_ms2") == {}
    assert sec.read_text(encoding="utf-8") == "HOST_SECRET_DATA\n" and sec.stat().st_mtime_ns == sec_mtime


def test_splits_and_scoring_readers_refuse_symlinks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _make_world(tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(env["ws"]))
    monkeypatch.delenv("STUDIO_THREAD_WORKSPACE_ROOT", raising=False)
    sec, h_json, h_tsv, host_dir = env["host_secret"], env["host_json"], env["host_tsv"], env["host_dir"]
    sec_mtime = sec.stat().st_mtime_ns
    (d := env["runs"] / "splits_scoring").mkdir(parents=True)
    (evil_ms := d / "evil.msalign").symlink_to(sec)
    with pytest.raises((beneath_io.BeneathPathError, ProgramLocationRefused)):
        splits.group_map(evil_ms)
    (real_ms := d / "good.msalign").write_text(_msalign_text(), encoding="utf-8")
    (evil_split_root := d / "split_dir_link").symlink_to(host_dir)
    with pytest.raises(beneath_io.BeneathPathError):
        splits.split_msalign(real_ms, evil_split_root, "salt")
    assert sec.exists()
    (d / "good.feature").symlink_to(h_tsv)
    with pytest.raises((beneath_io.BeneathPathError, ProgramLocationRefused)):
        splits.split_msalign(real_ms, d / "out_feat", "salt")
    assert not (d / "out_feat").exists() or not any((d / "out_feat").rglob("*"))
    (d / "good.feature").unlink()
    (out_split := d / "out_split").mkdir()
    (out_split / "SPLIT.json").symlink_to(h_json)
    with pytest.raises(beneath_io.BeneathPathError):
        splits.split_msalign(real_ms, out_split, "salt")
    (evil_dst := d / "checked.txt").symlink_to(sec)
    with pytest.raises(beneath_io.BeneathPathError):
        splits._write_checked(evil_dst, "overwrite")
    (evil_tsv := d / "evil_toppic_proteoform.tsv").symlink_to(h_tsv)
    for fn in (evidence.passing_rows, fdr.score_at_fixed_fdr, ptm_evidence.parse_proteoform_tsv):
        with pytest.raises(beneath_io.BeneathPathError):
            fn(evil_tsv)
    (cycle_dir := d / "cycle_00001").mkdir()
    (cycle_dir / "sym_cand").symlink_to(host_dir)
    assert ptm_evidence.evidence_from_run([cycle_dir]).total == 0
    assert sec.read_text(encoding="utf-8") == "HOST_SECRET_DATA\n" and sec.stat().st_mtime_ns == sec_mtime


@pytest.mark.asyncio
async def test_normal_paths_work_under_symlinked_workspace_and_db_realpath(tmp_path: Path, db_store: Any) -> None:
    env = _make_world(tmp_path, symlink_ws=True)
    ws, real_ws = env["ws"], env["real_ws"]
    await seed_thread(db_store, SWEEP_THREAD, real_ws)
    (run1 := real_ws / ".msryzen" / "sweeps" / "r1").mkdir(parents=True)
    stage1 = _make_stage(run1, mode="joint")
    res, trial = stage1._run_trial(
        {"topfd": {}, "toppic": {"ptm_strategy": "phospho_var_only"}},
        "A", stage1.work_root / "cycle_00001" / "p1", 1, "p1", within_run=True,
    )
    assert trial.status == "ok" and res.proteoform_pass_count == 6
    assert (stage1.work_root / "split_groups.json").is_file()
    ctl1 = _make_ctl(tmp_path, db_store, run1)
    ctl1._state.trials, ctl1._state.baseline_id = [trial.to_dict()], trial.trial_id
    await ctl1.create()
    assert await ctl1.start(max_cycles=1) and (run1 / "results.json").is_file() and (run1 / "trajectory.tsv").is_file()
    (run2 := ws / ".msryzen" / "sweeps" / "r2").mkdir(parents=True)
    stages2 = [
        StubStage(name="gap"), StubStage(name="hypothesize"), StubStage(name="design"),
        StubStage(name="acquire", return_value=StageOutput(
            proposals=[{"proposal_id": "p1", "op_type": "submit_trial", "config": {"toppic": {}}}],
        )),
        _make_stage(run2, mode="toppic"), StubStage(name="reflect"),
    ]
    ctl2 = _make_ctl(tmp_path, db_store, run2, stages=stages2)
    await ctl2.create()
    assert await ctl2.start(max_cycles=1) and (run2 / "results.json").is_file() and (run2 / "trajectory.tsv").is_file()
    assert json.loads((run2 / "results.json").read_text(encoding="utf-8"))["final"]["pfm"] == 6


class _RemoteLikeStore:
    def __init__(self) -> None:
        self.state = "CREATED"

    async def insert_run(self, *args: Any, **kwargs: Any) -> None: return None
    async def mark_started(self, *args: Any) -> None: self.state = "RUNNING"
    async def get_run(self, *args: Any) -> dict[str, Any]: return {"state": self.state}
    async def insert_cycle(self, *args: Any, **kwargs: Any) -> None: return None
    async def finish_cycle(self, *args: Any, **kwargs: Any) -> None: return None
    async def update_run_state(self, _rid: str, state: str, **kwargs: Any) -> None: self.state = state


async def _run_bwrap_sh(step_dir: Path, ws: Path, sh_cmd: str, run_id: str = "bw") -> None:
    spec = ToolSpec(
        name="msconvert", default_binary="/bin/sh", version="1", supported_input_extensions=(),
        param_defs={}, expected_output_patterns=(), build_command=lambda _p, _i, _o: ["/bin/sh", "-c", sh_cmd],
        hooks={"parse_progress": lambda *_a: None, "validate_inputs": lambda *_a: None},
    )
    cfg = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
    res = await runner.run_tool_process(
        spec, (), step_dir, {"binary_path": "/bin/sh", "run_id": run_id, "_workspace_root": str(ws)}, cfg,
    )
    assert res.status == "completed", res.error_message


@pytest.mark.asyncio
async def test_controller_start_without_db_read_under_symlinked_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_world(tmp_path, symlink_ws=True)
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(env["ws"].parent))
    run_dir = env["ws"] / ".msryzen" / "sweeps" / "r_remote"
    run_dir.mkdir(parents=True)
    cfg_p = tmp_path / "run_remote.yaml"
    cfg_p.write_text(_MINIMAL_YAML + "run_id: r_remote\n", encoding="utf-8")
    cfg = dataclasses.replace(RunConfig.from_yaml(cfg_p), thread_id=SWEEP_THREAD)
    stages = [StubStage(name=n) for n in ("gap", "hypothesize", "design", "acquire", "execute", "reflect")]
    ctl = RunController(cfg, _RemoteLikeStore(), CheckpointManager(run_dir), stages, output_dir=run_dir)
    await ctl.create()
    reason = await ctl.start(max_cycles=1)
    assert reason and (run_dir / "results.json").is_file() and (run_dir / "trajectory.tsv").is_file()


def _forged_checkpoint_payload(run_id: str, result_tsv: str, verify_tsv: str) -> dict[str, Any]:
    base = T.Trial(
        trial_id="t-base", cycle_id=0, config={"toppic": {}}, split="A",
        status="ok", pfm=6.0, role="baseline", result_tsv=result_tsv,
    )
    ver = T.Trial(
        trial_id="t-ver", cycle_id=1, config={"toppic": {}}, split="B",
        status="ok", pfm=6.0, role="verify", result_tsv=verify_tsv,
    )
    return {
        "run_id": run_id, "cycle_id": 1, "engine": 3,
        "trials": [base.to_dict(), ver.to_dict()],
        "baseline_id": "t-base", "incumbent_id": "t-base",
    }


@pytest.mark.asyncio
async def test_forged_checkpoint_result_tsv_outside_run_is_refused_and_not_read(
    tmp_path: Path, db_store: Any,
) -> None:
    env = _make_world(tmp_path)
    ws, other_tsv = env["ws"], env["host_tsv"]
    secrets_file = tmp_path / "state" / "secrets" / "models"
    secrets_file.parent.mkdir(parents=True)
    secrets_file.write_text("SECRET_KEY\n", encoding="utf-8")
    missing_probe = tmp_path / "state" / "secrets" / "missing_probe"
    sibling_tsv = env["runs"] / "other_run" / "sibling_toppic_proteoform.tsv"
    sibling_tsv.parent.mkdir(parents=True)
    sibling_tsv.write_text(_proteoform_tsv_text(), encoding="utf-8")
    await seed_thread(db_store, SWEEP_THREAD, ws)

    run_dir = env["runs"] / "forged_run"
    (run_dir / "checkpoints").mkdir(parents=True)
    stage = _make_stage(run_dir, mode="toppic")
    stage = dataclasses.replace(stage, validation="holdout")
    stages = [
        *[StubStage(name=n) for n in ("gap", "hypothesize", "design", "acquire")],
        stage,
        StubStage(name="reflect"),
    ]
    ctl = _make_ctl(tmp_path, db_store, run_dir, stages=stages)
    await ctl.create()
    ckpt_file = run_dir / "checkpoints" / "cycle_00001.json"
    ckpt_file.write_text(json.dumps(_forged_checkpoint_payload(
        ctl.config.run_id, str(other_tsv), str(secrets_file),
    )), encoding="utf-8")

    await ctl.resume_from_checkpoint()
    await ctl.start(max_cycles=1)
    assert ctl.run_state.evidence.get("mass_error") is None
    doc = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    assert doc["baseline_trial"]["result_tsv"] is None
    assert doc["verification"]["decision"] == "error"

    for bad_path in (other_tsv, secrets_file, missing_probe, sibling_tsv):
        assert execute_io.existing_file_beneath(str(bad_path), roots=(run_dir,)) is None
        with pytest.raises(beneath_io.BeneathPathError):
            evidence.passing_rows(bad_path, roots=(run_dir,))


def test_holdout_split_preserves_renamed_moved_and_external_symlink_feature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_world(tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(env["ws"]))
    monkeypatch.delenv("STUDIO_THREAD_WORKSPACE_ROOT", raising=False)
    ro = tmp_path / "ro_data"
    for d in ("d1", "d2", "raw", "links"):
        (ro / d).mkdir(parents=True)
    (fasta := ro / "db.fasta").write_text(">P0\nMEYP\n", encoding="utf-8")
    (ms_plain := ro / "d1" / "sample_ms2.msalign").write_text(_msalign_text(), encoding="utf-8")
    (feat_renamed := ro / "d1" / "custom_names.feature").write_text(_feature_text(), encoding="utf-8")
    (feat_moved := ro / "d2" / "other_dir.feature").write_text(_feature_text(), encoding="utf-8")
    (raw_ms := ro / "raw" / "sample_ms2.msalign").write_text(_msalign_text(), encoding="utf-8")
    (raw_feat := ro / "raw" / "real_feats.feature").write_text(_feature_text(), encoding="utf-8")
    (link_ms := ro / "links" / "sample_ms2.msalign").symlink_to(raw_ms)
    (link_feat := ro / "links" / "sample_ms2.feature").symlink_to(raw_feat)
    seen_cmds: list[tuple[list[str], bool]] = []

    class _CheckFeatureRunner(_FakeRunner):
        def run(self, cmd: list[str], cwd: Path, timeout: int) -> ToppicRunResult:
            seen_cmds.append((list(cmd), (cwd / "sample_ms2.feature").is_file()))
            return super().run(cmd, cwd, timeout)

    cases = ((ms_plain, feat_renamed), (ms_plain, feat_moved), (link_ms, None), (link_ms, link_feat))
    for idx, (ms_p, feat_p) in enumerate(cases):
        wr = env["runs"] / f"feat_case_{idx}"
        stage = ExecuteStage(fasta_path=fasta, msalign_path=ms_p, feature_path=feat_p,
                             work_root=wr, runner=_CheckFeatureRunner(), validation="holdout")
        res, trial = stage._run_trial({"toppic": {}}, "A", wr / "cycle_00001" / "p1", 1, "p1", within_run=True)
        assert trial.status == "ok" and res.proteoform_pass_count == 6
        assert "--no-topfd-feature" not in seen_cmds[-1][0] and seen_cmds[-1][1]
        assert json.loads((wr / "inputs" / "split" / "SPLIT.json").read_text(encoding="utf-8"))["feature_split"]

    assert splits.split_msalign(link_ms, env["runs"] / "direct_ext_split" / "split", "salt-ext").feature_split is True


@pytest.mark.asyncio
async def test_joint_stage_default_msalign_path_runs_holdout_without_error(tmp_path: Path) -> None:
    mzml = tmp_path / "sample.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")
    fasta = tmp_path / "db.fasta"
    fasta.write_text(">P0\nMEYP\n", encoding="utf-8")
    stage = ExecuteStage(
        fasta_path=fasta, work_root=tmp_path / "joint_run",
        mzml_path=mzml, runner=_FakeRunner(mode="toppic"), topfd_runner=_FakeRunner(mode="topfd"),
        mode="joint", validation="holdout",
    )
    assert stage.msalign_path == Path("")
    assert stage.run_identity()["mode"] == "joint"
    st = SimpleNamespace(
        run_id="r-joint", cycle_id=0, trials=[], baseline_id=None, incumbent_id=None,
        metric_history={}, diagnostic_metrics={}, best_metric_values={}, best_config={},
        best_params={}, evidence={}, verification={}, adopted_config={},
        depth_gate_tripped=False, cpu_hours_used=0.0, comparability_uncertain=False,
        verify_allowed=True,
    )
    await stage.bootstrap(st)
    st.cycle_id = 1
    await stage.run(st, StageOutput(proposals=[{"proposal_id": "p1", "op_type": "submit_trial", "config": {}}]))
    decision = await stage.finalize(st)
    assert decision["final_full_pfm"] == 6


@pytest.mark.asyncio
async def test_analyzers_stream_from_proc_self_fd_and_dead_glob_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import topdown_agent.analysis.feature as feat_mod
    import topdown_agent.analysis.msalign as ms_mod

    assert not hasattr(execute_mod, "_msalign_stem")
    seen_paths: dict[str, list[str]] = {"ms": [], "feat": [], "disc": [], "pf": []}
    orig_ms = ms_mod.analyze_msalign_quality
    orig_feat = feat_mod.analyze_topfd_feature_quality
    orig_disc = execute_mod.analyze_proteoform_tsv
    orig_pf = execute_io.analyze_toppic_proteoforms

    def _wrap(key: str, fn: Any) -> Any:
        def _inner(path: Any, *args: Any, **kwargs: Any) -> Any:
            seen_paths[key].append(str(path))
            return fn(path, *args, **kwargs)
        return _inner

    monkeypatch.setattr(ms_mod, "analyze_msalign_quality", _wrap("ms", orig_ms))
    monkeypatch.setattr(feat_mod, "analyze_topfd_feature_quality", _wrap("feat", orig_feat))
    monkeypatch.setattr(execute_mod, "analyze_proteoform_tsv", _wrap("disc", orig_disc))
    monkeypatch.setattr(execute_io, "analyze_toppic_proteoforms", _wrap("pf", orig_pf))

    env = _make_world(tmp_path)
    stage = _make_stage(env["runs"] / "fd_stream", mode="joint")
    res, trial = stage._run_trial(
        {"topfd": {}, "toppic": {}}, "full", stage.work_root / "cycle_00001" / "p1", 1, "p1", within_run=True,
    )
    assert trial.status == "ok" and res.proteoform_pass_count == 6
    for key in ("ms", "feat", "disc", "pf"):
        assert seen_paths[key] and all(p.startswith("/proc/self/fd/") for p in seen_paths[key]), (key, seen_paths)


@needs_bwrap
@pytest.mark.asyncio
async def test_bwrap_sandbox_preplanted_checkpoint_forged_result_tsv_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, db_store: Any,
) -> None:
    sessions = tmp_path / "sessions"
    ws = sessions / "mine"
    other_ws = sessions / "other"
    other_tsv = other_ws / ".msryzen" / "sweeps" / "other_r" / "other_toppic_proteoform.tsv"
    other_tsv.parent.mkdir(parents=True)
    other_tsv.write_text(_proteoform_tsv_text(), encoding="utf-8")
    state_dir = tmp_path / "state"
    secrets_file = state_dir / "secrets" / "models"
    secrets_file.parent.mkdir(parents=True)
    secrets_file.write_text("KEY\n", encoding="utf-8")

    run_dir = ws / ".msryzen" / "sweeps" / "bw_ckpt"
    step_dir = run_dir / "sandbox_step"
    (run_dir / "checkpoints").mkdir(parents=True)
    step_dir.mkdir(parents=True)
    await seed_thread(db_store, SWEEP_THREAD, ws)
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state_dir))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(sessions))
    monkeypatch.delenv("STUDIO_TOOL_SANDBOX_DISABLED", raising=False)

    stage = _make_stage(run_dir, mode="toppic")
    stage = dataclasses.replace(stage, validation="holdout")
    stages = [
        *[StubStage(name=n) for n in ("gap", "hypothesize", "design", "acquire")],
        stage,
        StubStage(name="reflect"),
    ]
    ctl = _make_ctl(tmp_path, db_store, run_dir, stages=stages)
    await ctl.create()
    forged = json.dumps(_forged_checkpoint_payload(ctl.config.run_id, str(other_tsv), str(secrets_file)))
    await _run_bwrap_sh(step_dir, ws, f"cat > ../checkpoints/cycle_00001.json << 'EOF'\n{forged}\nEOF\n", "bw-ckpt")

    await ctl.resume_from_checkpoint()
    await ctl.start(max_cycles=1)
    assert ctl.run_state.evidence.get("mass_error") is None
    doc = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    assert doc["baseline_trial"]["result_tsv"] is None
    assert doc["verification"]["decision"] == "error"


@needs_bwrap
@pytest.mark.asyncio
async def test_bwrap_sandbox_preplanted_exec_symlinks_refused_by_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, db_store: Any,
) -> None:
    env = _make_world(tmp_path)
    host_dir, sec, h_json, h_tsv = env["host_dir"], env["host_secret"], env["host_json"], env["host_tsv"]
    sessions = tmp_path / "sessions"
    ws = sessions / "mine"
    run_dir = ws / ".msryzen" / "sweeps" / "bw_sweep"
    step_dir = run_dir / "sandbox_step"
    step_dir.mkdir(parents=True)
    await seed_thread(db_store, SWEEP_THREAD, ws)
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(sessions))
    monkeypatch.delenv("STUDIO_TOOL_SANDBOX_DISABLED", raising=False)
    sec_mtime, tsv_mtime = sec.stat().st_mtime_ns, h_tsv.stat().st_mtime_ns

    peer_dir = run_dir / "cycle_00001" / "p1"
    sh_cmd = (
        f'mkdir -p ../cycle_00001/p1; '
        f'ln -s "{sec}" ../results.json; '
        f'ln -s "{sec}" ../trajectory.tsv; '
        f'ln -s "{sec}" ../candidate_modifications.json; '
        f'ln -s "{h_json}" ../RUN_IDENTITY.json; '
        f'ln -s "{h_json}" ../split_groups.json; '
        f'ln -s "{sec}" ../stage-diagnostics.jsonl; '
        f'ln -s "{sec}" ../cycle_00001/p1/stage-diagnostics.json; '
        f'ln -s "{h_tsv}" ../cycle_00001/p1/evil_toppic_proteoform.tsv; '
        f'ln -s "{host_dir}" ../bad_split; '
        "echo ok > dummy.txt"
    )
    await _run_bwrap_sh(step_dir, ws, sh_cmd, "bw-sw")
    with beneath_io.anchor_scope(ws):
        _make_ctl(tmp_path, db_store, run_dir)._write_results("converged")
        with pytest.raises(beneath_io.BeneathPathError):
            _make_ctl(tmp_path, db_store, run_dir)._write_trajectory()
        stage = _make_stage(run_dir)
        with pytest.raises(beneath_io.BeneathPathError):
            StageResources().write(
                peer_dir / "stage-diagnostics.json", tool="toppic", timeout=10, outcome=_fake_outcome(),
            )
        with pytest.raises(beneath_io.BeneathPathError):
            evidence.passing_rows(peer_dir / "evil_toppic_proteoform.tsv")
        with pytest.raises(beneath_io.BeneathPathError):
            fdr.score_at_fixed_fdr(peer_dir / "evil_toppic_proteoform.tsv")
        with pytest.raises(beneath_io.BeneathPathError):
            ptm_evidence.parse_proteoform_tsv(peer_dir / "evil_toppic_proteoform.tsv")
        with pytest.raises(beneath_io.BeneathPathError):
            splits.split_msalign(stage.msalign_path, run_dir / "bad_split", "salt")
    assert sec.read_text(encoding="utf-8") == "HOST_SECRET_DATA\n"
    assert sec.stat().st_mtime_ns == sec_mtime and h_tsv.stat().st_mtime_ns == tsv_mtime


def _init_ext_roots_db(state_dir: Path, ws: Path, ext: Path) -> None:
    import sqlite3

    from topdown_agent.db import bootstrap

    (db_p := state_dir / f"db-v{bootstrap.SCHEMA_VERSION}" / "jobs.db").parent.mkdir(parents=True, exist_ok=True)
    sql = "INSERT INTO roots(root_id, kind, abs_path, workspace_id, origin, created_at) VALUES (?,?,?,?,?,'2026')"
    with sqlite3.connect(str(db_p)) as conn:
        conn.executescript(bootstrap.SCHEMA_PATH.read_text(encoding="utf-8"))
        conn.execute(sql, ("w1", "workspace", str(ws), None, None))
        conn.execute(sql, ("x1", "external", str(ext), "w1", "user"))


def test_prior_msryzen_run_outputs_accepted_as_customer_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _make_world(tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(env["ws"]))
    monkeypatch.delenv("STUDIO_THREAD_WORKSPACE_ROOT", raising=False)
    (prev := env["ws"] / ".msryzen" / "runs" / "prev_topfd").mkdir(parents=True)
    fa, ms, ft, mz = prev / "db.fasta", prev / "s_ms2.msalign", prev / "s_ms2.feature", prev / "s.mzML"
    fa.write_text(">P0\nMEYP\n", encoding="utf-8")
    ms.write_text(_msalign_text(), encoding="utf-8")
    ft.write_text(_feature_text(), encoding="utf-8")
    mz.write_text("<mzML/>", encoding="utf-8")

    assert splits.split_msalign(ms, env["runs"] / "split_prev", "salt-p").feature_split is True
    cases = (("toppic", "holdout", "A"), ("toppic", "none", "full"), ("joint", "holdout", "A"))
    for i, (mode, val, sp) in enumerate(cases):
        wr = env["runs"] / f"cur_{i}"
        st = ExecuteStage(fasta_path=fa, msalign_path=ms, feature_path=ft, mzml_path=mz, work_root=wr,
                          runner=_FakeRunner(), topfd_runner=_FakeRunner(mode="topfd"), mode=mode, validation=val)
        res, tr = st._run_trial({"topfd": {}, "toppic": {}}, sp, wr / "c1" / "p1", 1, "p1", within_run=True)
        assert tr.status == "ok" and res.proteoform_pass_count == 6


def test_customer_input_symlinks_refused_in_holdout_and_none_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_world(tmp_path)
    sec, h_tsv = env["host_secret"], env["host_tsv"]
    sessions = tmp_path / "sessions"
    ws, other = sessions / "mine", sessions / "other"
    (ws / "data").mkdir(parents=True)
    other.mkdir(parents=True)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(sessions))
    fa, gms, gmz = ws / "data" / "db.fasta", ws / "data" / "good_ms2.msalign", ws / "data" / "good.mzML"
    fa.write_text(">P0\nMEYP\n", encoding="utf-8")
    gms.write_text(_msalign_text(), encoding="utf-8")
    gmz.write_text("<mzML/>", encoding="utf-8")
    (other_ms := other / "o_ms2.msalign").write_text(_msalign_text(), encoding="utf-8")
    (ems := ws / "data" / "evil_ms2.msalign").symlink_to(sec)
    (oms := ws / "data" / "other_ms2.msalign").symlink_to(other_ms)
    (bmz := ws / "data" / "bad.mzML").symlink_to(sec)
    (bfa := ws / "data" / "bad.fasta").symlink_to(sec)
    (bft := ws / "data" / "good_ms2.feature").symlink_to(h_tsv)
    bad_cases = (
        {"fasta_path": fa, "msalign_path": gms, "mode": "toppic"},
        {"fasta_path": fa, "msalign_path": ems, "mode": "toppic"},
        {"fasta_path": fa, "msalign_path": oms, "mode": "toppic"},
        {"fasta_path": bfa, "msalign_path": gms, "feature_path": None, "mode": "toppic"},
        {"fasta_path": fa, "mzml_path": bmz, "mode": "topfd"},
    )
    for idx, (val, sp) in enumerate((("holdout", "A"), ("none", "full"))):
        for j, kw in enumerate(bad_cases):
            bft.unlink() if kw["fasta_path"] == bfa and bft.is_symlink() else None
            wr = ws / ".msryzen" / "sweeps" / f"bad_{idx}_{j}"
            st = ExecuteStage(work_root=wr, runner=_FakeRunner(), topfd_runner=_FakeRunner(mode="topfd"),
                              validation=val, **kw)
            with pytest.raises((beneath_io.BeneathPathError, ProgramLocationRefused)):
                st._run_trial({"topfd": {}, "toppic": {}}, sp, wr / "c1" / "p1", 1, "p1", within_run=True)
            assert not (wr / "inputs" / "split").exists()
        bft.symlink_to(h_tsv)
    assert sec.read_text(encoding="utf-8") == "HOST_SECRET_DATA\n"


def _setup_multisession(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, symlink_ws: bool = False,
) -> dict[str, Path]:
    sessions, reg_ext, state = tmp_path / "sessions", tmp_path / "reg_ext", tmp_path / "state"
    sessions.mkdir(parents=True)
    ws, other = sessions / "mine", sessions / "other"
    if symlink_ws:
        (real_ws := tmp_path / "real_ws").mkdir(parents=True)
        ws.symlink_to(real_ws)
    else:
        ws.mkdir(parents=True)
        real_ws = ws
    for d in (ws / "data", other, reg_ext):
        d.mkdir(parents=True, exist_ok=True)
    _init_ext_roots_db(state, real_ws, reg_ext)
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "unrelated_ws"))
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(sessions))
    monkeypatch.delenv("STUDIO_DB_PATH", raising=False)
    (ext_feat := reg_ext / "ext.feature").write_text(_feature_text(), encoding="utf-8")
    (other / "sec.msalign").write_text(_msalign_text(), encoding="utf-8")
    (fa := ws / "data" / "db.fasta").write_text(">P0\nMEYP\n", encoding="utf-8")
    (ms := ws / "data" / "reg_ms2.msalign").write_text(_msalign_text(), encoding="utf-8")
    (ws / "data" / "reg_ms2.feature").symlink_to(ext_feat)
    (mz := ws / "data" / "s.mzML").write_text("<mzML/>", encoding="utf-8")
    return {
        "sessions": sessions, "ws": ws, "real_ws": real_ws, "other": other,
        "state": state, "fa": fa, "ms": ms, "mz": mz, "ext_feat": ext_feat,
    }


def test_multi_session_registered_roots_and_topfd_diagnostics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    m = _setup_multisession(tmp_path, monkeypatch, symlink_ws=True)
    (run_dir := m["ws"] / ".msryzen" / "sweeps" / "multi_r").mkdir(parents=True)
    with execute_io.run_controller_scope(m["real_ws"], run_dir):
        assert execute_io._topfd_diagnostics(m["ms"])
        st = ExecuteStage(
            fasta_path=m["fa"], msalign_path=m["ms"], mzml_path=m["mz"], work_root=run_dir,
            mode="joint", validation="holdout", runner=_FakeRunner(), topfd_runner=_FakeRunner(mode="topfd"),
        )
        res, tr = st._run_trial({"topfd": {}, "toppic": {}}, "A", run_dir / "c1" / "p1", 1, "p1", within_run=True)
        assert tr.status == "ok" and res.proteoform_pass_count == 6
        with pytest.raises(ProgramLocationRefused):
            execute_io.open_customer_input_stream(m["other"] / "sec.msalign")


def test_symlink_parent_cannot_forge_msryzen_or_session_anchor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _make_world(tmp_path)
    (host_dir := env["host_dir"]).joinpath(".msryzen/runs/evil").mkdir(parents=True)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(env["ws"]))
    monkeypatch.delenv("STUDIO_THREAD_WORKSPACE_ROOT", raising=False)
    assert execute_io.resolve_run_anchors(None, host_dir / ".msryzen" / "runs" / "evil") == ()
    (sym := env["ws"] / "evil_sym").symlink_to(host_dir)
    assert execute_io.resolve_run_anchors(None, sym / ".msryzen" / "runs" / "evil") == (env["ws"],)
    real_sess, fake_sess = tmp_path / "real_sess", tmp_path / "fake_sess"
    (real_sess / "s1" / "sub").mkdir(parents=True)
    fake_sess.symlink_to(real_sess)
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(real_sess))
    assert execute_io.resolve_run_anchors(None, fake_sess / "s1" / "sub") == ()
    assert execute_io.resolve_run_anchors(None, real_sess / "s1" / "sub") == (real_sess / "s1",)


def test_internal_msalign_with_external_feature_split_succeeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _make_world(tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(env["ws"]))
    monkeypatch.delenv("STUDIO_THREAD_WORKSPACE_ROOT", raising=False)
    (ro := tmp_path / "ro_data").mkdir()
    (ext_feat := ro / "custom.feature").write_text(_feature_text(), encoding="utf-8")
    (fasta := ro / "db.fasta").write_text(">P0\nMEYP\n", encoding="utf-8")
    (wr := env["runs"] / "mixed_split").joinpath("artifacts", "topfd").mkdir(parents=True)
    (int_ms := wr / "artifacts" / "topfd" / "sample_ms2.msalign").write_text(_msalign_text(), encoding="utf-8")
    sp_res = splits.split_msalign(int_ms, wr / "inputs" / "s1", "mix", feature_path=ext_feat, src_roots=(wr,))
    assert sp_res.feature_split
    st = ExecuteStage(fasta_path=fasta, msalign_path=int_ms, feature_path=ext_feat,
                      work_root=wr, runner=_FakeRunner(), validation="holdout")
    res, tr = st._run_trial({"toppic": {}}, "A", wr / "c1" / "p1", 1, "p1", within_run=True)
    assert tr.status == "ok" and res.proteoform_pass_count == 6
    (evil_feat := env["ws"] / "evil.feature").symlink_to(env["host_tsv"])
    with pytest.raises((beneath_io.BeneathPathError, ProgramLocationRefused)):
        splits.split_msalign(int_ms, wr / "inputs" / "s2", "mix", feature_path=evil_feat, src_roots=(wr,))


def test_read_shift_evidence_confined_to_work_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _make_world(tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(env["ws"]))
    (stage := _make_stage(env["runs"] / "shift_ev")).work_root.mkdir(parents=True)
    for p in (ext_ev := tmp_path / "ext_ev", other_ev := env["runs"] / "other_ev", ok_ev := stage.work_root / "c1"):
        p.mkdir(parents=True)
        (p / "a_toppic_proteoform.tsv").write_text(_proteoform_tsv_text(), encoding="utf-8")
    (sym_ev := stage.work_root / "sym_ev").symlink_to(ext_ev)
    st = SimpleNamespace(metric_history={})
    for d in (ext_ev, other_ev, sym_ev):
        stage._read_shift_evidence(st, [SimpleNamespace(work_dir=d)])
        assert "_shift_masses" not in st.metric_history
    stage._read_shift_evidence(st, [SimpleNamespace(work_dir=ok_ev)])
    assert st.metric_history.get("_shift_masses")


@needs_bwrap
@pytest.mark.asyncio
async def test_bwrap_customer_inputs_and_symlinks_multi_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_world(tmp_path)
    sec, h_tsv = env["host_secret"], env["host_tsv"]
    m = _setup_multisession(tmp_path, monkeypatch)
    ws, other, fa, reg_ms = m["ws"], m["other"], m["fa"], m["ms"]
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.delenv("STUDIO_TOOL_SANDBOX_DISABLED", raising=False)
    (ws / "data" / "bad_ms2.msalign").symlink_to(sec)
    (ws / "data" / "other_ms2.msalign").symlink_to(other / "sec.msalign")
    (bad_f_ms := ws / "data" / "bad_f_ms2.msalign").write_text(_msalign_text(), encoding="utf-8")
    (ws / "data" / "bad_f_ms2.feature").symlink_to(h_tsv)
    (step_dir := ws / ".msryzen" / "sweeps" / "bw_cust" / "step").mkdir(parents=True)
    sh = f'mkdir -p ../prev_run; ln -s "{h_tsv}" ../prev_run/sym_ms2.feature; echo ok > out.txt'
    await _run_bwrap_sh(step_dir, ws, sh, "bw-cust")
    (prev_sym_ms := step_dir.parent / "prev_run" / "sym_ms2.msalign").write_text(_msalign_text(), encoding="utf-8")
    bads = (ws / "data" / "bad_ms2.msalign", ws / "data" / "other_ms2.msalign", bad_f_ms, prev_sym_ms)
    checks = [(val, sp, bad) for val, sp in (("holdout", "A"), ("none", "full")) for bad in bads]
    with execute_io.run_controller_scope(ws, step_dir.parent):
        for val, sp in (("holdout", "A"), ("none", "full")):
            ok = ExecuteStage(fasta_path=fa, msalign_path=reg_ms, work_root=step_dir.parent / f"ok_{val}",
                              runner=_FakeRunner(), validation=val)
            _, ok_tr = ok._run_trial({"toppic": {}}, sp, ok.work_root / "c1" / "p1", 1, "p1", within_run=True)
            assert ok_tr.status == "ok"
        for i, (val, sp, bad_ms) in enumerate(checks):
            bad = ExecuteStage(fasta_path=fa, msalign_path=bad_ms, work_root=step_dir.parent / f"b_{i}",
                               runner=_FakeRunner(), validation=val)
            with pytest.raises((beneath_io.BeneathPathError, ProgramLocationRefused)):
                bad._run_trial({"toppic": {}}, sp, bad.work_root / "c1" / "p1", 1, "p1", within_run=True)


def test_outer_state_and_ws_anchors_allow_multisession_customer_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_world(tmp_path)
    m = _setup_multisession(tmp_path, monkeypatch)
    ws, state, fa, ms = m["ws"], m["state"], m["fa"], m["ms"]
    (run_dir := ws / ".msryzen" / "sweeps" / "outer_anc").mkdir(parents=True)
    (ws / "data" / "evil.feature").symlink_to(env["host_tsv"])
    with beneath_io.anchor_scope(ws), beneath_io.anchor_scope(state):
        with execute_io.open_customer_input_stream(ms) as fh:
            assert "BEGIN IONS" in fh.read()
        assert splits.split_msalign(ms, run_dir / "split_outer", "salt").feature_split is True
        st = ExecuteStage(fasta_path=fa, msalign_path=ms, work_root=run_dir, runner=_FakeRunner(), validation="holdout")
        res, tr = st._run_trial({"toppic": {}}, "A", run_dir / "c1" / "p1", 1, "p1", within_run=True)
        assert tr.status == "ok" and res.proteoform_pass_count == 6
        for forbidden in (m["other"] / "sec.msalign", ws / "data" / "evil.feature"):
            with pytest.raises((beneath_io.BeneathPathError, ProgramLocationRefused)):
                execute_io.open_customer_input_stream(forbidden)


def test_unanchored_ws2_without_db_ws_refuses_host_symlinks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _make_world(tmp_path)
    (ws1 := tmp_path / "ws1").mkdir()
    (ws2_data := (ws2 := tmp_path / "ws2") / "data").mkdir(parents=True)
    (state := tmp_path / "state").mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws1))
    monkeypatch.delenv("STUDIO_THREAD_WORKSPACE_ROOT", raising=False)
    (fa := ws2_data / "db.fasta").write_text(">P0\nMEYP\n", encoding="utf-8")
    (ms := ws2_data / "plain_ms2.msalign").write_text(_msalign_text(), encoding="utf-8")
    (ws2_data / "plain_ms2.feature").symlink_to(env["host_tsv"])
    (wr := ws2 / ".msryzen" / "sweeps" / "unanchored").mkdir(parents=True)
    with beneath_io.anchor_scope(ws1), beneath_io.anchor_scope(state):
        with pytest.raises((beneath_io.BeneathPathError, ProgramLocationRefused)):
            execute_io.open_customer_input_stream(ws2_data / "plain_ms2.feature")
        with pytest.raises((beneath_io.BeneathPathError, ProgramLocationRefused)):
            splits.split_msalign(ms, wr / "sp1", "salt")
        assert not (wr / "sp1" / "A").exists()
        st = ExecuteStage(fasta_path=fa, msalign_path=ms, work_root=wr, runner=_FakeRunner(), validation="holdout")
        with pytest.raises((beneath_io.BeneathPathError, ProgramLocationRefused)):
            st._run_trial({"toppic": {}}, "A", wr / "c1" / "p1", 1, "p1", within_run=True)
        assert not (wr / "inputs" / "split").exists()


@needs_bwrap
@pytest.mark.asyncio
async def test_bwrap_unanchored_ws2_symlink_refused_and_split_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_world(tmp_path)
    (ws1 := tmp_path / "ws1").mkdir()
    (ws2_data := (ws2 := tmp_path / "ws2") / "data").mkdir(parents=True)
    (step_dir := ws2 / ".msryzen" / "sweeps" / "bw_ws2" / "step").mkdir(parents=True)
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws2))
    monkeypatch.delenv("STUDIO_THREAD_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("STUDIO_TOOL_SANDBOX_DISABLED", raising=False)
    tsv_mtime = env["host_tsv"].stat().st_mtime_ns
    sh_cmd = f'ln -s "{env["host_tsv"]}" ../../../../data/bw_ms2.feature && echo ok > out.txt'
    await _run_bwrap_sh(step_dir, ws2, sh_cmd, "bw2")
    assert (ws2_data / "bw_ms2.feature").is_symlink()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws1))
    (fa := ws2_data / "db.fasta").write_text(">P0\nMEYP\n", encoding="utf-8")
    (ms := ws2_data / "bw_ms2.msalign").write_text(_msalign_text(), encoding="utf-8")
    wr = step_dir.parent
    with pytest.raises((beneath_io.BeneathPathError, ProgramLocationRefused)):
        splits.split_msalign(ms, wr / "sp_bw", "salt")
    assert not (wr / "sp_bw" / "A").exists()
    st = ExecuteStage(fasta_path=fa, msalign_path=ms, work_root=wr, runner=_FakeRunner(), validation="holdout")
    with pytest.raises((beneath_io.BeneathPathError, ProgramLocationRefused)):
        st._run_trial({"toppic": {}}, "A", wr / "c1" / "p1", 1, "p1", within_run=True)
    assert not (wr / "inputs" / "split").exists() and env["host_tsv"].stat().st_mtime_ns == tsv_mtime


@pytest.mark.asyncio
async def test_symlinked_session_root_allows_legit_inputs_and_blocks_sw_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_sess, sess_link = tmp_path / "real_sess", tmp_path / "sess_link"
    (ws_real := real_sess / "mine").joinpath("data").mkdir(parents=True)
    sess_link.symlink_to(real_sess)
    (unrelated_ws := tmp_path / "unrelated_ws").mkdir()
    (fake_sess := tmp_path / "fake_sess").symlink_to(unrelated_ws)
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(sess_link))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(unrelated_ws))
    (fa := ws_real / "data" / "db.fasta").write_text(">P0\nMEYP\n", encoding="utf-8")
    (ms := ws_real / "data" / "s_ms2.msalign").write_text(_msalign_text(), encoding="utf-8")
    (ws_real / "data" / "s_ms2.feature").write_text(_feature_text(), encoding="utf-8")
    (mz := ws_real / "data" / "s.mzML").write_text("<mzML/>", encoding="utf-8")
    assert execute_io.resolve_run_anchors(None, fake_sess / "s1" / "sub") == ()
    assert execute_io.resolve_run_anchors(None, ws_real / ".msryzen" / "sweeps" / "r1") == (ws_real,)
    assert execute_io.resolve_run_anchors(None, sess_link / "mine" / ".msryzen" / "sweeps" / "r1") == (
        sess_link / "mine", ws_real,
    )
    for base_ws in (ws_real, sess_link / "mine"):
        (wr := base_ws / ".msryzen" / "sweeps" / f"run_{base_ws.parent.name}").mkdir(parents=True)
        st = ExecuteStage(
            fasta_path=fa, msalign_path=ms, mzml_path=mz, work_root=wr,
            runner=_FakeRunner(), topfd_runner=_FakeRunner(mode="topfd"), mode="joint", validation="holdout",
        )
        res, tr = st._run_trial({"topfd": {}, "toppic": {}}, "A", wr / "c1" / "p1", 1, "p1", within_run=True)
        assert tr.status == "ok" and res.proteoform_pass_count == 6
    (ctl_dir := ws_real / ".msryzen" / "sweeps" / "r_sym_sess").mkdir(parents=True)
    (cfg_p := tmp_path / "run_sym.yaml").write_text(_MINIMAL_YAML + "run_id: r_sym_sess\n", encoding="utf-8")
    cfg = dataclasses.replace(RunConfig.from_yaml(cfg_p), thread_id=SWEEP_THREAD)
    stages = [StubStage(name=n) for n in ("gap", "hypothesize", "design", "acquire", "execute", "reflect")]
    ctl = RunController(cfg, _RemoteLikeStore(), CheckpointManager(ctl_dir), stages, output_dir=ctl_dir)
    await ctl.create()
    assert await ctl.start(max_cycles=1) and (ctl_dir / "results.json").is_file()


def test_multisession_direct_run_identity_succeeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    m = _setup_multisession(tmp_path, monkeypatch)
    wr = m["ws"] / ".msryzen" / "sweeps" / "direct_id"
    st_toppic = ExecuteStage(fasta_path=m["fa"], msalign_path=m["ms"], work_root=wr, mode="toppic")
    ident = st_toppic.run_identity()
    assert not ident["fasta"].startswith("missing:") and not ident["msalign"].startswith("missing:")
    assert ident["feature"] and not ident["feature"].startswith("missing:")
    st_joint = ExecuteStage(fasta_path=m["fa"], mzml_path=m["mz"], work_root=wr, mode="joint")
    assert not st_joint.run_identity()["topfd_input"]["mzml"].startswith("missing:")
    (bad_ms := m["ws"] / "data" / "bad_id_ms2.msalign").write_text(_msalign_text(), encoding="utf-8")
    (m["ws"] / "data" / "bad_id_ms2.feature").symlink_to(m["other"] / "sec.msalign")
    with pytest.raises((beneath_io.BeneathPathError, ProgramLocationRefused)):
        ExecuteStage(fasta_path=m["fa"], msalign_path=bad_ms, work_root=wr, mode="toppic").run_identity()
