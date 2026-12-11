"""Red-test suite for Card 4A Round 2 dual-track review findings (items 1-8)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.tools._sweep_format import (
    _report_summary,
    _resolve_confined_variant_table,
    _verification_summary,
)
from topdown_agent.runtime.experimentalist import agent_bridge as ab
from topdown_agent.runtime.experimentalist.config import RunConfig, input_read_scope
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.presets.evidence import evaluate_autosearch_eligibility
from topdown_agent.runtime.presets.store import _sanitize_param_configs
from topdown_agent.runtime.search_harness import (
    HarnessRegistry,
    HarnessReport,
    JudgeConfig,
    PairedMetricCascadeJudge,
    PipelineSpec,
    PipelineStepSpec,
    PtmDiscoveryProgram,
    RegistryToolAdapter,
    SearchRequest,
    StopReason,
    TrialNode,
    TruncationProfilingProgram,
    TuneParamsAction,
    WorldState,
)
from topdown_agent.runtime.search_harness.protocols import (
    ActionContext,
    CascadeJudge,
    StepExecutionOutcome,
    StepExecutionRequest,
)
from topdown_agent.runtime.search_harness.runner_bridge import (
    _build_results_doc,
    _collect_run_inputs,
    build_declarative_pipeline,
    run_harness_cli,
    validate_v2_pipeline_and_fixed,
)
from topdown_agent.runtime.search_harness.service_executor import (
    SpectrumSplitProvider,
    TuneParamsActionHandler,
)
from topdown_agent.runtime.search_harness.tool_adapter import (
    ParameterValidationError,
    ValidationOptions,
    comparability_locks_for_spec,
)
from topdown_agent.service import toolsandbox_host
from topdown_agent.service.specs import TOOL_SPECS


def _write_msalign_with_features(path: Path, feature_groups: list[tuple[int, str]]) -> None:
    blocks = [
        (
            f"BEGIN IONS\nID={sid}\nSPECTRUM_ID={sid}\n"
            f"PRECURSOR_FEATURE_ID={fid}\nPRECURSOR_MASS=10000.0\nPRECURSOR_CHARGE=10\n"
            "100.0\t10.0\nEND IONS\n"
        )
        for sid, fid in feature_groups
    ]
    path.write_text("".join(blocks), encoding="utf-8")


def _write_feature_table(path: Path, spectrum_ids: list[int]) -> None:
    header = "Spec_ID\tFraction_ID\tFile_name\tScans\tMS_one_ID\tMS_one_scans\tPrecursor_mass\tPrecursor_intensity\n"
    rows = [f"{sid}\t0\tsample.mzML\t{sid}\t{sid}\t{sid}\t10000.0\t1000.0\n" for sid in spectrum_ids]
    path.write_text(header + "".join(rows), encoding="utf-8")


def _write_proteoform_tsv(path: Path, n_rows: int) -> None:
    header = (
        "Spectrum-level cutoff type:\tFDR\nSpectrum-level cutoff value:\t0.01\n"
        "Proteoform-level cutoff type:\tFDR\nProteoform-level cutoff value:\t0.01\n"
        "Data file name\tPrsm ID\tSpectrum ID\tScan(s)\tProteoform\tProtein accession\t"
        "First residue\tLast residue\t#unexpected modifications\t#variable PTMs\tMIScore\tQ-value\n"
    )
    rows = [
        f"s.msalign\t{i}\t{i}\t{i}\tM.(A)[Acetyl]KDEF.L\tP10001\t1\t6\t0\t1\t0.9\t0.001\n"
        for i in range(1, n_rows + 1)
    ]
    path.write_text(header + "".join(rows), encoding="utf-8")


class _RecordingTsvExecutor:
    """Writes deterministic proteoform TSVs and records every split and input tuple seen."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    async def execute_step(self, request: StepExecutionRequest) -> StepExecutionOutcome:
        self.calls.append((request.split, request.inputs))
        request.work_dir.mkdir(parents=True, exist_ok=True)
        tol = float(request.params.get("mass_error_tolerance") or 15.0)
        out_name = "sample_toppic_proteoform_single.tsv"
        _write_proteoform_tsv(request.work_dir / out_name, 10 if tol < 15.0 else 4)
        return StepExecutionOutcome(request.step_id, request.tool_name, "ok", (out_name,), elapsed_s=0.01)


def _seed_msalign_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    ws = tmp_path / "ws"
    ws.mkdir()
    fasta = ws / "db.fasta"
    fasta.write_text(">P10001\nMAKDEF\n", encoding="utf-8")
    ms = ws / "sample_ms2.msalign"
    _write_msalign_with_features(ms, [(i, str((i - 1) // 2 + 1)) for i in range(1, 9)])
    return ws, ms, fasta


def test_r2_item1_path_like_and_reuse_blocked_params_locked_and_confined(tmp_path: Path) -> None:
    """Item 1: path-like and reuse-blocked params are locked against tuning and confined on overrides."""
    ws, ms, fasta = _seed_msalign_workspace(tmp_path)
    outside = tmp_path / "outside.ini"
    outside.write_text("secret=1\n", encoding="utf-8")
    inside = ws / "valid.mod"
    inside.write_text("C57\n", encoding="utf-8")

    adapter = RegistryToolAdapter()
    cases = [
        ("flashdeconv", ("ini_file", "log_file", "fd_ida_log")),
        ("mspathfindert", ("mod_file", "scans_file", "param_file")),
        ("msconvert", ("config_file", "filelist", "contact_info")),
    ]
    for tool_name, param_names in cases:
        pipe = PipelineSpec(f"p_{tool_name}", (PipelineStepSpec(step_id="s1", tool_name=tool_name),))
        axes = {a.name: a for a in adapter.discover_axes(pipe)}
        handler = TuneParamsActionHandler(adapter=adapter)
        ctx = ActionContext("t1", {"s1": {}}, pipe, (str(ms),), tmp_path / "w", str(ws), WorldState("r", "p"))
        for pname in param_names:
            assert axes[pname].locked is True, f"{tool_name}.{pname} must be locked"
            with pytest.raises(ParameterValidationError, match="locked"):
                adapter.validate_params(
                    tool_name, {pname: "/etc/passwd"}, options=ValidationOptions(authorized_file_params=(pname,)),
                )
            with pytest.raises(ParameterValidationError, match="file_param"):
                handler.resolve(TuneParamsAction("s1", {pname: "/etc/passwd"}), ctx)

    out = ws / ".msryzen" / "runs" / "r1"
    out.mkdir(parents=True)
    with toolsandbox_host.host_read_scope(output_root=out, workspace_root=ws), input_read_scope(ws, output_root=out):
        from topdown_agent.runtime.experimentalist.config import validate_input_read_path

        for tool_name, pname, bad_val in (
            ("flashdeconv", "ini_file", "/etc/passwd"),
            ("mspathfindert", "mod_file", str(outside)),
            ("mspathfindert", "scans_file", str(outside)),
            ("msconvert", "config_file", "/etc/passwd"),
        ):
            pipe_doc = {
                "pipeline_id": "bad",
                "steps": [{"step_id": "s1", "tool_name": tool_name, "base_params": {pname: bad_val}}],
            }
            with pytest.raises(ValueError):
                validate_v2_pipeline_and_fixed(pipe_doc, {}, (str(ms), str(fasta)), validate_input_read_path)

        ok_doc = {
            "pipeline_id": "ok_in_ws",
            "steps": [{"step_id": "s1", "tool_name": "mspathfindert", "base_params": {"mod_file": str(inside)}}],
        }
        validate_v2_pipeline_and_fixed(ok_doc, {}, (str(ms), str(fasta)), validate_input_read_path)


def test_r2_item2_resolve_confined_variant_table_accepts_regular_and_rejects_escapes(tmp_path: Path) -> None:
    """Item 2: _resolve_confined_variant_table accepts valid regular files and rejects escapes/symlinks."""
    ws = tmp_path / "ws"
    ws.mkdir()
    valid = ws / "variants.vcf"
    valid.write_text("##fileformat=VCFv4.2\n", encoding="utf-8")
    outside = tmp_path / "outside.vcf"
    outside.write_text("##fileformat=VCFv4.2\n", encoding="utf-8")
    sym_escape = ws / "escape.vcf"
    sym_escape.symlink_to(outside)

    assert _resolve_confined_variant_table(str(valid), ws) == str(valid)
    assert _resolve_confined_variant_table("variants.vcf", ws) == str(valid)
    for bad in (str(outside), str(sym_escape), "../outside.vcf"):
        with pytest.raises(ValueError):
            _resolve_confined_variant_table(bad, ws)


def test_r2_item3_comparability_locks_cover_all_registered_engines(tmp_path: Path) -> None:
    """Item 3: comparability_locks_for_spec locks qvalue/decoy/fdr/tda params across all registered tools."""
    expected_locked = {
        "diann": ("precursor_qvalue", "protein_qvalue", "matrix_spec_qvalue"),
        "sage": ("generate_decoys", "decoy_tag"),
        "philosopher-report": ("report_decoys", "psm_fdr", "peptide_fdr", "ion_fdr", "protein_fdr", "decoy_prefix"),
        "ptmshepherd": ("print_decoys", "glyco_fdr"),
        "peptideprophet": ("decoyprobs", "decoy_prefix"),
        "maxquant": ("decoy_mode", "psm_fdr", "protein_fdr", "site_fdr"),
        "percolator": ("train_fdr_initial", "test_fdr", "train_fdr", "spectral_counting_fdr", "decoy_prefix"),
        "easypqp": ("nofdr", "psm_fdr_threshold", "decoy_prefix"),
    }
    for tool_name, expected in expected_locked.items():
        _base, locked = comparability_locks_for_spec(TOOL_SPECS[tool_name])
        for pname in expected:
            assert pname in locked, f"{tool_name}.{pname} must be comparability-locked"

    _td_base, td_locked = comparability_locks_for_spec(TOOL_SPECS["topfd"])
    assert "env_cnn_cutoff" not in td_locked
    assert "ecscore_cutoff" not in td_locked

    ws, ms, fasta = _seed_msalign_workspace(tmp_path)
    with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
        from topdown_agent.runtime.experimentalist.config import validate_input_read_path

        for tool_name, bad_params in (
            ("diann", {"precursor_qvalue": 0.5}),
            ("sage", {"generate_decoys": False}),
            ("maxquant", {"fasta_path": str(fasta), "decoy_mode": "randomize"}),
            ("percolator", {"train_fdr_initial": 0.25}),
        ):
            bad_pipe = {
                "pipeline_id": "relax",
                "steps": [{"step_id": "s1", "tool_name": tool_name, "base_params": bad_params}],
            }
            with pytest.raises(ValueError, match="comparability"):
                validate_v2_pipeline_and_fixed(bad_pipe, {}, (str(ms), str(fasta)), validate_input_read_path)


@pytest.mark.asyncio
async def test_r2_item4_and_item5_heldout_verification_preset_eligibility_and_no_fake_final(tmp_path: Path) -> None:
    """Items 4 & 5: holdout results populate full paired fields, pass preset eligibility, and never fake final."""
    ws, ms, fasta = _seed_msalign_workspace(tmp_path)
    out_dir = ws / ".msryzen" / "runs" / "r-r2-held"
    out_dir.mkdir(parents=True)
    js = await make_job_store(tmp_path)
    await seed_thread(js, "t-r2-held", ws)
    store = ExperimentalistStore(js)
    try:
        with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
            cfg = RunConfig.from_dict({
                "run_id": "r-r2-held",
                "thread_id": "t-r2-held",
                "dataset_path": str(ms),
                "fasta_path": str(fasta),
                "program_name": "param_tuning",
                "proposer": "classic",
                "validation": "holdout",
                "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 5.0},
            })
        await run_harness_cli(cfg, store, out_dir, anchor=ws, max_cycles=2, step_executor=_RecordingTsvExecutor())
        doc = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
        ver = doc["verification"]
        assert ver["baseline_heldout"] == 4.0
        assert ver["incumbent_heldout"] == 10.0
        assert ver["heldout_paired"]["gained"] == 6
        assert ver["heldout_paired"]["lost"] == 0
        assert ver["heldout_resolvable"] is True
        assert _verification_summary(doc, finalized=True, state="COMPLETED")["status"] == "paired"

        row = {"run_id": "r-r2-held", "state": "COMPLETED", "outputs_dir": str(out_dir), "comparability_uncertain": 0}
        eligible, reason = evaluate_autosearch_eligibility(row, doc, workspace_root=ws)
        assert eligible is True, reason

        assert "toppic" in doc["adopted_config"] and "search" not in doc["adopted_config"]
        cleaned, fingerprints = _sanitize_param_configs(doc["adopted_config"], TOOL_SPECS)
        assert "toppic" in cleaned and "toppic" in fingerprints
        assert doc["final"] is None
        assert _report_summary(doc, finalized=True, status={})["final_full_pfm"] is None
    finally:
        await js.close()


def test_r2_item4_nested_annotation_stats_and_item5_real_full_split(tmp_path: Path) -> None:
    """Items 4 & 5: nested annotation stats set heldout_annotation_paired; real split='full' sets final."""
    ws, ms, fasta = _seed_msalign_workspace(tmp_path)
    with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
        cfg = RunConfig.from_dict({
            "run_id": "r-r2-ann",
            "thread_id": "t-r2-ann",
            "dataset_path": str(ms),
            "fasta_path": str(fasta),
            "program_name": "param_tuning",
            "objective": "annotation",
            "validation": "holdout",
            "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 5.0},
        })
    adapter = RegistryToolAdapter()
    pipe = build_declarative_pipeline(adapter, inputs=(str(ms), str(fasta)))
    state = WorldState("r-r2-ann", "param_tuning")
    base_sel = TrialNode(
        "base_0", None, "param_tuning", 0, "selection", TuneParamsAction("search", {}),
        {"search": {"mass_error_tolerance": 15.0}}, {"proteoform_pass_count": 10.0, "named_ptm_count": 2.0}, {},
    )
    inc_sel = TrialNode(
        "t1", "base_0", "param_tuning", 1, "selection", TuneParamsAction("search", {"mass_error_tolerance": 10.0}),
        {"search": {"mass_error_tolerance": 10.0}}, {"proteoform_pass_count": 10.0, "named_ptm_count": 8.0}, {},
    )
    p_keys = tuple(f"p{i}" for i in range(10))
    held_base = TrialNode(
        "held_base_2", None, "param_tuning", 1, "heldout", TuneParamsAction("search", {}),
        base_sel.config, {"proteoform_pass_count": 10.0, "named_ptm_count": 2.0}, {},
        paired_keys={"proteoform_pass_count": p_keys, "named_ptm_count": ("a1", "a2")},
    )
    held_inc = TrialNode(
        "held_inc_3", "base_0", "param_tuning", 1, "heldout", inc_sel.action,
        inc_sel.config, {"proteoform_pass_count": 10.0, "named_ptm_count": 8.0}, {},
        paired_keys={"proteoform_pass_count": p_keys, "named_ptm_count": tuple(f"a{i}" for i in range(1, 9))},
    )
    full_t = TrialNode(
        "full_4", "t1", "param_tuning", 1, "full", inc_sel.action,
        inc_sel.config, {"proteoform_pass_count": 22.0, "named_ptm_count": 15.0}, {},
    )
    for node in (base_sel, inc_sel, held_base, held_inc, full_t):
        state.add_trial(node)
    state.baseline_id = "base_0"
    state.set_incumbent("t1")

    judge = PairedMetricCascadeJudge(JudgeConfig(
        objective="annotation", primary_metric="proteoform_pass_count", secondary_metric="named_ptm_count",
    ))
    hr = judge.evaluate_heldout(held_base, held_inc, baseline_selection=base_sel, incumbent_selection=inc_sel)
    report = HarnessReport(
        run_id="r-r2-ann", program_name="param_tuning", stop_reason=StopReason.CONVERGED,
        incumbent_trial_id="t1", best_config=inc_sel.config, elites={}, evidence_count=0,
        total_trials=5, cycles_completed=1, elapsed_s=1.0, degraded_cycles=0,
        checkpoint_rel="checkpoint.json", report_rel="harness_report.json", heldout_result=hr,
    )
    doc = _build_results_doc(
        cfg, report, state, primary_metric="proteoform_pass_count", pipeline=pipe, adapter=adapter,
    )
    ver = doc["verification"]
    assert ver["baseline_heldout"] == 10.0 and ver["incumbent_heldout"] == 10.0
    assert ver["heldout_paired"]["delta"] == 0
    assert ver["heldout_annotation_paired"]["gained"] == 6
    assert ver["heldout_resolvable"] is True
    assert _verification_summary(doc, finalized=True, state="COMPLETED")["status"] == "paired"
    row = {"run_id": "r-r2-ann", "state": "COMPLETED", "outputs_dir": str(ws / "run"), "comparability_uncertain": 0}
    assert evaluate_autosearch_eligibility(row, doc, workspace_root=ws) == (True, None)
    assert doc["final"] is not None and doc["final"]["split"] == "full" and doc["final"]["pfm"] == 22.0


@pytest.mark.asyncio
async def test_r2_item6_spectrum_split_grouping_feature_and_fail_closed_non_msalign(tmp_path: Path) -> None:
    """Item 6: SpectrumSplitProvider preserves precursor groups, attaches half_feat, fails closed on non-.msalign."""
    ws = tmp_path / "ws"
    ws.mkdir()
    fasta = ws / "db.fasta"
    fasta.write_text(">P10001\nMAKDEF\n", encoding="utf-8")
    ms = ws / "sample_ms2.msalign"
    # Spectra 1,2,3 share precursor feature 42; 4,5,6 share 99; 7,8 share 77.
    _write_msalign_with_features(
        ms, [(1, "42"), (2, "42"), (3, "42"), (4, "99"), (5, "99"), (6, "99"), (7, "77"), (8, "77")],
    )
    feat = ws / "sample_ms2.feature"
    _write_feature_table(feat, list(range(1, 9)))

    provider = SpectrumSplitProvider(split_root=ws / "splits", salt="grp-salt", anchor=ws)
    sel = await provider.resolve_inputs((str(ms), str(fasta)), "selection", ws / "t0")
    held = await provider.resolve_inputs((str(ms), str(fasta)), "heldout", ws / "t1")

    meta = json.loads((ws / "splits" / "SPLIT.json").read_text(encoding="utf-8"))
    assert meta["grouping"] == 3
    assert meta["feature_split"] is True
    assert any(p.endswith("/A/sample_ms2.feature") for p in sel)
    assert any(p.endswith("/B/sample_ms2.feature") for p in held)

    a_text = Path(next(p for p in sel if p.endswith(".msalign"))).read_text(encoding="utf-8")
    b_text = Path(next(p for p in held if p.endswith(".msalign"))).read_text(encoding="utf-8")
    for fid in ("42", "99", "77"):
        marker = f"PRECURSOR_FEATURE_ID={fid}\n"
        assert (marker in a_text) != (marker in b_text), f"feature {fid} leaked across A and B"

    pbf = ws / "sample.pbf"
    pbf.write_text("pbf\n", encoding="utf-8")
    mzml = ws / "sample.mzML"
    mzml.write_text("<mzML/>\n", encoding="utf-8")
    for non_ms in (pbf, mzml):
        with pytest.raises(ValueError, match="msalign"):
            await provider.resolve_inputs((str(non_ms), str(fasta)), "selection", ws / "t2")

    js = await make_job_store(tmp_path)
    await seed_thread(js, "t-r2-fail", ws)
    store = ExperimentalistStore(js)
    try:
        sm = ab.SweepManager(store, Path(js._db_path), ws / ".msryzen" / "runs")
        with pytest.raises(ValueError, match="msalign"):
            await sm.start_run(
                dataset_path=str(pbf), fasta_path=str(fasta), goal=None,
                max_cpu_hours=1.0, max_wall_clock_hours=1.0, thread_id="t-r2-fail",
                outputs_root=ws / ".msryzen" / "runs", program_name="param_tuning", validation="holdout",
            )
    finally:
        await js.close()


@pytest.mark.asyncio
async def test_r2_item7_collect_run_inputs_auto_discovers_sibling_feature_safely(tmp_path: Path) -> None:
    """Item 7: _collect_run_inputs includes regular sibling .feature for none/holdout and skips escaping symlinks."""
    ws, ms, fasta = _seed_msalign_workspace(tmp_path)
    feat = ws / "sample_ms2.feature"
    _write_feature_table(feat, list(range(1, 9)))

    js = await make_job_store(tmp_path)
    await seed_thread(js, "t-r2-feat", ws)
    store = ExperimentalistStore(js)
    try:
        with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
            cfg_none = RunConfig.from_dict({
                "run_id": "r-r2-feat-none", "thread_id": "t-r2-feat",
                "dataset_path": str(ms), "fasta_path": str(fasta),
                "program_name": "param_tuning", "proposer": "classic", "validation": "none",
                "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 5.0},
            })
        assert str(feat) in _collect_run_inputs(cfg_none)
        assert str(feat) in _collect_run_inputs(cfg_none, anchor=ws)
        exec_none = _RecordingTsvExecutor()
        out_none = ws / ".msryzen" / "runs" / "r-r2-feat-none"
        out_none.mkdir(parents=True)
        await run_harness_cli(cfg_none, store, out_none, anchor=ws, max_cycles=1, step_executor=exec_none)
        assert exec_none.calls and all(str(feat) in ins for _sp, ins in exec_none.calls)

        with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
            cfg_hold = RunConfig.from_dict({
                "run_id": "r-r2-feat-hold", "thread_id": "t-r2-feat",
                "dataset_path": str(ms), "fasta_path": str(fasta),
                "program_name": "param_tuning", "proposer": "classic", "validation": "holdout",
                "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 5.0},
            })
        exec_hold = _RecordingTsvExecutor()
        out_hold = ws / ".msryzen" / "runs" / "r-r2-feat-hold"
        out_hold.mkdir(parents=True)
        await run_harness_cli(cfg_hold, store, out_hold, anchor=ws, max_cycles=2, step_executor=exec_hold)
        sel_calls = [ins for sp, ins in exec_hold.calls if sp == "selection"]
        held_calls = [ins for sp, ins in exec_hold.calls if sp == "heldout"]
        assert any(any(p.endswith("/A/sample_ms2.feature") for p in ins) for ins in sel_calls)
        assert any(any(p.endswith("/B/sample_ms2.feature") for p in ins) for ins in held_calls)

        feat.unlink()
        outside_feat = tmp_path / "outside.feature"
        _write_feature_table(outside_feat, [1, 2])
        feat.symlink_to(outside_feat)
        assert str(feat) not in _collect_run_inputs(cfg_none, anchor=ws)
    finally:
        await js.close()


@pytest.mark.asyncio
async def test_r2_item8_run_harness_cli_preserves_program_secondary_metrics(tmp_path: Path) -> None:
    """Item 8: run_harness_cli does not overwrite non-param_tuning programs' secondary_metric with named_ptm_count."""
    ws, ms, fasta = _seed_msalign_workspace(tmp_path)
    captured_secondary: dict[str, str | None] = {}

    class _SpyProgram:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        @property
        def metadata(self) -> Any:
            return self._inner.metadata

        def build_policy(self, adapter: Any, request: SearchRequest) -> Any:
            return self._inner.build_policy(adapter, request)

        def build_fallback_policy(self, adapter: Any, request: SearchRequest) -> Any:
            return self._inner.build_fallback_policy(adapter, request)

        def build_judge(self, request: SearchRequest) -> CascadeJudge:
            judge = self._inner.build_judge(request)
            captured_secondary[self._inner.metadata.name] = judge.config.secondary_metric
            return judge

        def elite_dimensions(self, request: SearchRequest) -> dict[str, str]:
            return self._inner.elite_dimensions(request)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    reg = HarnessRegistry()
    reg.register(_SpyProgram(TruncationProfilingProgram(require_paired_stats=False)))
    reg.register(_SpyProgram(PtmDiscoveryProgram(require_paired_stats=False)))

    js = await make_job_store(tmp_path)
    await seed_thread(js, "t-r2-sec", ws)
    store = ExperimentalistStore(js)
    try:
        for prog_name, expected in (
            ("truncation_profiling", "truncated_proteoform_count"),
            ("ptm_discovery", "localized_ptm_count"),
        ):
            out_dir = ws / ".msryzen" / "runs" / f"r-{prog_name}"
            out_dir.mkdir(parents=True)
            with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
                cfg = RunConfig.from_dict({
                    "run_id": f"r-{prog_name}", "thread_id": "t-r2-sec",
                    "dataset_path": str(ms), "fasta_path": str(fasta),
                    "program_name": prog_name, "proposer": "classic", "validation": "none",
                    "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 5.0},
                })
            await run_harness_cli(
                cfg, store, out_dir, anchor=ws, max_cycles=1, registry=reg, step_executor=_RecordingTsvExecutor(),
            )
            assert captured_secondary[prog_name] == expected
    finally:
        await js.close()


def test_r2_signoff_p1_resource_executable_and_path_params_locked_and_rejected(tmp_path: Path) -> None:
    """Signoff P1: resource_params, modifications.files, and executable/path params are locked and rejected."""
    ws, ms, fasta = _seed_msalign_workspace(tmp_path)
    out = ws / ".msryzen" / "runs" / "r-signoff"
    out.mkdir(parents=True)
    in_ws_bin = ws / "fake_bin"
    in_ws_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    in_ws_ann = ws / "annotation.txt"
    in_ws_ann.write_text("sample\t1\n", encoding="utf-8")
    outside = tmp_path / "outside.dat"
    outside.write_text("secret\n", encoding="utf-8")

    adapter = RegistryToolAdapter()
    lock_cases = [
        ("opair", ("java_bin", "dotnet_bin")),
        ("msbooster", ("msbooster_jar", "batmass_io_jar", "unimod_obo")),
        ("easypqp", ("unimod_xml", "rt_reference", "im_reference")),
        ("percolator", ("init_weights", "picked_protein_fasta", "pepxml_output")),
        ("philosopher-database", ("add_sequences",)),
        ("tmtintegrator", ("combined_protein",)),
        ("diann", ("out_lib",)),
        ("ptmshepherd", ("glycodatabase",)),
        ("ionquant", ("annotation_by_group",)),
    ]
    for tool_name, param_names in lock_cases:
        pipe = PipelineSpec(f"p_{tool_name}", (PipelineStepSpec(step_id="s1", tool_name=tool_name),))
        axes = {a.name: a for a in adapter.discover_axes(pipe)}
        handler = TuneParamsActionHandler(adapter=adapter)
        ctx = ActionContext("t1", {"s1": {}}, pipe, (str(ms),), tmp_path / "w", str(ws), WorldState("r", "p"))
        for pname in param_names:
            assert axes[pname].locked is True, f"{tool_name}.{pname} must be locked"
            bad_val: Any = [f"g1={outside}"] if axes[pname].value_type == "str_list" else "/etc/passwd"
            with pytest.raises(ParameterValidationError, match="locked"):
                adapter.validate_params(
                    tool_name, {pname: bad_val}, options=ValidationOptions(authorized_file_params=(pname,)),
                )
            with pytest.raises(ParameterValidationError, match="file_param"):
                handler.resolve(TuneParamsAction("s1", {pname: bad_val}), ctx)

    with toolsandbox_host.host_read_scope(output_root=out, workspace_root=ws), input_read_scope(ws, output_root=out):
        from topdown_agent.runtime.experimentalist.config import validate_input_read_path

        for tool_name, pname in (
            ("opair", "dotnet_bin"),
            ("opair", "java_bin"),
            ("msbooster", "msbooster_jar"),
            ("msbooster", "batmass_io_jar"),
            ("msbooster", "unimod_obo"),
        ):
            pipe_doc = {
                "pipeline_id": "bad_res",
                "steps": [{"step_id": "s1", "tool_name": tool_name, "base_params": {pname: str(in_ws_bin)}}],
            }
            with pytest.raises(ValueError, match="resource|executable"):
                validate_v2_pipeline_and_fixed(pipe_doc, {}, (str(ms), str(fasta)), validate_input_read_path)

        path_override_cases: list[tuple[str, dict[str, Any]]] = [
            ("easypqp", {"unimod_xml": str(outside)}),
            ("easypqp", {"rt_reference": "/etc/passwd"}),
            ("easypqp", {"im_reference": str(outside)}),
            ("percolator", {"init_weights": str(outside)}),
            ("percolator", {"picked_protein_fasta": str(outside)}),
            ("percolator", {"pepxml_output": "/etc/passwd"}),
            ("philosopher-database", {"add_sequences": str(outside)}),
            ("tmtintegrator", {"annotation_file": str(in_ws_ann), "combined_protein": str(outside)}),
            ("diann", {"out_lib": str(outside)}),
            ("ptmshepherd", {"glycodatabase": str(outside)}),
            ("ionquant", {"annotation_by_group": [f"g1={outside}"]}),
        ]
        for tool_name, bad_params in path_override_cases:
            pipe_doc = {
                "pipeline_id": "bad_path",
                "steps": [{"step_id": "s1", "tool_name": tool_name, "base_params": bad_params}],
            }
            with pytest.raises(ValueError):
                validate_v2_pipeline_and_fixed(pipe_doc, {}, (str(ms), str(fasta)), validate_input_read_path)


def test_r2_signoff_p2_qval_comparability_lock_and_topfd_cutoffs_tunable(tmp_path: Path) -> None:
    """Signoff P2: comparability_locks_for_spec locks qval params while keeping topfd score cutoffs tunable."""
    _base, tmt_locked = comparability_locks_for_spec(TOOL_SPECS["tmtintegrator"])
    assert "glyco_qval" in tmt_locked

    _td_base, td_locked = comparability_locks_for_spec(TOOL_SPECS["topfd"])
    assert "env_cnn_cutoff" not in td_locked
    assert "ecscore_cutoff" not in td_locked

    ws, ms, fasta = _seed_msalign_workspace(tmp_path)
    out = ws / ".msryzen" / "runs" / "r-qval"
    out.mkdir(parents=True)
    ann = ws / "annotation.txt"
    ann.write_text("sample\t1\n", encoding="utf-8")
    with toolsandbox_host.host_read_scope(output_root=out, workspace_root=ws), input_read_scope(ws, output_root=out):
        from topdown_agent.runtime.experimentalist.config import validate_input_read_path

        bad_pipe = {
            "pipeline_id": "relax_qval",
            "steps": [{
                "step_id": "s1",
                "tool_name": "tmtintegrator",
                "base_params": {"annotation_file": str(ann), "glyco_qval": 0.5},
            }],
        }
        with pytest.raises(ValueError, match="comparability"):
            validate_v2_pipeline_and_fixed(bad_pipe, {}, (str(ms), str(fasta)), validate_input_read_path)
