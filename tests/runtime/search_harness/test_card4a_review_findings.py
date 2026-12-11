"""Regression tests for Card 4A Track A and Track B review findings (items 1-11)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import _schema_validation
from topdown_agent.agent.tools.sweep import StartSweepRunSchema, build_sweep_tools
from topdown_agent.runtime.experimentalist import agent_bridge as ab
from topdown_agent.runtime.experimentalist import steering
from topdown_agent.runtime.experimentalist.config import RunConfig, input_read_scope, verify_resume_config_json
from topdown_agent.runtime.experimentalist.remote_store import RemoteStoreError
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.search_harness import (
    BudgetSpec,
    DeclarativePipelineExecutor,
    ParamTuningProgram,
    RegistryToolAdapter,
    SearchAxis,
    SearchHarness,
    SearchRequest,
    StopReason,
    ToolServiceStepExecutor,
    WorldState,
)
from topdown_agent.runtime.search_harness.llm_proposer import HybridProposerPolicy, ModelProposerHook
from topdown_agent.runtime.search_harness.pipeline_executor import _sha256_file_prefix
from topdown_agent.runtime.search_harness.programs.param_tuning import DeterministicCoordinatePolicy
from topdown_agent.runtime.search_harness.protocols import StepExecutionOutcome, StepExecutionRequest
from topdown_agent.runtime.search_harness.runner_bridge import (
    StoreHarnessObserver,
    _transition_terminal_state,
    build_declarative_pipeline,
    run_harness_cli,
)
from topdown_agent.runtime.search_harness.service_executor import SpectrumSplitProvider
from topdown_agent.service import toolsandbox_host


def _write_msalign(path: Path, n_spectra: int = 8) -> None:
    blocks = [
        f"BEGIN IONS\nID={i}\nSPECTRUM_ID={i}\nPRECURSOR_MASS=10000.0\nPRECURSOR_CHARGE=10\n100.0\t10.0\nEND IONS\n"
        for i in range(1, n_spectra + 1)
    ]
    path.write_text("".join(blocks), encoding="utf-8")


def _write_real_proteoform_tsv(path: Path, n_rows: int) -> None:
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


def _write_real_ic_tsv(path: Path, n_rows: int) -> None:
    header = "Scan\tSequence\tModifications\tProteinName\tStart\tEnd\tSpecEValue\tEValue\tQValue\tPepQValue\n"
    rows = [
        f"{i}\tMAKDEF\t\tP{1000 + (i % 3)}\t1\t6\t1e-12\t1e-11\t0.001\t0.001\n"
        for i in range(1, n_rows + 1)
    ]
    path.write_text(header + "".join(rows), encoding="utf-8")


class _TsvOnlyExecutor:
    """Writes real TSV output files without supplying any precomputed metrics or paired_keys."""

    def __init__(self, *, mode: str = "proteoform") -> None:
        self._mode = mode
        self.splits_seen: list[str] = []
        self.inputs_by_split: dict[str, tuple[str, ...]] = {}

    async def execute_step(self, request: StepExecutionRequest) -> StepExecutionOutcome:
        self.splits_seen.append(request.split)
        self.inputs_by_split[request.split] = request.inputs
        request.work_dir.mkdir(parents=True, exist_ok=True)
        if self._mode == "ic":
            if "feature" in request.step_id:
                (request.work_dir / "sample.ms1ft").write_text("ms1ft\n", encoding="utf-8")
                return StepExecutionOutcome(request.step_id, request.tool_name, "ok", ("sample.ms1ft",), elapsed_s=0.01)
            tol = float(request.params.get("pm_tolerance") or 10.0)
            out_name = "sample_IcTda.tsv"
            _write_real_ic_tsv(request.work_dir / out_name, 10 if tol < 10.0 else 4)
            return StepExecutionOutcome(request.step_id, request.tool_name, "ok", (out_name,), elapsed_s=0.01)
        tol = float(request.params.get("mass_error_tolerance") or 15.0)
        out_name = "sample_toppic_proteoform_single.tsv"
        _write_real_proteoform_tsv(request.work_dir / out_name, 10 if tol < 15.0 else 4)
        return StepExecutionOutcome(request.step_id, request.tool_name, "ok", (out_name,), elapsed_s=0.01)


@pytest.mark.asyncio
async def test_item1_item5_item11_real_tsv_parsing_metrics_results_and_cycle_projection(tmp_path: Path) -> None:
    """Items 1, 5, 11: real TSV parsers drive param_tuning adoption, results verification, and cycle metrics."""
    ws = tmp_path / "ws"
    ws.mkdir()
    fasta = ws / "db.fasta"
    fasta.write_text(">P10001\nMAKDEF\n", encoding="utf-8")
    msalign = ws / "sample_ms2.msalign"
    _write_msalign(msalign, 8)
    out_dir = ws / ".msryzen" / "runs" / "r-real-tsv"
    out_dir.mkdir(parents=True)

    js = await make_job_store(tmp_path)
    await seed_thread(js, "t-r1", ws)
    store = ExperimentalistStore(js)
    try:
        with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
            cfg = RunConfig.from_dict({
                "run_id": "r-real-tsv",
                "thread_id": "t-r1",
                "dataset_path": str(msalign),
                "fasta_path": str(fasta),
                "program_name": "param_tuning",
                "proposer": "classic",
                "validation": "holdout",
                "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 5.0},
            })
        exec_fake = _TsvOnlyExecutor(mode="proteoform")
        rep = await run_harness_cli(cfg, store, out_dir, anchor=ws, max_cycles=2, step_executor=exec_fake)
        assert rep.incumbent_trial_id != "base_0"
        assert "heldout" in exec_fake.splits_seen
        assert exec_fake.inputs_by_split["selection"] != exec_fake.inputs_by_split["heldout"]

        results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
        assert results["decision"] == "tuned"
        assert results["verification"]["decision"] == "tuned"
        assert results["adopted_config"] == {"toppic": rep.best_config["search"]}
        assert results["final"] is None

        cycles = await store.get_cycles("r-real-tsv")
        assert cycles and any(c.get("best_metric_value") == 10.0 for c in cycles)

        sm = ab.SweepManager(store, Path(js._db_path), ws / ".msryzen" / "runs")
        status = await sm.get_status("r-real-tsv")
        assert status is not None
        assert status["best_proteoform_pass_count"] == 10.0
        assert status["baseline_pfm"] == 4.0
        assert len(status["trajectory_proteoform_pass_count"]) >= 2

        await store.update_run_state("r-real-tsv", "RUNNING", expected_state="COMPLETED", clear_finished_at=True)
        running_status = await sm.get_status("r-real-tsv")
        assert running_status is not None
        cp = running_status["cycle_progress"]
        assert cp["harness"] == "v2"
        assert "gap" not in cp["stages"]
        assert cp["trials_done"] >= 2
    finally:
        await js.close()


@pytest.mark.asyncio
async def test_item1_ic_tsv_metric_inference_and_parser(tmp_path: Path) -> None:
    """Item 1: .pbf pipeline infers prsm_pass_count/unique_proteins_pass and parses IC TSV without fake metrics."""
    ws = tmp_path / "ws"
    ws.mkdir()
    fasta = ws / "db.fasta"
    fasta.write_text(">P1000\nMAKDEF\n", encoding="utf-8")
    pbf = ws / "sample.pbf"
    pbf.write_text("pbf\n", encoding="utf-8")
    out_dir = ws / ".msryzen" / "runs" / "r-ic"
    out_dir.mkdir(parents=True)

    js = await make_job_store(tmp_path)
    await seed_thread(js, "t-ic", ws)
    store = ExperimentalistStore(js)
    try:
        with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
            cfg = RunConfig.from_dict({
                "run_id": "r-ic",
                "thread_id": "t-ic",
                "dataset_path": str(pbf),
                "fasta_path": str(fasta),
                "program_name": "param_tuning",
                "proposer": "classic",
                "validation": "none",
                "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 5.0},
            })
        exec_fake = _TsvOnlyExecutor(mode="ic")
        rep = await run_harness_cli(cfg, store, out_dir, anchor=ws, max_cycles=1, step_executor=exec_fake)
        assert "heldout" not in exec_fake.splits_seen
        ws_loaded = WorldState.load_checkpoint(out_dir, "checkpoint.json", anchor=ws)
        base = ws_loaded.get_trial(ws_loaded.baseline_id)
        assert base is not None and base.metrics["prsm_pass_count"] == 4.0
        assert base.metrics["unique_proteins_pass"] == 3.0
        assert rep.elites.get("depth") is not None
    finally:
        await js.close()


def test_item2_comparability_locks_on_declarative_pipelines() -> None:
    """Item 2: build_declarative_pipeline locks 1% FDR and decoy/tda comparability axes."""
    adapter = RegistryToolAdapter()
    ms_pipe = build_declarative_pipeline(adapter, inputs=("/d/sample_ms2.msalign", "/d/db.fasta"))
    search_step = ms_pipe.steps[-1]
    assert search_step.base_params.get("decoy") is True
    assert search_step.base_params.get("spectrum_cutoff_type") == "FDR"
    assert search_step.base_params.get("spectrum_cutoff_value") == 0.01
    assert search_step.base_params.get("proteoform_cutoff_type") == "FDR"
    assert search_step.base_params.get("proteoform_cutoff_value") == 0.01
    for key in ("decoy", "spectrum_cutoff_type", "spectrum_cutoff_value",
                "proteoform_cutoff_type", "proteoform_cutoff_value"):
        assert key in search_step.locked_params
    axes = {a.name: a for a in adapter.discover_axes(ms_pipe)}
    assert axes["decoy"].locked is True
    assert axes["proteoform_cutoff_value"].locked is True

    pbf_pipe = build_declarative_pipeline(adapter, inputs=("/d/sample.pbf", "/d/db.fasta"))
    ic_step = pbf_pipe.steps[-1]
    assert ic_step.base_params.get("tda") == 1
    assert "tda" in ic_step.locked_params
    assert "include_decoys" in ic_step.locked_params


def test_item3_tool_service_step_executor_uses_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    """Item 3: ToolServiceStepExecutor._get_service() calls ToolService.auto()."""
    from topdown_agent.service import service as svc_mod

    called: list[str] = []

    class _SentinelService:
        @classmethod
        def auto(cls) -> str:
            called.append("auto")
            return "auto-instance"

        def __init__(self) -> None:
            raise AssertionError("bare ToolService() must not be called")

    monkeypatch.setattr(svc_mod, "ToolService", _SentinelService)
    executor = ToolServiceStepExecutor()
    assert executor._get_service() == "auto-instance"
    assert called == ["auto"]


@pytest.mark.asyncio
async def test_item4_spectrum_split_provider_splits_msalign_deterministically(tmp_path: Path) -> None:
    """Item 4: SpectrumSplitProvider splits .msalign into A (selection) and B (heldout) while full is raw."""
    ws = tmp_path / "ws"
    ws.mkdir()
    ms = ws / "sample_ms2.msalign"
    _write_msalign(ms, 8)
    fasta = ws / "db.fasta"
    fasta.write_text(">P1\nMAKDEF\n", encoding="utf-8")
    provider = SpectrumSplitProvider(split_root=ws / "splits", salt="salt-1", anchor=ws)
    sel = await provider.resolve_inputs((str(ms), str(fasta)), "selection", ws / "t0")
    held = await provider.resolve_inputs((str(ms), str(fasta)), "heldout", ws / "t1")
    full = await provider.resolve_inputs((str(ms), str(fasta)), "full", ws / "t2")
    assert sel[0] != held[0]
    assert full == (str(ms), str(fasta))
    assert Path(sel[0]).is_file() and Path(held[0]).is_file()
    assert sel[0].endswith("/A/sample_ms2.msalign")
    assert held[0].endswith("/B/sample_ms2.msalign")


def test_item6_schema_supports_sav_disambiguation_and_default_program_objective(tmp_path: Path) -> None:
    """Item 6: StartSweepRunSchema allows sav_disambiguation and omitting objective uses program default."""
    parsed = StartSweepRunSchema.model_validate({
        "fasta_path": "/tmp/a.fasta",
        "program": "sav_mutation",
        "objective": "sav_disambiguation",
    })
    assert parsed.objective == "sav_disambiguation"
    omitted = StartSweepRunSchema.model_validate({"fasta_path": "/tmp/a.fasta", "program": "sav_mutation"})
    assert omitted.objective is None

    metrics = _schema_validation.measure_tool_strict_metrics(
        type("T", (), {"name": "start_autosearch", "args_schema": StartSweepRunSchema})()
    )
    assert metrics["optional_params"] <= _schema_validation.STRICT_LIMITS["max_optional_params"]
    assert metrics["union_params"] <= _schema_validation.STRICT_LIMITS["max_union_params"]

    ws = tmp_path / "ws"
    ws.mkdir()
    fasta = ws / "db.fasta"
    fasta.write_text(">P1\nMAKDEF\n", encoding="utf-8")
    ms = ws / "s_ms2.msalign"
    _write_msalign(ms, 2)
    with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
        cfg = RunConfig.from_dict({
            "dataset_path": str(ms),
            "fasta_path": str(fasta),
            "program_name": "sav_mutation",
            "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 5.0},
        })
    assert cfg.objective == "sav_disambiguation"


@pytest.mark.asyncio
async def test_item7_proposer_degraded_limit_dedup_and_strict_int_enum(tmp_path: Path) -> None:
    """Item 7: int enum rejects float 1.0; dedup filters tried configs; 3 LLM faults trigger DEGRADED_LIMIT."""
    axes = (
        SearchAxis("search", "num_shift", "int", default=1, min_value=0, max_value=2, enum_values=(0, 1, 2)),
        SearchAxis("search", "mass_error_tolerance", "float", default=15.0, min_value=1.0, max_value=50.0),
    )

    async def _float_for_int(_s: str, _u: str) -> str:
        return json.dumps({"proposals": [{"step_id": "search", "params": {"num_shift": 1.0}}]})

    hook_float = ModelProposerHook(invoker=_float_for_int)
    assert await hook_float({"cycle": 1}, axes, 2) == ()

    async def _dup_inc(_s: str, _u: str) -> str:
        return json.dumps({"proposals": [{"step_id": "search", "params": {"num_shift": 1}}]})

    state = WorldState("r-dup", "param_tuning")
    from topdown_agent.runtime.search_harness import TrialNode, TuneParamsAction

    state.add_trial(TrialNode(
        "base_0", None, "param_tuning", 0, "selection",
        TuneParamsAction("search", {}), {"search": {"num_shift": 1, "mass_error_tolerance": 15.0}},
        {"primary": 5.0}, {},
    ))
    state.set_incumbent("base_0")
    hybrid_dup = HybridProposerPolicy(
        hook=ModelProposerHook(invoker=_dup_inc), fallback=DeterministicCoordinatePolicy(),
    )
    deduped = await hybrid_dup.propose(state, axes, phase="param_tuning", cycle=1, max_candidates=2)
    assert deduped and all(a.params != {"num_shift": 1} for a in deduped)

    async def _always_fail(_s: str, _u: str) -> str:
        raise RuntimeError("llm down")

    adapter = RegistryToolAdapter()
    pipe = build_declarative_pipeline(adapter, inputs=("/d/sample_ms2.msalign", "/d/db.fasta"))
    out_dir = tmp_path / "deg"
    out_dir.mkdir()
    from topdown_agent.runtime.search_harness.runner_bridge import _attach_llm_proposer

    prog = _attach_llm_proposer(ParamTuningProgram(require_paired_stats=False), ModelProposerHook(invoker=_always_fail))
    harness = SearchHarness(
        adapter=adapter,
        executor=DeclarativePipelineExecutor(adapter=adapter, step_executor=_TsvOnlyExecutor()),
    )
    req = SearchRequest(
        run_id="r-deg",
        program_name="param_tuning",
        pipeline=pipe,
        inputs=("/d/sample_ms2.msalign", "/d/db.fasta"),
        output_root=str(out_dir),
        budget=BudgetSpec(max_cycles=5, max_concurrency=1),
        primary_metric="proteoform_pass_count",
        secondary_metric="named_ptm_count",
        metadata={"validation": "none", "disable_heldout": True},
    )
    rep = await harness.run(req, prog)
    assert rep.stop_reason is StopReason.DEGRADED_LIMIT
    assert rep.degraded_cycles == 3


@pytest.mark.asyncio
async def test_item8_resume_additional_cycles_finish_signal_and_http_409(tmp_path: Path) -> None:
    """Item 8: resume runs additional cycles, finish triggers heldout, and HTTP 409 conflict is handled."""
    ws = tmp_path / "ws"
    ws.mkdir()
    fasta = ws / "db.fasta"
    fasta.write_text(">P10001\nMAKDEF\n", encoding="utf-8")
    ms = ws / "sample_ms2.msalign"
    _write_msalign(ms, 8)
    out_dir = ws / ".msryzen" / "runs" / "r-res"
    out_dir.mkdir(parents=True)

    js = await make_job_store(tmp_path)
    await seed_thread(js, "t-res", ws)
    store = ExperimentalistStore(js)
    try:
        with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
            cfg = RunConfig.from_dict({
                "run_id": "r-res",
                "thread_id": "t-res",
                "dataset_path": str(ms),
                "fasta_path": str(fasta),
                "program_name": "param_tuning",
                "proposer": "classic",
                "validation": "none",
                "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 5.0},
            })
        rep1 = await run_harness_cli(cfg, store, out_dir, anchor=ws, max_cycles=1, step_executor=_TsvOnlyExecutor())
        assert rep1.cycles_completed == 1
        await store.update_run_state("r-res", "CREATED", expected_state="COMPLETED", clear_finished_at=True)
        rep2 = await run_harness_cli(cfg, store, out_dir, anchor=ws, max_cycles=2, step_executor=_TsvOnlyExecutor())
        assert rep2.cycles_completed == 3

        steering.request_finish(out_dir)
        obs = StoreHarnessObserver(store, "r-res", out_dir, anchor=ws)
        await obs.refresh_control_state()
        assert obs.should_finish() is True

        class _ConflictRemoteStore:
            async def get_run(self, _rid: str) -> dict[str, Any]:
                return {"state": "RUNNING"}

            async def update_run_state(self, *_a: Any, **_kw: Any) -> None:
                raise RemoteStoreError("update_run_state: HTTP 409 conflict")

        await _transition_terminal_state(
            _ConflictRemoteStore(), "r-res", StopReason.CONVERGED, out_dir / "results.json",
        )
    finally:
        await js.close()


@pytest.mark.asyncio
async def test_item9_start_autosearch_variant_table_confined_without_polluting_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Item 9: variant_table_path outside workspace or via escaping symlink is refused with 0 DB roots added."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    fasta = ws / "db.fasta"
    fasta.write_text(">P1\nMAKDEF\n", encoding="utf-8")
    ms = ws / "sample_ms2.msalign"
    _write_msalign(ms, 2)
    outside = tmp_path / "secret.vcf"
    outside.write_text("##fileformat=VCFv4.2\n", encoding="utf-8")
    sym_escape = ws / "escape_link.vcf"
    sym_escape.symlink_to(outside)

    js = await make_job_store(tmp_path)
    await seed_thread(js, "t-i9", ws)
    spawned: list[Any] = []
    monkeypatch.setattr(ab, "_spawn_runner", lambda **kw: spawned.append(kw))
    try:
        class _Svc:
            def list_tools(self) -> list[str]:
                return []

        jm = JobManager(service=_Svc(), workspace_root=ws, store=js, lineage_store=LineageStore())
        adapter = AgentAdapter(jm, _Svc(), ws)
        start_tool = {t.name: t for t in build_sweep_tools(adapter)}["start_autosearch"]
        cfg = {"configurable": {"thread_id": "t-i9"}}

        with sqlite3.connect(js._db_path) as cx:
            roots_before = cx.execute("SELECT abs_path FROM roots ORDER BY abs_path").fetchall()

        for bad_path in (str(outside), str(sym_escape)):
            res = json.loads(
                await start_tool.ainvoke(
                    {
                        "dataset_path": str(ms),
                        "fasta_path": str(fasta),
                        "program": "sav_mutation",
                        "variant_table_path": bad_path,
                    },
                    cfg,
                )
            )
            assert res["ok"] is False
            assert res["field"] == "variant_table_path"

        with sqlite3.connect(js._db_path) as cx:
            roots_after = cx.execute("SELECT abs_path FROM roots ORDER BY abs_path").fetchall()
        assert roots_after == roots_before
        assert spawned == []
    finally:
        await js.close()


@pytest.mark.asyncio
async def test_item10_hardening_pipeline_fixed_params_resume_preflight_and_sha256_symlink(tmp_path: Path) -> None:
    """Item 10: rejects unsafe pipeline/fixed_params/resume mismatch, preflights before spawn, and blocks symlinks."""
    ws = tmp_path / "ws"
    ws.mkdir()
    fasta = ws / "db.fasta"
    fasta.write_text(">P1\nMAKDEF\n", encoding="utf-8")
    ms = ws / "sample_ms2.msalign"
    _write_msalign(ms, 2)
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    sym = ws / "sym.txt"
    sym.symlink_to(outside)

    assert _sha256_file_prefix(sym, anchor=ws) is None

    base = {
        "dataset_path": str(ms),
        "fasta_path": str(fasta),
        "program_name": "param_tuning",
        "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 5.0},
    }
    with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
        with pytest.raises(ValueError):
            RunConfig.from_dict({
                **base,
                "pipeline": {
                    "pipeline_id": "bad_hatch",
                    "steps": [{"step_id": "search", "required_families": ["top-down", "search-engine"],
                               "base_params": {"extra_cmdline": "--bad"}}],
                },
            })
        with pytest.raises(ValueError):
            RunConfig.from_dict({
                **base,
                "pipeline": {
                    "pipeline_id": "bad_fdr",
                    "steps": [{"step_id": "search", "required_families": ["top-down", "search-engine"],
                               "base_params": {"decoy": False}}],
                },
            })
        with pytest.raises(ValueError):
            RunConfig.from_dict({**base, "fixed_params": {"search": {"decoy": False}}})

        cfg = RunConfig.from_dict(base)
        stored = cfg.to_serializable_dict()
        stored["harness"] = "v1"
        with pytest.raises(ValueError, match="harness"):
            verify_resume_config_json(cfg, stored)

    js = await make_job_store(tmp_path)
    await seed_thread(js, "t-pre", ws)
    store = ExperimentalistStore(js)
    try:
        sm = ab.SweepManager(store, Path(js._db_path), ws / ".msryzen" / "runs")
        with pytest.raises(ValueError, match="preflight"):
            await sm.start_run(
                dataset_path=str(ms),
                fasta_path=str(fasta),
                goal=None,
                max_cpu_hours=1.0,
                max_wall_clock_hours=1.0,
                thread_id="t-pre",
                outputs_root=ws / ".msryzen" / "runs",
                program_name="sav_mutation",
                pipeline={
                    "pipeline_id": "deconv_only",
                    "steps": [{"step_id": "deconv", "required_families": ["top-down", "deconvolution"]}],
                },
            )
    finally:
        await js.close()
