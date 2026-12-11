"""Red tests for Track A & Track B review findings on custom pipelines, templates, and phases."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from tests.api.conftest import api_client  # noqa: F401 - pytest fixture
from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools.sweep import build_sweep_tools
from topdown_agent.api import deps as _deps
from topdown_agent.cli._v2_args import load_start_config_with_v2_overrides
from topdown_agent.runtime.experimentalist import agent_bridge as ab
from topdown_agent.runtime.experimentalist.config import RunConfig, input_read_scope
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.search_harness import (
    PipelineSpec,
    PipelineStepSpec,
    SearchRequest,
    default_registry,
)
from topdown_agent.runtime.search_harness._engine_helpers import _select_heldout_phase
from topdown_agent.runtime.search_harness.custom_phases import (
    build_custom_phases_program,
    parse_custom_phases,
)
from topdown_agent.runtime.search_harness.programs.sav_mutation import SavMutationProgram
from topdown_agent.runtime.search_harness.protocols import StepExecutionOutcome, StepExecutionRequest
from topdown_agent.runtime.search_harness.runner_bridge import run_harness_cli
from topdown_agent.runtime.search_harness.tool_adapter import _EXEC_PARAM_SUFFIXES
from topdown_agent.service import beneath_io, toolsandbox_host


def _seed_ws(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    fasta = ws / "db.fasta"
    fasta.write_text(">P10001\nMAKDEFGHIKLMNPQRSTVWY\n", encoding="utf-8")
    ms = ws / "sample_ms2.msalign"
    ms.write_text(
        "BEGIN IONS\nID=1\nSPECTRUM_ID=1\nPRECURSOR_FEATURE_ID=1\n"
        "PRECURSOR_MASS=10000.0\nPRECURSOR_CHARGE=10\n100.0\t10.0\nEND IONS\n",
        encoding="utf-8",
    )
    cfg = ws / "config.yaml"
    cfg.write_text(
        yaml.safe_dump({
            "run_id": "rev-test-run", "thread_id": "t-rev", "dataset_path": str(ms),
            "fasta_path": str(fasta), "validation": "none", "proposer": "classic",
            "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 5.0},
        }),
        encoding="utf-8",
    )
    return ws, ms, fasta, cfg


def _toppic_tsv(n_ptm: int, *, include_trunc: bool = True) -> str:
    header = (
        "Spectrum-level cutoff type:\tFDR\nSpectrum-level cutoff value:\t0.01\n"
        "Proteoform-level cutoff type:\tFDR\nProteoform-level cutoff value:\t0.01\n"
        "Data file name\tPrsm ID\tSpectrum ID\tScan(s)\tProteoform\tProtein accession\t"
        "First residue\tLast residue\tPrevious amino acid\tNext amino acid\tProteoform type\t"
        "#unexpected modifications\t#variable PTMs\t# Matched fragments\tMIScore\tE-value\tQ-value\n"
    )
    rows: list[str] = []
    for i in range(1, n_ptm + 1):
        rows.append(
            f"s.msalign\t{i}\t{i}\t{i}\tM.(A)[Acetyl]KDEFGHIK.L\tP10001\t1\t10\t-\tL\tPREFIX\t"
            "0\t1\t18\t0.95\t1e-12\t0.001\n"
        )
    if include_trunc:
        for j in range(1, 5):
            idx = n_ptm + j
            rows.append(
                f"s.msalign\t{idx}\t{idx}\t{idx}\tK.DEFGHIKLMN.P\tP10001\t3\t12\tK\tP\tINTERNAL\t"
                "0\t0\t16\t0.85\t1e-10\t0.001\n"
            )
    return header + "".join(rows)


@pytest.mark.timeout(5)
def test_track_b_p1_cli_loader_blocks_relative_escape_symlink_fifo_and_oversized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Track B P1 #1 & #2: CLI --pipeline/--phases loader blocks traversal, CWD, outside, symlink, FIFO, >1 MiB."""
    ws, _ms, _fasta, cfg = _seed_ws(tmp_path)
    outside = tmp_path / "outside_pipe.json"
    valid_pipe = json.dumps({"pipeline_id": "p", "steps": [{"step_id": "search", "tool_name": "toppic"}]})
    outside.write_text(valid_pipe, encoding="utf-8")

    in_ws_pipe = ws / "ok.json"
    in_ws_pipe.write_text(valid_pipe, encoding="utf-8")
    sym_file = ws / "sym_pipe.json"
    sym_file.symlink_to(outside)
    sym_dir = ws / "sym_dir"
    sym_dir.symlink_to(tmp_path)
    fifo_path = ws / "pipe.fifo"
    os.mkfifo(fifo_path)
    big_file = ws / "big_pipe.json"
    big_file.write_text("{" + (" " * (1024 * 1024 + 64)) + "}", encoding="utf-8")

    monkeypatch.chdir(ws)
    bad_inputs = [
        "../outside_pipe.json",
        "ok.json",
        str(outside),
        str(sym_file),
        str(sym_dir / "outside_pipe.json"),
        str(fifo_path),
        str(big_file),
    ]
    with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
        for bad in bad_inputs:
            ns = argparse.Namespace(config=cfg, program=None, pipeline=bad, template=None, phases=None)
            with pytest.raises((ValueError, beneath_io.BeneathPathError, OSError)):
                load_start_config_with_v2_overrides(ns, (ws,))


def test_track_b_p1_nonexistent_outside_paths_rejected_in_config_and_rest(
    api_client: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811 - pytest fixture
) -> None:
    """Track B P1 #3: non-existent out-of-workspace paths fail closed in RunConfig and POST /autosearch."""
    ws, ms, fasta, _cfg = _seed_ws(tmp_path)
    nonexist_mzml = "/var/tmp/nonexistent_outside_trackb.mzML"
    nonexist_log = "/var/tmp/nonexistent_outside_trackb.log"
    cases = [
        {"pipeline": {"pipeline_id": "p1", "steps": [
            {"step_id": "s1", "tool_name": "toppic", "static_inputs": [nonexist_mzml]},
        ]}},
        {"pipeline": {"pipeline_id": "p2", "steps": [
            {"step_id": "s1", "tool_name": "flashdeconv", "base_params": {"log_file": nonexist_log}},
        ]}},
        {"pipeline": {"pipeline_id": "p3", "steps": [
            {"step_id": "s1", "tool_name": "flashdeconv"},
        ]}, "fixed_params": {"s1": {"log_file": nonexist_log}}},
    ]
    with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
        for extra in cases:
            with pytest.raises(ValueError):
                RunConfig.from_dict({
                    "run_id": "r-nonexist", "dataset_path": str(ms), "fasta_path": str(fasta),
                    "validation": "none",
                    "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 5.0},
                    **extra,
                })

    _deps.clear_sweep_manager()
    from topdown_agent.api.deps import get_thread_store
    from topdown_agent.config import settings

    rest_ws = Path(settings.studio_workspace() or str(ws))
    api_client.get("/autosearch")
    api_client.portal.call(seed_thread, get_thread_store(), "t-nonexist-rest", rest_ws)
    r_fasta = rest_ws / "db.fasta"
    r_fasta.write_text(">P10001\nMAKDEF\n", encoding="utf-8")
    r_ms = rest_ws / "sample_ms2.msalign"
    r_ms.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    spawned: list[Any] = []

    async def _no_spawn(**kw: Any) -> int:
        spawned.append(kw)
        return 1

    monkeypatch.setattr(ab, "_spawn_runner", _no_spawn)
    for extra in cases:
        res = api_client.post("/autosearch", json={
            "dataset_path": str(r_ms), "fasta_path": str(r_fasta), "validation": "none",
            "thread_id": "t-nonexist-rest", **extra,
        })
        assert res.status_code in (400, 422), (extra, res.status_code, res.text)
    assert spawned == []
    _deps.clear_sweep_manager()


@pytest.mark.asyncio
async def test_track_a_p1_single_phase_custom_param_tuning_maps_secondary_and_elites(tmp_path: Path) -> None:
    """Track A P1 #1: single-phase custom param_tuning maps secondary_metric and elite_dimensions to real metrics."""
    ws, ms, fasta, _cfg = _seed_ws(tmp_path)
    pipe = PipelineSpec("p_single", (PipelineStepSpec(step_id="search", tool_name="toppic"),))
    prog = build_custom_phases_program(
        [{"phase_id": "t1", "program_name": "param_tuning", "objective": "annotation"}],
        registry=default_registry(),
    )
    req = SearchRequest(
        run_id="r-dims", program_name="custom_phases", pipeline=pipe,
        inputs=(str(ms), str(fasta)), output_root=str(ws),
        objective="annotation", primary_metric="proteoform_pass_count", secondary_metric="secondary",
    )
    dims = prog.elite_dimensions(req)
    assert dims.get("annotation") == "named_ptm_count", dims

    class _AnnotationGainExec:
        async def execute_step(self, request: StepExecutionRequest) -> StepExecutionOutcome:
            request.work_dir.mkdir(parents=True, exist_ok=True)
            out_name = "sample_toppic_proteoform_single.tsv"
            tol = float(request.params.get("mass_error_tolerance") or 15.0)
            n_ptm = 14 if tol != 15.0 else 4
            (request.work_dir / out_name).write_text(_toppic_tsv(n_ptm, include_trunc=False), encoding="utf-8")
            return StepExecutionOutcome(request.step_id, request.tool_name, "ok", (out_name,), elapsed_s=0.01)

    out_dir = ws / ".msryzen" / "runs" / "single-pt-ann"
    out_dir.mkdir(parents=True)
    js = await make_job_store(tmp_path)
    await seed_thread(js, "t-single-ann", ws)
    try:
        with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
            cfg = RunConfig.from_dict({
                "run_id": "single-pt-ann", "thread_id": "t-single-ann", "dataset_path": str(ms),
                "fasta_path": str(fasta), "validation": "none", "proposer": "classic",
                "phases": [{"phase_id": "t1", "program_name": "param_tuning", "objective": "annotation"}],
                "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 5.0},
            })
        report = await run_harness_cli(
            cfg, ExperimentalistStore(js), out_dir, anchor=ws, max_cycles=1, step_executor=_AnnotationGainExec(),
        )
        assert report.incumbent_trial_id is not None and not report.incumbent_trial_id.startswith("base_")
    finally:
        await js.close()


@pytest.mark.asyncio
async def test_track_a_p1_observer_continuity_trunc_to_param_and_sav_to_ic_and_heldout_guard(
    tmp_path: Path,
) -> None:
    """Track A P1 #2: observer continuity covers trunc->param_tuning, sav->ic param_tuning, and heldout SAV guard."""
    ws, ms, fasta, _cfg = _seed_ws(tmp_path)
    reg = default_registry()

    # 1. [truncation_profiling -> param_tuning(annotation)]: Phase 0 mounts PtmEvidenceParser.
    prog_tp = build_custom_phases_program(
        [
            {"phase_id": "trunc0", "program_name": "truncation_profiling", "budget_weight": 0.5},
            {"phase_id": "tune1", "program_name": "param_tuning", "budget_weight": 0.5, "objective": "annotation"},
        ],
        registry=reg,
    )
    p0_pf_types = {type(p).__name__ for p in prog_tp.phases[0][1].extra_parsers().get("proteoform_table", ())}
    assert "PtmEvidenceParser" in p0_pf_types and "TruncationEvidenceParser" in p0_pf_types

    # 2. [sav_mutation -> param_tuning]: Phase 0 mounts IcEvidenceParser on ic_identification_tables.
    prog_si = build_custom_phases_program(
        [
            {"phase_id": "sav0", "program_name": "sav_mutation", "budget_weight": 0.5},
            {"phase_id": "tune1", "program_name": "param_tuning", "budget_weight": 0.5},
        ],
        registry=reg,
    )
    p0_ic_types = {type(p).__name__ for p in prog_si.phases[0][1].extra_parsers().get("ic_identification_tables", ())}
    assert "IcEvidenceParser" in p0_ic_types and "SavDisambiguationParser" in p0_ic_types

    # 3. Heldout guard: when variant_fasta_active=True and inc_phase is tune1, select sav_mutation judge!
    pipe = PipelineSpec("p_sav", (PipelineStepSpec(step_id="search", tool_name="toppic"),))
    req = SearchRequest(
        run_id="r-guard", program_name="custom_phases", pipeline=pipe,
        inputs=(str(ms), str(fasta)), output_root=str(ws), objective="balanced",
    )
    held_prog, held_req = _select_heldout_phase(prog_si, "tune1", req, variant_fasta_active=True)
    assert isinstance(getattr(held_prog, "_inner", held_prog), SavMutationProgram)
    assert held_req.objective == "sav_disambiguation"

    # 4. E2E [truncation_profiling -> param_tuning(annotation)] adopts annotation gain in Phase 1.
    class _TruncThenAnnExec:
        async def execute_step(self, request: StepExecutionRequest) -> StepExecutionOutcome:
            request.work_dir.mkdir(parents=True, exist_ok=True)
            out_name = "sample_toppic_proteoform_single.tsv"
            tol = float(request.params.get("mass_error_tolerance") or 15.0)
            n_ptm = 14 if tol != 15.0 else 4
            (request.work_dir / out_name).write_text(_toppic_tsv(n_ptm, include_trunc=True), encoding="utf-8")
            return StepExecutionOutcome(request.step_id, request.tool_name, "ok", (out_name,), elapsed_s=0.01)

    out_dir = ws / ".msryzen" / "runs" / "trunc-to-ann"
    out_dir.mkdir(parents=True)
    js = await make_job_store(tmp_path)
    await seed_thread(js, "t-trunc-ann", ws)
    try:
        with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
            cfg = RunConfig.from_dict({
                "run_id": "trunc-to-ann", "thread_id": "t-trunc-ann", "dataset_path": str(ms),
                "fasta_path": str(fasta), "validation": "none", "proposer": "classic",
                "phases": [
                    {"phase_id": "trunc0", "program_name": "truncation_profiling", "budget_weight": 0.5},
                    {"phase_id": "tune1", "program_name": "param_tuning", "budget_weight": 0.5,
                     "objective": "annotation"},
                ],
                "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 5.0},
            })
        report = await run_harness_cli(
            cfg, ExperimentalistStore(js), out_dir, anchor=ws, max_cycles=2, step_executor=_TruncThenAnnExec(),
        )
        assert report.incumbent_trial_id is not None and not report.incumbent_trial_id.startswith("base_")
    finally:
        await js.close()


@pytest.mark.asyncio
async def test_p2_cleanups_blank_program_caps_objective_and_exec_suffixes(
    api_client: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811 - pytest fixture
) -> None:
    """P2 cleanups: blank program fails closed, blank required_capabilities rejected, tool validates objective."""
    for suffix in ("_binary", "binary_path", "launcher_path"):
        assert suffix in _EXEC_PARAM_SUFFIXES

    with pytest.raises(ValueError, match="required_capabilities"):
        parse_custom_phases([{"phase_id": "p1", "program_name": "param_tuning", "required_capabilities": ["  "]}])

    _deps.clear_sweep_manager()
    from topdown_agent.api.deps import get_thread_store
    from topdown_agent.config import settings

    ws = Path(settings.studio_workspace() or str(tmp_path / "ws_p2"))
    ws.mkdir(parents=True, exist_ok=True)
    api_client.get("/autosearch")
    api_client.portal.call(seed_thread, get_thread_store(), "t-p2", ws)
    fasta = ws / "db.fasta"
    fasta.write_text(">P10001\nMAKDEF\n", encoding="utf-8")
    ms = ws / "sample_ms2.msalign"
    ms.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    res_blank = api_client.post("/autosearch", json={
        "dataset_path": str(ms), "fasta_path": str(fasta), "program": "   ", "thread_id": "t-p2",
    })
    assert res_blank.status_code in (400, 422), (res_blank.status_code, res_blank.text)
    _deps.clear_sweep_manager()

    # Tool-level early objective validation with stubbed SweepManager.
    js = await make_job_store(tmp_path)
    await seed_thread(js, "t-p2-tool", ws)
    try:
        class _DummySvc:
            def list_tools(self) -> list[str]:
                return []

            def locate(self, _spec: Any) -> tuple[str, str | None]:
                return "/bin/true", None

        class _FakeSM:
            async def start_run(self, **kw: Any) -> Any:
                out = Path(kw["outputs_root"]) / "fake"
                return SimpleNamespace(run_id="fake", pid=1, outputs_dir=out, log_path=out / "runner.log")

        monkeypatch.setattr(ab, "SweepManager", lambda *_a, **_k: _FakeSM())
        jm = JobManager(service=_DummySvc(), workspace_root=ws, store=js, lineage_store=LineageStore())
        adapter = AgentAdapter(jm, _DummySvc(), ws)
        start_tool = next(t for t in build_sweep_tools(adapter) if t.name == "start_autosearch")
        bad_obj = json.loads(await start_tool.ainvoke({
            "dataset_path": str(ms), "fasta_path": str(fasta),
            "program": "param_tuning", "objective": "sav_disambiguation",
        }, {"configurable": {"thread_id": "t-p2-tool"}}))
        assert bad_obj["ok"] is False and bad_obj["error_code"] == "INVALID_ARGUMENT"
    finally:
        await js.close()
