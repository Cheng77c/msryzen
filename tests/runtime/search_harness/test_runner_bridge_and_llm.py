"""Tests for live LLM proposer, StoreHarnessObserver, declarative pipeline builder, and CLI runner bridge."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.experimentalist import steering
from topdown_agent.runtime.experimentalist.config import RunConfig, input_read_scope
from topdown_agent.runtime.experimentalist.remote_store import RUNNER_OPS
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.search_harness import (
    EvidenceRecord,
    PipelineSpec,
    PipelineStepSpec,
    ProgramMetadata,
    RegistryToolAdapter,
    SearchAxis,
    TuneParamsAction,
    WorldState,
    default_registry,
)
from topdown_agent.runtime.search_harness.llm_proposer import (
    HybridProposerPolicy,
    ModelProposerHook,
    build_llm_proposer,
)
from topdown_agent.runtime.search_harness.programs.param_tuning import DeterministicCoordinatePolicy
from topdown_agent.runtime.search_harness.protocols import StepExecutionOutcome, StepExecutionRequest
from topdown_agent.runtime.search_harness.runner_bridge import (
    StoreHarnessObserver,
    build_declarative_pipeline,
    run_harness_cli,
)
from topdown_agent.service import toolsandbox_host

REPO_ROOT = Path(__file__).resolve().parents[3]


def _sample_axes() -> tuple[SearchAxis, ...]:
    return (
        SearchAxis(
            step_id="search",
            name="mass_error_tolerance",
            value_type="float",
            default=15.0,
            min_value=1.0,
            max_value=50.0,
            description="Mass tolerance in ppm",
        ),
        SearchAxis(
            step_id="search",
            name="num_shift",
            value_type="int",
            default=1,
            min_value=0,
            max_value=2,
            enum_values=(0, 1, 2),
            description="Unexpected shifts",
        ),
        SearchAxis(
            step_id="search",
            name="decoy",
            value_type="bool",
            default=True,
            locked=True,
            description="Locked target-decoy flag",
        ),
    )


def _write_proteoform_tsv(path: Path, rows: list[tuple[str, str, str, str, str, str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "Data file name\tPrsm ID\tSpectrum ID\tProteoform\tProtein accession\t"
        "First residue\tLast residue\t#unexpected modifications\t"
        "MIScore\tProteoform E-value\tQ-value\n"
    )
    lines = [header]
    for idx, (pid, acc, seq, start, end, shifts, miscore) in enumerate(rows, start=1):
        lines.append(
            f"sample.msalign\t{pid}\t{idx}\t{seq}\t{acc}\t{start}\t{end}\t{shifts}\t{miscore}\t1e-12\t0.001\n"
        )
    path.write_text("".join(lines), encoding="utf-8")


class _ProteoformFakeExecutor:
    """Writes realistic proteoform TSV artifacts to exercise PTM, truncation, and SAV parsers."""

    def __init__(self) -> None:
        self.calls: list[StepExecutionRequest] = []

    async def execute_step(self, request: StepExecutionRequest) -> StepExecutionOutcome:
        self.calls.append(request)
        request.work_dir.mkdir(parents=True, exist_ok=True)
        out_name = "sample_toppic_proteoform.tsv"
        out_path = request.work_dir / out_name
        has_mod_table = bool(request.params.get("variable_ptm_file_name") or request.params.get("mod_file_name"))
        if has_mod_table:
            rows = [
                ("1", "P10001", "M.(A)[Acetyl]KDEFGHIK.L", "1", "10", "0", "0.92"),
                ("2", "P10001", "M.(A)[Acetyl]KDEFGHIK.L", "1", "10", "0", "0.88"),
                ("3", "P10002", "K.LMNPQ(S)[Phospho]RST.V", "3", "11", "0", "0.95"),
                ("4", "P10002", "K.LMNPQ(S)[Phospho]RST.V", "3", "11", "0", "0.91"),
                ("5", "P10003", "M.ACDEFGHIK.L", "1", "9", "0", "-"),
            ]
            metrics = {
                "proteoform_pass_count": 10.0,
                "named_ptm_count": 4.0,
                "localized_ptm_count": 4.0,
                "primary": 10.0,
                "secondary": 4.0,
            }
            pkeys = {
                "proteoform_pass_count": tuple(f"pfm_{i}" for i in range(10)),
                "named_ptm_count": ("ptm_1", "ptm_2", "ptm_3", "ptm_4"),
                "localized_ptm_count": ("ptm_1", "ptm_2", "ptm_3", "ptm_4"),
                "primary": tuple(f"pfm_{i}" for i in range(10)),
                "secondary": ("ptm_1", "ptm_2", "ptm_3", "ptm_4"),
            }
        else:
            tol = float(request.params.get("mass_error_tolerance") or 15.0)
            bonus = 4 if tol < 15.0 else 0
            rows = [
                ("1", "P10001", "M.(A)[42.0106]KDEFGHIK.L", "1", "10", "1", "-"),
                ("2", "P10001", "M.(A)[42.0110]KDEFGHIK.L", "1", "10", "1", "-"),
                ("3", "P10002", "K.LMNPQ(S)[79.9663]RST.V", "3", "11", "1", "-"),
                ("4", "P10002", "K.LMNPQ(S)[79.9660]RST.V", "3", "11", "1", "-"),
            ]
            count = 5 + bonus
            metrics = {
                "proteoform_pass_count": float(count),
                "named_ptm_count": 0.0,
                "localized_ptm_count": 0.0,
                "primary": float(count),
                "secondary": 0.0,
            }
            pkeys = {
                "proteoform_pass_count": tuple(f"pfm_{i}" for i in range(count)),
                "named_ptm_count": (),
                "localized_ptm_count": (),
                "primary": tuple(f"pfm_{i}" for i in range(count)),
                "secondary": (),
            }
        _write_proteoform_tsv(out_path, rows)
        ev = (
            EvidenceRecord(
                evidence_id="pending:ptm_shift_cluster:42.01",
                kind="ptm_shift_cluster",
                source_trial_id="pending",
                payload={
                    "center_mass_da": 42.0108,
                    "support": 3,
                    "candidate_residues": ["K", "A"],
                    "catalog_matches": ["Acetyl"],
                },
                confidence=0.95,
                artifact_rel=out_name,
            ),
        )
        return StepExecutionOutcome(
            step_id=request.step_id,
            tool_name=request.tool_name,
            status="ok",
            output_files=(out_name,),
            metrics=metrics,
            paired_keys=pkeys,
            evidence=ev,
            elapsed_s=0.02,
        )


def test_clean_subprocess_cold_start_stays_fast_with_no_heavy_sdks() -> None:
    """Importing search_harness including llm_proposer and runner_bridge must load zero heavy SDKs."""
    code = (
        "import sys, time; t=time.perf_counter(); "
        "import topdown_agent.runtime.search_harness; "
        "import topdown_agent.runtime.search_harness.llm_proposer; "
        "import topdown_agent.runtime.search_harness.runner_bridge; "
        "mods=['langchain_anthropic','langchain_openai','langchain_google_genai',"
        "'langchain_deepseek','anthropic','openai','google.genai','httpx']; "
        "heavy=[m for m in mods if m in sys.modules]; "
        "print(f'{time.perf_counter()-t:.4f}|{heavy}')"
    )
    env = {
        "PATH": os.environ.get("PATH", "/opt/mamba/bin:/usr/bin:/bin"),
        "HOME": str(REPO_ROOT),
        "PYTHONPATH": str(REPO_ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    elapsed_str, heavy_str = proc.stdout.strip().split("|", 1)
    assert heavy_str == "[]", f"unexpected heavy modules loaded: {heavy_str}"
    assert float(elapsed_str) < 1.5, f"cold start exceeded 1.5s: {elapsed_str}s"


@pytest.mark.asyncio
async def test_model_proposer_parses_valid_json_and_rejects_locked_or_invalid_params() -> None:
    """ModelProposerHook accepts valid unlocked actions and fail-closes unknown/locked/out-of-bounds params."""
    meta = ProgramMetadata(name="param_tuning", title="Param Tuning", description="Tune params")
    payload = {
        "proposals": [
            {"step_id": "search", "params": {"mass_error_tolerance": 10.0}, "rationale": "tighten ppm"},
            {"step_id": "search", "params": {"decoy": False}, "rationale": "attempt locked param"},
            {"step_id": "unknown_step", "params": {"num_shift": 2}, "rationale": "bad step"},
            {"step_id": "search", "params": {"mass_error_tolerance": 999.0}, "rationale": "out of range"},
            {"step_id": "search", "params": {"unknown_param": 1}, "rationale": "unknown param"},
        ]
    }

    async def _fake_invoke(_sys: str, _usr: str) -> str:
        return f"```json\n{json.dumps(payload)}\n```"

    hook = build_llm_proposer(program_metadata=meta, invoker=_fake_invoke)
    actions = await hook({"cycle": 1}, _sample_axes(), 4)
    assert len(actions) == 1
    assert isinstance(actions[0], TuneParamsAction)
    assert actions[0].step_id == "search"
    assert actions[0].params == {"mass_error_tolerance": 10.0}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["exception", "malformed_json", "only_locked"])
async def test_model_proposer_isolates_faults_and_hybrid_falls_back(mode: str) -> None:
    """Model failures, non-JSON output, or locked-only edits degrade to () and fall back to deterministic policy."""
    async def _faulty(_sys: str, _usr: str) -> str:
        if mode == "exception":
            raise RuntimeError("provider timeout")
        if mode == "malformed_json":
            return "not valid json {{"
        return json.dumps({"proposals": [{"step_id": "search", "params": {"decoy": False}}]})

    hook = ModelProposerHook(invoker=_faulty)
    axes = _sample_axes()
    assert await hook({"cycle": 1}, axes, 2) == ()

    state = WorldState(run_id="r-fallback", program_name="param_tuning")
    hybrid = HybridProposerPolicy(hook=hook, fallback=DeterministicCoordinatePolicy())
    fallback_actions = await hybrid.propose(state, axes, phase="param_tuning", cycle=1, max_candidates=2)
    assert len(fallback_actions) >= 1
    assert all(isinstance(a, TuneParamsAction) for a in fallback_actions)


def test_build_declarative_pipeline_derives_from_extensions_and_explicit_specs() -> None:
    """build_declarative_pipeline derives pipelines declaratively for .msalign/.mzML/.pbf and fails closed."""
    adapter = RegistryToolAdapter()

    msalign_pipe = build_declarative_pipeline(adapter, inputs=("/data/sample_ms2.msalign", "/data/db.fasta"))
    assert len(msalign_pipe.steps) == 1
    adapter.validate_pipeline(msalign_pipe)

    mzml_pipe = build_declarative_pipeline(adapter, inputs=("/data/sample.mzML", "/data/db.fasta"))
    assert len(mzml_pipe.steps) == 2
    assert mzml_pipe.steps[1].input_from == (mzml_pipe.steps[0].step_id,)
    adapter.validate_pipeline(mzml_pipe)

    pbf_pipe = build_declarative_pipeline(adapter, inputs=("/data/sample.pbf", "/data/db.fasta"))
    assert len(pbf_pipe.steps) == 2
    assert pbf_pipe.steps[1].input_from == (pbf_pipe.steps[0].step_id,)
    adapter.validate_pipeline(pbf_pipe)

    explicit = PipelineSpec(
        pipeline_id="custom_explicit",
        steps=(PipelineStepSpec(step_id="search", required_families=("top-down", "search-engine")),),
    )
    built_explicit = build_declarative_pipeline(
        adapter, inputs=("/data/sample_ms2.msalign", "/data/db.fasta"), explicit_pipeline=explicit.to_dict(),
    )
    assert built_explicit.pipeline_id == "custom_explicit"

    with pytest.raises(ValueError):
        build_declarative_pipeline(adapter, inputs=("/data/unsupported.xyz", "/data/db.fasta"))


@pytest.mark.asyncio
async def test_store_harness_observer_enforces_runner_ops_and_control_signals(tmp_path: Path) -> None:
    """StoreHarnessObserver only calls RUNNER_OPS and reflects PAUSED/ABORTED + steering.jsonl."""
    calls: list[str] = []
    state_box = {"state": "RUNNING"}

    class _StrictRunnerStore:
        def __getattr__(self, name: str) -> Any:
            if name not in RUNNER_OPS:
                raise AssertionError(f"forbidden store op outside RUNNER_OPS: {name}")

            async def _fn(*args: Any, **kwargs: Any) -> Any:
                calls.append(name)
                if name == "get_run":
                    return {"run_id": args[0], "state": state_box["state"]}
                if name == "get_cycles":
                    return []
                return None

            return _fn

    out_dir = tmp_path / "run_obs"
    out_dir.mkdir()
    obs = StoreHarnessObserver(_StrictRunnerStore(), "run_obs", out_dir, anchor=tmp_path)
    steering.inject_steering(out_dir, "tighten precursor tolerance")
    await obs.refresh_control_state()
    assert obs.drain_steering() == ("tighten precursor tolerance",)
    assert obs.drain_steering() == ()
    assert not obs.should_pause()
    assert not obs.should_abort()

    await obs.on_event("cycle_completed", {"phase": "param_tuning", "cycle": 1, "best_metric": 12.0})
    assert "insert_cycle" in calls
    assert "insert_stage_output" in calls
    assert "finish_cycle" in calls
    assert "touch_heartbeat" in calls
    assert set(calls).issubset(RUNNER_OPS)

    state_box["state"] = "PAUSED"
    await obs.refresh_control_state()
    assert obs.should_pause()

    state_box["state"] = "ABORTED"
    await obs.refresh_control_state()
    assert obs.should_abort()


def test_run_config_validates_program_objective_and_confined_variant_table(tmp_path: Path) -> None:
    """RunConfig auto-sets harness='v2', validates program objectives, and confines variant_table_path."""
    ws = tmp_path / "ws"
    ws.mkdir()
    fasta = ws / "db.fasta"
    fasta.write_text(">P10001\nMAKDEFGHIKL\n", encoding="utf-8")
    msalign = ws / "sample_ms2.msalign"
    msalign.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    vcf = ws / "variants.tsv"
    vcf.write_text("accession\tposition\tref\talt\nP10001\t2\tA\tG\n", encoding="utf-8")
    outside = tmp_path / "outside.tsv"
    outside.write_text("accession\tposition\tref\talt\n", encoding="utf-8")

    base = {
        "dataset_path": str(msalign),
        "fasta_path": str(fasta),
        "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 5.0},
    }
    with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
        cfg = RunConfig.from_dict({
            **base,
            "program_name": "sav_mutation",
            "objective": "sav_disambiguation",
            "variant_table_path": str(vcf),
        })
        assert cfg.harness == "v2"
        assert cfg.program_name == "sav_mutation"
        assert cfg.objective == "sav_disambiguation"
        assert cfg.variant_table_path == vcf
        ser = cfg.to_serializable_dict()
        assert ser["harness"] == "v2"
        assert ser["program_name"] == "sav_mutation"
        assert ser["variant_table_path"] == str(vcf)

        with pytest.raises(ValueError, match="unknown search program"):
            RunConfig.from_dict({**base, "program_name": "does_not_exist"})

        with pytest.raises(ValueError, match="objective"):
            RunConfig.from_dict({**base, "program_name": "param_tuning", "objective": "sav_disambiguation"})

        with pytest.raises(ValueError):
            RunConfig.from_dict({**base, "program_name": "sav_mutation", "variant_table_path": str(outside)})


@pytest.mark.asyncio
async def test_run_harness_cli_end_to_end_persists_checkpoint_report_results_and_mirrors_runs(
    tmp_path: Path,
) -> None:
    """run_harness_cli executes deep_characterization end-to-end and mirrors COMPLETED state into runs."""
    ws = tmp_path / "ws"
    ws.mkdir()
    fasta = ws / "db.fasta"
    fasta.write_text(">P10001\nMAKDEFGHIKL\n>P10002\nKLMNPQSRSTV\n", encoding="utf-8")
    msalign = ws / "sample_ms2.msalign"
    msalign.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    out_dir = ws / ".msryzen" / "runs" / "run-v2-e2e"
    out_dir.mkdir(parents=True)

    job_store = await make_job_store(tmp_path)
    await seed_thread(job_store, "t-v2", ws)
    store = ExperimentalistStore(job_store)
    try:
        with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
            cfg = RunConfig.from_dict({
                "run_id": "run-v2-e2e",
                "thread_id": "t-v2",
                "dataset_path": str(msalign),
                "fasta_path": str(fasta),
                "program_name": "ptm_discovery",
                "objective": "annotation",
                "proposer": "classic",
                "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 5.0},
            })
        report = await run_harness_cli(
            cfg,
            store,
            out_dir,
            anchor=ws,
            max_cycles=2,
            step_executor=_ProteoformFakeExecutor(),
            registry=default_registry(),
        )
        assert report.program_name == "ptm_discovery"
        assert (out_dir / "checkpoint.json").is_file()
        assert (out_dir / "harness_report.json").is_file()
        assert (out_dir / "results.json").is_file()

        loaded_ws = WorldState.load_checkpoint(out_dir, "checkpoint.json", anchor=ws)
        assert loaded_ws.program_name == "ptm_discovery"
        assert len(loaded_ws.evidence.all_records()) >= 1

        results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
        assert results["harness"] == "v2"
        assert results["program_name"] == "ptm_discovery"
        assert results["stop_reason"] == report.stop_reason.value
        assert isinstance(results["elites"], dict)
        assert isinstance(results["evidence_summary"], dict)
        assert "best_config" in results

        row = await store.get_run("run-v2-e2e")
        assert row is not None
        assert row["state"] == "COMPLETED"
        assert row["finished_at"] is not None
    finally:
        await job_store.close()


def _make_v2_cli_fakes(events: list[str]) -> tuple[Any, Any, Any, Any]:
    import contextlib

    from topdown_agent.runtime.search_harness import HarnessReport, StopReason

    @contextlib.contextmanager
    def _ticket(_dir: Any) -> Any:
        events.append("ticket")
        yield "tkt"

    @contextlib.asynccontextmanager
    async def _slot(*_a: Any, **_kw: Any) -> Any:
        events.append("slot")
        yield True

    @contextlib.contextmanager
    def _hb(*_a: Any, **_kw: Any) -> Any:
        events.append("heartbeat")
        yield

    async def _run_cli(cfg: RunConfig, _store: Any, _outputs: Path, **_kw: Any) -> HarnessReport:
        events.append(f"harness:{cfg.program_name}")
        return HarnessReport(
            run_id=cfg.run_id, program_name=cfg.program_name or "param_tuning", stop_reason=StopReason.CONVERGED,
            incumbent_trial_id=None, best_config={}, elites={}, heldout_result=None, total_trials=1,
            cycles_completed=1, elapsed_s=0.1, degraded_cycles=0, evidence_count=0,
            checkpoint_rel="checkpoint.json", report_rel="harness_report.json",
        )

    return _ticket, _slot, _hb, _run_cli


@pytest.mark.asyncio
async def test_cli_start_flow_routes_v2_config_to_run_harness_cli_with_slot_and_heartbeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cli/run.py _run_start_flow keeps queue_slot/heartbeat and delegates v2 configs to run_harness_cli."""
    import argparse

    import yaml

    import topdown_agent.runtime.search_harness.runner_bridge as rb
    from topdown_agent.cli import run as cli_run

    ws = tmp_path / "ws"
    ws.mkdir()
    fasta = ws / "db.fasta"
    fasta.write_text(">P10001\nMAKDEFGHIKL\n", encoding="utf-8")
    msalign = ws / "sample_ms2.msalign"
    msalign.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    cfg_path = ws / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "run_id": "cli-v2-run",
            "thread_id": "t-cli-v2",
            "dataset_path": str(msalign),
            "fasta_path": str(fasta),
            "program_name": "param_tuning",
            "proposer": "classic",
            "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 5.0},
        }),
        encoding="utf-8",
    )
    events: list[str] = []
    ticket_fn, slot_fn, hb_fn, run_cli_fn = _make_v2_cli_fakes(events)
    monkeypatch.setattr(cli_run, "reserved_ticket", ticket_fn)
    monkeypatch.setattr(cli_run, "queue_slot", slot_fn)
    monkeypatch.setattr(cli_run, "_heartbeat", hb_fn)
    monkeypatch.setattr(cli_run, "_activate_models", lambda _args: None)
    monkeypatch.setattr(rb, "run_harness_cli", run_cli_fn)

    job_store = await make_job_store(tmp_path)
    await seed_thread(job_store, "t-cli-v2", ws)
    try:
        args = argparse.Namespace(
            db=Path(job_store._db_path), backend=None, thread="t-cli-v2",
            config=cfg_path, outputs=None, anchor=[str(ws)], max_cycles=1,
        )
        assert await cli_run._run_start_flow(args, ExperimentalistStore(job_store)) == 0
        assert events == ["ticket", "slot", "heartbeat", "harness:param_tuning"]
    finally:
        await job_store.close()
