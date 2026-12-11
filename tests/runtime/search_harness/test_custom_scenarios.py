"""Unit and integration tests for custom pipeline, template, and phases in Search Harness v2."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.experimentalist.config import (
    RunConfig,
    input_read_scope,
    validate_input_read_path,
    verify_resume_config_json,
)
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.search_harness import (
    PhaseSpec,
    PtmScenario,
    RegistryToolAdapter,
    default_ptm_catalog,
    default_registry,
)
from topdown_agent.runtime.search_harness.pipeline_builder import (
    build_declarative_pipeline,
    validate_v2_pipeline_and_fixed,
)
from topdown_agent.runtime.search_harness.protocols import StepExecutionOutcome, StepExecutionRequest
from topdown_agent.runtime.search_harness.runner_bridge import (
    _attach_llm_proposer,
    preflight_v2_run_config,
    run_harness_cli,
)
from topdown_agent.service import toolsandbox_host


def _seed_ws(tmp_path: Path) -> tuple[Path, Path, Path]:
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
    return ws, ms, fasta


def _base_cfg(ms: Path, fasta: Path, **extra: Any) -> dict[str, Any]:
    return {
        "run_id": "custom-test-run",
        "thread_id": "t-custom",
        "dataset_path": str(ms),
        "fasta_path": str(fasta),
        "validation": "none",
        "proposer": "classic",
        "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 5.0},
        **extra,
    }


def _proteoform_tsv(rows: list[tuple[int, str, int, int, int]]) -> str:
    header = (
        "Spectrum-level cutoff type:\tFDR\nSpectrum-level cutoff value:\t0.01\n"
        "Proteoform-level cutoff type:\tFDR\nProteoform-level cutoff value:\t0.01\n"
        "Data file name\tPrsm ID\tSpectrum ID\tScan(s)\tProteoform\tProtein accession\t"
        "First residue\tLast residue\t#unexpected modifications\t#variable PTMs\tMIScore\tQ-value\n"
    )
    lines = [
        f"s.msalign\t{pid}\t{pid}\t{pid}\t{pform}\tP10001\t{first}\t{last}\t{unexp}\t0\t0.9\t0.001\n"
        for pid, pform, first, last, unexp in rows
    ]
    return header + "".join(lines)


class _RealisticTsvExecutor:
    """Writes realistic TopPIC proteoform TSVs so real observers emit PTM, truncation, and SAV evidence."""

    def __init__(self) -> None:
        self.calls: list[StepExecutionRequest] = []

    async def execute_step(self, request: StepExecutionRequest) -> StepExecutionOutcome:
        self.calls.append(request)
        request.work_dir.mkdir(parents=True, exist_ok=True)
        out_name = "sample_toppic_proteoform_single.tsv"
        rows = [
            (1, "M.(A)[42.0106]KDEFGHIK.L", 1, 10, 1),
            (2, "M.(A)[42.0106]KDEFGHIK.L", 1, 10, 1),
            (3, "M.(A)[42.0106]KDEFGHIK.L", 1, 10, 1),
            (4, "K.DEFGHIKLMN.P", 3, 12, 0),
            (5, "D.EFGHIKLMNP.Q", 4, 13, 0),
            (6, "M.AKDEFGHIKLMNPQRSTVWY.-", 1, 21, 0),
        ]
        (request.work_dir / out_name).write_text(_proteoform_tsv(rows), encoding="utf-8")
        return StepExecutionOutcome(
            step_id=request.step_id,
            tool_name=request.tool_name,
            status="ok",
            output_files=(out_name,),
            elapsed_s=0.01,
        )


def test_pipeline_and_template_mutual_exclusion_and_template_validation(tmp_path: Path) -> None:
    """build_declarative_pipeline and validate_v2_pipeline_and_fixed reject both pipeline+template and bad templates."""
    ws, ms, fasta = _seed_ws(tmp_path)
    mzml = ws / "sample.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")
    adapter = RegistryToolAdapter(workspace=ws)
    explicit = {"pipeline_id": "p_one", "steps": [{"step_id": "search", "tool_name": "toppic"}]}

    with pytest.raises(ValueError, match="both"):
        build_declarative_pipeline(
            adapter, inputs=(str(mzml), str(fasta)), explicit_pipeline=explicit, template_name="topdown-topfd",
        )
    with pytest.raises(ValueError):
        build_declarative_pipeline(adapter, inputs=(str(mzml), str(fasta)), template_name="   ")

    with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
        with pytest.raises(ValueError, match="both"):
            validate_v2_pipeline_and_fixed(
                explicit, {}, (str(mzml), str(fasta)), validate_input_read_path, template_name="topdown-topfd",
            )
        with pytest.raises(ValueError, match="unknown official template"):
            validate_v2_pipeline_and_fixed(
                None, {}, (str(mzml), str(fasta)), validate_input_read_path, template_name="nonexistent-template",
            )
        with pytest.raises(ValueError, match="comparability"):
            validate_v2_pipeline_and_fixed(
                None,
                {"search": {"decoy": False}},
                (str(mzml), str(fasta)),
                validate_input_read_path,
                template_name="topdown-topfd",
            )
        validate_v2_pipeline_and_fixed(
            None,
            {"search": {"num_shift": 1}},
            (str(mzml), str(fasta)),
            validate_input_read_path,
            template_name="topdown-topfd",
        )


def test_run_config_template_pipeline_and_phases_rules(tmp_path: Path) -> None:
    """RunConfig validates template, pipeline, and phases conflicts, harness inference, and resume matching."""
    ws, ms, fasta = _seed_ws(tmp_path)
    mzml = ws / "sample.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")
    explicit = {"pipeline_id": "p_custom", "steps": [{"step_id": "search", "tool_name": "toppic"}]}
    valid_phases = [
        {"phase_id": "tune", "program_name": "param_tuning", "budget_weight": 0.6},
        {"phase_id": "sav", "program": "sav_mutation", "budget_weight": 0.4},
    ]
    with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
        cfg_tpl = RunConfig.from_dict({
            "run_id": "r-tpl",
            "mzml_path": str(mzml),
            "fasta_path": str(fasta),
            "template": "topdown-topfd",
            "validation": "none",
            "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 5.0},
        })
        assert cfg_tpl.harness == "v2"
        assert cfg_tpl.template == "topdown-topfd"
        assert cfg_tpl.pipeline is None

        cfg_pipe = RunConfig.from_dict(_base_cfg(ms, fasta, pipeline=explicit))
        assert cfg_pipe.harness == "v2"
        assert cfg_pipe.pipeline is not None
        assert cfg_pipe.pipeline["pipeline_id"] == "p_custom"

        cfg_phases = RunConfig.from_dict(_base_cfg(ms, fasta, phases=valid_phases))
        assert cfg_phases.harness == "v2"
        assert cfg_phases.program_name is None
        assert cfg_phases.phases is not None and len(cfg_phases.phases) == 2
        assert cfg_phases.phases[1]["program_name"] == "sav_mutation"
        assert cfg_phases.phases[1]["objective"] == "sav_disambiguation"

        # Resume mismatch catches altered template or phases.
        stored_tpl = cfg_tpl.to_serializable_dict()
        stored_tpl["template"] = "topdown-flashdeconv"
        with pytest.raises(ValueError, match="disagrees"):
            verify_resume_config_json(cfg_tpl, stored_tpl)

        stored_ph = cfg_phases.to_serializable_dict()
        stored_ph["phases"] = [{"phase_id": "only_tune", "program_name": "param_tuning"}]
        with pytest.raises(ValueError, match="disagrees"):
            verify_resume_config_json(cfg_phases, stored_ph)


@pytest.mark.parametrize(
    "extra",
    [
        {"pipeline": {"pipeline_id": "p", "steps": [{"step_id": "s", "tool_name": "toppic"}]},
         "template": "topdown-topfd"},
        {"template": ""},
        {"template": "no-such-template"},
        {"template": "topdown-topfd", "harness": "v1"},
        {"pipeline": {"pipeline_id": "p", "steps": [{"step_id": "s", "tool_name": "toppic"}]}, "harness": "v1"},
        {"phases": [{"phase_id": "p1", "program_name": "param_tuning"}], "harness": "v1"},
        {"phases": [{"phase_id": "p1", "program_name": "param_tuning"}], "program_name": "param_tuning"},
        {"phases": []},
        {"phases": [{"phase_id": f"p{i}", "program_name": "param_tuning"} for i in range(13)]},
        {"phases": [{"phase_id": "bad/id", "program_name": "param_tuning"}]},
        {"phases": [{"phase_id": "dup", "program_name": "param_tuning"},
                    {"phase_id": "dup", "program_name": "ptm_discovery"}]},
        {"phases": [{"phase_id": "p1", "program_name": "unknown_program"}]},
        {"phases": [{"phase_id": "nested", "program_name": "deep_characterization"}]},
        {"phases": [{"phase_id": "p1", "program_name": "param_tuning", "budget_weight": 0.0}]},
        {"phases": [{"phase_id": "p1", "program_name": "param_tuning", "budget_weight": True}]},
        {"phases": [{"phase_id": "p1", "program_name": "param_tuning", "objective": "sav_disambiguation"}]},
        {"phases": [{"phase_id": "p1", "program_name": "sav_mutation", "objective": "depth"}]},
        {"phases": [{"phase_id": "p1", "program_name": "param_tuning", "unknown_field": 1}]},
    ],
)
def test_run_config_rejects_invalid_custom_scenario_inputs(tmp_path: Path, extra: dict[str, Any]) -> None:
    """RunConfig.from_dict fails closed on all invalid pipeline/template/phases combinations."""
    ws, ms, fasta = _seed_ws(tmp_path)
    with (
        toolsandbox_host.host_read_scope(workspace_root=ws),
        input_read_scope(ws),
        pytest.raises(ValueError),
    ):
        RunConfig.from_dict(_base_cfg(ms, fasta, **extra))


def test_preflight_validates_every_sub_program_in_custom_phases(tmp_path: Path) -> None:
    """preflight_v2_run_config fails closed when any custom phase fails capability/analyzer preflight."""
    ws, ms, fasta = _seed_ws(tmp_path)
    mzml = ws / "sample.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")
    deconv_only_pipe = {
        "pipeline_id": "deconv_only",
        "steps": [{"step_id": "deconv", "tool_name": "topfd"}],
    }
    with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
        cfg = RunConfig.from_dict({
            "run_id": "r-bad-preflight",
            "mzml_path": str(mzml),
            "fasta_path": str(fasta),
            "pipeline": deconv_only_pipe,
            "phases": [
                {"phase_id": "tune", "program_name": "param_tuning"},
                {"phase_id": "sav", "program_name": "sav_mutation"},
            ],
            "validation": "none",
            "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 5.0},
        })
        with pytest.raises(ValueError, match="sav_mutation"):
            preflight_v2_run_config(cfg, anchor=ws)


def test_custom_phases_observer_continuity_and_llm_proposer_attachment() -> None:
    """Custom phases wrap earlier phases with downstream observers and attach LLM proposer to param_tuning."""
    from topdown_agent.runtime.search_harness.custom_phases import build_custom_phases_program

    prog = build_custom_phases_program(
        [
            PhaseSpec(phase_id="p_tune", program_name="param_tuning", budget_weight=0.5, objective="balanced"),
            PhaseSpec(phase_id="p_trunc", program_name="truncation_profiling", budget_weight=0.5, objective="balanced"),
        ],
        registry=default_registry(),
    )
    phase0_parsers = prog.phases[0][1].extra_parsers()
    parser_types = {type(p).__name__ for p in phase0_parsers.get("proteoform_table", ())}
    assert "PtmEvidenceParser" in parser_types
    assert "TruncationEvidenceParser" in parser_types

    seen: list[str] = []

    def _dummy_hook(*_a: Any, **_k: Any) -> Any:
        seen.append("called")
        return ()

    wrapped = _attach_llm_proposer(prog, _dummy_hook)
    assert type(wrapped.phases[0][1]).__name__ == "_HybridPolicyProgram"
    assert type(wrapped.phases[1][1]).__name__ != "_HybridPolicyProgram"
    wrapped_parsers = {type(p).__name__ for p in wrapped.phases[0][1].extra_parsers().get("proteoform_table", ())}
    assert "TruncationEvidenceParser" in wrapped_parsers


@pytest.mark.asyncio
async def test_custom_phases_execution_and_sweep_manager_views(tmp_path: Path) -> None:
    """run_harness_cli executes custom phases and SweepManager status/world_state/evidence/results work cleanly."""
    from topdown_agent.runtime.experimentalist.agent_bridge import SweepManager

    ws, ms, fasta = _seed_ws(tmp_path)
    out_dir = ws / ".msryzen" / "runs" / "custom-exec-1"
    out_dir.mkdir(parents=True)
    js = await make_job_store(tmp_path)
    await seed_thread(js, "t-custom", ws)
    store = ExperimentalistStore(js)
    try:
        with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
            cfg = RunConfig.from_dict(_base_cfg(
                ms,
                fasta,
                run_id="custom-exec-1",
                phases=[
                    {"phase_id": "step_tune", "program_name": "param_tuning", "budget_weight": 0.5},
                    {"phase_id": "step_trunc", "program_name": "truncation_profiling", "budget_weight": 0.5},
                ],
            ))
        report = await run_harness_cli(
            cfg, store, out_dir, anchor=ws, max_cycles=2, step_executor=_RealisticTsvExecutor(),
        )
        assert report.program_name == "custom_phases"
        assert report.total_trials >= 2

        results_doc = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
        assert results_doc["harness"] == "v2"
        assert results_doc["program_name"] == "custom_phases"
        assert [p["phase_id"] for p in results_doc["phases"]] == ["step_tune", "step_trunc"]

        sm = SweepManager(store=store, db_path=Path(js._db_path), outputs_root=ws / ".msryzen" / "runs")
        status = await sm.get_status("custom-exec-1")
        assert status is not None
        assert status["harness"] == "v2"
        assert status["program_name"] == "custom_phases"
        assert status["program_metadata"] is not None
        assert status["program_metadata"]["phase_names"] == ["step_tune", "step_trunc"]

        ws_view = await sm.get_world_state("custom-exec-1")
        assert ws_view is not None
        assert ws_view["program_name"] == "custom_phases"
        assert ws_view["program_metadata"]["phase_names"] == ["step_tune", "step_trunc"]

        ev_view = await sm.get_evidence("custom-exec-1")
        assert ev_view is not None
        assert ev_view["total_count"] >= 1
        assert "truncation_profile" in ev_view["by_kind"] or "ptm_shift_cluster" in ev_view["by_kind"]
    finally:
        await js.close()


def test_ptm_scenario_catalog_presets_unchanged() -> None:
    """PtmScenario preset mechanism in ptm_catalog remains completely intact and unchanged."""
    cat = default_ptm_catalog()
    scenarios = cat.scenarios
    assert scenarios, "default_ptm_catalog().scenarios must not be empty"
    for sid, scen in scenarios.items():
        assert isinstance(scen, PtmScenario)
        assert scen.scenario_id == sid
        assert cat.scenario(sid) == scen
        doc = scen.to_dict()
        assert doc["scenario_id"] == sid
        assert isinstance(doc["variable_ptm_ids"], list)
        assert isinstance(doc["num_shift_hybrid"], int)
