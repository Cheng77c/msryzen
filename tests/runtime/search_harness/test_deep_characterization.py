"""Card 3 tests: 4-phase deep_characterization composable program, serialization, and cross-instance resume."""
from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from blockbuster import blockbuster_ctx

from topdown_agent.runtime.search_harness import (
    BudgetSpec,
    BuildVariantFastaAction,
    CompositeProgram,
    DeclarativePipelineExecutor,
    DeepCharacterizationProgram,
    GenerateModTableAction,
    PhaseSpec,
    PipelineSpec,
    PipelineStepSpec,
    ProgramMetadata,
    RegistryToolAdapter,
    ResultParserRegistry,
    RunAnalysisAction,
    SearchHarness,
    SearchRequest,
    StaticSplitProvider,
    StopReason,
    VerdictKind,
    WorldState,
    default_registry,
)
from topdown_agent.runtime.search_harness.protocols import StepExecutionOutcome
from topdown_agent.service.models import ParamDef
from topdown_agent.service.packs.fields import Analyzer, FileParam, Modifications
from topdown_agent.service.specs import InputRole, ToolSpec

from .conftest import FakeClock

_DEEP_HEADER = "\t".join(
    [
        "Data file name",
        "Prsm ID",
        "Scan(s)",
        "Protein accession",
        "First residue",
        "Last residue",
        "Previous amino acid",
        "Next amino acid",
        "Proteoform",
        "Protein N-terminal form",
        "# Variable PTMs",
        "# Unexpected modifications",
        "MIScore",
        "#matched fragment ions",
        "E-value",
        "Proteoform-level Q-value",
    ]
)


def _render_deep_tsv(rows: list[list[str]]) -> str:
    preamble = [
        "********************** Parameters **********************",
        "Proteoform-level cutoff type:\tFDR",
        "Proteoform-level cutoff value:\t0.01",
        "MIScore threshold:\t0.15",
        "********************** Results **********************",
        _DEEP_HEADER,
    ]
    return "\n".join([*preamble, *("\t".join(r) for r in rows)]) + "\n"


def _write_deep_fasta(path: Path) -> Path:
    records = [
        ">sp|P04637|TP53_HUMAN Cellular tumor antigen p53",
        "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP",
        ">sp|P69905|HBA_HUMAN Hemoglobin subunit alpha",
        "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHG",
    ]
    for idx in range(8):
        records.append(f">sp|P8000{idx}|BG{idx}_HUMAN Background protein {idx}")
        records.append("MKKLLVVGGCCPPWWQQRRHHNNKKLLVVGGCCPPWWQQRRHHNN")
    path.write_text("\n".join(records) + "\n", encoding="utf-8")
    return path


def _synthetic_deep_specs() -> dict[str, ToolSpec]:
    def _noop(_p: dict[str, Any], _i: tuple[Path, ...], _o: Path) -> list[str]:
        return ["noop"]

    tool = ToolSpec(
        name="synth-deep-search",
        default_binary="/bin/true",
        version="1.0",
        supported_input_extensions=(".msalign", ".fasta", ".fa"),
        inputs=(
            InputRole(role="spectra", extensions=(".msalign",)),
            InputRole(role="database", extensions=(".fasta", ".fa"), type="fasta"),
        ),
        file_params=(FileParam(param="var_mod_file", format="ptm_table"),),
        modifications=Modifications(params=(), tables=(("var_mod_file", "variable"),)),
        param_defs={
            "mass_tol_ppm": ParamDef(
                name="mass_tol_ppm", type="float", default=15.0, min_value=5.0, max_value=30.0, effect="result",
            ),
            "var_mod_file": ParamDef(name="var_mod_file", type="str", default=""),
            "miscore_threshold": ParamDef(
                name="miscore_threshold", type="float", default=0.15, min_value=0.05, max_value=0.8, effect="result",
            ),
            "proteoform_type": ParamDef(
                name="proteoform_type",
                type="str",
                default="COMPLETE,PREFIX,SUFFIX",
                description="Allowed proteoform types (COMPLETE/PREFIX/SUFFIX/INTERNAL)",
            ),
        },
        expected_output_patterns=("*_proteoform.tsv",),
        build_command=_noop,
        family=("synth-deep", "search-engine"),
        capabilities=("psm_search",),
        analyzers=(Analyzer(analyzer="proteoform_table", files=("_proteoform.tsv",)),),
    )
    return {tool.name: tool}


class _DeepDiskStepExecutor:
    """Async StepExecutor emitting proteoform TSVs responsive to tuning, PTM tables, and variant FASTAs."""

    def __init__(self, *, emit_sav_hit: bool = True) -> None:
        self.calls: list[dict[str, Any]] = []
        self._emit_sav_hit = emit_sav_hit

    async def execute_step(self, request: Any) -> StepExecutionOutcome:
        fasta_path = next((p for p in request.inputs if p.lower().endswith((".fasta", ".fa"))), "")
        has_var_fasta = "sav_variants" in Path(fasta_path).name
        has_mod_table = bool(request.params.get("var_mod_file"))
        tol = float(request.params.get("mass_tol_ppm", 15.0))
        self.calls.append(
            {"split": request.split, "has_mod_table": has_mod_table, "has_var_fasta": has_var_fasta, "tol": tol}
        )

        rows: list[list[str]] = [
            # Recurring +14.0157 Da shift on P04637 (D7) -> feeds both PTM discovery and SAV disambiguation
            [
                "s.msalign", "1", "101", "sp|P04637|TP53_HUMAN", "1", "60", "-", "-",
                "-.MEEPQS(D)[+14.0157]PSVEPPL.-", "NONE", "0", "1", "-", "7", "1e-6", "0.002",
            ],
            [
                "s.msalign", "2", "102", "sp|P04637|TP53_HUMAN", "1", "60", "-", "-",
                "-.MEEPQS(D)[+14.0156]PSVEPPL.-", "NONE", "0", "1", "-", "7", "1e-6", "0.002",
            ],
            # Signal peptide SUFFIX cleavage at residue 21 (A/S motif) -> feeds truncation_profiling
            [
                "s.msalign", "3", "103", "sp|P69905|HBA_HUMAN", "21", "60", "A", "-",
                "A.SGLVFGAAK.-", "NONE", "0", "0", "-", "12", "1e-10", "0.001",
            ],
            [
                "s.msalign", "4", "104", "sp|P69905|HBA_HUMAN", "1", "60", "-", "-",
                "-.MVLSPADKTNVK.-", "NME", "0", "0", "-", "14", "1e-11", "0.001",
            ],
        ]
        if tol < 15.0:
            rows.append(
                [
                    "s.msalign", "5", "105", "sp|P80000|BG0_HUMAN", "1", "45", "-", "-",
                    "-.MKKLLVVGG.-", "NONE", "0", "0", "-", "11", "1e-9", "0.001",
                ]
            )
        if has_mod_table:
            for offset in range(5):
                scan_id = str(106 + offset)
                rows.append(
                    [
                        "s.msalign", str(6 + offset), scan_id, f"sp|P8000{offset}|BG{offset}_HUMAN", "1", "45",
                        "-", "-", "-.MKK[Methyl]LLVVGG.-", "NONE", "1", "0", "[K3:0.92]", "15", "1e-11", "0.001",
                    ]
                )
        if has_var_fasta and self._emit_sav_hit:
            rows.append(
                [
                    "s.msalign", "8", "101", "sp|P04637|TP53_HUMAN|VAR_D7E", "1", "60", "-", "-",
                    "-.MEEPQSEPSVEPPL.-", "NONE", "0", "0", "-", "19", "1e-13", "0.0002",
                ]
            )
        out_name = f"deep_{request.split}_proteoform.tsv"

        def _write() -> None:
            request.work_dir.mkdir(parents=True, exist_ok=True)
            (request.work_dir / out_name).write_text(_render_deep_tsv(rows), encoding="utf-8")

        await asyncio.to_thread(_write)
        return StepExecutionOutcome(
            step_id=request.step_id,
            tool_name=request.tool_name,
            status="ok",
            output_files=(out_name,),
            elapsed_s=0.04,
        )


class _PauseAfterPhaseObserver:
    """Requests pause immediately after *stop_after_phase* completes a cycle."""

    def __init__(self, stop_after_phase: str) -> None:
        self._target = stop_after_phase
        self._pause = False
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def on_event(self, event: str, payload: Mapping[str, Any]) -> None:
        self.events.append((event, dict(payload)))
        if event == "cycle_completed" and payload.get("phase") == self._target:
            self._pause = True

    def should_pause(self) -> bool:
        return self._pause

    def should_abort(self) -> bool:
        return False

    def drain_steering(self) -> tuple[str, ...]:
        return ()


def test_registry_has_five_programs_and_phase_spec_serialization_with_phase_names() -> None:
    reg = default_registry()
    names = [meta.name for meta in reg.list_programs()]
    assert names == [
        "deep_characterization",
        "param_tuning",
        "ptm_discovery",
        "sav_mutation",
        "truncation_profiling",
    ]

    deep = reg.get("deep_characterization")
    assert isinstance(deep, CompositeProgram)
    assert isinstance(deep, DeepCharacterizationProgram)
    meta = deep.metadata
    assert meta.phase_names == ("baseline_tuning", "ptm_discovery", "truncation_profiling", "sav_mutation")
    assert [p.phase_id for p in meta.phases] == list(meta.phase_names)
    assert [p.program_name for p in meta.phases] == [
        "param_tuning", "ptm_discovery", "truncation_profiling", "sav_mutation",
    ]
    assert sum(p.budget_weight for p in meta.phases) == pytest.approx(1.0, abs=1e-6)
    assert {"tune_params", "generate_mod_table", "run_analysis", "build_variant_fasta"}.issubset(meta.supported_actions)
    assert "sav_disambiguation" in meta.supported_objectives

    # PhaseSpec round-trip serialization + fail-closed validation.
    for phase in meta.phases:
        doc = phase.to_dict()
        restored = PhaseSpec.from_dict(doc)
        assert restored == phase
    with pytest.raises(ValueError):
        PhaseSpec.from_dict({"phase_id": "", "program_name": "param_tuning"})
    with pytest.raises(ValueError):
        PhaseSpec.from_dict({"phase_id": "p1", "program_name": "param_tuning", "budget_weight": -1.0})

    # Single-phase ProgramMetadata defaults phase_names to ().
    single = ProgramMetadata(name="single", title="Single", description="One phase")
    assert single.phase_names == ()


def _build_deep_harness(
    adapter: RegistryToolAdapter,
    base_fasta: Path,
    *,
    emit_sav_hit: bool = True,
) -> tuple[SearchHarness, ResultParserRegistry]:
    parsers = ResultParserRegistry(load_builtins=False)
    executor = DeclarativePipelineExecutor(
        adapter=adapter,
        step_executor=_DeepDiskStepExecutor(emit_sav_hit=emit_sav_hit),
        parsers=parsers,
    )
    harness = SearchHarness(
        adapter=adapter,
        executor=executor,
        clock=FakeClock(),
        split_provider=StaticSplitProvider(
            {"selection": ("sel.msalign", str(base_fasta)), "heldout": ("held.msalign", str(base_fasta))}
        ),
    )
    return harness, parsers


@pytest.mark.asyncio
async def test_deep_characterization_four_phase_evidence_relay_pause_and_cross_instance_resume(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    base_fasta = _write_deep_fasta(workspace / "base.fasta")
    out_root = workspace / "deep_run"

    adapter = RegistryToolAdapter(specs=_synthetic_deep_specs())
    pipe = PipelineSpec(
        pipeline_id="deep_pipe",
        steps=(PipelineStepSpec(step_id="search", required_capabilities=("psm_search",)),),
    )
    default_registry().preflight("deep_characterization", adapter, pipe)

    req = SearchRequest(
        run_id="deep-resume-01",
        program_name="deep_characterization",
        pipeline=pipe,
        inputs=("sel.msalign", str(base_fasta)),
        output_root=str(out_root),
        budget=BudgetSpec(max_cycles=4, max_concurrency=1),
        objective="balanced",
        metadata={"require_paired_stats": False},
        workspace_anchor=str(workspace),
    )

    # First SearchHarness instance: run Phase 1 & Phase 2, then pause.
    harness_1, parsers_1 = _build_deep_harness(adapter, base_fasta, emit_sav_hit=True)
    pause_obs = _PauseAfterPhaseObserver(stop_after_phase="ptm_discovery")
    with blockbuster_ctx():
        report_1 = await harness_1.run(req, DeepCharacterizationProgram(require_paired_stats=False), observer=pause_obs)

    assert report_1.stop_reason is StopReason.PAUSED
    raw_ckpt = (out_root / report_1.checkpoint_rel).read_text(encoding="utf-8")
    parsed_ckpt = json.loads(
        raw_ckpt,
        parse_constant=lambda tok: (_ for _ in ()).throw(AssertionError(f"non-RFC8259 token: {tok}")),
    )
    assert parsed_ckpt["completed_phases"] == ["baseline_tuning", "ptm_discovery"]
    assert parsers_1.get_all("proteoform_table") == ()

    # Second completely fresh SearchHarness instance: resume from checkpoint.json.
    harness_2, parsers_2 = _build_deep_harness(adapter, base_fasta, emit_sav_hit=True)
    with blockbuster_ctx():
        report_2 = await harness_2.run(req, DeepCharacterizationProgram(require_paired_stats=False))

    assert report_2.stop_reason in (StopReason.CONVERGED, StopReason.BUDGET_EXHAUSTED)
    assert parsers_2.get_all("proteoform_table") == ()
    loaded = WorldState.load_checkpoint(out_root, report_2.checkpoint_rel, anchor=workspace)
    assert loaded.completed_phases == ["baseline_tuning", "ptm_discovery", "truncation_profiling", "sav_mutation"]

    trials = loaded.query_trials(split="selection")
    assert {"baseline_tuning", "ptm_discovery", "truncation_profiling", "sav_mutation"}.issubset(
        {t.phase for t in trials}
    )
    assert any(isinstance(t.action, GenerateModTableAction) for t in trials if t.phase == "ptm_discovery")
    assert any(isinstance(t.action, RunAnalysisAction) for t in trials if t.phase == "truncation_profiling")
    assert any(isinstance(t.action, BuildVariantFastaAction) for t in trials if t.phase == "sav_mutation")

    all_ev = loaded.evidence.all_records()
    assert {
        "ptm_shift_cluster", "ptm_candidate", "truncation_profile", "cleavage_motif",
        "protein_truncation_lineage", "sav_variant_fasta", "sav_candidate", "sav_disambiguation",
    }.issubset({rec.kind for rec in all_ev})
    assert all(rec.source_trial_id != "pending" for rec in all_ev)
    assert report_2.heldout_result is not None and report_2.heldout_result.adopted is True
    assert report_2.heldout_result.verdict.kind is VerdictKind.ADOPTED
    assert report_2.heldout_result.verdict.stats.get("comparability_scope") == "variant_targeted"


@pytest.mark.asyncio
async def test_deep_characterization_heldout_uses_winning_phase_judge_when_sav_phase_rejects(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    base_fasta = _write_deep_fasta(workspace / "base.fasta")
    out_root = workspace / "deep_no_sav"

    adapter = RegistryToolAdapter(specs=_synthetic_deep_specs())
    pipe = PipelineSpec(
        pipeline_id="deep_pipe_no_sav",
        steps=(PipelineStepSpec(step_id="search", required_capabilities=("psm_search",)),),
    )
    req = SearchRequest(
        run_id="deep-no-sav-01",
        program_name="deep_characterization",
        pipeline=pipe,
        inputs=("sel.msalign", str(base_fasta)),
        output_root=str(out_root),
        budget=BudgetSpec(max_cycles=4, max_concurrency=1),
        objective="balanced",
        metadata={"require_paired_stats": False},
        workspace_anchor=str(workspace),
    )

    parsers = ResultParserRegistry(load_builtins=False)
    executor = DeclarativePipelineExecutor(
        adapter=adapter, step_executor=_DeepDiskStepExecutor(emit_sav_hit=False), parsers=parsers,
    )
    harness = SearchHarness(
        adapter=adapter,
        executor=executor,
        clock=FakeClock(),
        split_provider=StaticSplitProvider(
            {"selection": ("sel.msalign", str(base_fasta)), "heldout": ("held.msalign", str(base_fasta))}
        ),
    )
    report = await harness.run(req, DeepCharacterizationProgram(require_paired_stats=False))

    # SAV phase produced 0 confirmed SAVs so prior PTM/baseline incumbent remains and heldout passes on its judge.
    assert report.heldout_result is not None
    assert report.heldout_result.adopted is True
    assert report.heldout_result.verdict.stats.get("comparability_scope") != "variant_targeted"
    assert parsers.get_all("proteoform_table") == ()
