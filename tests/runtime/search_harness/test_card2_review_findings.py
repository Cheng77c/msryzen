"""Red tests for Card 2 Track A & Track B independent review findings (items 1-11)."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from topdown_agent.analysis.ptm_discovery import KNOWN_PTMS, extract_shifts, match_known
from topdown_agent.runtime.ptm_format import PTMFormatError
from topdown_agent.runtime.search_harness import (
    ActionContext,
    BudgetSpec,
    CompositeProgram,
    DeclarativePipelineExecutor,
    GenerateModTableAction,
    ParameterValidationError,
    PhaseSpec,
    PipelineSpec,
    PipelineStepSpec,
    PtmDiscoveryPolicy,
    PtmDiscoveryProgram,
    PtmEvidenceParser,
    RegistryToolAdapter,
    ResultParserRegistry,
    RunAnalysisAction,
    SearchHarness,
    SearchRequest,
    ShiftObservation,
    TrialNode,
    TruncationAnalysisActionHandler,
    TruncationEvidenceParser,
    TruncationProfilingProgram,
    TuneParamsAction,
    WorldState,
    cluster_mass_shifts,
    default_ptm_catalog,
)
from topdown_agent.runtime.search_harness.programs._tsv_io import read_tsv_table, row_passes_cutoff
from topdown_agent.runtime.search_harness.programs.ptm_discovery import GenerateModTableActionHandler
from topdown_agent.runtime.search_harness.protocols import StepExecutionOutcome
from topdown_agent.runtime.search_harness.ptm_catalog import CustomShiftSpec, render_ptm_table
from topdown_agent.service.beneath_io import BeneathPathError
from topdown_agent.service.models import ParamDef
from topdown_agent.service.packs.fields import Analyzer, FileParam, Modifications
from topdown_agent.service.specs import ToolSpec

from .conftest import FakeClock

_REAL_DATA_DIR = Path(__file__).resolve().parents[1] / "experimentalist" / "data"
_REAL_TSV = _REAL_DATA_DIR / "toppic181_proteoform_real.tsv"
_REAL_VAR_TSV = _REAL_DATA_DIR / "toppic181_proteoform_variable_ptm_real.tsv"


def _real_ptm_tool(adapter: RegistryToolAdapter) -> str:
    return next(
        name
        for name in adapter.find_tools(families=("top-down", "search-engine"))
        if any(fp.format == "ptm_table" for fp in getattr(adapter.get_spec(name), "file_params", ()))
    )


def _dual_mod_specs() -> dict[str, ToolSpec]:
    def _noop(_p: dict[str, Any], _i: tuple[Path, ...], _o: Path) -> list[str]:
        return ["noop"]

    spec = ToolSpec(
        name="synth-dual-mod",
        default_binary="/bin/true",
        version="1.0",
        supported_input_extensions=(".msalign", ".fasta"),
        param_defs={
            "var_mod_tbl": ParamDef(name="var_mod_tbl", type="str", default=""),
            "loc_mod_tbl": ParamDef(name="loc_mod_tbl", type="str", default=""),
            "miscore_cutoff": ParamDef(
                name="miscore_cutoff", type="float", default=0.15, min_value=0.05, max_value=0.9,
            ),
            "num_shift": ParamDef(name="num_shift", type="int", default=2, enum_values=(0, 1, 2)),
            "localize_delta_mass": ParamDef(name="localize_delta_mass", type="bool", default=False),
            "proteoform_type": ParamDef(
                name="proteoform_type",
                type="str",
                default="COMPLETE",
                description="Allowed proteoform types (COMPLETE/PREFIX/SUFFIX/INTERNAL)",
            ),
        },
        expected_output_patterns=("*_prsm.xml", "*_proteoform_single.tsv"),
        build_command=_noop,
        family=("synth-dual", "search-engine"),
        capabilities=("psm_search",),
        file_params=(
            FileParam(param="var_mod_tbl", format="ptm_table"),
            FileParam(param="loc_mod_tbl", format="ptm_table"),
        ),
        modifications=Modifications(
            params=("var_mod_tbl", "loc_mod_tbl", "num_shift"),
            localization=("miscore_cutoff", "loc_mod_tbl"),
            tables=(("var_mod_tbl", "variable"), ("loc_mod_tbl", "local")),
        ),
        analyzers=(Analyzer(analyzer="proteoform_table", files=("_proteoform_single.tsv",)),),
    )
    return {spec.name: spec}


# Finding 1 (P0): multi-parser ResultParserRegistry + SearchHarness auto-mounting extra_parsers
@pytest.mark.asyncio
async def test_f1_multi_parser_registry_and_default_harness_auto_mounts_extra_parsers(tmp_path: Path) -> None:
    reg = ResultParserRegistry(load_builtins=True)
    reg.register("proteoform_table", PtmEvidenceParser())
    reg.register("proteoform_table", TruncationEvidenceParser())
    all_parsers = reg.get_all("proteoform_table")
    assert len(all_parsers) >= 3  # builtin + PtmEvidenceParser + TruncationEvidenceParser

    adapter = RegistryToolAdapter()
    tool_name = _real_ptm_tool(adapter)
    pipe = PipelineSpec(
        pipeline_id="real-default-parsers",
        steps=(
            PipelineStepSpec(
                step_id="search",
                required_families=("top-down", "search-engine"),
                tool_name=tool_name,
                base_params={"decoy": True},
            ),
        ),
    )

    class _RealTsvExec:
        async def execute_step(self, request: Any) -> StepExecutionOutcome:
            def _copy() -> str:
                request.work_dir.mkdir(parents=True, exist_ok=True)
                fname = "run_toppic_proteoform_single.tsv"
                (request.work_dir / fname).write_text(_REAL_TSV.read_text(encoding="utf-8"), encoding="utf-8")
                return fname

            fname = await asyncio.to_thread(_copy)
            return StepExecutionOutcome(
                step_id=request.step_id, tool_name=request.tool_name, status="ok",
                output_files=(fname,), elapsed_s=0.05,
            )

    # Default DeclarativePipelineExecutor without manual load_builtins=False override.
    executor = DeclarativePipelineExecutor(adapter=adapter, step_executor=_RealTsvExec())
    harness = SearchHarness(adapter=adapter, executor=executor, clock=FakeClock())
    prog = PtmDiscoveryProgram(require_paired_stats=False)
    req = SearchRequest(
        run_id="f1-default",
        program_name="ptm_discovery",
        pipeline=pipe,
        inputs=("sample.msalign", "db.fasta"),
        output_root=str(tmp_path / "run_f1"),
        budget=BudgetSpec(max_cycles=1, max_concurrency=1),
        objective="annotation",
    )
    report = await harness.run(req, prog)
    loaded = WorldState.load_checkpoint(Path(req.output_root), report.checkpoint_rel)
    ev_kinds = {r.kind for r in loaded.evidence.all_records()}
    assert "ptm_localization" in ev_kinds


# Finding 2 (P0): cross-trial unique evidence_id rewriting prevents EvidenceLedger silent drops
@pytest.mark.asyncio
async def test_f2_cross_trial_evidence_ids_rewritten_uniquely(tmp_path: Path) -> None:
    adapter = RegistryToolAdapter(specs=_dual_mod_specs())
    pipe = PipelineSpec(
        pipeline_id="f2-pipe",
        steps=(PipelineStepSpec(step_id="search", required_families=("synth-dual", "search-engine")),),
    )
    call_idx = 0

    class _MultiTrialExec:
        async def execute_step(self, request: Any) -> StepExecutionOutcome:
            nonlocal call_idx
            call_idx += 1
            request.work_dir.mkdir(parents=True, exist_ok=True)
            fname = f"run_{call_idx}_proteoform_single.tsv"
            src = _REAL_TSV if call_idx == 1 else _REAL_VAR_TSV
            (request.work_dir / fname).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            return StepExecutionOutcome(
                step_id=request.step_id, tool_name=request.tool_name, status="ok",
                output_files=(fname,), elapsed_s=0.02,
            )

    executor = DeclarativePipelineExecutor(adapter=adapter, step_executor=_MultiTrialExec())
    harness = SearchHarness(adapter=adapter, executor=executor, clock=FakeClock())
    req = SearchRequest(
        run_id="f2-unique-ev",
        program_name="ptm_discovery",
        pipeline=pipe,
        inputs=("s.msalign", "db.fasta"),
        output_root=str(tmp_path / "run_f2"),
        budget=BudgetSpec(max_cycles=2, max_concurrency=1),
        objective="annotation",
        metadata={"require_paired_stats": False},
    )
    report = await harness.run(req, PtmDiscoveryProgram(require_paired_stats=False))
    loaded = WorldState.load_checkpoint(Path(req.output_root), report.checkpoint_rel)
    loc_records = loaded.evidence.by_kind("ptm_localization")
    assert len(loc_records) >= 2
    assert len({r.evidence_id for r in loc_records}) == len(loc_records)
    assert all(not r.evidence_id.startswith("pending:") for r in loc_records)


# Finding 3 (P0): _core_sequence strips [...] before flanking dots on real TopPIC 1.8.1 TSV
def test_f3_truncation_core_sequence_handles_decimal_shift_on_real_toppic_tsv() -> None:
    from topdown_agent.runtime.search_harness.programs._truncation_parser import _core_sequence

    parser = TruncationEvidenceParser()
    parsed = parser.parse(_REAL_TSV, context={"source_trial_id": "real0", "artifact_rel": _REAL_TSV.name})
    motif_rec = next(r for r in parsed.evidence if r.kind == "cleavage_motif")
    motifs = {row["motif"]: row["count"] for row in motif_rec.payload["top_p1_p1prime"]}
    assert "P/T" in motifs
    # Decimal point inside [+97.0576] must not truncate the C-terminal tail of the proteoform sequence.
    raw_pf = "TKSAPAPKKG(IS)[+97.0576]SKAMGIMNSFVNDIFK"
    core = _core_sequence(raw_pf)
    assert core == "TKSAPAPKKGISSKAMGIMNSFVNDIFK"
    assert core[-1] == "K"


# Finding 4 (P1): PtmCatalog indexes site-split names from modifications_for_sites
def test_f4_catalog_bidirectional_closure_for_site_split_names() -> None:
    cat = default_ptm_catalog()
    for split_name, expected_id in (
        ("Acetylation any", "acetyl"),
        ("Acetylation N-term", "acetyl"),
        ("Formylation any", "formyl"),
        ("Formylation N-term", "formyl"),
        ("Glycation (Hex) any", "glycation"),
        ("Glycation (Hex) N-term", "glycation"),
    ):
        entry = cat.get_by_name(split_name)
        assert entry is not None and entry.ptm_id == expected_id
    assert extract_shifts("M.(K)[Acetylation any]A.(K)[Formylation any].R") == pytest.approx(
        [42.010565, 27.994915], abs=1e-6,
    )


# Finding 5 (P1): PtmEvidenceParser scientific semantics on real TopPIC 1.8.1 TSVs
def test_f5_ptm_parser_semantics_on_real_toppic181_tsvs() -> None:
    parser = PtmEvidenceParser()
    parsed_real = parser.parse(_REAL_TSV, context={"source_trial_id": "r1", "artifact_rel": _REAL_TSV.name})
    # 12 passing proteoforms: 4 pure variable Oxidation rows (#Var>0, #Unexp=0, MIScore='-').
    # [Acetyl]- lines have #Var=0 and must NOT count as named_ptm or emit a false acetyl cluster.
    assert parsed_real.metrics["proteoform_pass_count"] == 12.0
    assert parsed_real.metrics["named_ptm_count"] == 4.0
    assert parsed_real.metrics["localized_ptm_count"] == 4.0
    clusters = [r.payload for r in parsed_real.evidence if r.kind == "ptm_shift_cluster"]
    assert not any("acetyl" in (c.get("catalog_matches") or ()) for c in clusters)
    # No false Custom_-1p02 cluster from 13C isotope error -1.0160 Da.
    assert not any(abs(c["center_mass_da"] - (-1.016)) < 0.05 for c in clusters)
    # Internal fragment starting at residue 42 with Oxidation at pos 3 must have position 'any', not 'N-term'.
    ox_cluster = next(c for c in clusters if "oxidation" in (c.get("catalog_matches") or ()))
    assert ox_cluster["positions"] == ["any"]

    parsed_var = parser.parse(_REAL_VAR_TSV, context={"source_trial_id": "r2", "artifact_rel": _REAL_VAR_TSV.name})
    # 6 pure variable Oxidation rows (#Var=1, #Unexp=0, MIScore='-').
    assert parsed_var.metrics["named_ptm_count"] == 6.0
    assert parsed_var.metrics["localized_ptm_count"] == 6.0


# Finding 6 (P1): 13C isotope & precursor residual filter + blind KNOWN_PTMS hygiene
def test_f6_isotope_and_residual_filtering_plus_blind_known_ptms() -> None:
    assert "Deamidation" not in KNOWN_PTMS
    rec, unmatched = match_known([1.00235], tol=0.02)
    assert rec == {}
    assert unmatched == [(1.0, 1)]

    obs = [
        ShiftObservation(mass_da=1.00235, residue="N"),
        ShiftObservation(mass_da=1.003, residue="Q"),
        ShiftObservation(mass_da=-1.016, residue="P"),
        ShiftObservation(mass_da=-1.015, residue="E"),
        ShiftObservation(mass_da=0.02, residue="A"),
        ShiftObservation(mass_da=-0.03, residue="G"),
        ShiftObservation(mass_da=79.9663, residue="S"),
        ShiftObservation(mass_da=79.9670, residue="T"),
    ]
    clusters = cluster_mass_shifts(obs, tolerance_da=0.05, min_support=2)
    assert len(clusters) == 1
    assert clusters[0].catalog_matches == ("phospho",)


# Finding 7 (P1): _axis_tune_values honors enum_values + co-writes local table + gates miscore tuning
@pytest.mark.asyncio
async def test_f7_enum_values_honored_and_local_table_co_written(tmp_path: Path) -> None:
    adapter = RegistryToolAdapter(specs=_dual_mod_specs())
    pipe = PipelineSpec(
        pipeline_id="f7-dual",
        steps=(PipelineStepSpec(step_id="search", required_families=("synth-dual", "search-engine")),),
    )
    axes = adapter.discover_axes(pipe)
    ws = WorldState(run_id="f7", program_name="ptm_discovery")
    ws.add_trial(
        TrialNode(
            trial_id="t0", parent_id=None, phase="ptm_discovery", cycle=0, split="selection",
            action=TuneParamsAction(step_id="search", params={}),
            config={"search": {"var_mod_tbl": "", "loc_mod_tbl": "", "miscore_cutoff": 0.15, "num_shift": 2,
                               "localize_delta_mass": False}},
            metrics={"proteoform_pass_count": 10.0}, artifacts={},
        )
    )
    ws.set_incumbent("t0", phase="ptm_discovery")
    policy = PtmDiscoveryPolicy(adapter=adapter, pipeline=pipe)
    actions = await policy.propose(ws, axes, phase="ptm_discovery", cycle=1, max_candidates=10)
    tune_params = [a.params for a in actions if isinstance(a, TuneParamsAction)]
    # num_shift has enum_values=(0, 1, 2) -> must NEVER propose 3; bool axis must NEVER propose int 2.
    assert all(p.get("num_shift") in (None, 0, 1, 2) for p in tune_params)
    assert all(isinstance(p["localize_delta_mass"], bool) for p in tune_params if "localize_delta_mass" in p)
    # Without loc_mod_tbl configured on incumbent, must NOT propose miscore_cutoff tuning.
    assert all("miscore_cutoff" not in p for p in tune_params)

    # GenerateModTableActionHandler co-writes and authorizes BOTH variable and local ptm_table params.
    handler = GenerateModTableActionHandler(adapter)
    ctx = ActionContext(
        trial_id="t1", base_config={"search": {}}, pipeline=pipe, inputs=("s.msalign",),
        work_dir=tmp_path / "work", workspace_anchor=None, state=ws,
    )
    res = handler.resolve(
        GenerateModTableAction(step_id="search", modifications=({"ptm_id": "phospho"},), output_name="mods.txt"),
        ctx,
    )
    assert set(res.authorized_file_params["search"]) == {"var_mod_tbl", "loc_mod_tbl"}
    assert Path(res.config["search"]["var_mod_tbl"]).is_file()
    assert Path(res.config["search"]["loc_mod_tbl"]).is_file()


# Finding 8 (P1): TruncationAnalysisActionHandler anchor/trial isolation + multi-output & cache-hit tracking
@pytest.mark.asyncio
async def test_f8_truncation_handler_isolation_and_cache_hit_multi_output(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    outside_root = tmp_path / "outside_run"
    (outside_root / "trials" / "t0" / "search").mkdir(parents=True)
    (outside_root / "trials" / "t0" / "search" / "ok.tsv").write_text(_REAL_TSV.read_text(encoding="utf-8"))
    run_root = ws_dir / "run"
    (run_root / "trials" / "t1").mkdir(parents=True)
    (run_root / "secret.tsv").write_text(_REAL_TSV.read_text(encoding="utf-8"))

    handler = TruncationAnalysisActionHandler()
    pipe = PipelineSpec(
        pipeline_id="f8",
        steps=(PipelineStepSpec(step_id="search", required_families=("synth-dual", "search-engine")),),
    )
    ws = WorldState(run_id="f8", program_name="truncation_profiling")

    # Non-trial file in output_root must be refused.
    ctx_in = ActionContext(
        trial_id="t1", base_config={"search": {}}, pipeline=pipe, inputs=("s.msalign",),
        work_dir=run_root / "trials" / "t1", workspace_anchor=str(ws_dir), state=ws,
    )
    with pytest.raises((BeneathPathError, FileNotFoundError)):
        handler.resolve(RunAnalysisAction(analyzer_id="truncation_profiling", artifact_rel="secret.tsv"), ctx_in)

    # work_dir outside workspace_anchor must fail closed with BeneathPathError.
    ctx_out = ActionContext(
        trial_id="t1", base_config={"search": {}}, pipeline=pipe, inputs=("s.msalign",),
        work_dir=outside_root / "trials" / "t1", workspace_anchor=str(ws_dir), state=ws,
    )
    with pytest.raises(BeneathPathError):
        handler.resolve(
            RunAnalysisAction(analyzer_id="truncation_profiling", artifact_rel="trials/t0/search/ok.tsv"), ctx_out,
        )

    # Multi-output + cache hit: XML first, TSV second -> artifact tracking finds TSV in cached source dir.
    adapter = RegistryToolAdapter(specs=_dual_mod_specs())

    class _MultiOutExec:
        async def execute_step(self, request: Any) -> StepExecutionOutcome:
            request.work_dir.mkdir(parents=True, exist_ok=True)
            (request.work_dir / "out_prsm.xml").write_text("<xml/>", encoding="utf-8")
            (request.work_dir / "out_proteoform_single.tsv").write_text(_REAL_TSV.read_text(encoding="utf-8"))
            return StepExecutionOutcome(
                step_id=request.step_id, tool_name=request.tool_name, status="ok",
                output_files=("out_prsm.xml", "out_proteoform_single.tsv"), elapsed_s=0.02,
            )

    executor = DeclarativePipelineExecutor(adapter=adapter, step_executor=_MultiOutExec())
    out1 = await executor.execute(
        pipe, config={"search": {}}, inputs=("s.msalign",), split="selection", work_dir=run_root / "trials" / "base_0",
    )
    out2 = await executor.execute(
        pipe, config={"search": {}}, inputs=("s.msalign",), split="selection", work_dir=run_root / "trials" / "t_hit",
    )
    assert out2.cache_hits == 1
    assert out1.artifacts["search"].endswith("out_proteoform_single.tsv")
    assert "trials/base_0/search/out_proteoform_single.tsv" in out2.artifacts["search"]


# Finding 9 (P1): _tsv_io S_ISREG/size cap, QUOTE_NONE, extra columns, and fail-closed cutoff
def test_f9_tsv_io_robustness_and_fail_closed_cutoff(tmp_path: Path) -> None:
    # Unclosed quote + extra column must not swallow rows or crash.
    tsv_text = (
        "Data file name\tProtein accession\tProtein description\tProteoform\tE-value\tProteoform-level Q-value\n"
        's.msalign\tP1\tDesc with "unclosed quote\tPEPTK\t1e-8\t0.001\textra_col\n'
        "s.msalign\tP2\tNormal desc\tPEPTK\t1e-9\t0.002\n"
    )
    tsv_path = tmp_path / "quoted.tsv"
    tsv_path.write_text(tsv_text, encoding="utf-8")
    table = read_tsv_table(tsv_path)
    assert len(table.rows) == 2
    assert table.rows[1]["Protein accession"] == "P2"

    # Fail-closed on missing cutoff column or negative Q-value/E-value.
    assert row_passes_cutoff({"Protein accession": "P1"}, "FDR", 0.01) is False
    assert row_passes_cutoff({"Protein accession": "P1", "Proteoform-level Q-value": "-0.01"}, "FDR", 0.01) is False
    assert row_passes_cutoff({"Protein accession": "P1", "E-value": "-1e-5"}, "EVALUE", 0.01) is False

    # Size cap enforced cleanly.
    from topdown_agent.runtime.search_harness.programs import _tsv_io

    assert _tsv_io.MAX_TSV_BYTES >= 1024 * 1024
    with pytest.raises(ValueError, match="size"):
        read_tsv_table(tsv_path, max_bytes=16)


# Finding 10 (P1): build_judge preserves balanced & rejects invalid + CompositeProgram metadata + skip redundant heldout
@pytest.mark.asyncio
async def test_f10_judge_objective_composite_metadata_and_skip_redundant_heldout(tmp_path: Path) -> None:
    pipe = PipelineSpec(
        pipeline_id="f10",
        steps=(PipelineStepSpec(step_id="search", required_families=("synth-dual", "search-engine")),),
    )
    prog_pairs = ((PtmDiscoveryProgram, "ptm_discovery"), (TruncationProfilingProgram, "truncation_profiling"))
    for prog_cls, name in prog_pairs:
        prog = prog_cls()
        req_bal = SearchRequest(
            run_id="r", program_name=name, pipeline=pipe, inputs=("a.msalign",),
            output_root=str(tmp_path), objective="balanced",
        )
        assert prog.build_judge(req_bal).config.objective == "balanced"
        req_bad = SearchRequest(
            run_id="r", program_name=name, pipeline=pipe, inputs=("a.msalign",),
            output_root=str(tmp_path), objective="invalid_obj",
        )
        with pytest.raises(ValueError):
            prog.build_judge(req_bad)

    comp = CompositeProgram(
        "combo",
        phases=(
            (PhaseSpec(phase_id="p1", program_name="ptm_discovery"), PtmDiscoveryProgram()),
            (PhaseSpec(phase_id="p2", program_name="truncation_profiling"), TruncationProfilingProgram()),
        ),
    )
    assert {"generate_mod_table", "run_analysis", "tune_params"}.issubset(set(comp.metadata.supported_actions))
    assert {"localized_ptm_count", "truncated_proteoform_count"}.issubset(set(comp.metadata.metric_dimensions))

    # When incumbent has identical (config, pipeline_id, inputs) as baseline, held-out is skipped.
    adapter = RegistryToolAdapter(specs=_dual_mod_specs())
    held_calls = 0

    class _OnlyTruncExec:
        async def execute_step(self, request: Any) -> StepExecutionOutcome:
            nonlocal held_calls
            if request.split == "heldout":
                held_calls += 1
            request.work_dir.mkdir(parents=True, exist_ok=True)
            fname = "out_proteoform_single.tsv"
            (request.work_dir / fname).write_text(_REAL_TSV.read_text(encoding="utf-8"))
            return StepExecutionOutcome(
                step_id=request.step_id, tool_name=request.tool_name, status="ok",
                output_files=(fname,), elapsed_s=0.01,
            )

    # Lock all tunable axes so only RunAnalysisAction runs with identical config/pipeline/inputs.
    locked = {"search": ("var_mod_tbl", "loc_mod_tbl", "miscore_cutoff", "num_shift",
                         "localize_delta_mass", "proteoform_type")}
    executor = DeclarativePipelineExecutor(adapter=adapter, step_executor=_OnlyTruncExec())
    harness = SearchHarness(adapter=adapter, executor=executor, clock=FakeClock())
    req = SearchRequest(
        run_id="f10-skip-held",
        program_name="truncation_profiling",
        pipeline=pipe,
        inputs=("s.msalign",),
        output_root=str(tmp_path / "run_f10"),
        budget=BudgetSpec(max_cycles=1, max_concurrency=1),
        objective="annotation",
        locked_params=locked,
        metadata={"require_paired_stats": False},
    )
    report = await harness.run(req, TruncationProfilingProgram(require_paired_stats=False))
    assert report.heldout_result is None
    assert held_calls == 0


# Finding 11 (Security + P2): TuneParamsAction cannot overwrite file_params + ptm_catalog hardening
@pytest.mark.asyncio
async def test_f11_tune_params_blocks_file_param_override_and_catalog_hardening(tmp_path: Path) -> None:
    adapter = RegistryToolAdapter(specs=_dual_mod_specs())
    pipe = PipelineSpec(
        pipeline_id="f11",
        steps=(PipelineStepSpec(step_id="search", required_families=("synth-dual", "search-engine")),),
    )
    # 1. TuneParamsAction attempting to overwrite authorized file_param must fail closed!
    from topdown_agent.runtime.search_harness.service_executor import TuneParamsActionHandler

    ws = WorldState(run_id="f11", program_name="ptm_discovery")
    ctx = ActionContext(
        trial_id="t2",
        base_config={"search": {"var_mod_tbl": str(tmp_path / "mods.txt")}},
        pipeline=pipe,
        inputs=("s.msalign",),
        work_dir=tmp_path / "t2",
        workspace_anchor=None,
        state=ws,
    )
    handler = TuneParamsActionHandler(adapter=adapter)
    with pytest.raises(ParameterValidationError, match="file_param"):
        handler.resolve(TuneParamsAction(step_id="search", params={"var_mod_tbl": "/etc/passwd"}), ctx)

    # 2. Extreme float 1e308 must not overflow cluster_mass_shifts to inf.
    clusters = cluster_mass_shifts([1e308, 1e308, 79.9663, 79.9665], min_support=2)
    assert len(clusters) == 1
    assert clusters[0].catalog_matches == ("phospho",)

    # 3. Control chars in custom shift name and bool mass/unimod_id must fail closed.
    with pytest.raises(PTMFormatError):
        render_ptm_table((), custom_shifts=(CustomShiftSpec(name="Bad\x00Name", mass_da=50.0, residues="K"),))
    with pytest.raises(PTMFormatError):
        render_ptm_table((), custom_shifts=(CustomShiftSpec(name="Bad\tName", mass_da=50.0, residues="K"),))
    with pytest.raises(PTMFormatError):
        render_ptm_table((), custom_shifts=({"name": "BoolMass", "mass": True, "residues": "K"},))
    with pytest.raises(PTMFormatError):
        render_ptm_table((), custom_shifts=({"name": "BoolUnimod", "mass": 50.0, "residues": "K", "unimod_id": True},))

    # 4. Ambiguous match preserves ambiguous & alternative_ptm_ids in ptm_candidate payload.
    tsv_path = tmp_path / "ambig.tsv"
    tsv_path.write_text(
        "Data file name\tProtein accession\tProteoform\t# Unexpected modifications\t# Variable PTMs\t"
        "MIScore\tE-value\tProteoform-level Q-value\n"
        "s.msalign\tP1\tM.(K)[+42.0106]A\t1\t0\t0.9\t1e-9\t0.001\n"
        "s.msalign\tP2\tM.(K)[+42.0106]A\t1\t0\t0.9\t1e-9\t0.001\n",
        encoding="utf-8",
    )
    parsed = PtmEvidenceParser().parse(tsv_path, context={"source_trial_id": "t0", "artifact_rel": "ambig.tsv"})
    cand = next(r.payload for r in parsed.evidence if r.kind == "ptm_candidate")
    assert cand["ambiguous"] is True
    assert "nterm_acetyl" in cand["alternative_ptm_ids"]
