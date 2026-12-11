"""Card 3 Track A & Track B review red tests covering all 10 findings."""
from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Any

import pytest

from topdown_agent.runtime.search_harness import (
    ActionContext,
    BudgetSpec,
    BuildVariantFastaAction,
    BuildVariantFastaActionHandler,
    CapabilityError,
    DeclarativePipelineExecutor,
    DeepCharacterizationProgram,
    ParameterValidationError,
    ParamTuningProgram,
    PipelineSpec,
    PipelineStepSpec,
    PtmEvidenceParser,
    RegistryToolAdapter,
    ResultParserRegistry,
    RunAnalysisAction,
    SavDisambiguationJudge,
    SavDisambiguationParser,
    SavMutationProgram,
    SearchHarness,
    SearchRequest,
    StaticSplitProvider,
    StopReason,
    TrialNode,
    TrialStatus,
    TuneParamsAction,
    TuneParamsActionHandler,
    ValidationOptions,
    VerdictKind,
    WorldState,
    default_registry,
)
from topdown_agent.runtime.search_harness._engine_helpers import _merge_resolution_extras
from topdown_agent.runtime.search_harness.programs._sav_parser import read_confined_text
from topdown_agent.runtime.search_harness.protocols import ActionResolution, PipelineOutcome, StepExecutionOutcome
from topdown_agent.service.models import ParamDef
from topdown_agent.service.packs.fields import Analyzer, EscapeHatch, FileParam, Modifications
from topdown_agent.service.specs import InputRole, ToolSpec

from .conftest import FakeClock

_REAL_TOPPIC_TSV = (
    Path(__file__).resolve().parents[1] / "experimentalist" / "data" / "toppic181_proteoform_real.tsv"
)

_MSPF_HEADER = (
    "Scan\tPre\tSequence\tPost\tModifications\tComposition\tProteinName\t"
    "ProteinDesc\tProteinLength\tStart\tEnd\tCharge\tMostAbundantIsotopeMz\t"
    "Mass\tMs1Features\t#MatchedFragments\tProbability\tSpecEValue\tEValue\tQValue\tPepQValue"
)

_TOPPIC_HEADER = "\t".join(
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
        "# Unexpected modifications",
        "Unexpected modifications",
        "# Variable PTMs",
        "MIScore",
        "# Matched fragments",
        "E-value",
        "Proteoform-level Q-value",
    ]
)


def _render_toppic_tsv(rows: list[list[str]]) -> str:
    preamble = [
        "********************** Parameters **********************",
        "Proteoform-level cutoff type:\tFDR",
        "Proteoform-level cutoff value:\t0.01",
        "MIScore threshold:\t0.15",
        "********************** Results **********************",
        _TOPPIC_HEADER,
    ]
    return "\n".join([*preamble, *("\t".join(r) for r in rows)]) + "\n"


def _write_bg_fasta(path: Path, extra_records: list[tuple[str, str]] | None = None) -> Path:
    lines: list[str] = []
    for hdr, seq in extra_records or [
        ("sp|P04637|TP53_HUMAN p53", "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP"),
    ]:
        lines.extend([f">{hdr}", seq])
    for idx in range(9):
        lines.extend([f">sp|P7000{idx}|BG{idx}_HUMAN bg", "MKKLLVVGGCCPPWWQQRRHHNNKKLLVVGGCCPPWWQQRRHHNN"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _synthetic_toppic_like_specs() -> dict[str, ToolSpec]:
    def _noop(_p: dict[str, Any], _i: tuple[Path, ...], _o: Path) -> list[str]:
        return ["noop"]

    tool = ToolSpec(
        name="synth-rev-search",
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
            "proteoform_type": ParamDef(
                name="proteoform_type",
                type="str",
                default="COMPLETE,PREFIX,SUFFIX",
                description="Allowed proteoform types (COMPLETE/PREFIX/SUFFIX/INTERNAL)",
            ),
        },
        expected_output_patterns=("*_proteoform.tsv",),
        build_command=_noop,
        family=("synth-rev", "search-engine"),
        capabilities=("psm_search",),
        analyzers=(Analyzer(analyzer="proteoform_table", files=("_proteoform.tsv",)),),
    )
    return {tool.name: tool}


# Finding 1 [P0]: TopPIC 1.8.1 "# Matched fragments" (real fixture) & MSPathFinderT "#MatchedFragments"
def test_f1_p0_fragment_support_parses_real_toppic181_and_mspathfindert_columns(tmp_path: Path) -> None:
    assert _REAL_TOPPIC_TSV.is_file(), f"missing fixture {_REAL_TOPPIC_TSV}"
    # Inject one variant row matching the real TopPIC 1.8.1 column layout ("# Matched fragments").
    real_text = _REAL_TOPPIC_TSV.read_text(encoding="utf-8")
    variant_copy = tmp_path / "toppic181_with_var.tsv"
    lines = real_text.splitlines()
    # Clone line 73 (Scan 11693, # Matched fragments = 25) as a variant hit on the same scan.
    target_line = next(ln for ln in lines if "\t11693\t" in ln)
    cols = target_line.split("\t")
    cols[17] = "sp|P58876|H2B1D_HUMAN|VAR_A50S"
    cols[35] = "25"
    cols[36] = "1e-18"
    variant_copy.write_text("\n".join([*lines, "\t".join(cols)]) + "\n", encoding="utf-8")

    parser = SavDisambiguationParser(min_delta_log10_evalue=1.0, min_fragment_support=10)
    parsed = parser.parse(variant_copy, context={"source_trial_id": "t1", "artifact_rel": variant_copy.name})
    assert parsed.metrics["mean_fragment_support"] == 25.0
    assert parsed.metrics["confirmed_sav_count"] == 1.0


# Finding 2 [P1]: _pick_wt_competitor must never compare cross-scan unmodified WT against a variant scan
def test_f2_p1_no_cross_scan_unmodified_wt_false_rejection_and_baseline_scan_support(tmp_path: Path) -> None:
    rows = [
        # High-abundance unmodified WT on scan 500 with tiny E-value 1e-30 (must NOT beat scan 101 variant!)
        [
            "s.msalign", "1", "500", "sp|P04637|TP53_HUMAN", "1", "60", "-", "-",
            "-.MEEPQSDPSVEPPL.-", "NONE", "0", "", "0", "-", "30", "1e-30", "0.0001",
        ],
        # Variant hit on scan 101 with NO WT row on scan 101 in this TSV.
        [
            "s.msalign", "2", "101", "sp|P04637|TP53_HUMAN|VAR_D7E", "1", "60", "-", "-",
            "-.MEEPQSEPSVEPPL.-", "NONE", "0", "", "0", "-", "18", "1e-12", "0.0005",
        ],
    ]
    var_tsv = tmp_path / "variant_proteoform.tsv"
    var_tsv.write_text(_render_toppic_tsv(rows), encoding="utf-8")

    parser = SavDisambiguationParser(min_delta_log10_evalue=1.0, min_fragment_support=4)
    no_base = parser.parse(var_tsv, context={"source_trial_id": "t1", "artifact_rel": var_tsv.name})
    disamb_none = next(r for r in no_base.evidence if r.kind == "sav_disambiguation").payload
    assert disamb_none["verdict"] != "favors_ptm"
    assert disamb_none["competitor_source"] == "none"
    # Raw -log10(E) (12.0) must NOT be fabricated as comparative delta_log10_evalue without a competitor.
    assert disamb_none["delta_log10_evalue"] == 0.0

    # When baseline WT-only TSV carries scan 101 WT (E-value 1e-6), compare against baseline scan 101!
    base_rows = [
        [
            "s.msalign", "10", "101", "sp|P04637|TP53_HUMAN", "1", "60", "-", "-",
            "-.MEEPQS(D)[+14.0157]PSVEPPL.-", "NONE", "1", "+14.0157:[7]", "0", "-", "8", "1e-6", "0.002",
        ],
    ]
    base_tsv = tmp_path / "base_proteoform.tsv"
    base_tsv.write_text(_render_toppic_tsv(base_rows), encoding="utf-8")
    with_base = parser.parse(
        var_tsv,
        context={
            "source_trial_id": "t1",
            "artifact_rel": var_tsv.name,
            "baseline_tsv_path": str(base_tsv),
            "anchor": str(tmp_path),
        },
    )
    disamb_base = next(r for r in with_base.evidence if r.kind == "sav_disambiguation").payload
    assert disamb_base["competitor_source"] == "baseline_tsv_same_scan"
    assert disamb_base["verdict"] == "favors_sav"
    assert disamb_base["delta_log10_evalue"] == pytest.approx(6.0, abs=1e-4)


# Finding 3 [P1]: Standalone SavMutationProgram mounts PtmEvidenceParser so fresh Entry A works without checkpoint
@pytest.mark.asyncio
async def test_f3_p1_standalone_sav_program_discovers_blind_shifts_from_fresh_baseline(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    base_fasta = _write_bg_fasta(workspace / "base.fasta")
    adapter = RegistryToolAdapter(specs=_synthetic_toppic_like_specs())
    pipe = PipelineSpec(
        pipeline_id="fresh_sav_pipe",
        steps=(PipelineStepSpec(step_id="search", required_capabilities=("psm_search",)),),
    )

    class _FreshShiftExecutor:
        async def execute_step(self, request: Any) -> StepExecutionOutcome:
            fasta_in = next((p for p in request.inputs if p.endswith(".fasta")), "")
            is_var = "sav_variants" in Path(fasta_in).name
            rows = [
                [
                    "s.msalign", "1", "101", "sp|P04637|TP53_HUMAN", "1", "60", "-", "-",
                    "-.MEEPQS(D)[+14.0157]PSVEPPL.-", "NONE", "1", "+14.0157:[7]", "0", "-", "8", "1e-6", "0.002",
                ],
                [
                    "s.msalign", "2", "102", "sp|P04637|TP53_HUMAN", "1", "60", "-", "-",
                    "-.MEEPQS(D)[+14.0156]PSVEPPL.-", "NONE", "1", "+14.0156:[7]", "0", "-", "8", "1e-6", "0.002",
                ],
            ]
            if is_var:
                rows.append(
                    [
                        "s.msalign", "3", "101", "sp|P04637|TP53_HUMAN|VAR_D7E", "1", "60", "-", "-",
                        "-.MEEPQSEPSVEPPL.-", "NONE", "0", "", "0", "-", "18", "1e-12", "0.0003",
                    ]
                )
            out_name = f"fresh_{request.split}_proteoform.tsv"

            def _write() -> None:
                request.work_dir.mkdir(parents=True, exist_ok=True)
                (request.work_dir / out_name).write_text(_render_toppic_tsv(rows), encoding="utf-8")

            await asyncio.to_thread(_write)
            return StepExecutionOutcome(step_id=request.step_id, tool_name=request.tool_name, output_files=(out_name,))

    parsers = ResultParserRegistry(load_builtins=False)
    executor = DeclarativePipelineExecutor(adapter=adapter, step_executor=_FreshShiftExecutor(), parsers=parsers)
    harness = SearchHarness(adapter=adapter, executor=executor, clock=FakeClock())
    req = SearchRequest(
        run_id="fresh-entry-a",
        program_name="sav_mutation",
        pipeline=pipe,
        inputs=("sample.msalign", str(base_fasta)),
        output_root=str(workspace / "out"),
        budget=BudgetSpec(max_cycles=2, max_concurrency=1),
        objective="sav_disambiguation",
        workspace_anchor=str(workspace),
    )
    report = await harness.run(req, SavMutationProgram())
    assert report.stop_reason in (StopReason.CONVERGED, StopReason.BUDGET_EXHAUSTED)
    loaded = WorldState.load_checkpoint(Path(req.output_root), report.checkpoint_rel, anchor=workspace)
    assert loaded.evidence.by_kind("ptm_shift_cluster"), "baseline must populate ptm_shift_cluster automatically"
    var_trials = [t for t in loaded.query_trials(split="selection") if isinstance(t.action, BuildVariantFastaAction)]
    assert len(var_trials) == 1 and var_trials[0].metrics["confirmed_sav_count"] == 1.0
    assert parsers.get_all("proteoform_table") == ()


# Finding 4 [P1]: BuildVariantFastaActionHandler replaces base FASTA in step.static_inputs via cloned PipelineSpec
def test_f4_p1_builder_replaces_static_inputs_fasta_in_cloned_pipeline(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    base_fasta = _write_bg_fasta(workspace / "base.fasta")
    adapter = RegistryToolAdapter(specs=_synthetic_toppic_like_specs())
    pipe = PipelineSpec(
        pipeline_id="static_fasta_pipe",
        steps=(
            PipelineStepSpec(
                step_id="search",
                required_capabilities=("psm_search",),
                static_inputs=(str(base_fasta),),
            ),
        ),
    )
    handler = BuildVariantFastaActionHandler(adapter, max_expansion_ratio=1.25)
    ctx = ActionContext(
        trial_id="t1",
        base_config={"search": {}},
        pipeline=pipe,
        inputs=("sample.msalign",),
        work_dir=workspace / "run" / "trials" / "t1",
        workspace_anchor=str(workspace),
        state=WorldState("r-static", "sav_mutation"),
    )
    act = BuildVariantFastaAction(
        base_fasta=str(base_fasta),
        variants=({"accession": "P04637", "position": 7, "ref": "D", "alt": "E"},),
        output_name="var_static.fasta",
    )
    res = handler.resolve(act, ctx)
    expected_path = str(ctx.work_dir / "var_static.fasta")
    assert res.pipeline.pipeline_id != pipe.pipeline_id
    assert res.pipeline.steps[0].static_inputs == (expected_path,)
    assert pipe.steps[0].static_inputs == (str(base_fasta),)


# Finding 5 [P1]: _ptm_parser emits localization intervals on ptm_shift_cluster from real TopPIC 1.8.1 TSV
def test_f5_p1_ptm_parser_extracts_shift_intervals_from_real_toppic181_tsv() -> None:
    parser = PtmEvidenceParser(min_support=1)
    parsed = parser.parse(_REAL_TOPPIC_TSV, context={"source_trial_id": "t0", "artifact_rel": _REAL_TOPPIC_TSV.name})
    clusters = [r.payload for r in parsed.evidence if r.kind == "ptm_shift_cluster"]
    assert clusters
    shift_15 = next((c for c in clusters if abs(float(c["center_mass_da"]) - 15.9436) <= 0.05), None)
    assert shift_15 is not None
    intervals = shift_15.get("intervals") or []
    assert intervals, "ptm_shift_cluster must include localization intervals"
    # Line 73: First residue=2, Unexpected modifications=+15.9436:[44-55] -> protein coords 45..56.
    assert any(
        iv["accession"] == "sp|P58876|H2B1D_HUMAN" and iv["start"] == 45 and iv["end"] == 56
        for iv in intervals
    )


# Finding 6 [P1]: Phase 2 mounts TruncationEvidenceParser & read-only RunAnalysisAction does not hijack incumbent.phase
@pytest.mark.asyncio
async def test_f6_p1_readonly_run_analysis_does_not_hijack_incumbent_phase_with_paired_stats(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    base_fasta = _write_bg_fasta(workspace / "base.fasta")
    adapter = RegistryToolAdapter(specs=_synthetic_toppic_like_specs())
    pipe = PipelineSpec(
        pipeline_id="deep_paired",
        steps=(PipelineStepSpec(step_id="search", required_capabilities=("psm_search",)),),
    )

    class _PairedExecutor:
        async def execute_step(self, request: Any) -> StepExecutionOutcome:
            has_mod = bool(request.params.get("var_mod_file"))
            rows = [
                [
                    "s.msalign", "1", "101", "sp|P04637|TP53_HUMAN", "1", "60", "-", "-",
                    "-.MEEPQS(D)[+14.0157]PSVEPPL.-", "NONE", "1", "+14.0157:[7]", "0", "-", "8", "1e-6", "0.002",
                ],
                [
                    "s.msalign", "2", "102", "sp|P04637|TP53_HUMAN", "1", "60", "-", "-",
                    "-.MEEPQS(D)[+14.0156]PSVEPPL.-", "NONE", "1", "+14.0156:[7]", "0", "-", "8", "1e-6", "0.002",
                ],
                [
                    "s.msalign", "3", "103", "sp|P70000|BG0_HUMAN", "21", "45", "A", "-",
                    "A.SGLVFGAAK.-", "NONE", "0", "", "0", "-", "12", "1e-10", "0.001",
                ],
            ]
            if has_mod:
                for offset in range(6):
                    rows.append([
                        "s.msalign", str(10 + offset), str(200 + offset), f"sp|P7000{offset}|BG{offset}_HUMAN",
                        "1", "45", "-", "-", "-.MKK[Methyl]LLVVGG.-", "NONE", "0", "", "1", "[K3:0.95]",
                        "16", "1e-11", "0.001",
                    ])
            out_name = f"paired_{request.split}_proteoform.tsv"

            def _write() -> None:
                request.work_dir.mkdir(parents=True, exist_ok=True)
                (request.work_dir / out_name).write_text(_render_toppic_tsv(rows), encoding="utf-8")

            await asyncio.to_thread(_write)
            return StepExecutionOutcome(step_id=request.step_id, tool_name=request.tool_name, output_files=(out_name,))

    parsers = ResultParserRegistry(load_builtins=False)
    executor = DeclarativePipelineExecutor(adapter=adapter, step_executor=_PairedExecutor(), parsers=parsers)
    harness = SearchHarness(
        adapter=adapter, executor=executor, clock=FakeClock(),
        split_provider=StaticSplitProvider(
            {"selection": ("sel.msalign", str(base_fasta)), "heldout": ("held.msalign", str(base_fasta))}
        ),
    )
    req = SearchRequest(
        run_id="deep-paired-01",
        program_name="deep_characterization",
        pipeline=pipe,
        inputs=("sel.msalign", str(base_fasta)),
        output_root=str(workspace / "out"),
        budget=BudgetSpec(max_cycles=4, max_concurrency=1),
        objective="balanced",
        workspace_anchor=str(workspace),
    )
    report = await harness.run(req, DeepCharacterizationProgram(require_paired_stats=True))
    loaded = WorldState.load_checkpoint(Path(req.output_root), report.checkpoint_rel, anchor=workspace)
    inc = loaded.get_trial(loaded.incumbent_id)
    assert inc is not None
    assert inc.phase == "ptm_discovery", f"expected ptm_discovery incumbent, got {inc.phase!r}"
    assert not isinstance(inc.action, RunAnalysisAction)
    assert "truncated_proteoform_count" in inc.paired_keys
    assert any(isinstance(t.action, RunAnalysisAction) for t in loaded.query_trials(split="selection"))
    assert report.heldout_result is not None and report.heldout_result.adopted is True


def _mspf_row(scan: str, mods: str, prot: str, frags: str, sev: str, ev: str, qv: str) -> str:
    return (
        f"{scan}\t-\tMEEPQSDPSVEPPL\t-\t{mods}\tC1H1\t{prot}\tp53\t60\t1\t14\t5\t"
        f"500.0\t1500.0\t1\t{frags}\t0.99\t{sev}\t{ev}\t{qv}\t{qv}"
    )


# Finding 7 [P1]: MSPathFinderT ic_identification_tables support + preflight fail-closed on incompatible pipeline
def test_f7_p1_mspathfindert_ic_tsv_support_and_preflight_fail_closed(tmp_path: Path) -> None:
    rows = [
        _mspf_row("101", "Methyl 7", "sp|P04637|TP53_HUMAN", "8", "1e-6", "1e-5", "0.002"),
        _mspf_row("101", "", "sp|P04637|TP53_HUMAN|VAR_D7E", "20", "1e-12", "1e-11", "0.0005"),
        _mspf_row("102", "", "XXX_sp|P04637|TP53_HUMAN|VAR_D7E", "25", "1e-20", "1e-19", "0.0"),
    ]
    ic_tsv = tmp_path / "sample_IcTda.tsv"
    ic_tsv.write_text("\n".join([_MSPF_HEADER, *rows]) + "\n", encoding="utf-8")

    parser = SavDisambiguationParser(min_delta_log10_evalue=1.0, min_fragment_support=4)
    parsed = parser.parse(ic_tsv, context={"source_trial_id": "t1", "artifact_rel": ic_tsv.name})
    assert parsed.metrics["variant_proteoform_count"] == 1.0
    assert parsed.metrics["confirmed_sav_count"] == 1.0
    assert parsed.metrics["mean_fragment_support"] == 20.0
    assert parsed.metrics["mean_delta_log10_evalue"] == pytest.approx(6.0, abs=1e-4)

    prog = SavMutationProgram()
    assert "ic_identification_tables" in prog.extra_parsers()

    # Preflight must fail closed on a pipeline declaring no compatible identification analyzer.
    def _noop(_p: dict[str, Any], _i: tuple[Path, ...], _o: Path) -> list[str]:
        return ["noop"]

    incompat = ToolSpec(
        name="no-id-analyzer-tool",
        default_binary="/bin/true",
        version="1.0",
        supported_input_extensions=(".raw",),
        param_defs={},
        expected_output_patterns=("*.qc",),
        build_command=_noop,
        capabilities=("psm_search",),
        analyzers=(Analyzer(analyzer="fake_qc_only", files=(".qc",)),),
    )
    adapter = RegistryToolAdapter(specs={incompat.name: incompat})
    pipe = PipelineSpec(
        pipeline_id="bad_pipe",
        steps=(PipelineStepSpec(step_id="s1", required_capabilities=("psm_search",)),),
    )
    with pytest.raises(CapabilityError, match="proteoform_table|ic_identification_tables"):
        default_registry().preflight("sav_mutation", adapter, pipe)


# Finding 8 & 9 [P1]: Non-finite context["expansion_ratio"] fail-closed + binary byte-cap read_confined_text
def test_f8_f9_p1_nonfinite_context_expansion_ratio_and_binary_byte_cap(tmp_path: Path) -> None:
    rows = [
        [
            "s.msalign", "1", "101", "sp|P04637|TP53_HUMAN", "1", "60", "-", "-",
            "-.MEEPQS(D)[Methyl]PSVEPPL.-", "NONE", "0", "", "1", "[D7:0.9]", "8", "1e-6", "0.002",
        ],
        [
            "s.msalign", "2", "101", "sp|P04637|TP53_HUMAN|VAR_D7E", "1", "60", "-", "-",
            "-.MEEPQSEPSVEPPL.-", "NONE", "0", "", "0", "-", "18", "1e-12", "0.0005",
        ],
    ]
    tsv = tmp_path / "sav_proteoform.tsv"
    tsv.write_text(_render_toppic_tsv(rows), encoding="utf-8")

    parser = SavDisambiguationParser()
    for bad_ratio in (float("nan"), float("inf"), "not-a-number"):
        parsed = parser.parse(
            tsv,
            context={"source_trial_id": "t1", "artifact_rel": tsv.name, "expansion_ratio": bad_ratio},
        )
        assert parsed.metrics.get("incomparable") == 1.0
        assert all(math.isfinite(v) for v in parsed.metrics.values())
        judge = SavDisambiguationJudge()
        res = judge.evaluate_selection(
            None,
            TrialNode(
                trial_id="t1", parent_id=None, phase="sav_mutation", cycle=1, split="selection",
                action=BuildVariantFastaAction("db.fasta", (), "v.fasta"),
                config={"search": {}}, metrics=parsed.metrics, artifacts={},
            ),
        )
        assert not res.adopted and res.verdict.kind is VerdictKind.INCOMPARABLE

    # Finding 9: Multi-byte UTF-8 file exceeding byte cap must raise ValueError instead of silently truncating.
    utf8_file = tmp_path / "multibyte.txt"
    utf8_file.write_bytes("中".encode() * 10)  # 30 bytes, 10 chars
    with pytest.raises(ValueError, match="exceeds max allowed size"):
        read_confined_text(utf8_file, anchor=tmp_path, max_bytes=20, label="test")


# Finding 10 [P2]: Trusted handler metrics precedence, bare FASTA accession match, ParamTuning metadata & W12 neg tests
def test_f10_p2_handler_metric_precedence_canonical_match_metadata_and_w12_locks(tmp_path: Path) -> None:
    out = PipelineOutcome(
        status=TrialStatus.OK,
        metrics={"expansion_ratio": 1.01, "confirmed_sav_count": 2.0},
        artifacts={},
    )
    res = ActionResolution(
        config={},
        pipeline=PipelineSpec(pipeline_id="p", steps=(PipelineStepSpec(step_id="s1"),)),
        extra_metrics={"expansion_ratio": 1.50, "truncated_by_cap": 1.0},
    )
    merged = _merge_resolution_extras(out, res)
    assert merged.metrics["expansion_ratio"] == 1.50
    assert merged.metrics["confirmed_sav_count"] == 2.0

    # 10b: Bare FASTA header ">P04637" matches UniProt accession "sp|P04637|TP53_HUMAN".
    ws = tmp_path / "ws"
    ws.mkdir()
    bare_fasta = _write_bg_fasta(
        ws / "bare.fasta",
        extra_records=[("P04637 bare header", "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP")],
    )
    adapter = RegistryToolAdapter(specs=_synthetic_toppic_like_specs())
    pipe = PipelineSpec(
        pipeline_id="bare_p", steps=(PipelineStepSpec(step_id="search", required_capabilities=("psm_search",)),),
    )
    handler = BuildVariantFastaActionHandler(adapter, max_expansion_ratio=1.25)
    ctx = ActionContext(
        trial_id="t1", base_config={"search": {}}, pipeline=pipe, inputs=("a.msalign", str(bare_fasta)),
        work_dir=ws / "run" / "trials" / "t1", workspace_anchor=str(ws), state=WorldState("r", "sav_mutation"),
    )
    built = handler.resolve(
        BuildVariantFastaAction(
            base_fasta=str(bare_fasta),
            variants=({"accession": "sp|P04637|TP53_HUMAN", "position": 7, "ref": "D", "alt": "E"},),
            output_name="bare_var.fasta",
        ),
        ctx,
    )
    assert built.extra_metrics["variants_written"] == 1.0
    assert {"proteoform_pass_count", "named_ptm_count"}.issubset(ParamTuningProgram().metadata.metric_dimensions)

    # 10c: SavMutationProgram forwards request.metadata thresholds consistently to builder/parser/judge.
    req_meta = SearchRequest(
        run_id="r-meta", program_name="sav_mutation", pipeline=pipe, inputs=("a.msalign", str(bare_fasta)),
        output_root=str(ws / "out"), objective="sav_disambiguation",
        metadata={"max_expansion_ratio": 1.10, "min_delta_log10_evalue": 2.5, "min_fragment_support": 9},
    )
    prog = SavMutationProgram()
    handlers = prog.action_handlers(adapter, req_meta)
    parsers = prog.extra_parsers(req_meta)
    judge = prog.build_judge(req_meta)
    assert judge.config.max_expansion_ratio == pytest.approx(1.10)
    assert judge.config.min_delta_log10_evalue == pytest.approx(2.5)
    assert judge.config.min_fragment_support == 9
    assert handlers["build_variant_fasta"]._max_expansion_ratio == pytest.approx(1.10)
    sav_p = next(p for p in parsers["proteoform_table"] if isinstance(p, SavDisambiguationParser))
    assert sav_p._min_delta_log10_evalue == pytest.approx(2.5)
    assert sav_p._min_fragment_support == 9


def test_f10_p2_w12_negative_tune_and_authorized_file_param_locks(tmp_path: Path) -> None:
    def _noop(_p: dict[str, Any], _i: tuple[Path, ...], _o: Path) -> list[str]:
        return ["noop"]

    locked_spec = ToolSpec(
        name="w12-guarded-tool",
        default_binary="/bin/true",
        version="1.0",
        supported_input_extensions=(".mzml",),
        inputs=(
            InputRole(role="database", extensions=(), type="fasta", as_="param:database_path"),
            InputRole(role="annotation", extensions=(), type="annotation_tsv", as_="param:annotation_file"),
        ),
        escape_hatches=(EscapeHatch(param="extra_args", style="argv"),),
        param_defs={
            "database_path": ParamDef(name="database_path", type="str", default="orig.fasta"),
            "annotation_file": ParamDef(name="annotation_file", type="str", default="ann.tsv"),
            "extra_args": ParamDef(name="extra_args", type="str", default=""),
        },
        expected_output_patterns=("*.tsv",),
        build_command=_noop,
        capabilities=("psm_search",),
    )
    w12_adapter = RegistryToolAdapter(specs={locked_spec.name: locked_spec})
    w12_pipe = PipelineSpec(
        pipeline_id="w12", steps=(PipelineStepSpec(step_id="search", required_capabilities=("psm_search",)),),
    )
    tune_handler = TuneParamsActionHandler(adapter=w12_adapter)
    w12_ctx = ActionContext(
        trial_id="t2", base_config={"search": {"database_path": "orig.fasta"}}, pipeline=w12_pipe,
        inputs=("a.mzml",), work_dir=tmp_path / "w12", workspace_anchor=str(tmp_path),
        state=WorldState("r2", "param_tuning"),
    )
    with pytest.raises(ParameterValidationError, match="file_param"):
        tune_handler.resolve(TuneParamsAction(step_id="search", params={"database_path": "/etc/passwd"}), w12_ctx)
    for forbidden_key, val in (("extra_args", "--evil"), ("annotation_file", "/etc/shadow")):
        with pytest.raises(ParameterValidationError, match="locked"):
            w12_adapter.validate_params(
                locked_spec.name,
                {forbidden_key: val},
                options=ValidationOptions(authorized_file_params=("extra_args", "annotation_file")),
            )
