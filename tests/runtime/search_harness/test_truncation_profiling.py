"""Card 2 tests: truncation_profiling parser, RunAnalysisAction handler, and plugin."""
from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Any

import pytest
from blockbuster import blockbuster_ctx

from topdown_agent.runtime.search_harness import (
    ActionContext,
    BudgetSpec,
    DeclarativePipelineExecutor,
    PipelineSpec,
    PipelineStepSpec,
    RegistryToolAdapter,
    ResultParserRegistry,
    RunAnalysisAction,
    SearchHarness,
    SearchRequest,
    StopReason,
    TrialNode,
    TuneParamsAction,
    WorldState,
    default_registry,
)
from topdown_agent.runtime.search_harness.programs.truncation_profiling import (
    TruncationAnalysisActionHandler,
    TruncationEvidenceParser,
    TruncationProfilingProgram,
)
from topdown_agent.runtime.search_harness.protocols import StepExecutionOutcome
from topdown_agent.service.beneath_io import BeneathPathError
from topdown_agent.service.models import ParamDef
from topdown_agent.service.packs.fields import Analyzer
from topdown_agent.service.specs import ToolSpec

from .conftest import FakeClock

_TRUNC_HEADER = "\t".join(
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
        "E-value",
        "Proteoform-level Q-value",
    ]
)


def _sample_trunc_tsv(rows: list[list[str]]) -> str:
    preamble = [
        "********************** Parameters **********************",
        "Proteoform-level cutoff type:\tFDR",
        "Proteoform-level cutoff value:\t0.01",
        "********************** Results **********************",
        _TRUNC_HEADER,
    ]
    return "\n".join([*preamble, *("\t".join(r) for r in rows)]) + "\n"


def _synthetic_trunc_specs() -> dict[str, ToolSpec]:
    def _noop(_p: dict[str, Any], _i: tuple[Path, ...], _o: Path) -> list[str]:
        return ["noop"]

    tool = ToolSpec(
        name="synth-trunc-search",
        default_binary="/bin/true",
        version="1.0",
        supported_input_extensions=(".msalign", ".fasta"),
        param_defs={
            "proteoform_type": ParamDef(
                name="proteoform_type",
                type="str",
                default="COMPLETE",
                description="Allowed proteoform types (comma list of COMPLETE/PREFIX/SUFFIX/INTERNAL)",
            ),
            "n_terminal_form": ParamDef(
                name="n_terminal_form",
                type="str",
                default="NONE,NME",
                description="Allowed N-terminal forms (comma list of NONE/NME/NME_ACETYLATION/M_ACETYLATION)",
            ),
            "allow_internal_cleavage": ParamDef(
                name="allow_internal_cleavage",
                type="bool",
                default=False,
                description="Enable internal truncation cleavage search",
            ),
        },
        expected_output_patterns=("*_proteoform.tsv",),
        build_command=_noop,
        family=("synth-trunc", "search-engine"),
        capabilities=("psm_search",),
        analyzers=(Analyzer(analyzer="truncation_evidence", files=("_proteoform.tsv",)),),
    )
    return {tool.name: tool}


def _rich_trunc_rows() -> list[list[str]]:
    return [
        # COMPLETE intact protein (prev=-, next=-)
        ["s.msalign", "1", "101", "P_SIG", "1", "120", "-", "-", "-.MKTLLVFGAAK.-", "NONE", "1e-12", "0.001"],
        # COMPLETE with NME (prev=M, first=2, next=-)
        ["s.msalign", "2", "102", "P_SIG", "2", "120", "M", "-", "M.KTLLVFGAAK.-", "NME", "1e-11", "0.001"],
        # SUFFIX with signal peptide cleavage at pos 21 (P1=A, P1'=S)
        ["s.msalign", "3", "103", "P_SIG", "21", "120", "A", "-", "A.SGLVFGAAK.-", "NONE", "1e-10", "0.002"],
        # SUFFIX with signal peptide cleavage at pos 21 again (P1=A, P1'=S)
        ["s.msalign", "4", "104", "P_SIG2", "21", "110", "A", "-",
         "A.SGLVFGAAK.-", "NME_ACETYLATION", "1e-10", "0.002"],
        # PREFIX C-term cleavage at pos 95 (P1=K, P1'=R)
        ["s.msalign", "5", "105", "P_SIG", "1", "95", "-", "R", "-.MKTLLVFGAAK.R", "M_ACETYLATION", "1e-9", "0.003"],
        # INTERNAL cleaved at both ends (N: pos 24 A/S, C: pos 95 K/R)
        ["s.msalign", "6", "106", "P_SIG", "24", "95", "A", "R", "A.SLVFGAAK.R", "NONE", "1e-8", "0.004"],
        # Decoy row must be ignored
        ["s.msalign", "7", "107", "DECOY_X", "15", "90", "A", "R", "A.SLVFGAAK.R", "NONE", "1e-12", "0.0"],
        # Failing Q-value row must be ignored
        ["s.msalign", "8", "108", "P_FAIL", "20", "90", "A", "R", "A.SLVFGAAK.R", "NONE", "1.0", "0.50"],
    ]


def test_truncation_parser_classifies_categories_nterm_motifs_and_lineages(tmp_path: Path) -> None:
    tsv = tmp_path / "sample_proteoform.tsv"
    tsv.write_text(_sample_trunc_tsv(_rich_trunc_rows()), encoding="utf-8")

    parser = TruncationEvidenceParser()
    parsed = parser.parse(tsv, context={"source_trial_id": "t0", "artifact_rel": "sample_proteoform.tsv"})
    m = parsed.metrics
    assert all(math.isfinite(v) for v in m.values())
    assert m["proteoform_pass_count"] == 6.0
    assert m["complete_count"] == 2.0
    assert m["prefix_count"] == 1.0
    assert m["suffix_count"] == 2.0
    assert m["internal_count"] == 1.0
    assert m["truncated_proteoform_count"] == 4.0
    assert m["complete_ratio"] == pytest.approx(2.0 / 6.0, abs=1e-5)
    assert m["signal_peptide_hotspot_count"] == 3.0  # positions 21, 21, 24 all in [15, 35]
    assert len(parsed.paired_keys["proteoform_pass_count"]) == 6
    assert len(parsed.paired_keys["truncated_proteoform_count"]) == 4

    by_kind = {}
    for rec in parsed.evidence:
        by_kind.setdefault(rec.kind, []).append(rec)
    assert {"truncation_profile", "cleavage_motif", "protein_truncation_lineage"}.issubset(by_kind)

    profile = by_kind["truncation_profile"][0].payload
    assert profile["nterm_form_distribution"]["NONE"] == 3
    assert profile["nterm_form_distribution"]["NME"] == 1
    assert profile["nterm_form_distribution"]["NME_ACETYLATION"] == 1
    assert profile["nterm_form_distribution"]["M_ACETYLATION"] == 1

    motif_payload = by_kind["cleavage_motif"][0].payload
    top_motifs = {row["motif"]: row["count"] for row in motif_payload["top_p1_p1prime"]}
    assert top_motifs["A/S"] == 3
    assert top_motifs["K/R"] == 2
    assert any(h["position"] == 21 and h["in_signal_peptide_window"] for h in motif_payload["n_term_hotspots"])
    assert any(h["position"] == 95 for h in motif_payload["c_term_hotspots"])

    lineages = {rec.payload["accession"]: rec.payload for rec in by_kind["protein_truncation_lineage"]}
    assert "P_SIG" in lineages
    p_sig_intervals = [(iv["first"], iv["last"]) for iv in lineages["P_SIG"]["intervals"]]
    assert p_sig_intervals == [(1, 95), (1, 120), (2, 120), (21, 120), (24, 95)]
    assert lineages["P_SIG"]["form_count"] == 5


def test_truncation_parser_handles_nan_corrupt_rows_and_refuses_symlink_escape(tmp_path: Path) -> None:
    corrupt_rows = [
        ["s.msalign", "1", "10", "P1", "20", "90", "A", "-", "A.SGLV.-", "NONE", "1e-9", "0.001"],
        ["s.msalign", "2", "11", "P2", "bad", "nan", "A", "R", "A.SGLV.R", "NONE", "1e-8", "0.002"],
        ["s.msalign", "3", "12", "P3", "1", "50", "-", "-", "-.MGLV.-", "NONE", "NaN", "NaN"],
        ["s.msalign", "4", "13", "P4", "1", "50", "-", "-", "-.MGLV.-", "NONE", "inf", "inf"],
    ]
    tsv = tmp_path / "corrupt.tsv"
    tsv.write_text(_sample_trunc_tsv(corrupt_rows), encoding="utf-8")

    parser = TruncationEvidenceParser()
    parsed = parser.parse(tsv, context={"source_trial_id": "t_corrupt", "artifact_rel": "corrupt.tsv"})
    assert all(math.isfinite(v) for v in parsed.metrics.values())
    assert parsed.metrics["proteoform_pass_count"] == 2.0

    ws = WorldState(run_id="r-trunc-nan", program_name="truncation_profiling")
    ws.add_trial(
        TrialNode(
            trial_id="t_corrupt", parent_id=None, phase="truncation_profiling", cycle=0, split="selection",
            action=TuneParamsAction(step_id="search", params={}), config={"search": {}},
            metrics=parsed.metrics, artifacts={"search": "corrupt.tsv"}, paired_keys=parsed.paired_keys,
        )
    )
    for rec in parsed.evidence:
        ws.evidence.add(rec)
    ws.save_checkpoint(tmp_path / "cp")
    reloaded = WorldState.load_checkpoint(tmp_path / "cp")
    assert len(reloaded.evidence.all_records()) == len(parsed.evidence)

    # Symlink escape refused fail-closed.
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.tsv"
    secret.write_text(_sample_trunc_tsv(_rich_trunc_rows()), encoding="utf-8")
    link = tmp_path / "escape.tsv"
    link.symlink_to(secret)
    with pytest.raises(BeneathPathError):
        parser.parse(link)


def test_truncation_analysis_handler_direct_outcome_and_path_confinement(tmp_path: Path) -> None:
    real_ws = tmp_path / "real_ws"
    real_ws.mkdir()
    link_ws = tmp_path / "link_ws"
    link_ws.symlink_to(real_ws)

    run_root = link_ws / "run_out"
    base_dir = run_root / "trials" / "base_0" / "search"
    base_dir.mkdir(parents=True)
    (base_dir / "sample_proteoform.tsv").write_text(_sample_trunc_tsv(_rich_trunc_rows()), encoding="utf-8")

    handler = TruncationAnalysisActionHandler()
    ws = WorldState(run_id="r-handler", program_name="truncation_profiling")
    pipe = PipelineSpec(
        pipeline_id="synth-trunc-pipe",
        steps=(PipelineStepSpec(step_id="search", required_families=("synth-trunc", "search-engine")),),
    )
    ctx = ActionContext(
        trial_id="t1", base_config={"search": {}}, pipeline=pipe, inputs=("a.msalign",),
        work_dir=run_root / "trials" / "t1", workspace_anchor=str(link_ws), state=ws,
    )
    act = RunAnalysisAction(
        analyzer_id="truncation_profiling",
        artifact_rel="trials/base_0/search/sample_proteoform.tsv",
    )
    res = handler.resolve(act, ctx)
    assert res.direct_outcome is not None
    assert res.direct_outcome.metrics["truncated_proteoform_count"] == 4.0
    assert any(rec.kind == "cleavage_motif" for rec in res.direct_outcome.evidence)

    # Path traversal and symlinked TSV inside run_root must fail closed.
    for bad_rel in ("../outside.tsv", "/etc/hosts", "trials/../../etc/passwd"):
        with pytest.raises(BeneathPathError):
            handler.resolve(RunAnalysisAction(analyzer_id="truncation_profiling", artifact_rel=bad_rel), ctx)

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.tsv").write_text(_sample_trunc_tsv(_rich_trunc_rows()), encoding="utf-8")
    (base_dir / "evil_link.tsv").symlink_to(outside / "secret.tsv")
    with pytest.raises(BeneathPathError):
        handler.resolve(
            RunAnalysisAction(analyzer_id="truncation_profiling", artifact_rel="trials/base_0/search/evil_link.tsv"),
            ctx,
        )


def _make_trunc_pipeline(adapter: RegistryToolAdapter, *, use_real_specs: bool) -> PipelineSpec:
    if not use_real_specs:
        return PipelineSpec(
            pipeline_id="synth-td-trunc",
            steps=(PipelineStepSpec(step_id="search", required_families=("synth-trunc", "search-engine")),),
        )
    real_tool = next(
        name
        for name in adapter.find_tools(families=("top-down", "search-engine"))
        if "proteoform_type" in adapter.get_spec(name).param_defs
    )
    return PipelineSpec(
        pipeline_id="real-td-trunc",
        steps=(
            PipelineStepSpec(
                step_id="search",
                required_families=("top-down", "search-engine"),
                tool_name=real_tool,
                base_params={"decoy": True},
            ),
        ),
    )


class _DiskWritingTruncExecutor:
    def __init__(self, *, use_real_specs: bool) -> None:
        self._use_real_specs = use_real_specs
        self.engine_calls = 0

    async def execute_step(self, request: Any) -> StepExecutionOutcome:
        self.engine_calls += 1

        def _write_outputs() -> tuple[str, float]:
            request.work_dir.mkdir(parents=True, exist_ok=True)
            ptype = str(request.params.get("proteoform_type") or "")
            allow_int = bool(request.params.get("allow_internal_cleavage", False))
            expanded = ("INTERNAL" in ptype) or allow_int
            rows = _rich_trunc_rows()[:2] if not expanded else _rich_trunc_rows()
            if expanded:
                for idx in range(20, 30):
                    rows.append([
                        "s.msalign", str(idx), str(200 + idx), f"P_EXT_{idx}", "22", "90",
                        "A", "-", "A.SGLVFGAAK.-", "NONE", "1e-9", "0.001",
                    ])
            fname = "sample_toppic_proteoform_single.tsv" if self._use_real_specs else "sample_proteoform.tsv"
            (request.work_dir / fname).write_text(_sample_trunc_tsv(rows), encoding="utf-8")
            return fname, float(len(rows) - (2 if expanded else 0))

        fname, pass_cnt = await asyncio.to_thread(_write_outputs)
        return StepExecutionOutcome(
            step_id=request.step_id, tool_name=request.tool_name, status="ok",
            output_files=(fname,),
            metrics={"proteoform_pass_count": pass_cnt},
            elapsed_s=0.04,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("use_real_specs", [False, True])
async def test_truncation_profiling_program_end_to_end_under_blockbuster(
    tmp_path: Path, use_real_specs: bool,
) -> None:
    reg = default_registry()
    program = reg.get("truncation_profiling")
    assert isinstance(program, TruncationProfilingProgram)
    assert "run_analysis" in program.metadata.supported_actions
    assert "truncated_proteoform_count" in program.metadata.metric_dimensions

    adapter = RegistryToolAdapter() if use_real_specs else RegistryToolAdapter(specs=_synthetic_trunc_specs())
    pipe = _make_trunc_pipeline(adapter, use_real_specs=use_real_specs)
    reg.preflight("truncation_profiling", adapter, pipe)

    step_exec = _DiskWritingTruncExecutor(use_real_specs=use_real_specs)
    parsers = ResultParserRegistry(load_builtins=False)
    trunc_parser = TruncationEvidenceParser()
    parsers.register("truncation_evidence", trunc_parser)
    parsers.register("proteoform_table", trunc_parser)

    executor = DeclarativePipelineExecutor(adapter=adapter, step_executor=step_exec, parsers=parsers)
    harness = SearchHarness(adapter=adapter, executor=executor, clock=FakeClock())
    req = SearchRequest(
        run_id=f"trunc-e2e-{'real' if use_real_specs else 'synth'}",
        program_name="truncation_profiling",
        pipeline=pipe,
        inputs=("sample.msalign", "db.fasta"),
        output_root=str(tmp_path / f"run_{use_real_specs}"),
        budget=BudgetSpec(max_cycles=3, max_concurrency=1),
        objective="annotation",
        metadata={"require_paired_stats": True, "max_primary_loss_ratio": 0.1},
    )
    with blockbuster_ctx():
        report = await harness.run(req, program)

    assert report.stop_reason in (StopReason.CONVERGED, StopReason.BUDGET_EXHAUSTED)
    loaded = WorldState.load_checkpoint(Path(req.output_root), report.checkpoint_rel)
    run_analysis_trials = [t for t in loaded.query_trials() if isinstance(t.action, RunAnalysisAction)]
    assert run_analysis_trials, "expected at least one RunAnalysisAction executed via direct_outcome"
    assert step_exec.engine_calls < len(loaded.query_trials())
    ev_kinds = {r.kind for r in loaded.evidence.all_records()}
    assert {"truncation_profile", "cleavage_motif", "protein_truncation_lineage"}.issubset(ev_kinds)
