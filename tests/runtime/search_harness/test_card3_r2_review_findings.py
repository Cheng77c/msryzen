"""Card 3 Round 2 review red tests covering baseline TSV confinement, top-1 plumbing, and static FASTA auth."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from blockbuster import blockbuster_ctx

from topdown_agent.runtime.search_harness import (
    ActionContext,
    BudgetSpec,
    BuildVariantFastaAction,
    BuildVariantFastaActionHandler,
    DeclarativePipelineExecutor,
    DeepCharacterizationProgram,
    ExecuteOptions,
    GenerateModTableAction,
    PipelineSpec,
    PipelineStepSpec,
    RegistryToolAdapter,
    ResultParserRegistry,
    SavDisambiguationParser,
    SavMutationProgram,
    SearchHarness,
    SearchRequest,
    StaticSplitProvider,
    StopReason,
    TrialStatus,
    VerdictKind,
    WorldState,
)
from topdown_agent.runtime.search_harness._engine_helpers import _inherit_authorized_params
from topdown_agent.runtime.search_harness.protocols import StepExecutionOutcome
from topdown_agent.service import beneath_io
from topdown_agent.service.models import ParamDef
from topdown_agent.service.packs.fields import Analyzer, FileParam, Modifications
from topdown_agent.service.specs import InputRole, ToolSpec

from .conftest import FakeClock

_HEADER = "\t".join(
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


def _render_tsv(rows: list[list[str]]) -> str:
    preamble = [
        "********************** Parameters **********************",
        "Proteoform-level cutoff type:\tFDR",
        "Proteoform-level cutoff value:\t0.01",
        "MIScore threshold:\t0.15",
        "********************** Results **********************",
        _HEADER,
    ]
    return "\n".join([*preamble, *("\t".join(r) for r in rows)]) + "\n"


def _write_fasta(path: Path) -> Path:
    lines = [
        ">sp|P04637|TP53_HUMAN p53",
        "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP",
    ]
    for idx in range(9):
        lines.extend([f">sp|P7000{idx}|BG{idx}_HUMAN bg", "MKKLLVVGGCCPPWWQQRRHHNNKKLLVVGGCCPPWWQQRRHHNN"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _synthetic_search_specs() -> dict[str, ToolSpec]:
    def _noop(_p: dict[str, Any], _i: tuple[Path, ...], _o: Path) -> list[str]:
        return ["noop"]

    tool = ToolSpec(
        name="synth-r2-search",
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
        family=("synth-r2", "search-engine"),
        capabilities=("psm_search",),
        analyzers=(Analyzer(analyzer="proteoform_table", files=("_proteoform.tsv",)),),
    )
    return {tool.name: tool}


def _wt_rows() -> list[list[str]]:
    return [
        [
            "s.msalign", "1", "101", "sp|P04637|TP53_HUMAN", "1", "60", "-", "-",
            "-.MEEPQS(D)[+14.0157]PSVEPPL.-", "NONE", "1", "+14.0157:[7]", "0", "-", "8", "1e-6", "0.002",
        ],
        [
            "s.msalign", "2", "102", "sp|P04637|TP53_HUMAN", "1", "60", "-", "-",
            "-.MEEPQS(D)[+14.0156]PSVEPPL.-", "NONE", "1", "+14.0156:[7]", "0", "-", "8", "1e-6", "0.002",
        ],
        [
            "s.msalign", "3", "500", "sp|P04637|TP53_HUMAN", "1", "60", "-", "-",
            "-.MEEPQSDPSVEPPL.-", "NONE", "0", "", "0", "-", "28", "1e-30", "0.0001",
        ],
    ]


def _top1_variant_rows() -> list[list[str]]:
    # Realistic top-1-per-scan engine: scan 101 WT row is replaced by VAR_D7E (not duplicated).
    return [
        [
            "s.msalign", "1", "101", "sp|P04637|TP53_HUMAN|VAR_D7E", "1", "60", "-", "-",
            "-.MEEPQSEPSVEPPL.-", "NONE", "0", "", "0", "-", "18", "1e-12", "0.0003",
        ],
        [
            "s.msalign", "2", "500", "sp|P04637|TP53_HUMAN", "1", "60", "-", "-",
            "-.MEEPQSDPSVEPPL.-", "NONE", "0", "", "0", "-", "28", "1e-30", "0.0001",
        ],
    ]


def test_sav_parser_baseline_tsv_enforces_root_anchor_and_fail_closed_confinement(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    (ws / "sub").mkdir(parents=True)
    outside.mkdir()

    var_tsv = ws / "var.tsv"
    var_tsv.write_text(_render_tsv(_top1_variant_rows()), encoding="utf-8")
    secret_tsv = outside / "secret.tsv"
    secret_tsv.write_text(_render_tsv(_wt_rows()), encoding="utf-8")
    symlink_tsv = ws / "link_base.tsv"
    symlink_tsv.symlink_to(secret_tsv)
    valid_rel_tsv = ws / "sub" / "base.tsv"
    valid_rel_tsv.write_text(_render_tsv(_wt_rows()), encoding="utf-8")

    parser = SavDisambiguationParser(min_delta_log10_evalue=1.0, min_fragment_support=4)

    # 1. Explicit root boundary must block outside baseline_tsv_path.
    with pytest.raises(beneath_io.BeneathPathError):
        parser.parse(var_tsv, context={"root": str(ws), "baseline_tsv_path": str(secret_tsv)})

    # 2. Active anchor scope must block outside baseline_tsv_path even when context omits anchor/root.
    with pytest.raises(beneath_io.BeneathPathError):
        beneath_io.call_with_anchor(
            ws, parser.parse, var_tsv, context={"baseline_tsv_path": str(secret_tsv)},
        )

    # 3. Missing both root and anchor must fail closed instead of falling back to '/'.
    with pytest.raises(beneath_io.BeneathPathError):
        parser.parse(var_tsv, context={"baseline_tsv_path": str(secret_tsv)})

    # 4. Symlinks and parent traversals inside boundary must be refused.
    with pytest.raises(beneath_io.BeneathPathError):
        parser.parse(var_tsv, context={"root": str(ws), "anchor": str(ws), "baseline_tsv_path": str(symlink_tsv)})
    with pytest.raises(beneath_io.BeneathPathError):
        parser.parse(var_tsv, context={"root": str(ws), "baseline_tsv_path": "../outside/secret.tsv"})

    # 5. Relative baseline_tsv_path resolves against eff_root (not CWD) and succeeds when confined.
    parsed = parser.parse(var_tsv, context={"root": str(ws), "baseline_tsv_path": "sub/base.tsv"})
    disamb = next(r for r in parsed.evidence if r.kind == "sav_disambiguation").payload
    assert disamb["competitor_source"] == "baseline_tsv_same_scan"
    assert disamb["verdict"] == "favors_sav"
    assert parsed.metrics["confirmed_sav_count"] == 1.0


@pytest.mark.asyncio
async def test_sav_mutation_top1_per_scan_disambiguates_via_plumbed_baseline_tsv_selection_and_heldout(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    base_fasta = _write_fasta(ws / "base.fasta")
    adapter = RegistryToolAdapter(specs=_synthetic_search_specs())
    pipe = PipelineSpec(
        pipeline_id="top1_sav_pipe",
        steps=(PipelineStepSpec(step_id="search", required_capabilities=("psm_search",)),),
    )

    class _Top1StepExecutor:
        async def execute_step(self, request: Any) -> StepExecutionOutcome:
            fasta_in = next((p for p in request.inputs if p.lower().endswith((".fasta", ".fa"))), "")
            is_var = "sav_variants" in Path(fasta_in).name
            rows = _top1_variant_rows() if is_var else _wt_rows()
            out_name = f"top1_{request.split}_proteoform.tsv"

            def _write() -> None:
                request.work_dir.mkdir(parents=True, exist_ok=True)
                (request.work_dir / out_name).write_text(_render_tsv(rows), encoding="utf-8")

            await asyncio.to_thread(_write)
            return StepExecutionOutcome(
                step_id=request.step_id, tool_name=request.tool_name, output_files=(out_name,),
            )

    parsers = ResultParserRegistry(load_builtins=False)
    executor = DeclarativePipelineExecutor(adapter=adapter, step_executor=_Top1StepExecutor(), parsers=parsers)
    harness = SearchHarness(
        adapter=adapter,
        executor=executor,
        clock=FakeClock(),
        split_provider=StaticSplitProvider(
            {"selection": ("sel.msalign", str(base_fasta)), "heldout": ("held.msalign", str(base_fasta))}
        ),
    )
    req = SearchRequest(
        run_id="top1-sav-e2e",
        program_name="sav_mutation",
        pipeline=pipe,
        inputs=("sel.msalign", str(base_fasta)),
        output_root=str(ws / "out"),
        budget=BudgetSpec(max_cycles=2, max_concurrency=1),
        objective="sav_disambiguation",
        workspace_anchor=str(ws),
    )
    with blockbuster_ctx():
        report = await harness.run(req, SavMutationProgram())

    assert report.stop_reason in (StopReason.CONVERGED, StopReason.BUDGET_EXHAUSTED)
    loaded = WorldState.load_checkpoint(Path(req.output_root), report.checkpoint_rel, anchor=ws)
    var_trials = [t for t in loaded.query_trials(split="selection") if isinstance(t.action, BuildVariantFastaAction)]
    assert len(var_trials) == 1
    assert var_trials[0].metrics["confirmed_sav_count"] == 1.0
    assert var_trials[0].verdict is not None and var_trials[0].verdict.kind is VerdictKind.ADOPTED
    disamb_recs = loaded.evidence.by_kind("sav_disambiguation")
    assert disamb_recs
    assert disamb_recs[0].payload["competitor_source"] == "baseline_tsv_same_scan"
    assert disamb_recs[0].payload["verdict"] == "favors_sav"
    assert report.heldout_result is not None
    assert report.heldout_result.adopted is True
    assert report.heldout_result.verdict.kind is VerdictKind.ADOPTED


@pytest.mark.asyncio
async def test_execute_options_passes_parser_context_with_builtin_analyzers_enabled(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    base_tsv = ws / "base_proteoform.tsv"
    base_tsv.write_text(_render_tsv(_wt_rows()), encoding="utf-8")
    adapter = RegistryToolAdapter(specs=_synthetic_search_specs())
    pipe = PipelineSpec(
        pipeline_id="ctx_pipe",
        steps=(PipelineStepSpec(step_id="search", required_capabilities=("psm_search",)),),
    )

    class _VarWriter:
        async def execute_step(self, request: Any) -> StepExecutionOutcome:
            out_name = "cand_proteoform.tsv"

            def _write() -> None:
                request.work_dir.mkdir(parents=True, exist_ok=True)
                (request.work_dir / out_name).write_text(_render_tsv(_top1_variant_rows()), encoding="utf-8")

            await asyncio.to_thread(_write)
            return StepExecutionOutcome(
                step_id=request.step_id, tool_name=request.tool_name, output_files=(out_name,),
            )

    parsers = ResultParserRegistry(load_builtins=True)
    parsers.register_extra("proteoform_table", SavDisambiguationParser())
    executor = DeclarativePipelineExecutor(adapter=adapter, step_executor=_VarWriter(), parsers=parsers)
    outcome = await executor.execute(
        pipe,
        config={"search": {}},
        inputs=("sel.msalign", str(_write_fasta(ws / "base.fasta"))),
        split="selection",
        work_dir=ws / "trials" / "t1",
        options=ExecuteOptions(
            anchor=str(ws),
            parser_context={"baseline_tsv_path": str(base_tsv), "root": str(ws), "anchor": str(ws)},
        ),
    )
    assert outcome.status is TrialStatus.OK
    assert outcome.metrics["confirmed_sav_count"] == 1.0


@pytest.mark.asyncio
async def test_deep_characterization_static_fasta_preserves_phase2_var_mod_file_authorization(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    base_fasta = _write_fasta(ws / "base.fasta")
    adapter = RegistryToolAdapter(specs=_synthetic_search_specs())
    pipe = PipelineSpec(
        pipeline_id="deep_static_fasta",
        steps=(
            PipelineStepSpec(
                step_id="search",
                required_capabilities=("psm_search",),
                static_inputs=(str(base_fasta),),
            ),
        ),
    )

    class _StaticDeepExecutor:
        async def execute_step(self, request: Any) -> StepExecutionOutcome:
            fasta_in = next((p for p in request.inputs if p.lower().endswith((".fasta", ".fa"))), "")
            has_var = "sav_variants" in Path(fasta_in).name
            has_mod = bool(request.params.get("var_mod_file"))
            rows = list(_top1_variant_rows() if has_var else _wt_rows())
            if has_mod:
                for offset in range(5):
                    rows.append([
                        "s.msalign", str(10 + offset), str(200 + offset), f"sp|P7000{offset}|BG{offset}_HUMAN",
                        "1", "45", "-", "-", "-.MKK[Methyl]LLVVGG.-", "NONE", "0", "", "1", "[K3:0.92]",
                        "15", "1e-11", "0.001",
                    ])
            out_name = f"deep_{request.split}_proteoform.tsv"

            def _write() -> None:
                request.work_dir.mkdir(parents=True, exist_ok=True)
                (request.work_dir / out_name).write_text(_render_tsv(rows), encoding="utf-8")

            await asyncio.to_thread(_write)
            return StepExecutionOutcome(
                step_id=request.step_id, tool_name=request.tool_name, output_files=(out_name,),
            )

    parsers = ResultParserRegistry(load_builtins=False)
    executor = DeclarativePipelineExecutor(adapter=adapter, step_executor=_StaticDeepExecutor(), parsers=parsers)
    harness = SearchHarness(
        adapter=adapter,
        executor=executor,
        clock=FakeClock(),
        split_provider=StaticSplitProvider({"selection": ("sel.msalign",), "heldout": ("held.msalign",)}),
    )
    req = SearchRequest(
        run_id="deep-static-auth",
        program_name="deep_characterization",
        pipeline=pipe,
        inputs=("sel.msalign",),
        output_root=str(ws / "out"),
        budget=BudgetSpec(max_cycles=4, max_concurrency=1),
        objective="balanced",
        metadata={"require_paired_stats": False},
        workspace_anchor=str(ws),
    )
    with blockbuster_ctx():
        report = await harness.run(req, DeepCharacterizationProgram(require_paired_stats=False))

    loaded = WorldState.load_checkpoint(Path(req.output_root), report.checkpoint_rel, anchor=ws)
    ptm_trials = [t for t in loaded.query_trials(split="selection") if isinstance(t.action, GenerateModTableAction)]
    sav_trials = [t for t in loaded.query_trials(split="selection") if isinstance(t.action, BuildVariantFastaAction)]
    assert ptm_trials and ptm_trials[0].verdict is not None and ptm_trials[0].verdict.kind is VerdictKind.ADOPTED
    assert len(sav_trials) == 1
    assert sav_trials[0].status is TrialStatus.OK, f"SAV trial failed: {sav_trials[0].error}"
    assert "var_mod_file" in sav_trials[0].authorized_file_params.get("search", ())
    assert sav_trials[0].metrics["confirmed_sav_count"] == 1.0
    assert report.heldout_result is not None and report.heldout_result.adopted is True


def test_consecutive_build_variant_fasta_replaces_prior_variant_static_input(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    base_fasta = _write_fasta(ws / "base.fasta")
    adapter = RegistryToolAdapter(specs=_synthetic_search_specs())
    pipe = PipelineSpec(
        pipeline_id="static_chain",
        steps=(
            PipelineStepSpec(
                step_id="search",
                required_capabilities=("psm_search",),
                static_inputs=(str(base_fasta),),
            ),
        ),
    )
    handler = BuildVariantFastaActionHandler(adapter, max_expansion_ratio=1.25)
    state = WorldState("chain-run", "sav_mutation")

    ctx1 = ActionContext(
        trial_id="t1", base_config={"search": {}}, pipeline=pipe, inputs=("sel.msalign",),
        work_dir=ws / "out" / "trials" / "t1", workspace_anchor=str(ws), state=state,
    )
    res1 = handler.resolve(
        BuildVariantFastaAction(
            base_fasta=str(base_fasta),
            variants=({"accession": "P04637", "position": 7, "ref": "D", "alt": "E"},),
            output_name="sav_variants_c1.fasta",
        ),
        ctx1,
    )
    expected_c1 = str(ctx1.work_dir / "sav_variants_c1.fasta")
    assert res1.pipeline.steps[0].static_inputs == (expected_c1,)

    # Second BuildVariantFastaAction runs on cloned pipeline whose static_inputs hold sav_variants_c1.fasta.
    ctx2 = ActionContext(
        trial_id="t2", base_config={"search": {}}, pipeline=res1.pipeline, inputs=("sel.msalign",),
        work_dir=ws / "out" / "trials" / "t2", workspace_anchor=str(ws), state=state,
    )
    res2 = handler.resolve(
        BuildVariantFastaAction(
            base_fasta=str(base_fasta),
            variants=({"accession": "P04637", "position": 21, "ref": "D", "alt": "E"},),
            output_name="sav_variants_c2.fasta",
        ),
        ctx2,
    )
    expected_c2 = str(ctx2.work_dir / "sav_variants_c2.fasta")
    assert res2.pipeline.pipeline_id != res1.pipeline.pipeline_id
    assert res2.pipeline.steps[0].static_inputs == (expected_c2,)

    # Changing step identity across pipeline clones must drop inherited authorized_file_params.
    changed_pipe = PipelineSpec(
        pipeline_id="alt_tool_pipe",
        steps=(PipelineStepSpec(step_id="search", required_capabilities=("psm_search",), tool_name="other-tool"),),
    )
    assert _inherit_authorized_params(pipe, changed_pipe, {"search": ("var_mod_file",)}, {}) == {}
    assert _inherit_authorized_params(pipe, res1.pipeline, {"search": ("var_mod_file",)}, {}) == {
        "search": ("var_mod_file",)
    }
