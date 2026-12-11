"""Card 3 tests: sav_mutation plugin, confined variant FASTA builder, and targeted SAV judge."""
from __future__ import annotations

import math
import os
import subprocess
import sys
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
    EvidenceRecord,
    PipelineSpec,
    PipelineStepSpec,
    RegistryToolAdapter,
    ResultParserRegistry,
    SavDisambiguationJudge,
    SavDisambiguationParser,
    SavJudgeConfig,
    SavMutationPolicy,
    SavMutationProgram,
    SearchHarness,
    SearchRequest,
    StaticSplitProvider,
    StopReason,
    TrialNode,
    TrialStatus,
    VerdictKind,
    WorldState,
    default_registry,
)
from topdown_agent.runtime.search_harness.programs._sav_parser import (
    read_confined_fasta,
    read_confined_variant_table,
)
from topdown_agent.runtime.search_harness.protocols import StepExecutionOutcome
from topdown_agent.service.beneath_io import BeneathPathError
from topdown_agent.service.models import ParamDef
from topdown_agent.service.packs.fields import Analyzer, FileParam
from topdown_agent.service.specs import InputRole, ToolSpec

from .conftest import FakeClock

_SAV_TSV_HEADER = "\t".join(
    [
        "Data file name",
        "Prsm ID",
        "Scan(s)",
        "Protein accession",
        "First residue",
        "Last residue",
        "Proteoform",
        "#matched fragment ions",
        "E-value",
        "Proteoform-level Q-value",
    ]
)


def _sample_sav_tsv(rows: list[list[str]]) -> str:
    preamble = [
        "********************** Parameters **********************",
        "Proteoform-level cutoff type:\tFDR",
        "Proteoform-level cutoff value:\t0.01",
        "********************** Results **********************",
        _SAV_TSV_HEADER,
    ]
    return "\n".join([*preamble, *("\t".join(r) for r in rows)]) + "\n"


def _write_sample_fasta(path: Path, n_extra: int = 7) -> Path:
    records = [
        ">sp|P04637|TP53_HUMAN Cellular tumor antigen p53",
        "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP",
        ">sp|P69905|HBA_HUMAN Hemoglobin subunit alpha",
        "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHG",
    ]
    for idx in range(n_extra):
        records.append(f">sp|P9000{idx}|BG{idx}_HUMAN Background protein {idx}")
        records.append("MKKLLVVGGCCPPWWQQRRHHNNKKLLVVGGCCPPWWQQRRHHNN")
    path.write_text("\n".join(records) + "\n", encoding="utf-8")
    return path


def _synthetic_positional_sav_specs() -> dict[str, ToolSpec]:
    def _noop(_p: dict[str, Any], _i: tuple[Path, ...], _o: Path) -> list[str]:
        return ["noop"]

    tool = ToolSpec(
        name="synth-pos-sav",
        default_binary="/bin/true",
        version="1.0",
        supported_input_extensions=(".msalign", ".fasta", ".fa"),
        inputs=(
            InputRole(role="spectra", extensions=(".msalign",)),
            InputRole(role="database", extensions=(".fasta", ".fa"), type="fasta"),
        ),
        param_defs={
            "mass_tol_ppm": ParamDef(
                name="mass_tol_ppm", type="float", default=10.0, min_value=1.0, max_value=30.0, effect="result",
            ),
        },
        expected_output_patterns=("*_proteoform.tsv",),
        build_command=_noop,
        family=("synth-sav", "search-engine"),
        capabilities=("psm_search",),
        analyzers=(Analyzer(analyzer="proteoform_table", files=("_proteoform.tsv",)),),
    )
    return {tool.name: tool}


def _synthetic_param_fasta_specs(*, via_input_role: bool = False) -> dict[str, ToolSpec]:
    def _noop(_p: dict[str, Any], _i: tuple[Path, ...], _o: Path) -> list[str]:
        return ["noop"]

    if via_input_role:
        inputs = (
            InputRole(role="spectra", extensions=(".mzml",)),
            InputRole(role="database", extensions=(), type="fasta", as_="param:database_path"),
        )
        file_params: tuple[FileParam, ...] = ()
        param_name = "database_path"
    else:
        inputs = (InputRole(role="spectra", extensions=(".mzml",)),)
        file_params = (FileParam(param="fasta_db", format="fasta"),)
        param_name = "fasta_db"

    tool = ToolSpec(
        name="synth-param-sav",
        default_binary="/bin/true",
        version="1.0",
        supported_input_extensions=(".mzml",),
        inputs=inputs,
        file_params=file_params,
        param_defs={
            param_name: ParamDef(name=param_name, type="str", default=""),
            "mass_tol_ppm": ParamDef(
                name="mass_tol_ppm", type="float", default=15.0, min_value=2.0, max_value=40.0, effect="result",
            ),
        },
        expected_output_patterns=("*_proteoform.tsv",),
        build_command=_noop,
        family=("synth-param-sav", "search-engine"),
        capabilities=("psm_search",),
        analyzers=(Analyzer(analyzer="proteoform_table", files=("_proteoform.tsv",)),),
    )
    return {tool.name: tool}


def _make_trial(
    trial_id: str,
    metrics: dict[str, float],
    *,
    status: TrialStatus = TrialStatus.OK,
    split: str = "selection",
    phase: str = "sav_mutation",
) -> TrialNode:
    return TrialNode(
        trial_id=trial_id,
        parent_id=None,
        phase=phase,
        cycle=1,
        split=split,
        action=BuildVariantFastaAction(base_fasta="db.fasta", variants=(), output_name="var.fasta"),
        config={"search": {}},
        metrics=metrics,
        artifacts={"search": "out_proteoform.tsv"},
        status=status,
    )


class _VariantAwareStepExecutor:
    """Async StepExecutor writing proteoform TSVs reflecting WT vs variant FASTA hits."""

    def __init__(self, *, favors_sav: bool = True, output_suffix: str = "_proteoform.tsv") -> None:
        self.calls: list[tuple[tuple[str, ...], dict[str, Any], str]] = []
        self._favors_sav = favors_sav
        self._output_suffix = output_suffix

    async def execute_step(self, request: Any) -> StepExecutionOutcome:
        import asyncio

        self.calls.append((tuple(request.inputs), dict(request.params), request.split))
        fasta_str = next((p for p in request.inputs if p.lower().endswith((".fasta", ".fa"))), "")
        if not fasta_str:
            fasta_str = str(request.params.get("database_path") or request.params.get("fasta_db") or "")
        is_variant = "sav_variants" in Path(fasta_str).name or "var_" in Path(fasta_str).name
        rows = [
            [
                "s.msalign", "1", "201", "sp|P04637|TP53_HUMAN", "1", "60",
                "-.MEEPQS(D)[+14.0157]PSVEPPLSQETFSDLWK.-", "8", "1e-6", "0.002",
            ],
            [
                "s.msalign", "2", "202", "sp|P04637|TP53_HUMAN", "1", "60",
                "-.MEEPQS(D)[+14.0155]PSVEPPLSQETFSDLWK.-", "7", "1e-6", "0.002",
            ],
        ]
        if is_variant:
            var_e = "1e-12" if self._favors_sav else "1e-5"
            var_frags = "18" if self._favors_sav else "2"
            rows.append(
                [
                    "s.msalign", "3", "201", "sp|P04637|TP53_HUMAN|VAR_D7E", "1", "60",
                    "-.MEEPQSEPSVEPPLSQETFSDLWK.-", var_frags, var_e, "0.0005",
                ]
            )
        out_name = f"sample_{request.split}{self._output_suffix}"

        def _write() -> None:
            request.work_dir.mkdir(parents=True, exist_ok=True)
            (request.work_dir / out_name).write_text(_sample_sav_tsv(rows), encoding="utf-8")

        await asyncio.to_thread(_write)
        return StepExecutionOutcome(
            step_id=request.step_id,
            tool_name=request.tool_name,
            status="ok",
            output_files=(out_name,),
            elapsed_s=0.05,
        )


def test_sav_disambiguation_parser_distinguishes_isobaric_methyl_vs_d_to_e_and_oxidation_vs_a_to_s(
    tmp_path: Path,
) -> None:
    rows = [
        # +14.016 Da Methyl vs D7E: variant strongly beats WT (+6 log10 E-value, 18 fragments) -> favors_sav
        [
            "s.msalign", "1", "101", "sp|P04637|TP53_HUMAN", "1", "60",
            "-.MEEPQS(D)[Methyl]PSVEPPL.-", "7", "1e-6", "0.001",
        ],
        [
            "s.msalign", "2", "101", "sp|P04637|TP53_HUMAN|VAR_D7E", "1", "60",
            "-.MEEPQSEPSVEPPL.-", "18", "1e-12", "0.0001",
        ],
        # +15.995 Da Oxidation vs A6S: WT Oxidation beats variant (-4 log10 E-value) -> favors_ptm
        [
            "s.msalign", "3", "102", "sp|P69905|HBA_HUMAN", "1", "60",
            "-.MVLSP(A)[Oxidation]DKTNVK.-", "16", "1e-11", "0.0005",
        ],
        [
            "s.msalign", "4", "102", "var|sp|P69905|HBA_HUMAN|A6S", "1", "60",
            "-.MVLSPSDKTNVK.-", "10", "1e-7", "0.002",
        ],
        # Weak fragment support -> ambiguous
        [
            "s.msalign", "5", "103", "sp|P90000|BG0_HUMAN", "1", "45",
            "-.MKKLL(G)[+14.0156]VCCPP.-", "6", "1e-6", "0.003",
        ],
        [
            "s.msalign", "6", "103", "sp|P90000|BG0_HUMAN|VAR_G6A", "1", "45",
            "-.MKKLLAVCCPP.-", "2", "1e-8", "0.001",
        ],
        # Decoy row ignored
        [
            "s.msalign", "7", "104", "DECOY_sp|P04637|TP53_HUMAN|VAR_D7E", "1", "60",
            "-.MEEPQSEPSVEPPL.-", "25", "1e-20", "0.0",
        ],
    ]
    tsv = tmp_path / "sav_proteoform.tsv"
    tsv.write_text(_sample_sav_tsv(rows), encoding="utf-8")

    parser = SavDisambiguationParser(min_delta_log10_evalue=1.0, min_fragment_support=4)
    parsed = parser.parse(
        tsv,
        context={
            "source_trial_id": "t1",
            "artifact_rel": "sav_proteoform.tsv",
            "expansion_ratio": 1.15,
            "truncated_by_cap": False,
        },
    )
    m = parsed.metrics
    assert all(math.isfinite(v) for v in m.values())
    assert m["variant_proteoform_count"] == 3.0
    assert m["confirmed_sav_count"] == 1.0
    assert m["disambiguated_sav_count"] == 1.0
    assert m["mean_delta_log10_evalue"] == pytest.approx(6.0, abs=1e-4)
    assert m["mean_fragment_support"] == pytest.approx(18.0, abs=1e-4)
    assert m["expansion_ratio"] == pytest.approx(1.15, abs=1e-6)
    assert m["truncated_by_cap"] == 0.0

    disamb = {
        rec.payload["mutation"]: rec.payload
        for rec in parsed.evidence
        if rec.kind == "sav_disambiguation"
    }
    assert disamb["D7E"]["verdict"] == "favors_sav"
    assert disamb["D7E"]["delta_log10_evalue"] == pytest.approx(6.0, abs=1e-4)
    assert disamb["D7E"]["fragment_support"] == 18
    assert any(a["ptm_id"] == "methyl" for a in disamb["D7E"]["ptm_ambiguities"])
    assert disamb["D7E"]["comparability_scope"] == "variant_targeted"
    assert disamb["A6S"]["verdict"] == "favors_ptm"
    assert any(a["ptm_id"] == "oxidation" for a in disamb["A6S"]["ptm_ambiguities"])
    assert disamb["G6A"]["verdict"] == "ambiguous"


def test_sav_disambiguation_judge_enforces_expansion_cap_finiteness_and_targeted_only_red_test() -> None:
    judge = SavDisambiguationJudge(
        SavJudgeConfig(
            max_expansion_ratio=1.25, min_confirmed_savs=1, min_delta_log10_evalue=1.5, min_fragment_support=6,
        )
    )
    with pytest.raises(AttributeError):
        judge.config = SavJudgeConfig()  # type: ignore[misc]  # verify SavDisambiguationJudge immutability

    over_cap = _make_trial(
        "t_over",
        {
            "confirmed_sav_count": 5.0, "disambiguated_sav_count": 5.0, "mean_delta_log10_evalue": 8.0,
            "mean_fragment_support": 20.0, "expansion_ratio": 1.40, "proteoform_pass_count": 5000.0,
        },
    )
    res_over = judge.evaluate_selection(None, over_cap)
    assert not res_over.adopted
    assert res_over.verdict.kind in (VerdictKind.INCOMPARABLE, VerdictKind.REJECTED)
    assert res_over.verdict.stats.get("comparability_scope") == "variant_targeted"

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_trial = _make_trial(
            "t_nan",
            {
                "confirmed_sav_count": 2.0, "disambiguated_sav_count": 2.0,
                "mean_delta_log10_evalue": bad_val, "mean_fragment_support": 12.0, "expansion_ratio": 1.10,
            },
        )
        res_bad = judge.evaluate_selection(None, bad_trial)
        assert not res_bad.adopted
        assert res_bad.verdict.kind in (VerdictKind.INCOMPARABLE, VerdictKind.REJECTED)

    inc_trial = _make_trial(
        "t_inc",
        {
            "confirmed_sav_count": 2.0, "mean_delta_log10_evalue": 4.0,
            "mean_fragment_support": 12.0, "expansion_ratio": 1.10, "incomparable": 1.0,
        },
    )
    assert judge.evaluate_selection(None, inc_trial).verdict.kind is VerdictKind.INCOMPARABLE

    # Global PFM count inflation alone MUST NOT trigger adoption when targeted SAV thresholds fail.
    global_only = _make_trial(
        "t_global",
        {
            "proteoform_pass_count": 9999.0, "primary": 9999.0, "confirmed_sav_count": 0.0,
            "disambiguated_sav_count": 0.0, "mean_delta_log10_evalue": 0.2,
            "mean_fragment_support": 2.0, "expansion_ratio": 1.10,
        },
    )
    res_global = judge.evaluate_selection(None, global_only)
    assert not res_global.adopted and res_global.verdict.kind is VerdictKind.REJECTED

    good_sav = _make_trial(
        "t_good",
        {
            "confirmed_sav_count": 1.0, "disambiguated_sav_count": 1.0,
            "mean_delta_log10_evalue": 5.5, "mean_fragment_support": 15.0, "expansion_ratio": 1.12,
        },
    )
    res_good = judge.evaluate_selection(None, good_sav)
    assert res_good.adopted and res_good.verdict.kind is VerdictKind.ADOPTED
    assert res_good.verdict.stats.get("comparability_scope") == "variant_targeted"

    base_held = _make_trial(
        "hb",
        {"confirmed_sav_count": 0.0, "mean_delta_log10_evalue": 0.0, "mean_fragment_support": 0.0},
        split="heldout",
    )
    inc_held = _make_trial(
        "hi",
        {
            "confirmed_sav_count": 1.0, "disambiguated_sav_count": 1.0,
            "mean_delta_log10_evalue": 4.2, "mean_fragment_support": 12.0, "expansion_ratio": 1.12,
        },
        split="heldout",
    )
    res_held = judge.evaluate_heldout(base_held, inc_held)
    assert res_held.adopted and res_held.verdict.stats.get("comparability_scope") == "variant_targeted"


def test_build_variant_fasta_handler_security_and_anchor_isolation(tmp_path: Path) -> None:
    workspace, outside = tmp_path / "ws", tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    base_fasta = _write_sample_fasta(workspace / "base.fasta")
    outside_fasta = _write_sample_fasta(outside / "secret.fasta")
    symlink_fasta = workspace / "link.fasta"
    symlink_fasta.symlink_to(outside_fasta)
    outside_vcf = outside / "secret.vcf"
    vcf_line = "1\t10\t.\tG\tA\t.\tPASS\tANN=A|missense|MOD|TP53|P04637|t|1|c|p.Asp7Glu\n"
    outside_vcf.write_text(vcf_line, encoding="utf-8")
    symlink_vcf = workspace / "link.vcf"
    symlink_vcf.symlink_to(outside_vcf)
    fifo_vcf = workspace / "evil.vcf"
    os.mkfifo(fifo_vcf)

    adapter = RegistryToolAdapter(specs=_synthetic_positional_sav_specs())
    pipe = PipelineSpec(
        pipeline_id="sav_sec", steps=(PipelineStepSpec(step_id="search", required_capabilities=("psm_search",)),),
    )
    handler = BuildVariantFastaActionHandler(adapter, max_expansion_ratio=1.25)
    state = WorldState("sec-run", "sav_mutation")
    ctx = ActionContext(
        trial_id="t1", base_config={"search": {}}, pipeline=pipe,
        inputs=("sample.msalign", str(base_fasta)), work_dir=workspace / "run" / "trials" / "t1",
        workspace_anchor=str(workspace), state=state,
    )
    sample_var = ({"accession": "P04637", "position": 7, "ref": "D", "alt": "E"},)

    for bad_name in ("../evil.fasta", "sub/evil.fasta", "evil\\x.fasta", "CON.fasta", "evil.txt", "evil\x00.fasta"):
        with pytest.raises(BeneathPathError):
            handler.resolve(BuildVariantFastaAction(str(base_fasta), sample_var, bad_name), ctx)

    escaped_ctx = ActionContext(
        trial_id="t1", base_config={"search": {}}, pipeline=pipe,
        inputs=("sample.msalign", str(base_fasta)), work_dir=outside / "trials" / "t1",
        workspace_anchor=str(workspace), state=state,
    )
    with pytest.raises(BeneathPathError):
        handler.resolve(BuildVariantFastaAction(str(base_fasta), sample_var, "safe_var.fasta"), escaped_ctx)

    for bad_fasta in (outside_fasta, symlink_fasta):
        with pytest.raises(BeneathPathError):
            read_confined_fasta(bad_fasta, anchor=workspace)
        with pytest.raises(BeneathPathError):
            handler.resolve(BuildVariantFastaAction(str(bad_fasta), sample_var, "safe_var.fasta"), ctx)

    for bad_table in (outside_vcf, symlink_vcf, fifo_vcf):
        with pytest.raises(BeneathPathError):
            read_confined_variant_table(bad_table, anchor=workspace)


@pytest.mark.parametrize("via_input_role", [False, True])
def test_build_variant_fasta_handler_updates_fasta_params_and_enforces_ratio_cap(
    tmp_path: Path, via_input_role: bool,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    base_fasta = _write_sample_fasta(workspace / "base.fasta", n_extra=6)  # 8 base proteins -> ratio 1.25 allows 2 vars

    specs = _synthetic_param_fasta_specs(via_input_role=via_input_role)
    adapter = RegistryToolAdapter(specs=specs)
    pipe = PipelineSpec(
        pipeline_id="param_fasta_pipe",
        steps=(PipelineStepSpec(step_id="search", required_capabilities=("psm_search",)),),
    )
    handler = BuildVariantFastaActionHandler(
        adapter, max_variants_per_protein=5, max_total_variants=20, max_expansion_ratio=1.25,
    )
    ctx = ActionContext(
        trial_id="t1",
        base_config={"search": {}},
        pipeline=pipe,
        inputs=("sample.mzml",),
        work_dir=workspace / "run" / "trials" / "t1",
        workspace_anchor=str(workspace),
        state=WorldState("run-param", "sav_mutation"),
    )
    act = BuildVariantFastaAction(
        base_fasta=str(base_fasta),
        variants=(
            {"accession": "P04637", "position": 7, "ref": "D", "alt": "E"},
            {"accession": "P04637", "position": 21, "ref": "D", "alt": "E"},
            {"accession": "P69905", "position": 6, "ref": "A", "alt": "S"},
        ),
        output_name="targeted_var.fasta",
    )
    res = handler.resolve(act, ctx)
    expected_param = "database_path" if via_input_role else "fasta_db"
    assert res.authorized_file_params == {"search": (expected_param,)}
    written = Path(res.config["search"][expected_param])
    assert written.is_file() and written.name == "targeted_var.fasta"
    assert "|VAR_D7E" in written.read_text(encoding="utf-8")
    assert res.extra_metrics["base_proteins"] == 8.0
    assert res.extra_metrics["variants_written"] == 2.0
    assert res.extra_metrics["expansion_ratio"] == pytest.approx(1.25, abs=1e-6)
    assert res.extra_metrics["truncated_by_cap"] == 1.0
    assert any(ev.kind == "sav_variant_fasta" for ev in res.extra_evidence)
    assert any(ev.kind == "sav_candidate" for ev in res.extra_evidence)

    # Validate that RegistryToolAdapter accepts the authorized FASTA parameter override.
    from topdown_agent.runtime.search_harness.tool_adapter import ValidationOptions

    checked = adapter.validate_params(
        "synth-param-sav",
        res.config["search"],
        options=ValidationOptions(authorized_file_params=res.authorized_file_params["search"]),
    )
    assert checked[expected_param] == str(written)


def _seed_blind_shift_state(run_id: str) -> WorldState:
    state = WorldState(run_id, "sav_mutation")
    entries = (
        ("b0:cal", {"center_mass_da": 0.04, "support": 10, "candidate_residues": ["D"], "proteins": ["P04637"]}, 0.9),
        ("b0:iso", {"center_mass_da": 1.00235, "support": 8, "candidate_residues": ["D"], "proteins": ["P04637"]}, 0.9),
        (
            "b0:real14",
            {
                "center_mass_da": 14.0157, "support": 5, "candidate_residues": ["D"],
                "proteins": ["P04637"], "intervals": [{"accession": "P04637", "start": 1, "end": 12}],
            },
            0.95,
        ),
    )
    for eid, payload, conf in entries:
        state.evidence.add(
            EvidenceRecord(
                evidence_id=eid, kind="ptm_shift_cluster", source_trial_id="base_0",
                payload=payload, confidence=conf, artifact_rel="base.tsv",
            )
        )
    return state


@pytest.mark.asyncio
async def test_sav_mutation_entry_a_blind_shift_filters_artifacts_and_runs_under_blockbuster(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    base_fasta = _write_sample_fasta(workspace / "base.fasta", n_extra=8)
    adapter = RegistryToolAdapter(specs=_synthetic_positional_sav_specs())
    pipe = PipelineSpec(
        pipeline_id="sav_blind_pipe",
        steps=(PipelineStepSpec(step_id="search", required_capabilities=("psm_search",)),),
    )
    state = _seed_blind_shift_state("blind-sav")
    out_root = workspace / "run_blind"
    req = SearchRequest(
        run_id="blind-sav", program_name="sav_mutation", pipeline=pipe,
        inputs=("sample.msalign", str(base_fasta)), output_root=str(out_root),
        budget=BudgetSpec(max_cycles=2, max_concurrency=1), objective="sav_disambiguation",
        workspace_anchor=str(workspace),
    )
    program = SavMutationProgram(max_expansion_ratio=1.25)
    policy = program.build_policy(adapter, req)
    assert isinstance(policy, SavMutationPolicy)

    with blockbuster_ctx():
        actions = await policy.propose(state, (), phase="sav_mutation", cycle=1, max_candidates=2)

    assert len(actions) == 1 and isinstance(actions[0], BuildVariantFastaAction)
    assert any(
        v["accession"] == "P04637" and v["position"] == 7 and v["ref"] == "D" and v["alt"] == "E"
        for v in actions[0].variants
    )

    state.save_checkpoint(out_root, anchor=workspace)
    executor = DeclarativePipelineExecutor(
        adapter=adapter, step_executor=_VariantAwareStepExecutor(favors_sav=True),
        parsers=ResultParserRegistry(load_builtins=False),
    )
    harness = SearchHarness(
        adapter=adapter, executor=executor, clock=FakeClock(),
        split_provider=StaticSplitProvider(
            {"selection": ("sel.msalign", str(base_fasta)), "heldout": ("held.msalign", str(base_fasta))}
        ),
    )
    with blockbuster_ctx():
        report = await harness.run(req, program)

    assert report.stop_reason in (StopReason.CONVERGED, StopReason.BUDGET_EXHAUSTED)
    assert report.heldout_result is not None and report.heldout_result.adopted
    assert report.heldout_result.verdict.stats.get("comparability_scope") == "variant_targeted"
    loaded = WorldState.load_checkpoint(out_root, report.checkpoint_rel, anchor=workspace)
    assert {"sav_variant_fasta", "sav_candidate", "sav_disambiguation"}.issubset(
        {rec.kind for rec in loaded.evidence.all_records()}
    )
    assert executor.parsers.get_all("proteoform_table") == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("use_real_specs", [False, True])
async def test_sav_mutation_entry_b_local_vcf_runs_on_synthetic_and_real_tool_specs(
    tmp_path: Path, use_real_specs: bool,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    base_fasta = _write_sample_fasta(workspace / "base.fasta", n_extra=8)
    vcf_path = workspace / "local_variants.vcf"
    vcf_path.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr17\t7579472\t.\tG\tC\t.\tPASS\tANN=C|missense_variant|MODERATE|TP53|P04637|tx|1|c.21G>C|p.Asp7Glu\n",
        encoding="utf-8",
    )

    if use_real_specs:
        adapter = RegistryToolAdapter()
        candidates = [
            name
            for name in adapter.find_tools(families=("top-down", "search-engine"))
            if any(a.analyzer == "proteoform_table" for a in getattr(adapter.get_spec(name), "analyzers", ()))
        ]
        assert candidates, "expected a real top-down search-engine spec with proteoform_table analyzer"
        pipe = PipelineSpec(
            pipeline_id="real_sav_pipe",
            steps=(PipelineStepSpec(step_id="search", tool_name=candidates[0]),),
        )
    else:
        adapter = RegistryToolAdapter(specs=_synthetic_positional_sav_specs())
        pipe = PipelineSpec(
            pipeline_id="synth_sav_pipe",
            steps=(PipelineStepSpec(step_id="search", required_capabilities=("psm_search",)),),
        )

    reg = default_registry()
    reg.preflight("sav_mutation", adapter, pipe)
    program = reg.get("sav_mutation")
    assert isinstance(program, SavMutationProgram)
    assert "build_variant_fasta" in program.metadata.supported_actions
    assert "sav_disambiguation" in program.metadata.supported_objectives
    assert "confirmed_sav_count" in program.metadata.metric_dimensions

    resolved_tool = adapter.resolve_step_tool(pipe.steps[0])
    spec = adapter.get_spec(resolved_tool)
    pf_analyzer = next(a for a in getattr(spec, "analyzers", ()) if a.analyzer == "proteoform_table")
    step_exec = _VariantAwareStepExecutor(favors_sav=True, output_suffix=pf_analyzer.files[0])
    executor = DeclarativePipelineExecutor(
        adapter=adapter, step_executor=step_exec, parsers=ResultParserRegistry(load_builtins=False),
    )
    harness = SearchHarness(adapter=adapter, executor=executor, clock=FakeClock())
    req = SearchRequest(
        run_id=f"sav-vcf-{'real' if use_real_specs else 'synth'}",
        program_name="sav_mutation",
        pipeline=pipe,
        inputs=("sample.msalign", str(base_fasta)),
        output_root=str(workspace / f"run_vcf_{use_real_specs}"),
        budget=BudgetSpec(max_cycles=2, max_concurrency=1),
        objective="sav_disambiguation",
        metadata={"variant_table_path": str(vcf_path)},
        workspace_anchor=str(workspace),
    )
    with blockbuster_ctx():
        report = await harness.run(req, program)

    assert report.stop_reason in (StopReason.CONVERGED, StopReason.BUDGET_EXHAUSTED)
    loaded = WorldState.load_checkpoint(Path(req.output_root), report.checkpoint_rel, anchor=workspace)
    variant_trials = [
        t for t in loaded.query_trials(split="selection") if isinstance(t.action, BuildVariantFastaAction)
    ]
    assert len(variant_trials) == 1
    assert variant_trials[0].metrics["confirmed_sav_count"] == 1.0
    assert variant_trials[0].verdict is not None and variant_trials[0].verdict.kind is VerdictKind.ADOPTED
    assert variant_trials[0].verdict.stats.get("comparability_scope") == "variant_targeted"


@pytest.mark.asyncio
async def test_sav_mutation_gracefully_skips_with_sav_skip_evidence_when_no_candidates(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    base_fasta = _write_sample_fasta(workspace / "base.fasta", n_extra=6)
    adapter = RegistryToolAdapter(specs=_synthetic_positional_sav_specs())
    pipe = PipelineSpec(
        pipeline_id="sav_empty_pipe",
        steps=(PipelineStepSpec(step_id="search", required_capabilities=("psm_search",)),),
    )

    class _NoShiftExecutor:
        def __init__(self) -> None:
            self.calls = 0

        async def execute_step(self, request: Any) -> StepExecutionOutcome:
            import asyncio

            self.calls += 1
            rows = [
                ["s.msalign", "1", "10", "sp|P04637|TP53_HUMAN", "1", "60", "-.MEEPQSDPSV.-", "10", "1e-9", "0.001"]
            ]
            out_name = "clean_proteoform.tsv"

            def _write() -> None:
                request.work_dir.mkdir(parents=True, exist_ok=True)
                (request.work_dir / out_name).write_text(_sample_sav_tsv(rows), encoding="utf-8")

            await asyncio.to_thread(_write)
            return StepExecutionOutcome(step_id=request.step_id, tool_name=request.tool_name, output_files=(out_name,))

    step_exec = _NoShiftExecutor()
    executor = DeclarativePipelineExecutor(
        adapter=adapter, step_executor=step_exec, parsers=ResultParserRegistry(load_builtins=False),
    )
    harness = SearchHarness(adapter=adapter, executor=executor, clock=FakeClock())
    req = SearchRequest(
        run_id="sav-empty",
        program_name="sav_mutation",
        pipeline=pipe,
        inputs=("sample.msalign", str(base_fasta)),
        output_root=str(workspace / "run_empty"),
        budget=BudgetSpec(max_cycles=3, max_concurrency=1),
        objective="sav_disambiguation",
        workspace_anchor=str(workspace),
    )
    report = await harness.run(req, SavMutationProgram())
    assert report.stop_reason is StopReason.CONVERGED
    assert report.cycles_completed == 0
    assert step_exec.calls == 1  # only baseline ran; 0 wasted SAV trials
    loaded = WorldState.load_checkpoint(Path(req.output_root), report.checkpoint_rel, anchor=workspace)
    skips = loaded.evidence.by_kind("sav_skip")
    assert len(skips) == 1
    assert skips[0].payload["reason"] == "no_sav_candidates"


def test_clean_subprocess_cold_start_and_zero_tool_name_literals() -> None:
    repo = Path(__file__).resolve().parents[3]
    probe = (
        "import sys, time; t=time.perf_counter(); "
        "import topdown_agent.runtime.search_harness; "
        "mods=('langchain_core','langchain_openai','langchain_anthropic','openai','anthropic'); "
        "heavy=[m for m in mods if m in sys.modules]; "
        "print(f'{time.perf_counter()-t:.4f}|{heavy}')"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", probe],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )
    elapsed_s, heavy_str = proc.stdout.strip().split("|", 1)
    assert float(elapsed_s) < 1.0
    assert heavy_str == "[]"

    lint = subprocess.run(
        [sys.executable, "ci/check_tool_name_literals.py"],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=False,
    )
    assert lint.returncode == 0, lint.stdout + lint.stderr
