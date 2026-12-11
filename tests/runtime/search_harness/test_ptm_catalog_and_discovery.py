"""Card 2 tests: unified PTM catalog, shift clustering, and ptm_discovery plugin."""
from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Any

import pytest
from blockbuster import blockbuster_ctx

from topdown_agent.analysis import ptm_discovery as analysis_ptm
from topdown_agent.path_bounds import PathBoundsError
from topdown_agent.runtime.ptm_format import PTMFormatError, parse_modifications
from topdown_agent.runtime.search_harness import (
    ActionContext,
    BudgetSpec,
    CapabilityError,
    DeclarativePipelineExecutor,
    EvidenceRecord,
    GenerateModTableAction,
    PipelineSpec,
    PipelineStepSpec,
    RegistryToolAdapter,
    ResultParserRegistry,
    SearchHarness,
    SearchRequest,
    StopReason,
    TrialNode,
    TuneParamsAction,
    WorldState,
    default_registry,
)
from topdown_agent.runtime.search_harness.programs.ptm_discovery import (
    GenerateModTableActionHandler,
    PtmDiscoveryPolicy,
    PtmDiscoveryProgram,
    PtmEvidenceParser,
)
from topdown_agent.runtime.search_harness.protocols import StepExecutionOutcome
from topdown_agent.runtime.search_harness.ptm_catalog import (
    CustomShiftSpec,
    PtmCatalog,
    ShiftObservation,
    cluster_mass_shifts,
    default_ptm_catalog,
    match_catalog,
    render_ptm_table,
)
from topdown_agent.service.beneath_io import BeneathPathError
from topdown_agent.service.models import ParamDef
from topdown_agent.service.packs.fields import Analyzer, FileParam, Modifications
from topdown_agent.service.specs import ToolSpec

from .conftest import FakeClock

_TSV_HEADER = "\t".join(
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
        "E-value",
        "Proteoform-level Q-value",
    ]
)


def _sample_ptm_tsv(rows: list[list[str]], *, miscore_threshold: float = 0.15) -> str:
    preamble = [
        "********************** Parameters **********************",
        "Proteoform-level cutoff type:\tFDR",
        "Proteoform-level cutoff value:\t0.01",
        f"MIScore threshold:\t{miscore_threshold}",
        "********************** Results **********************",
        _TSV_HEADER,
    ]
    return "\n".join([*preamble, *("\t".join(r) for r in rows)]) + "\n"


def _synthetic_ptm_specs() -> dict[str, ToolSpec]:
    def _noop(_p: dict[str, Any], _i: tuple[Path, ...], _o: Path) -> list[str]:
        return ["noop"]

    ptm_tool = ToolSpec(
        name="synth-ptm-search",
        default_binary="/bin/true",
        version="1.0",
        supported_input_extensions=(".msalign", ".fasta"),
        param_defs={
            "custom_mod_tbl": ParamDef(name="custom_mod_tbl", type="str", default=""),
            "max_var_mods": ParamDef(name="max_var_mods", type="int", default=2, min_value=1, max_value=5),
            "loc_score_cutoff": ParamDef(
                name="loc_score_cutoff", type="float", default=0.15, min_value=0.05, max_value=0.95,
            ),
            "tol_ppm": ParamDef(name="tol_ppm", type="float", default=15.0, min_value=5.0, max_value=30.0),
        },
        expected_output_patterns=("*_proteoform.tsv",),
        build_command=_noop,
        family=("synth-family", "search-engine"),
        capabilities=("psm_search",),
        file_params=(FileParam(param="custom_mod_tbl", format="ptm_table"),),
        modifications=Modifications(
            params=("custom_mod_tbl", "max_var_mods"),
            limit_param="max_var_mods",
            localization=("loc_score_cutoff", "custom_mod_tbl"),
            tables=(("custom_mod_tbl", "variable"),),
        ),
        analyzers=(Analyzer(analyzer="ptm_evidence", files=("_proteoform.tsv",)),),
    )
    plain_tool = ToolSpec(
        name="synth-no-mod-tool",
        default_binary="/bin/true",
        version="1.0",
        supported_input_extensions=(".raw",),
        param_defs={"tol_ppm": ParamDef(name="tol_ppm", type="float", default=10.0, min_value=1.0, max_value=50.0)},
        expected_output_patterns=("*.tsv",),
        build_command=_noop,
        family=("synth-family", "plain"),
        capabilities=("psm_search",),
    )
    return {ptm_tool.name: ptm_tool, plain_tool.name: plain_tool}


def _real_ptm_pipeline(adapter: RegistryToolAdapter) -> PipelineSpec:
    # Discover the real top-down search engine declaring a ptm_table parameter.
    tool = next(
        name
        for name in adapter.find_tools(families=("top-down", "search-engine"))
        if any(fp.format == "ptm_table" for fp in getattr(adapter.get_spec(name), "file_params", ()))
    )
    return PipelineSpec(
        pipeline_id="real-td-ptm",
        steps=(
            PipelineStepSpec(
                step_id="search",
                required_families=("top-down", "search-engine"),
                tool_name=tool,
                base_params={"decoy": True},
            ),
        ),
    )


def _synth_ptm_pipeline() -> PipelineSpec:
    return PipelineSpec(
        pipeline_id="synth-td-ptm",
        steps=(
            PipelineStepSpec(
                step_id="search",
                required_families=("synth-family", "search-engine"),
                analyzer_ids=("ptm_evidence",),
            ),
        ),
    )


def test_unified_catalog_merges_dictionary_and_known_ptms() -> None:
    catalog = default_ptm_catalog()
    assert isinstance(catalog, PtmCatalog)
    assert len(catalog.entries) >= 18
    for expected_id in ("acetyl", "methyl", "phospho", "ubiquitin", "formyl", "crotonyl", "succinyl"):
        assert catalog.get(expected_id) is not None
    assert catalog.scenario("histone") is not None
    assert catalog.get_by_name("GG-ubiquitin") is not None
    assert catalog.get_by_name("Crotonyl") is not None
    assert catalog.get_by_name("Formyl") is not None
    # Single source of truth: analysis/ptm_discovery derives KNOWN_PTMS from catalog.
    assert analysis_ptm.KNOWN_PTMS["Crotonyl"] == pytest.approx(68.026215, abs=1e-6)
    assert analysis_ptm.KNOWN_PTMS["GG-ubiquitin"] == pytest.approx(114.042927, abs=1e-6)
    assert analysis_ptm.KNOWN_PTMS["Formyl"] == pytest.approx(27.994915, abs=1e-6)
    assert analysis_ptm.KNOWN_PTMS["Acetyl"] == pytest.approx(42.010565, abs=1e-6)
    assert analysis_ptm.extract_shifts("M.(K)[Crotonyl]A.(K)[GG-ubiquitin].R") == pytest.approx(
        [68.026215, 114.042927], abs=1e-6,
    )


def test_match_catalog_returns_all_matches_and_ambiguity_flag() -> None:
    phospho_res = match_catalog(79.9663, tolerance_da=0.02)
    assert len(phospho_res.matches) == 1
    assert phospho_res.matches[0].entry.ptm_id == "phospho"
    assert phospho_res.ambiguous is False

    # Acetyl (42.0106) and N-term Acetyl (42.0106) share exact mass; tight tol excludes Trimethyl (42.0470).
    acetyl_res = match_catalog(42.0106, tolerance_da=0.02)
    matched_ids = {m.entry.ptm_id for m in acetyl_res.matches}
    assert "acetyl" in matched_ids and "trimethyl" not in matched_ids
    assert acetyl_res.ambiguous is True

    wide_res = match_catalog(42.028, tolerance_da=0.03)
    wide_ids = {m.entry.ptm_id for m in wide_res.matches}
    assert {"acetyl", "trimethyl"}.issubset(wide_ids)
    assert wide_res.ambiguous is True

    with pytest.raises(ValueError):
        match_catalog(float("nan"))
    with pytest.raises(ValueError):
        match_catalog(42.0, tolerance_da=-0.01)


def test_cluster_mass_shifts_groups_observations_and_infers_residues() -> None:
    obs = [
        ShiftObservation(mass_da=79.965, residue="S", position="any"),
        ShiftObservation(mass_da=79.968, residue="T", position="any"),
        ShiftObservation(mass_da=79.967, residue="S", position="any"),
        ShiftObservation(mass_da=199.051, residue="K", position="any"),
        ShiftObservation(mass_da=199.069, residue="K", position="any"),
        ShiftObservation(mass_da=199.060, residue="R", position="any"),
        ShiftObservation(mass_da=312.500, residue="A", position="any"),
        ShiftObservation(mass_da=float("nan"), residue="K", position="any"),
    ]
    clusters = cluster_mass_shifts(obs, tolerance_da=0.05, min_support=2)
    assert len(clusters) == 2
    by_novel = {bool(not c.catalog_matches): c for c in clusters}
    known_c = by_novel[False]
    novel_c = by_novel[True]
    assert known_c.support == 3
    assert "phospho" in known_c.catalog_matches
    assert known_c.candidate_residues[0] == "S"
    assert novel_c.support == 3
    assert novel_c.center_mass_da == pytest.approx(199.06, abs=0.02)
    assert novel_c.candidate_residues == ("K", "R")


def test_render_ptm_table_promotes_unknown_shifts_and_refuses_wildcard_any() -> None:
    table = render_ptm_table(
        entries=("phospho", "crotonyl"),
        custom_shifts=(CustomShiftSpec(name="Novel_199", mass_da=199.06, residues="KR", position="any"),),
    )
    parsed = parse_modifications(table)
    names = {row["name"]: row for row in parsed}
    assert names["Novel_199"]["unimod_id"] == -1
    assert names["Novel_199"]["residues"] == "KR"
    assert names["Novel_199"]["position"] == "any"
    assert names["Phosphorylation"]["residues"] == "STY"
    assert names["Crotonylation"]["residues"] == "K"

    # Terminal wildcard is legal; Position=any with Residues=* must fail closed.
    nterm_ok = render_ptm_table(
        entries=(),
        custom_shifts=(CustomShiftSpec(name="NtermCustom", mass_da=42.01, residues="*", position="N-term"),),
    )
    assert parse_modifications(nterm_ok)[0]["residues"] == "*"

    with pytest.raises(PTMFormatError):
        render_ptm_table(
            entries=(),
            custom_shifts=(CustomShiftSpec(name="IllegalWildcard", mass_da=199.06, residues="*", position="any"),),
        )
    with pytest.raises(PTMFormatError):
        render_ptm_table(entries=(), custom_shifts=())


def test_generate_mod_table_handler_real_and_synthetic_plus_path_security(tmp_path: Path) -> None:
    # 1. Synthetic tool with declarative ptm_table param.
    synth_adapter = RegistryToolAdapter(specs=_synthetic_ptm_specs())
    synth_handler = GenerateModTableActionHandler(synth_adapter)
    ws = WorldState(run_id="r-mod", program_name="ptm_discovery")
    work_dir = tmp_path / "work"
    act = GenerateModTableAction(
        step_id="search",
        modifications=(
            {"ptm_id": "phospho"},
            {"name": "Custom199", "mass": 199.06, "residues": "K", "position": "any"},
        ),
        output_name="mods_v1.txt",
    )
    ctx = ActionContext(
        trial_id="t1", base_config={"search": {}}, pipeline=_synth_ptm_pipeline(),
        inputs=("a.msalign",), work_dir=work_dir, workspace_anchor=None, state=ws,
    )
    res = synth_handler.resolve(act, ctx)
    assert res.authorized_file_params == {"search": ("custom_mod_tbl",)}
    mod_path = Path(res.config["search"]["custom_mod_tbl"])
    assert mod_path == work_dir / "mods_v1.txt"
    rows = parse_modifications(mod_path.read_text(encoding="utf-8"))
    assert any(r["name"] == "Custom199" and r["unimod_id"] == -1 for r in rows)

    # 2. Real TOOL_SPECS pipeline discovers ptm_table param with zero tool-name hardcoding.
    real_adapter = RegistryToolAdapter()
    real_handler = GenerateModTableActionHandler(real_adapter)
    real_ctx = ActionContext(
        trial_id="t2", base_config={"search": {}}, pipeline=_real_ptm_pipeline(real_adapter),
        inputs=("a.msalign", "db.fasta"), work_dir=tmp_path / "real_work", workspace_anchor=None, state=ws,
    )
    real_res = real_handler.resolve(act, real_ctx)
    auth_params = real_res.authorized_file_params["search"]
    assert len(auth_params) >= 1
    assert all(Path(real_res.config["search"][p]).is_file() for p in auth_params)

    # 3. Fail-closed when step declares no ptm_table file_param.
    no_mod_pipe = PipelineSpec(
        pipeline_id="no-mod",
        steps=(PipelineStepSpec(step_id="search", required_families=("synth-family", "plain")),),
    )
    with pytest.raises(CapabilityError):
        synth_handler.resolve(
            act,
            ActionContext(
                trial_id="t3", base_config={"search": {}}, pipeline=no_mod_pipe,
                inputs=("a.raw",), work_dir=tmp_path / "no_mod_work", workspace_anchor=None, state=ws,
            ),
        )

    # 4. Path traversal and illegal wildcard refused fail-closed.
    for bad_name in ("../evil.txt", "/tmp/evil.txt", "sub/evil.txt", "CON.txt", ""):
        bad_act = GenerateModTableAction(step_id="search", modifications=({"ptm_id": "phospho"},), output_name=bad_name)
        with pytest.raises((PathBoundsError, ValueError)):
            synth_handler.resolve(bad_act, ctx)

    bad_mod_act = GenerateModTableAction(
        step_id="search",
        modifications=({"name": "BadWild", "mass": 42.0, "residues": "*", "position": "any"},),
        output_name="bad.txt",
    )
    with pytest.raises(PTMFormatError):
        synth_handler.resolve(bad_mod_act, ctx)

    # 5. Symlinked workspace anchor succeeds.
    real_ws = tmp_path / "real_ws"
    real_ws.mkdir()
    link_ws = tmp_path / "link_ws"
    link_ws.symlink_to(real_ws)
    sym_ctx = ActionContext(
        trial_id="t4", base_config={"search": {}}, pipeline=_synth_ptm_pipeline(),
        inputs=("a.msalign",), work_dir=link_ws / "trials" / "t4", workspace_anchor=str(link_ws), state=ws,
    )
    sym_res = synth_handler.resolve(act, sym_ctx)
    assert Path(sym_res.config["search"]["custom_mod_tbl"]).is_file()


def test_ptm_evidence_parser_metrics_corrupt_nan_and_symlink_confinement(tmp_path: Path) -> None:
    rows = [
        ["s.msalign", "1", "10", "P1", "1", "50", "-", "-", "M.(S)[+79.9663]PEK.A",
         "NONE", "1", "79.9663", "0", "0.92", "1e-10", "0.001"],
        ["s.msalign", "2", "11", "P2", "1", "50", "-", "-", "M.(T)[Phospho]PEK.A",
         "NONE", "0", "-", "1", "[T2:0.85]", "1e-9", "0.002"],
        ["s.msalign", "3", "12", "P3", "1", "50", "-", "-", "M.(K)[+199.060]PEK.A",
         "NONE", "1", "199.060", "0", "NaN", "1e-8", "0.003"],
        ["s.msalign", "4", "13", "P4", "1", "50", "-", "-", "M.(K)[+199.065]PEK.A",
         "NONE", "1", "199.065", "0", "corrupt", "1e-8", "0.004"],
        ["s.msalign", "5", "14", "P5", "1", "50", "-", "-", "M.UNMODIFIED.-",
         "NONE", "0", "-", "0", "-", "1e-7", "0.005"],
        ["s.msalign", "6", "15", "P6", "1", "50", "-", "-", "M.(S)[+79.9663]BAD.-",
         "NONE", "1", "79.9663", "0", "0.90", "NaN", "NaN"],
        ["s.msalign", "7", "16", "DECOY_P7", "1", "50", "-", "-", "M.(S)[+79.9663]DEC.-",
         "NONE", "1", "79.9663", "0", "0.90", "1e-12", "0.0"],
    ]
    tsv = tmp_path / "run_proteoform.tsv"
    tsv.write_text(_sample_ptm_tsv(rows), encoding="utf-8")

    parser = PtmEvidenceParser()
    parsed = parser.parse(tsv, context={"source_trial_id": "t_base", "artifact_rel": "run_proteoform.tsv"})
    assert all(math.isfinite(v) for v in parsed.metrics.values())
    assert parsed.metrics["proteoform_pass_count"] == 5.0
    assert parsed.metrics["named_ptm_count"] == 1.0
    assert parsed.metrics["localized_ptm_count"] == 2.0
    assert parsed.metrics["unknown_shift_count"] == 2.0
    assert parsed.metrics["localization_rate"] == pytest.approx(0.5, abs=1e-6)
    assert len(parsed.paired_keys["proteoform_pass_count"]) == 5
    assert len(parsed.paired_keys["localized_ptm_count"]) == 2
    kinds = {rec.kind for rec in parsed.evidence}
    assert {"ptm_shift_cluster", "ptm_candidate", "ptm_localization"}.issubset(kinds)
    assert all(rec.source_trial_id == "t_base" and rec.artifact_rel == "run_proteoform.tsv" for rec in parsed.evidence)

    # Strict RFC-8259 checkpoint round-trip with parsed evidence & metrics.
    ws = WorldState(run_id="r-nan", program_name="ptm_discovery")
    ws.add_trial(
        TrialNode(
            trial_id="t_base", parent_id=None, phase="ptm_discovery", cycle=0, split="selection",
            action=TuneParamsAction(step_id="search", params={}), config={"search": {}},
            metrics=parsed.metrics, artifacts={"search": "run_proteoform.tsv"}, paired_keys=parsed.paired_keys,
        )
    )
    for rec in parsed.evidence:
        ws.evidence.add(rec)
    ws.save_checkpoint(tmp_path / "cp")
    reloaded = WorldState.load_checkpoint(tmp_path / "cp")
    assert len(reloaded.evidence.all_records()) == len(parsed.evidence)

    # Out-of-bounds symlinked TSV must fail closed.
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.tsv"
    secret.write_text(_sample_ptm_tsv(rows), encoding="utf-8")
    evil_link = tmp_path / "evil_link.tsv"
    evil_link.symlink_to(secret)
    with pytest.raises(BeneathPathError):
        parser.parse(evil_link)


@pytest.mark.asyncio
async def test_ptm_discovery_policy_consumes_cross_phase_evidence() -> None:
    adapter = RegistryToolAdapter(specs=_synthetic_ptm_specs())
    pipe = _synth_ptm_pipeline()
    axes = adapter.discover_axes(pipe)
    ws = WorldState(run_id="r-cross", program_name="ptm_discovery")
    ws.add_trial(
        TrialNode(
            trial_id="phase0_t0", parent_id=None, phase="open_search", cycle=0, split="selection",
            action=TuneParamsAction(step_id="search", params={}),
            config={"search": {"max_var_mods": 2, "loc_score_cutoff": 0.15}},
            metrics={"proteoform_pass_count": 20.0, "localized_ptm_count": 2.0}, artifacts={},
        )
    )
    ws.set_incumbent("phase0_t0", phase="open_search")
    # Pre-inject evidence produced by an earlier phase.
    ws.evidence.add(
        EvidenceRecord(
            evidence_id="ev-cluster-phospho",
            kind="ptm_shift_cluster",
            source_trial_id="phase0_t0",
            payload={
                "center_mass_da": 79.9663,
                "support": 5,
                "candidate_residues": ["S", "T"],
                "positions": ["any"],
                "catalog_matches": ["phospho"],
                "ambiguous": False,
                "is_novel": False,
            },
            confidence=0.9,
            artifact_rel="phase0/open_proteoform.tsv",
        )
    )
    ws.evidence.add(
        EvidenceRecord(
            evidence_id="ev-cluster-novel",
            kind="ptm_shift_cluster",
            source_trial_id="phase0_t0",
            payload={
                "center_mass_da": 199.06,
                "support": 4,
                "candidate_residues": ["K"],
                "positions": ["any"],
                "catalog_matches": [],
                "ambiguous": False,
                "is_novel": True,
            },
            confidence=0.8,
            artifact_rel="phase0/open_proteoform.tsv",
        )
    )

    policy = PtmDiscoveryPolicy(adapter=adapter, pipeline=pipe)
    act1 = await policy.propose(ws, axes, phase="ptm_discovery", cycle=1, max_candidates=1)
    assert len(act1) == 1 and isinstance(act1[0], GenerateModTableAction)
    assert any(m.get("ptm_id") == "phospho" for m in act1[0].modifications)
    ws.add_trial(
        TrialNode(
            trial_id="t1", parent_id="phase0_t0", phase="ptm_discovery", cycle=1, split="selection",
            action=act1[0], config={"search": {"max_var_mods": 2, "loc_score_cutoff": 0.15}},
            metrics={"proteoform_pass_count": 20.0, "localized_ptm_count": 8.0}, artifacts={},
        )
    )

    act2 = await policy.propose(ws, axes, phase="ptm_discovery", cycle=2, max_candidates=1)
    assert len(act2) == 1 and isinstance(act2[0], GenerateModTableAction)
    assert any(m.get("unimod_id") == -1 and m.get("residues") == "K" for m in act2[0].modifications)
    ws.add_trial(
        TrialNode(
            trial_id="t2", parent_id="phase0_t0", phase="ptm_discovery", cycle=2, split="selection",
            action=act2[0], config={"search": {"max_var_mods": 2, "loc_score_cutoff": 0.15}},
            metrics={"proteoform_pass_count": 20.0, "localized_ptm_count": 10.0}, artifacts={},
        )
    )

    act3 = await policy.propose(ws, axes, phase="ptm_discovery", cycle=3, max_candidates=2)
    assert act3 and all(isinstance(a, TuneParamsAction) for a in act3)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_real_specs", [False, True])
async def test_ptm_discovery_program_end_to_end_under_blockbuster(
    tmp_path: Path, use_real_specs: bool,
) -> None:
    reg = default_registry()
    program = reg.get("ptm_discovery")
    assert isinstance(program, PtmDiscoveryProgram)
    assert "generate_mod_table" in program.metadata.supported_actions
    assert "localized_ptm_count" in program.metadata.metric_dimensions

    adapter = RegistryToolAdapter() if use_real_specs else RegistryToolAdapter(specs=_synthetic_ptm_specs())
    pipe = _real_ptm_pipeline(adapter) if use_real_specs else _synth_ptm_pipeline()
    reg.preflight("ptm_discovery", adapter, pipe)

    class _DiskWritingPtmExecutor:
        async def execute_step(self, request: Any) -> StepExecutionOutcome:
            def _write_outputs() -> str:
                request.work_dir.mkdir(parents=True, exist_ok=True)
                has_mod = any(
                    isinstance(v, str) and v.endswith(".txt") and Path(v).is_file()
                    for v in request.params.values()
                )
                rows = [
                    ["s.msalign", str(i), str(10 + i), f"P{i}", "1", "40", "-", "-",
                     "M.(S)[Phospho]PEK.-" if has_mod else "M.(S)[+79.9663]PEK.-",
                     "NONE", "0" if has_mod else "1", "-" if has_mod else "79.9663",
                     "1" if has_mod else "0", "0.95" if has_mod else "0.05", "1e-9", "0.001"]
                    for i in range(1, 13)
                ]
                if not has_mod:
                    rows.extend([
                        ["s.msalign", "20", "30", "P20", "1", "40", "-", "-",
                         "M.(K)[+199.06]PEK.-", "NONE", "1", "199.06", "0", "0.05", "1e-9", "0.001"],
                        ["s.msalign", "21", "31", "P21", "1", "40", "-", "-",
                         "M.(K)[+199.06]PEK.-", "NONE", "1", "199.06", "0", "0.05", "1e-9", "0.001"],
                    ])
                fname = "sample_toppic_proteoform_single.tsv" if use_real_specs else "sample_proteoform.tsv"
                (request.work_dir / fname).write_text(_sample_ptm_tsv(rows), encoding="utf-8")
                return fname

            fname = await asyncio.to_thread(_write_outputs)
            return StepExecutionOutcome(
                step_id=request.step_id, tool_name=request.tool_name, status="ok",
                output_files=(fname,), elapsed_s=0.05,
            )

    parsers = ResultParserRegistry(load_builtins=False)
    ptm_parser = PtmEvidenceParser()
    parsers.register("ptm_evidence", ptm_parser)
    parsers.register("proteoform_table", ptm_parser)

    executor = DeclarativePipelineExecutor(adapter=adapter, step_executor=_DiskWritingPtmExecutor(), parsers=parsers)
    harness = SearchHarness(adapter=adapter, executor=executor, clock=FakeClock())
    req = SearchRequest(
        run_id=f"ptm-e2e-{'real' if use_real_specs else 'synth'}",
        program_name="ptm_discovery",
        pipeline=pipe,
        inputs=("sample.msalign", "db.fasta"),
        output_root=str(tmp_path / f"run_{use_real_specs}"),
        budget=BudgetSpec(max_cycles=3, max_concurrency=1),
        objective="annotation",
        metadata={"require_paired_stats": True, "max_primary_loss_ratio": 0.2},
    )
    with blockbuster_ctx():
        report = await harness.run(req, program)

    assert report.stop_reason in (StopReason.CONVERGED, StopReason.BUDGET_EXHAUSTED)
    assert report.evidence_count >= 3
    loaded = WorldState.load_checkpoint(Path(req.output_root), report.checkpoint_rel)
    inc = loaded.get_trial(report.incumbent_trial_id)
    assert inc is not None
    assert inc.metrics["localized_ptm_count"] == 12.0
    assert inc.trial_id != loaded.baseline_id
