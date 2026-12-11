"""Red tests for Card 2 Round 2 independent review findings."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from topdown_agent.runtime.search_harness import (
    ActionContext,
    BudgetSpec,
    CompositeProgram,
    DeclarativePipelineExecutor,
    GenerateModTableAction,
    PhaseSpec,
    PipelineSpec,
    PipelineStepSpec,
    PtmDiscoveryProgram,
    PtmEvidenceParser,
    RegistryToolAdapter,
    ResultParserRegistry,
    RunAnalysisAction,
    SearchHarness,
    SearchRequest,
    TruncationProfilingProgram,
    WorldState,
)
from topdown_agent.runtime.search_harness.programs.ptm_discovery import GenerateModTableActionHandler
from topdown_agent.runtime.search_harness.protocols import StepExecutionOutcome
from topdown_agent.service.beneath_io import BeneathPathError

from .conftest import FakeClock

_PROTEOFORM_HEADER = "\t".join(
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


def _render_tsv(rows: list[list[str]]) -> str:
    preamble = [
        "********************** Parameters **********************",
        "Proteoform-level cutoff type:\tFDR",
        "Proteoform-level cutoff value:\t0.01",
        "MIScore threshold:\t0.15",
        "********************** Results **********************",
        _PROTEOFORM_HEADER,
    ]
    return "\n".join([*preamble, *("\t".join(r) for r in rows)]) + "\n"


def _real_topdown_tool(adapter: RegistryToolAdapter, *, require_prsm: bool = False) -> str:
    for name in adapter.find_tools(families=("top-down", "search-engine")):
        spec = adapter.get_spec(name)
        has_ptm = any(fp.format == "ptm_table" for fp in getattr(spec, "file_params", ()))
        analyzer_ids = {a.analyzer for a in getattr(spec, "analyzers", ())}
        if has_ptm and "proteoform_table" in analyzer_ids and (not require_prsm or "prsm_table" in analyzer_ids):
            return name
    raise AssertionError("no top-down search engine with required analyzers found in TOOL_SPECS")


def _build_truncation_rows(*, complete_count: int, truncated_count: int, prefix: str) -> list[list[str]]:
    rows: list[list[str]] = []
    idx = 1
    for i in range(complete_count):
        rows.append([
            "s.msalign", str(idx), str(100 + idx), f"{prefix}_C{i}", "1", "120", "-", "-",
            "-.MKTLLVFGAAK.-", "NONE", "0", "-", "0", "-", "1e-12", "0.001",
        ])
        idx += 1
    for i in range(truncated_count):
        rows.append([
            "s.msalign", str(idx), str(100 + idx), f"{prefix}_T{i}", "21", "120", "A", "-",
            "A.SGLVFGAAK.-", "NONE", "0", "-", "0", "-", "1e-10", "0.001",
        ])
        idx += 1
    return rows


class _FixedTsvExec:
    def __init__(self, files: dict[str, str]) -> None:
        self._files = files

    async def execute_step(self, request: Any) -> StepExecutionOutcome:
        def _write() -> tuple[str, ...]:
            request.work_dir.mkdir(parents=True, exist_ok=True)
            for fname, text in self._files.items():
                (request.work_dir / fname).write_text(text, encoding="utf-8")
            return tuple(self._files.keys())

        output_files = await asyncio.to_thread(_write)
        return StepExecutionOutcome(
            step_id=request.step_id,
            tool_name=request.tool_name,
            status="ok",
            output_files=output_files,
            elapsed_s=0.02,
        )


def test_generate_mod_table_work_dir_outside_workspace_anchor_refused(tmp_path: Path) -> None:
    ws_dir = tmp_path / "workspace"
    ws_dir.mkdir()
    outside_dir = tmp_path / "outside"
    work_dir = outside_dir / "trials" / "t1"

    adapter = RegistryToolAdapter()
    tool_name = _real_topdown_tool(adapter)
    pipe = PipelineSpec(
        pipeline_id="anchor-test",
        steps=(
            PipelineStepSpec(
                step_id="search",
                required_families=("top-down", "search-engine"),
                tool_name=tool_name,
            ),
        ),
    )
    ws = WorldState(run_id="r-anchor", program_name="ptm_discovery")
    ctx = ActionContext(
        trial_id="t1",
        base_config={"search": {}},
        pipeline=pipe,
        inputs=("sample.msalign", "db.fasta"),
        work_dir=work_dir,
        workspace_anchor=str(ws_dir),
        state=ws,
    )
    act = GenerateModTableAction(
        step_id="search",
        modifications=({"ptm_id": "phospho"},),
        output_name="mods.txt",
    )
    handler = GenerateModTableActionHandler(adapter)

    with pytest.raises(BeneathPathError):
        handler.resolve(act, ctx)

    assert not work_dir.exists()
    assert not (work_dir / "mods.txt").exists()
    assert not outside_dir.exists()


@pytest.mark.asyncio
async def test_truncation_profiling_never_falls_back_to_prsm_table_on_real_tool(tmp_path: Path) -> None:
    adapter = RegistryToolAdapter()
    tool_name = _real_topdown_tool(adapter, require_prsm=True)
    pipe = PipelineSpec(
        pipeline_id="real-trunc-no-prsm",
        steps=(
            PipelineStepSpec(
                step_id="search",
                required_families=("top-down", "search-engine"),
                tool_name=tool_name,
                base_params={"decoy": True},
            ),
        ),
    )
    pf_tsv = _render_tsv(_build_truncation_rows(complete_count=5, truncated_count=7, prefix="PF"))
    prsm_tsv = _render_tsv(_build_truncation_rows(complete_count=20, truncated_count=28, prefix="PRSM"))
    step_exec = _FixedTsvExec(
        {"D1p_toppic_prsm.tsv": prsm_tsv, "D1p_toppic_proteoform_single.tsv": pf_tsv},
    )

    executor = DeclarativePipelineExecutor(adapter=adapter, step_executor=step_exec)
    harness = SearchHarness(adapter=adapter, executor=executor, clock=FakeClock())
    req = SearchRequest(
        run_id="r-trunc-no-prsm",
        program_name="truncation_profiling",
        pipeline=pipe,
        inputs=("D1p.msalign", "db.fasta"),
        output_root=str(tmp_path / "run_trunc"),
        budget=BudgetSpec(max_cycles=3, max_concurrency=1),
        objective="annotation",
        metadata={"require_paired_stats": False},
    )
    report = await harness.run(req, TruncationProfilingProgram(require_paired_stats=False))
    loaded = WorldState.load_checkpoint(Path(req.output_root), report.checkpoint_rel)

    analysis_trials = [t for t in loaded.query_trials() if isinstance(t.action, RunAnalysisAction)]
    assert analysis_trials, "expected RunAnalysisAction on proteoform table"
    assert all("_prsm" not in t.action.artifact_rel.lower() for t in analysis_trials)

    inc = loaded.get_trial(report.incumbent_trial_id)
    assert inc is not None
    assert inc.metrics["proteoform_pass_count"] == 12.0
    assert inc.metrics["truncated_proteoform_count"] == 7.0
    for elite_tid in report.elites.values():
        elite = loaded.get_trial(elite_tid)
        assert elite is not None
        assert elite.metrics["proteoform_pass_count"] == 12.0
        assert elite.metrics["truncated_proteoform_count"] == 7.0


def _make_ptm_req(run_id: str, program_name: str, pipe: PipelineSpec, out_dir: Path, max_cycles: int) -> SearchRequest:
    return SearchRequest(
        run_id=run_id,
        program_name=program_name,
        pipeline=pipe,
        inputs=("sample.msalign", "db.fasta"),
        output_root=str(out_dir),
        budget=BudgetSpec(max_cycles=max_cycles, max_concurrency=1),
        objective="annotation",
        metadata={"require_paired_stats": False},
    )


@pytest.mark.asyncio
async def test_harness_reuses_executor_with_scoped_parser_upsert_and_restores_state(tmp_path: Path) -> None:
    adapter = RegistryToolAdapter()
    tool_name = _real_topdown_tool(adapter)
    pipe = PipelineSpec(
        pipeline_id="scoped-parser-reuse",
        steps=(
            PipelineStepSpec(
                step_id="search",
                required_families=("top-down", "search-engine"),
                tool_name=tool_name,
                base_params={"decoy": True},
            ),
        ),
    )
    phospho_tsv = _render_tsv([
        ["s.msalign", "1", "10", "P1", "1", "40", "-", "-", "M.(S)[+79.9663]PEK.-",
         "NONE", "1", "79.9663", "0", "0.05", "1e-9", "0.001"],
        ["s.msalign", "2", "11", "P2", "1", "40", "-", "-", "M.(T)[+79.9663]PEK.-",
         "NONE", "1", "79.9663", "0", "0.05", "1e-9", "0.001"],
        ["s.msalign", "3", "12", "P3", "1", "40", "-", "-", "M.UNMODA.-",
         "NONE", "0", "-", "0", "-", "1e-9", "0.001"],
        ["s.msalign", "4", "13", "P4", "1", "40", "-", "-", "M.UNMODB.-",
         "NONE", "0", "-", "0", "-", "1e-9", "0.001"],
    ])
    step_exec = _FixedTsvExec({"sample_toppic_proteoform_single.tsv": phospho_tsv})
    executor = DeclarativePipelineExecutor(adapter=adapter, step_executor=step_exec)
    harness = SearchHarness(adapter=adapter, executor=executor, clock=FakeClock())
    pre_parsers = executor.parsers.get_all("proteoform_table")

    req1 = _make_ptm_req("r-min5", "ptm_discovery", pipe, tmp_path / "run_min5", 1)
    report1 = await harness.run(req1, PtmDiscoveryProgram(min_support=5, require_paired_stats=False))
    loaded1 = WorldState.load_checkpoint(Path(req1.output_root), report1.checkpoint_rel)
    assert loaded1.evidence.by_kind("ptm_shift_cluster") == ()
    assert executor.parsers.get_all("proteoform_table") == pre_parsers

    req2 = _make_ptm_req("r-min2", "ptm_discovery", pipe, tmp_path / "run_min2", 1)
    report2 = await harness.run(req2, PtmDiscoveryProgram(min_support=2, require_paired_stats=False))
    loaded2 = WorldState.load_checkpoint(Path(req2.output_root), report2.checkpoint_rel)
    clusters2 = loaded2.evidence.by_kind("ptm_shift_cluster")
    assert clusters2, "expected ptm_shift_cluster detected when min_support=2"
    assert any("phospho" in (r.payload.get("catalog_matches") or ()) for r in clusters2)
    assert any(isinstance(t.action, GenerateModTableAction) for t in loaded2.query_trials())
    assert executor.parsers.get_all("proteoform_table") == pre_parsers

    reg = ResultParserRegistry(load_builtins=False)
    p5, p2 = PtmEvidenceParser(min_support=5), PtmEvidenceParser(min_support=2)
    reg.register_extra("proteoform_table", p5)
    reg.register_extra("proteoform_table", p2)
    assert reg.get_all("proteoform_table") == (p2,)

    comp = CompositeProgram(
        "ptm-two-stage",
        phases=(
            (
                PhaseSpec(phase_id="strict", program_name="ptm_discovery"),
                PtmDiscoveryProgram(min_support=5, require_paired_stats=False),
            ),
            (
                PhaseSpec(phase_id="relaxed", program_name="ptm_discovery"),
                PtmDiscoveryProgram(min_support=2, require_paired_stats=False),
            ),
        ),
    )
    req_comp = _make_ptm_req("r-comp", "ptm-two-stage", pipe, tmp_path / "run_comp", 2)
    await harness.run(req_comp, comp)
    assert executor.parsers.get_all("proteoform_table") == pre_parsers
