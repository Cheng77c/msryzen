"""Tests for AutoSearch agent tool v2 program parameters, evidence/world_state views, and SKILL.md."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import _schema_validation
from topdown_agent.agent.tools.sweep import (
    InspectSweepSchema,
    StartSweepRunSchema,
    build_sweep_tools,
)
from topdown_agent.runtime.experimentalist import agent_bridge as ab
from topdown_agent.runtime.experimentalist.config import RunConfig, input_read_scope
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.search_harness import EvidenceRecord
from topdown_agent.runtime.search_harness.protocols import StepExecutionOutcome, StepExecutionRequest
from topdown_agent.runtime.search_harness.runner_bridge import run_harness_cli
from topdown_agent.service import toolsandbox_host
from topdown_agent.workspace import layout

REPO_ROOT = Path(__file__).resolve().parents[2]
TID = "t-tool-v2"
CFG = {"configurable": {"thread_id": TID}}


class _DummyService:
    async def submit(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover
        raise NotImplementedError

    def list_tools(self) -> list[str]:
        return []

    def locate(self, _spec: Any) -> tuple[str, str | None]:
        return "/bin/true", None


async def _make_adapter(tmp_path: Path) -> tuple[AgentAdapter, Any, Path]:
    ws = tmp_path / "workspace"
    ws.mkdir()
    store = await make_job_store(tmp_path)
    await seed_thread(store, TID, ws)
    jm = JobManager(service=_DummyService(), workspace_root=ws, store=store, lineage_store=LineageStore())
    return AgentAdapter(jm, _DummyService(), ws), store, ws


class _ToolFakeExecutor:
    async def execute_step(self, request: StepExecutionRequest) -> StepExecutionOutcome:
        request.work_dir.mkdir(parents=True, exist_ok=True)
        out_name = "tool_sample_toppic_proteoform.tsv"
        (request.work_dir / out_name).write_text(
            "Data file name\tPrsm ID\tSpectrum ID\tProteoform\tProtein accession\t"
            "First residue\tLast residue\t#unexpected modifications\tMIScore\tProteoform E-value\tQ-value\n"
            "s.msalign\t1\t1\tM.(A)[42.0106]KDEFGHIK.L\tP10001\t1\t10\t1\t-\t1e-12\t0.001\n",
            encoding="utf-8",
        )
        ev = (
            EvidenceRecord(
                evidence_id="pending:ptm:acetyl",
                kind="ptm_shift_cluster",
                source_trial_id="pending",
                payload={"center_mass_da": 42.0106, "support": 4, "path": str(request.work_dir / out_name)},
                confidence=0.95,
                artifact_rel=out_name,
            ),
            EvidenceRecord(
                evidence_id="pending:trunc:lineage",
                kind="truncation_profile",
                source_trial_id="pending",
                payload={"protein": "P10001", "cleavages": 2},
                confidence=0.80,
                artifact_rel=out_name,
            ),
        )
        return StepExecutionOutcome(
            step_id=request.step_id,
            tool_name=request.tool_name,
            status="ok",
            output_files=(out_name,),
            metrics={"proteoform_pass_count": 9.0, "named_ptm_count": 3.0, "primary": 9.0, "secondary": 3.0},
            paired_keys={"proteoform_pass_count": tuple(f"p{i}" for i in range(9))},
            evidence=ev,
            elapsed_s=0.01,
        )


def test_start_and_inspect_schemas_stay_within_strict_limits() -> None:
    """StartSweepRunSchema exposes program + variant_table_path within STRICT_LIMITS."""
    assert "program" in StartSweepRunSchema.model_fields
    assert "variant_table_path" in StartSweepRunSchema.model_fields
    metrics = _schema_validation.measure_tool_strict_metrics(
        type("T", (), {"name": "start_autosearch", "args_schema": StartSweepRunSchema})()
    )
    assert metrics["optional_params"] <= _schema_validation.STRICT_LIMITS["max_optional_params"]
    assert metrics["union_params"] <= _schema_validation.STRICT_LIMITS["max_union_params"]

    parsed_ev = InspectSweepSchema.model_validate({"view": "trace", "run_id": "r1", "kind": "evidence"})
    assert parsed_ev.kind == "evidence"
    parsed_ws = InspectSweepSchema.model_validate({"view": "trace", "run_id": "r1", "kind": "world_state"})
    assert parsed_ws.kind == "world_state"


@pytest.mark.asyncio
async def test_start_autosearch_refuses_escaped_variant_table_and_unknown_program(tmp_path: Path) -> None:
    """start_autosearch confines variant_table_path via resolve_file_params and fails closed on bad program."""
    adapter, store, ws = await _make_adapter(tmp_path)
    try:
        fasta = ws / "db.fasta"
        fasta.write_text(">P10001\nMAKDEFGHIKL\n", encoding="utf-8")
        msalign = ws / "sample_ms2.msalign"
        msalign.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
        outside = tmp_path / "outside.vcf"
        outside.write_text("##fileformat=VCFv4.2\n", encoding="utf-8")

        tools = {t.name: t for t in build_sweep_tools(adapter)}
        start_tool = tools["start_autosearch"]

        res_escape = json.loads(
            await start_tool.ainvoke(
                {
                    "dataset_path": str(msalign),
                    "fasta_path": str(fasta),
                    "program": "sav_mutation",
                    "variant_table_path": str(outside),
                },
                CFG,
            )
        )
        assert res_escape["ok"] is False
        assert res_escape["error_code"]
        assert res_escape["next_step"]

        res_bad_prog = json.loads(
            await start_tool.ainvoke(
                {
                    "dataset_path": str(msalign),
                    "fasta_path": str(fasta),
                    "program": "no_such_program",
                },
                CFG,
            )
        )
        assert res_bad_prog["ok"] is False
        assert res_bad_prog["error_code"] == "INVALID_ARGUMENT"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_inspect_autosearch_reads_v2_evidence_world_state_and_sanitized_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """inspect_autosearch formats v2 elites + faceted evidence and strips workspace root paths."""
    adapter, job_store, ws = await _make_adapter(tmp_path)
    try:
        fasta = ws / "db.fasta"
        fasta.write_text(">P10001\nMAKDEFGHIKL\n", encoding="utf-8")
        msalign = ws / "sample_ms2.msalign"
        msalign.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
        run_id = "tool-v2-run"
        out_dir = ws / layout.PRODUCT_RUNS_DIR / run_id
        out_dir.mkdir(parents=True, exist_ok=True)

        exp_store = ExperimentalistStore(job_store)
        with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
            cfg = RunConfig.from_dict({
                "run_id": run_id,
                "thread_id": TID,
                "dataset_path": str(msalign),
                "fasta_path": str(fasta),
                "program_name": "ptm_discovery",
                "objective": "annotation",
                "proposer": "classic",
                "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 5.0},
            })
        await run_harness_cli(
            cfg, exp_store, out_dir, anchor=ws, max_cycles=1, step_executor=_ToolFakeExecutor(),
        )
        monkeypatch.setattr(ab, "_runner_pid_state", lambda _d: "absent")

        tools = {t.name: t for t in build_sweep_tools(adapter)}
        inspect_tool = tools["inspect_autosearch"]

        ev_raw = await inspect_tool.ainvoke(
            {"view": "trace", "run_id": run_id, "kind": "evidence", "ref": "ptm_shift_cluster"},
            CFG,
        )
        assert str(ws) not in ev_raw
        ev_env = json.loads(ev_raw)
        assert ev_env["ok"] is True
        assert ev_env["data"]["count"] >= 1
        assert all(rec["kind"] == "ptm_shift_cluster" for rec in ev_env["data"]["evidence"])

        ws_env = json.loads(
            await inspect_tool.ainvoke(
                {"view": "trace", "run_id": run_id, "kind": "world_state", "response_format": "concise"},
                CFG,
            )
        )
        assert ws_env["ok"] is True
        assert ws_env["data"]["world_state"]["program_name"] == "ptm_discovery"

        concise_raw = await inspect_tool.ainvoke(
            {"view": "report", "run_id": run_id, "response_format": "concise"},
            CFG,
        )
        assert str(ws) not in concise_raw
        concise_env = json.loads(concise_raw)
        assert concise_env["ok"] is True
        assert concise_env["data"]["program_name"] == "ptm_discovery"
        assert isinstance(concise_env["data"]["elites"], dict)
        assert "ptm_shift_cluster" in concise_env["data"]["evidence_summary"]["by_kind"]

        detailed_raw = await inspect_tool.ainvoke(
            {"view": "report", "run_id": run_id, "response_format": "detailed"},
            CFG,
        )
        assert str(ws) not in detailed_raw
        detailed_env = json.loads(detailed_raw)
        assert detailed_env["ok"] is True
        assert detailed_env["data"]["program_name"] == "ptm_discovery"
        assert isinstance(detailed_env["data"]["elites"], dict)
        assert "by_kind" in detailed_env["data"]["evidence_summary"]
    finally:
        await job_store.close()


def test_autosearch_skill_card_documents_all_five_programs_and_faceted_evidence() -> None:
    """SKILL.md documents the 5 Search Harness programs and evidence inspection."""
    text = (REPO_ROOT / "topdown_agent/skills/autosearch/SKILL.md").read_text(encoding="utf-8")
    for prog_name in (
        "param_tuning",
        "ptm_discovery",
        "truncation_profiling",
        "sav_mutation",
        "deep_characterization",
    ):
        assert prog_name in text, f"SKILL.md missing program {prog_name}"
    assert "evidence" in text and "world_state" in text
