"""REST API tests for Search Harness v2 discovery, validation, world-state, and faceted evidence."""
from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from topdown_agent.api import deps as _deps
from topdown_agent.api.sweeps import get_evidence, get_world_state, list_programs
from topdown_agent.runtime.experimentalist import agent_bridge as ab
from topdown_agent.runtime.experimentalist.config import RunConfig, input_read_scope
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.search_harness import EvidenceRecord, default_registry
from topdown_agent.runtime.search_harness.protocols import StepExecutionOutcome, StepExecutionRequest
from topdown_agent.runtime.search_harness.runner_bridge import run_harness_cli
from topdown_agent.service import toolsandbox_host
from topdown_agent.workspace import layout


@pytest.fixture(autouse=True)
def _reset_sweep_manager() -> Any:
    _deps.clear_sweep_manager()
    yield
    _deps.clear_sweep_manager()


def _db_file() -> Path:
    from topdown_agent.runtime.state_db import studio_db_path

    return Path(studio_db_path())


def _ws_root() -> Path:
    from topdown_agent.config import settings

    raw = settings.studio_workspace()
    assert raw is not None
    return Path(raw)


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _seed_thread_workspace(client: Any, thread_id: str, ws: Path) -> None:
    from tests.helpers.state import seed_thread
    from topdown_agent.api.deps import get_thread_store

    client.get("/autosearch")
    client.portal.call(seed_thread, get_thread_store(), thread_id, ws)


class _ApiFakeExecutor:
    """Minimal deterministic executor producing PTM and truncation evidence for API end-to-end checks."""

    async def execute_step(self, request: StepExecutionRequest) -> StepExecutionOutcome:
        request.work_dir.mkdir(parents=True, exist_ok=True)
        out_name = "api_sample_toppic_proteoform.tsv"
        (request.work_dir / out_name).write_text(
            "Data file name\tPrsm ID\tSpectrum ID\tProteoform\tProtein accession\t"
            "First residue\tLast residue\t#unexpected modifications\tMIScore\tProteoform E-value\tQ-value\n"
            "s.msalign\t1\t1\tM.(A)[42.0106]KDEFGHIK.L\tP10001\t1\t10\t1\t-\t1e-12\t0.001\n"
            "s.msalign\t2\t2\tK.DEFGHIK.L\tP10001\t4\t10\t0\t-\t1e-11\t0.001\n",
            encoding="utf-8",
        )
        ev = (
            EvidenceRecord(
                evidence_id="pending:ptm:acetyl",
                kind="ptm_shift_cluster",
                source_trial_id="pending",
                payload={"center_mass_da": 42.0106, "support": 3, "catalog_matches": ["Acetyl"]},
                confidence=0.92,
                artifact_rel=out_name,
            ),
            EvidenceRecord(
                evidence_id="pending:trunc:nterm",
                kind="truncation_profile",
                source_trial_id="pending",
                payload={"protein": "P10001", "n_terminal_cleavages": 2},
                confidence=0.85,
                artifact_rel=out_name,
            ),
        )
        return StepExecutionOutcome(
            step_id=request.step_id,
            tool_name=request.tool_name,
            status="ok",
            output_files=(out_name,),
            metrics={"proteoform_pass_count": 8.0, "named_ptm_count": 2.0, "primary": 8.0, "secondary": 2.0},
            paired_keys={"proteoform_pass_count": ("k1", "k2", "k3", "k4", "k5", "k6", "k7", "k8")},
            evidence=ev,
            elapsed_s=0.01,
        )


def test_get_programs_route_priority_and_full_metadata(api_client: Any) -> None:
    """GET /autosearch/programs resolves before /{run_id} and returns all 5 registered programs."""
    assert callable(list_programs) and callable(get_world_state) and callable(get_evidence)
    res = api_client.get("/autosearch/programs")
    assert res.status_code == 200, res.text
    body = res.json()
    assert "programs" in body
    expected = {m.name: m.to_dict() for m in default_registry().list_programs()}
    assert len(expected) == 5
    got = {item["name"]: item for item in body["programs"]}
    assert set(got) == set(expected)
    for name, meta in expected.items():
        assert got[name] == meta


def test_create_sweep_rejects_unknown_program_bad_objective_and_escaped_variant_table(
    api_client: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /autosearch fails closed on invalid program, objective, variant_table_path, or pipeline."""
    ws = tmp_path / "ws_fail"
    ws.mkdir()
    _seed_thread_workspace(api_client, "t-fail", ws)
    fasta = ws / "db.fasta"
    fasta.write_text(">P10001\nMAKDEFGHIKL\n", encoding="utf-8")
    msalign = ws / "sample_ms2.msalign"
    msalign.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    outside_vcf = tmp_path / "escape_variants.vcf"
    outside_vcf.write_text("##fileformat=VCFv4.2\n", encoding="utf-8")

    spawned: list[dict[str, Any]] = []

    async def _no_spawn(**kw: Any) -> int:
        spawned.append(kw)
        return 1

    monkeypatch.setattr(ab, "_spawn_runner", _no_spawn)

    bad_cases = [
        {
            "program": "nonexistent_program",
            "dataset_path": str(msalign),
            "fasta_path": str(fasta),
            "thread_id": "t-fail",
        },
        {
            "program": "param_tuning",
            "objective": "sav_disambiguation",
            "dataset_path": str(msalign),
            "fasta_path": str(fasta),
            "thread_id": "t-fail",
        },
        {
            "program": "sav_mutation",
            "objective": "depth",
            "dataset_path": str(msalign),
            "fasta_path": str(fasta),
            "thread_id": "t-fail",
        },
        {
            "program": "sav_mutation",
            "objective": "sav_disambiguation",
            "dataset_path": str(msalign),
            "fasta_path": str(fasta),
            "variant_table_path": str(outside_vcf),
            "thread_id": "t-fail",
        },
        {
            "program": "param_tuning",
            "dataset_path": str(msalign),
            "fasta_path": str(fasta),
            "pipeline": {"pipeline_id": "empty_pipe", "steps": []},
            "thread_id": "t-fail",
        },
    ]
    for payload in bad_cases:
        res = api_client.post("/autosearch", json=payload)
        assert res.status_code in (400, 422), (payload, res.status_code, res.text)
    assert spawned == []


def test_create_sweep_accepts_v2_program_and_serializes_config_yaml(
    api_client: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /autosearch passes v2 program, objective, and confined variant_table_path into config.yaml."""
    ws = _ws_root()
    _seed_thread_workspace(api_client, "t-v2-post", ws)
    fasta = ws / "db.fasta"
    fasta.write_text(">P10001\nMAKDEFGHIKL\n", encoding="utf-8")
    msalign = ws / "sample_ms2.msalign"
    msalign.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    vcf = ws / "variants.tsv"
    vcf.write_text("accession\tposition\tref\talt\nP10001\t2\tA\tG\n", encoding="utf-8")

    captured: dict[str, Any] = {}

    async def _fake_spawn(**kw: Any) -> int:
        captured["yaml"] = kw["config_yaml"]
        with sqlite3.connect(_db_file()) as cx:
            cx.execute(
                "INSERT INTO sweep_runs (run_id, config_json, state, created_at, thread_id) "
                "VALUES (?, ?, ?, ?, ?)",
                (Path(kw["outputs_dir"]).name, json.dumps({"x": 1}), "CREATED", _now(), "t-v2-post"),
            )
            cx.commit()
        return 7777

    monkeypatch.setattr(ab, "_spawn_runner", _fake_spawn)
    monkeypatch.setattr(ab, "REGISTER_WAIT_SECONDS", 0.05)
    monkeypatch.setattr(ab, "_runner_pid_state", lambda _d: "absent")
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:9")

    res = api_client.post(
        "/autosearch",
        json={
            "program": "sav_mutation",
            "objective": "sav_disambiguation",
            "dataset_path": str(msalign),
            "fasta_path": str(fasta),
            "variant_table_path": str(vcf),
            "thread_id": "t-v2-post",
        },
    )
    assert res.status_code == 200, res.text
    import yaml

    parsed = yaml.safe_load(captured["yaml"])
    assert parsed["program_name"] == "sav_mutation"
    assert parsed["harness"] == "v2"
    assert parsed["objective"] == "sav_disambiguation"
    assert parsed["variant_table_path"] == str(vcf)


def test_v2_run_end_to_end_readable_via_status_list_trials_results_world_state_and_evidence(
    api_client: Any,
) -> None:
    """Running run_harness_cli populates all v2 REST endpoints including /world-state and /evidence?kind=..."""
    ws = _ws_root()
    _seed_thread_workspace(api_client, "t-v2-api", ws)
    fasta = ws / "db.fasta"
    fasta.write_text(">P10001\nMAKDEFGHIKL\n", encoding="utf-8")
    msalign = ws / "sample_ms2.msalign"
    msalign.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    run_id = "v2-api-run-1"
    out_dir = ws / layout.PRODUCT_RUNS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    async def _execute_v2_run() -> None:
        sm = await _deps.get_sweep_manager()
        assert isinstance(sm._store, ExperimentalistStore)
        with toolsandbox_host.host_read_scope(workspace_root=ws), input_read_scope(ws):
            cfg = RunConfig.from_dict({
                "run_id": run_id,
                "thread_id": "t-v2-api",
                "dataset_path": str(msalign),
                "fasta_path": str(fasta),
                "program_name": "deep_characterization",
                "objective": "balanced",
                "proposer": "classic",
                "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 5.0},
            })
        await run_harness_cli(
            cfg, sm._store, out_dir, anchor=ws, max_cycles=2, step_executor=_ApiFakeExecutor(),
        )

    api_client.portal.call(_execute_v2_run)

    status_res = api_client.get(f"/autosearch/{run_id}")
    assert status_res.status_code == 200, status_res.text
    status_body = status_res.json()
    assert status_body["harness"] == "v2"
    assert status_body["program_name"] == "deep_characterization"
    assert status_body["program_metadata"]["name"] == "deep_characterization"
    assert status_body["evidence_count"] >= 2
    assert isinstance(status_body["elites"], dict)
    assert status_body["stop_reason"] is not None

    list_body = api_client.get("/autosearch", params={"thread_id": "t-v2-api"}).json()
    row = next(r for r in list_body["runs"] if r["run_id"] == run_id)
    assert row["harness"] == "v2"
    assert row["program_name"] == "deep_characterization"
    assert row["evidence_count"] >= 2

    trials_body = api_client.get(f"/autosearch/{run_id}/trials").json()
    assert trials_body["harness"] == "v2"
    assert len(trials_body["trials"]) >= 1

    results_body = api_client.get(f"/autosearch/{run_id}/results").json()
    assert results_body["harness"] == "v2"
    assert results_body["program_name"] == "deep_characterization"
    assert isinstance(results_body["elites"], dict)
    assert isinstance(results_body["evidence_summary"], dict)

    ws_res = api_client.get(f"/autosearch/{run_id}/world-state")
    assert ws_res.status_code == 200, ws_res.text
    ws_body = ws_res.json()
    assert ws_body["run_id"] == run_id
    assert ws_body["program_name"] == "deep_characterization"
    assert len(ws_body["trials"]) >= 1
    assert api_client.get("/autosearch/unknown-run/world-state").status_code == 404

    ev_all = api_client.get(f"/autosearch/{run_id}/evidence")
    assert ev_all.status_code == 200, ev_all.text
    ev_all_body = ev_all.json()
    assert ev_all_body["count"] >= 2
    assert "ptm_shift_cluster" in ev_all_body["by_kind"]

    ev_ptm = api_client.get(f"/autosearch/{run_id}/evidence", params={"kind": "ptm_shift_cluster"})
    assert ev_ptm.status_code == 200, ev_ptm.text
    ev_ptm_body = ev_ptm.json()
    assert ev_ptm_body["count"] >= 1
    assert all(rec["kind"] == "ptm_shift_cluster" for rec in ev_ptm_body["evidence"])
