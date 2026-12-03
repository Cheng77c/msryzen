"""Tests for /autosearch router.

Exercise each endpoint via api_client (TestClient) without spawning real
sweep subprocesses. We seed sweep_runs / sweep_cycles via raw sqlite3 (sync)
so we avoid cross-event-loop issues with the cached aiosqlite connection.
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest

from topdown_agent.api import deps as _deps
from topdown_agent.workspace import layout


@pytest.fixture(autouse=True)
def _reset_sweep_manager():
    """Drop any cached SweepManager between tests so fresh STUDIO_WORKSPACE wins."""
    _deps.clear_sweep_manager()
    yield
    _deps.clear_sweep_manager()


def _db_file() -> Path:
    from topdown_agent.runtime.state_db import studio_db_path

    return Path(studio_db_path())


#: Every AutoSearch run belongs to a conversation (sweep_runs.thread_id is NOT NULL).
THREAD = "t-sweeps"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _seed_run(client, run_id: str, state: str = "RUNNING", thread_id: str = THREAD) -> None:
    """Open the state through any endpoint, then seed via sqlite3."""
    client.get("/autosearch")  # opens the state database
    with sqlite3.connect(_db_file()) as cx:
        cx.execute(
            "INSERT INTO sweep_runs (run_id, config_json, state, created_at, thread_id) "
            "VALUES (?, ?, ?, ?, ?)",
            (run_id, json.dumps({"x": 1}), state, _now(), thread_id),
        )
        cx.commit()


def _seed_cycle(client, run_id: str, cycle_id: int, **finish) -> None:
    with sqlite3.connect(_db_file()) as cx:
        cx.execute(
            "INSERT INTO sweep_cycles (run_id, cycle_id, started_at, status, "
            "stage_outputs_json) VALUES (?, ?, ?, 'ok', '{}')",
            (run_id, cycle_id, _now()),
        )
        if finish:
            cx.execute(
                "UPDATE sweep_cycles SET finished_at = ?, status = ?, "
                "stage_outputs_json = ?, best_metric_value = ? "
                "WHERE run_id = ? AND cycle_id = ?",
                (_now(), finish.get("status", "ok"),
                 json.dumps(finish.get("stage_outputs", {})),
                 finish.get("best_metric_value"),
                 run_id, cycle_id),
            )
        cx.commit()


def _seed_proposal(client, proposal_id: str, run_id: str, cycle_id: int,
                   op_args: dict) -> None:
    with sqlite3.connect(_db_file()) as cx:
        cx.execute(
            "INSERT INTO sweep_proposals (proposal_id, run_id, cycle_id, "
            "stage, op_type, op_args_json, risk_assessment_json, decision) "
            "VALUES (?, ?, ?, 'acquire', 'toppic.run', ?, '{}', 'accepted')",
            (proposal_id, run_id, cycle_id, json.dumps(op_args)),
        )
        cx.commit()


def test_list_returns_empty(api_client):
    res = api_client.get("/autosearch")
    assert res.status_code == 200
    assert res.json() == {"runs": []}


def test_list_shows_seeded_run(api_client):
    _seed_run(api_client, "r1")
    runs = api_client.get("/autosearch").json()["runs"]
    assert any(r["run_id"] == "r1" for r in runs)


def test_list_exposes_thread_ownership(api_client):
    _seed_run(api_client, "owned", state="COMPLETED", thread_id="thread-a")
    _seed_run(api_client, "other", state="COMPLETED", thread_id="thread-b")

    response = api_client.get("/autosearch", params={"thread_id": "thread-a"})
    assert response.status_code == 200
    runs = {run["run_id"]: run for run in response.json()["runs"]}
    assert set(runs) == {"owned"}
    assert runs["owned"]["thread_id"] == "thread-a"

    all_runs = {run["run_id"]: run for run in api_client.get("/autosearch").json()["runs"]}
    assert all_runs["other"]["thread_id"] == "thread-b"


def test_get_unknown_returns_404(api_client):
    assert api_client.get("/autosearch/nope").status_code == 404


def test_get_status_for_existing_run(api_client):
    _seed_run(api_client, "r1")
    _seed_cycle(api_client, "r1", 1, status="ok", best_metric_value=42.0)
    data = api_client.get("/autosearch/r1").json()
    assert data["run_id"] == "r1"
    assert data["cycles_total"] == 1
    assert data["cycles_completed"] == 1


def test_cycles_endpoint_decodes_json(api_client):
    _seed_run(api_client, "r1")
    _seed_cycle(api_client, "r1", 1,
                status="ok", stage_outputs={"a": 1}, best_metric_value=10.0)
    cycles = api_client.get("/autosearch/r1/cycles").json()["cycles"]
    assert len(cycles) == 1
    assert cycles[0]["stage_outputs"] == {"a": 1}


def test_scratch_unknown_returns_empty(api_client):
    res = api_client.get("/autosearch/r-noexist/scratch")
    assert res.status_code == 200
    assert res.json() == {"entries": []}


def test_log_unknown_returns_empty(api_client):
    res = api_client.get("/autosearch/r-noexist/log")
    assert res.status_code == 200
    assert res.json() == {"text": ""}


def test_config_missing_returns_404(api_client):
    res = api_client.get("/autosearch/nope/config")
    assert res.status_code == 404


def test_axes_empty_for_unknown(api_client):
    res = api_client.get("/autosearch/nope/axes")
    assert res.status_code == 200
    assert res.json() == {"axes": []}


def test_axes_derives_param_values(api_client):
    _seed_run(api_client, "r1")
    _seed_cycle(api_client, "r1", 1)
    _seed_proposal(api_client, "p1", "r1", 1, {"tol": 10, "n": 0})
    _seed_proposal(api_client, "p2", "r1", 1, {"tol": 15, "n": 0})
    _seed_proposal(api_client, "p3", "r1", 1, {"tol": 20, "n": 1})
    axes = api_client.get("/autosearch/r1/axes").json()["axes"]
    names = {a["name"] for a in axes}
    assert names == {"tol", "n"}


def test_pause_unknown_returns_404(api_client):
    res = api_client.post("/autosearch/nope/pause")
    assert res.status_code == 404


def test_pause_running_flips_state(api_client):
    _seed_run(api_client, "r1", state="RUNNING")
    body = api_client.post("/autosearch/r1/pause").json()
    assert body["ok"] is True and body["new_state"] == "PAUSED"


def test_abort_unknown_returns_404(api_client):
    res = api_client.post("/autosearch/nope/abort")
    assert res.status_code == 404


def test_delete_unknown_returns_404(api_client):
    res = api_client.delete("/autosearch/nope")
    assert res.status_code == 404


def test_delete_hides_from_list(api_client):
    _seed_run(api_client, "r1", state="COMPLETED")
    assert api_client.delete("/autosearch/r1").status_code == 200
    runs = api_client.get("/autosearch").json()["runs"]
    assert not any(r["run_id"] == "r1" for r in runs)


def test_resume_unknown_returns_400(api_client):
    res = api_client.post("/autosearch/nope/resume")
    assert res.status_code == 400


def test_the_promotion_routes_are_not_served(api_client):
    assert api_client.post("/autosearch/r/scratch/e/promote").status_code in (404, 405)
    assert api_client.get("/autosearch/r/promotions").status_code in (404, 405)
    for verb in ("approve", "reject"):
        res = api_client.post(f"/autosearch/r/promotions/q/{verb}", json={})
        assert res.status_code in (404, 405)


# ── Reasoning UI endpoints (cycle_stage_outputs, hypotheses) ───────────

def _seed_stage_output(run_id, cycle_id, order, stage_name, metadata):
    with sqlite3.connect(_db_file()) as cx:
        cx.execute(
            "INSERT INTO cycle_stage_outputs "
            "(run_id, cycle_id, stage_order, stage_name, summary, "
            " metadata_json, fallback_used, emitted_at) "
            "VALUES (?, ?, ?, ?, ?, ?, 0, ?)",
            (run_id, cycle_id, order, stage_name, f"{stage_name} summary",
             json.dumps(metadata), _now()),
        )
        cx.commit()


def test_cycle_stages_returns_per_stage_rows(api_client):
    _seed_run(api_client, "r1")
    _seed_cycle(api_client, "r1", 1)
    _seed_stage_output("r1", 1, 0, "gap", {"gaps": ["a"]})
    _seed_stage_output("r1", 1, 1, "hypothesize", {"hypotheses": []})
    res = api_client.get("/autosearch/r1/cycles/1/stages").json()
    assert [s["stage_name"] for s in res["stages"]] == ["gap", "hypothesize"]
    assert res["stages"][0]["metadata"] == {"gaps": ["a"]}


def test_hypotheses_listing_attaches_verdict(api_client):
    _seed_run(api_client, "r1")
    _seed_cycle(api_client, "r1", 1)
    hyp = {
        "_id": "h-1", "knob": "num_shift", "claim": "c",
        "mechanism": "m" * 10, "expected_direction": "up",
        "expected_pct": 5, "falsifier": "f" * 10, "confidence": 0.7,
    }
    _seed_stage_output("r1", 1, 1, "hypothesize", {"hypotheses": [hyp]})
    _seed_stage_output("r1", 1, 5, "reflect", {
        "verdict": "provisional_confirmed",
        "effect_size_pct": 6.0,
        "hypothesis_id": "h-1",
    })
    res = api_client.get("/autosearch/r1/hypotheses").json()
    assert len(res["hypotheses"]) == 1
    h = res["hypotheses"][0]
    assert h["hypothesis_id"] == "h-1"
    assert h["verdicts"][0]["verdict"] == "provisional_confirmed"


def test_hypothesis_detail_404_for_unknown(api_client):
    _seed_run(api_client, "r1")
    res = api_client.get("/autosearch/r1/hypotheses/h-doesnt-exist")
    assert res.status_code == 404


# ── Result interfaces (results / candidate-modifications / steering) ───

def _outputs_root() -> Path:
    return Path(os.environ["STUDIO_WORKSPACE"]) / layout.PRODUCT_RUNS_DIR


def test_results_null_until_finalized(api_client):
    assert api_client.get("/autosearch/r-none/results").json() is None


def test_results_returns_finalized_json(api_client):
    root = _outputs_root() / "r1"
    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": "r1", "stop_reason": "goal_met", "cycles": 2,
        "best_metric_values": {"proteoform_pass_count": 28.0},
        "diagnostic_metrics_best": {"effective_fdr": 0.0, "decoy_hits": 0.0},
    }
    (root / "results.json").write_text(json.dumps(payload))
    # No run record for r1: the results carry the preset-eligibility verdict (S6a contract).
    assert api_client.get("/autosearch/r1/results").json() == {
        **payload, "preset_eligible": False, "preset_ineligible_reason": "AutoSearch run record not found",
    }


def test_candidate_modifications_null_until_finalized(api_client):
    assert api_client.get("/autosearch/r-none/candidate-modifications").json() is None


def test_candidate_modifications_returns_json(api_client):
    root = _outputs_root() / "r1"
    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "recovered": {"Acetyl": 12, "Formyl": 3},
        "candidate_modifications": [[57.0, 6], [-117.0, 5]],
    }
    (root / "candidate_modifications.json").write_text(json.dumps(payload))
    assert api_client.get("/autosearch/r1/candidate-modifications").json() == payload


def test_steering_returns_queued_and_writes_file(api_client):
    body = api_client.post(
        "/autosearch/r1/steering", json={"directive": "  try error tolerance  "},
    ).json()
    assert body["status"] == "queued"
    assert body["directive"] == "try error tolerance"  # stripped
    assert (_outputs_root() / "r1" / "steering.jsonl").exists()


def test_create_sweep_without_workspace_rejected(api_client):
    """A thread with no workspace must not start AutoSearch — otherwise its
    artifacts fall back to the shared global default. The guard fires before
    any sweep subprocess is spawned, so no real run starts."""
    res = api_client.post(
        "/autosearch",
        json={
            "dataset_path": "/tmp/x.msalign",
            "fasta_path": "/tmp/db.fasta",
            "goal_value": 10,
            "thread_id": "thread-with-no-workspace",
        },
    )
    assert res.status_code == 400
    assert "WORKSPACE_NOT_SELECTED" in res.json()["detail"]


def test_create_sweep_rejects_an_msalign_in_joint_mode_with_the_reason(api_client, monkeypatch):
    """The config is parsed before any runner is spawned, and the reason reaches
    the client — it used to surface as a success toast over a dead process."""
    from topdown_agent.runtime.experimentalist import agent_bridge as ab

    spawned = []
    async def _no_spawn(**kw):
        spawned.append(kw)
        return 1
    monkeypatch.setattr(ab, "_spawn_runner", _no_spawn)
    res = api_client.post("/autosearch", json={
        "mode": "joint", "mzml_path": "/tmp/x.mzML", "dataset_path": "/tmp/x_ms2.msalign",
        "fasta_path": "/tmp/db.fasta", "goal_value": 10,
    })
    assert res.status_code == 400
    assert "not comparable" in res.json()["detail"]
    assert spawned == []


def test_create_sweep_passes_mode_and_protocol_through(api_client, monkeypatch):
    from topdown_agent.runtime.experimentalist import agent_bridge as ab

    captured = {}

    async def fake_spawn(**kw):
        captured["yaml"] = kw["config_yaml"]
        # The real runner registers its own row (state CREATED) before create returns; since
        # 7968d465 a create without that row is refused. Stand in for the runner's registration.
        with sqlite3.connect(_db_file()) as cx:
            cx.execute(
                "INSERT INTO sweep_runs (run_id, config_json, state, created_at, thread_id) "
                "VALUES (?, ?, ?, ?, ?)",
                (Path(kw["outputs_dir"]).name, json.dumps({"x": 1}), "CREATED", _now(), THREAD),
            )
            cx.commit()
        return 4242
    monkeypatch.setattr(ab, "_spawn_runner", fake_spawn)
    monkeypatch.setattr(ab, "REGISTER_WAIT_SECONDS", 0.05)
    monkeypatch.setattr(ab, "_runner_pid_state", lambda _d: "absent")
    # The test process holds the state directory, so it is the backend the runner calls back.
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:9")
    res = api_client.post("/autosearch", json={
        "mode": "topfd", "mzml_path": "/tmp/x.mzML", "fasta_path": "/tmp/db.fasta",
        "goal_value": 10, "validation": "none", "depth_gate": 0,
        "fixed_params": {"toppic": {"num_shift": 2}},
    })
    assert res.status_code == 200, res.text
    import yaml
    cfg = yaml.safe_load(captured["yaml"])
    assert cfg["mode"] == "topfd" and cfg["validation"] == "none" and cfg["depth_gate"] == 0
    assert cfg["fixed_params"] == {"toppic": {"num_shift": 2}}
    assert "dataset_path" not in cfg


# ── Run overview, trial ledger, steering history, knowledge review ─────────

def _write_engine3_run(run_id: str) -> Path:
    """A minimal engine-3 run directory: config, one checkpoint with a ledger."""
    from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager, RunState
    root = _outputs_root() / run_id
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.yaml").write_text(
        "run_id: x\nmzml_path: /d/s.mzML\nfasta_path: /d/h.fasta\nmode: joint\n"
        "validation: holdout\ngoal:\n  threshold: {metric: proteoform_pass_count, op: '>=', value: 70}\n"
        "budget: {max_cpu_hours: 24, max_wall_clock_hours: 12, max_disk_gb: 50, max_cycles: 20}\n",
        encoding="utf-8",
    )
    base = {"trial_id": "t-base", "cycle_id": 0, "config": {"topfd": {}, "toppic": {}},
            "split": "A", "pfm": 30.0, "role": "baseline"}
    cand = {"trial_id": "t-1", "cycle_id": 1, "config": {"topfd": {}, "toppic": {"num_shift": 2}},
            "split": "A", "pfm": 34.0, "role": "candidate", "block": "toppic",
            "parent_id": "t-base", "cached": {"topfd": True}, "result_tsv": "/nowhere.tsv",
            "paired": {"ref": "t-base", "gained": 5, "lost": 1, "delta": 4, "z": 1.6,
                       "p_gain": 0.11, "p_loss": 0.98, "p_two_sided": 0.22}}
    st = RunState(run_id=run_id, cycle_id=1, trials=[base, cand], baseline_id="t-base",
                  incumbent_id="t-1", best_metric_values={"proteoform_pass_count": 34.0},
                  cpu_hours_used=1.25,
                  scheduler={"order": ["toppic", "topfd"], "block": "toppic", "cycles": 1,
                             "stall": 0, "exhausted": [], "log": []})
    CheckpointManager(root).save(st)
    return root


def test_status_carries_mode_goal_budget_and_schedule(api_client):
    _seed_run(api_client, "e3")
    _write_engine3_run("e3")
    body = api_client.get("/autosearch/e3").json()
    assert body["mode"] == "joint" and body["validation"] == "holdout"
    assert body["goal"]["value"] == 70
    assert body["budget"]["max_cycles"] == 20 and body["cpu_hours_used"] == 1.25
    assert body["scheduler"]["block"] == "toppic"
    assert body["baseline_pfm"] == 30.0 and body["incumbent_id"] == "t-1"
    runs = api_client.get("/autosearch").json()["runs"]
    row = next(r for r in runs if r["run_id"] == "e3")
    assert row["mode"] == "joint" and row["best_pfm"] == 34.0 and row["baseline_pfm"] == 30.0


def test_trials_endpoint_returns_ledger_and_effects(api_client):
    _seed_run(api_client, "e3t")
    _write_engine3_run("e3t")
    body = api_client.get("/autosearch/e3t/trials").json()
    assert [t["trial_id"] for t in body["trials"]] == ["t-base", "t-1"]
    assert "result_tsv" not in body["trials"][1]
    assert body["trials"][1]["cached"] == {"topfd": True}
    [eff] = body["effects"]
    assert eff["knob"] == "toppic.num_shift"
    assert eff["observations"][0]["gained"] == 5


def test_trials_endpoint_empty_for_old_runs(api_client):
    _seed_run(api_client, "old")
    assert api_client.get("/autosearch/old/trials").json()["trials"] == []


def test_steering_history(api_client):
    _seed_run(api_client, "st")
    assert api_client.get("/autosearch/st/steering").json() == {"directives": []}
    api_client.post("/autosearch/st/steering", json={"directive": "改调 TopFD"})
    d = api_client.get("/autosearch/st/steering").json()["directives"]
    assert [x["directive"] for x in d] == ["改调 TopFD"] and d[0]["ts"]


def test_scratch_view_splits_note_and_evidence(api_client):
    from topdown_agent.runtime.experimentalist.scratch import ScratchPad

    _seed_run(api_client, "kr")
    pad = ScratchPad(_outputs_root() / "kr", "kr")
    pad.append(1, "toppic", "high_leverage", "num_shift 1→2 有效", "t-1")

    scratch = api_client.get("/autosearch/kr/scratch").json()["entries"]
    assert scratch[0]["body"] == "num_shift 1→2 有效" and scratch[0]["evidence"] == "t-1"


def test_scratch_view_entries_carry_no_promotion_flag(api_client):
    from topdown_agent.runtime.experimentalist.scratch import ScratchPad

    _seed_run(api_client, "np")
    ScratchPad(_outputs_root() / "np", "np").append(1, "toppic", "pitfalls", "x", "t-1")

    [entry] = api_client.get("/autosearch/np/scratch").json()["entries"]
    assert "promotable" not in entry
