"""Tests for runtime.experimentalist.store."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

SWEEP_THREAD = "t-sweep"


@pytest.fixture
async def store(tmp_path: Path):
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    yield ExperimentalistStore(js)
    await js.close()


class TestSweepRuns:
    async def test_insert_and_get(self, store: ExperimentalistStore):
        await store.insert_run("run-1", json.dumps({"a": 1}), state="CREATED", thread_id=SWEEP_THREAD)
        r = await store.get_run("run-1")
        assert r is not None
        assert r["state"] == "CREATED"
        assert json.loads(r["config_json"]) == {"a": 1}
        assert r["created_at"] is not None
        assert r["started_at"] is None

    async def test_mark_started(self, store: ExperimentalistStore):
        await store.insert_run("run-2", "{}", thread_id=SWEEP_THREAD)
        await store.mark_started("run-2")
        r = await store.get_run("run-2")
        assert r["state"] == "RUNNING"
        assert r["started_at"] is not None

    async def test_mark_started_does_not_overwrite_paused(self, store: ExperimentalistStore):
        await store.insert_run("run-paused", "{}", state="PAUSED", thread_id=SWEEP_THREAD)
        await store.mark_started("run-paused")
        r = await store.get_run("run-paused")
        assert r["state"] == "PAUSED"
        assert r["started_at"] is None

    async def test_update_state_with_finish(self, store: ExperimentalistStore, tmp_path: Path):
        out = tmp_path / "ws" / "runs" / "run-3"
        await store.insert_run("run-3", "{}", thread_id=SWEEP_THREAD, outputs_dir=str(out))
        await store.update_run_state(
            "run-3", "COMPLETED", finished_at=True, final_report_path=str(out / "r.md"),
            expected_state="CREATED",
        )
        r = await store.get_run("run-3")
        assert r["state"] == "COMPLETED"
        assert r["finished_at"] is not None
        assert r["outputs_dir"] == str(out)
        assert r["final_report_path"] == str(out / "r.md")

    async def test_a_final_report_outside_the_output_root_is_refused(self, store: ExperimentalistStore,
                                                                     tmp_path: Path):
        await store.insert_run("run-3b", "{}", thread_id=SWEEP_THREAD, outputs_dir=str(tmp_path / "ws" / "o"))
        with pytest.raises(ValueError, match="not under the output root"):
            await store.update_run_state(
                "run-3b", "COMPLETED", final_report_path="/elsewhere/r.md", expected_state="CREATED",
            )

    async def test_a_run_without_a_workspace_is_refused(self, store: ExperimentalistStore):
        from topdown_agent.workspace import WorkspaceNotSelectedError

        with pytest.raises(WorkspaceNotSelectedError):
            await store.insert_run("run-3c", "{}", thread_id="t-no-workspace")
        assert await store.get_run("run-3c") is None

    async def test_comparability_uncertain(self, store: ExperimentalistStore):
        await store.insert_run("run-4", "{}", thread_id=SWEEP_THREAD)
        await store.update_run_state("run-4", "RUNNING", comparability_uncertain=True, expected_state="CREATED")
        r = await store.get_run("run-4")
        assert r["comparability_uncertain"] == 1

    async def test_update_run_flags_preserves_state(self, store: ExperimentalistStore):
        await store.insert_run("run-flags", "{}", state="PAUSED", thread_id=SWEEP_THREAD)
        await store.update_run_flags("run-flags", comparability_uncertain=True)
        r = await store.get_run("run-flags")
        assert r["state"] == "PAUSED"
        assert r["comparability_uncertain"] == 1

    async def test_list_by_state(self, store: ExperimentalistStore):
        await store.insert_run("a", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
        await store.insert_run("b", "{}", state="COMPLETED", thread_id=SWEEP_THREAD)
        await store.insert_run("c", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
        running = await store.list_runs(state="RUNNING")
        assert {r["run_id"] for r in running} == {"a", "c"}


class TestSweepCycles:
    async def test_insert_and_finish(self, store: ExperimentalistStore):
        await store.insert_run("run-5", "{}", thread_id=SWEEP_THREAD)
        await store.insert_cycle("run-5", 1)
        await store.finish_cycle(
            "run-5", 1,
            status="ok",
            stage_outputs={"gap": ["g1"]},
            best_metric_value=1850.0,
            notes="hit threshold",
        )
        cycles = await store.get_cycles("run-5")
        assert len(cycles) == 1
        c = cycles[0]
        assert c["status"] == "ok"
        assert c["best_metric_value"] == 1850.0
        assert json.loads(c["stage_outputs_json"]) == {"gap": ["g1"]}
        assert c["finished_at"] is not None

    async def test_cycles_ordered_by_id(self, store: ExperimentalistStore):
        await store.insert_run("run-6", "{}", thread_id=SWEEP_THREAD)
        await store.insert_cycle("run-6", 2)
        await store.insert_cycle("run-6", 1)
        await store.insert_cycle("run-6", 3)
        cycles = await store.get_cycles("run-6")
        assert [c["cycle_id"] for c in cycles] == [1, 2, 3]


class TestSweepProposals:
    async def test_full_lifecycle(self, store: ExperimentalistStore):
        await store.insert_run("run-7", "{}", thread_id=SWEEP_THREAD)
        await store.insert_cycle("run-7", 1)
        await store.insert_proposal(
            proposal_id="p-1",
            run_id="run-7",
            cycle_id=1,
            stage="hypothesize",
            op_type="submit_toppic",
            op_args={"e": 15},
            rationale="try -l",
            risk_assessment={"final_risk": "safe", "source": "rule_table"},
        )
        pending = await store.list_pending_proposals("run-7")
        assert len(pending) == 1
        assert pending[0]["op_type"] == "submit_toppic"

        await store.decide_proposal(
            "p-1", decision="accepted", decided_by="auto"
        )
        pending = await store.list_pending_proposals("run-7")
        assert len(pending) == 0

    async def test_fallback_decision(self, store: ExperimentalistStore):
        await store.insert_run("run-8", "{}", thread_id=SWEEP_THREAD)
        await store.insert_cycle("run-8", 1)
        await store.insert_proposal(
            "p-2", "run-8", 1, "design", "swap_fasta",
            {"new": "x.fasta"}, "exploring", {"final_risk": "high"},
        )
        await store.decide_proposal(
            "p-2", decision="fallback_taken", decided_by="fallback",
            fallback_action="AUTO_REJECT_AND_MARK_UNCOMPARABLE",
        )
        pending = await store.list_pending_proposals("run-8")
        assert len(pending) == 0


class TestNodeIntegration:
    async def test_sweep_run_id_on_nodes(self, store: ExperimentalistStore, tmp_path: Path):
        """Sanity: nodes table accepts the new sweep_run_id column."""
        await store.insert_run("run-9", "{}", thread_id=SWEEP_THREAD)
        js = store.job_store
        await js.ensure_lineage_root("root-1", str(tmp_path / "ws" / "d"), thread_id=SWEEP_THREAD)
        async with js.transaction() as conn:
            await conn.execute(
                """
                INSERT INTO nodes (
                    node_id, root_id, status, submitted_at,
                    params_json, params_fingerprint, sweep_run_id, tool
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("n-1", "root-1", "COMPLETED", "2026-01-01T00:00:00Z",
                 "{}", "f1", "run-9", "toppic"),
            )
        async with js.read() as conn, conn.execute(
            "SELECT sweep_run_id FROM nodes WHERE node_id = 'n-1'"
        ) as cur:
            row = await cur.fetchone()
        assert row["sweep_run_id"] == "run-9"
