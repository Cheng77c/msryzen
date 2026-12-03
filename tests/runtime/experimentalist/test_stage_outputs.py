"""Tests for migration 005 (cycle_stage_outputs) + ExperimentalistStore methods
+ RunController per-stage persistence hook.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager
from topdown_agent.runtime.experimentalist.controller import (
    RunController, StageOutput, StubStage,
)
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.experimentalist.stages.llm._hypothesis_id import (
    hypothesis_id,
)
from tests.helpers.state import make_job_store, seed_thread

SWEEP_THREAD = "t-sweep"


@pytest.fixture
async def store(tmp_path: Path):
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    yield ExperimentalistStore(js)
    await js.close()


# ────────────────────── store ──────────────────────

class TestStageOutputsStore:
    async def test_insert_and_read(self, store: ExperimentalistStore):
        # Need a parent sweep_runs + sweep_cycles row to satisfy FK.
        await store.insert_run("r1", "{}", thread_id=SWEEP_THREAD)
        await store.insert_cycle("r1", 1)
        await store.insert_stage_output(
            run_id="r1", cycle_id=1, stage_order=0, stage_name="gap",
            summary="2 gaps", metadata={"gaps": ["k1", "k2"]},
        )
        await store.insert_stage_output(
            run_id="r1", cycle_id=1, stage_order=1, stage_name="hypothesize",
            summary="1 hyp",
            metadata={"hypotheses": [{
                "_id": "h-abc", "knob": "num_shift",
                "claim": "c", "mechanism": "m" * 10,
                "expected_direction": "up", "expected_pct": 5,
                "falsifier": "f" * 10, "confidence": 0.7,
            }]},
        )

        rows = await store.get_stage_outputs_for_cycle("r1", 1)
        assert len(rows) == 2
        assert [r["stage_name"] for r in rows] == ["gap", "hypothesize"]
        assert rows[0]["metadata"]["gaps"] == ["k1", "k2"]
        assert rows[0]["fallback_used"] is False

    async def test_resume_replaces_same_stage(self, store: ExperimentalistStore):
        await store.insert_run("r2", "{}", thread_id=SWEEP_THREAD)
        await store.insert_cycle("r2", 1)
        await store.insert_stage_output(
            run_id="r2", cycle_id=1, stage_order=0, stage_name="gap",
            summary="old", metadata={"v": 1},
        )
        await store.insert_stage_output(
            run_id="r2", cycle_id=1, stage_order=0, stage_name="gap",
            summary="new", metadata={"v": 2}, replace=True,
        )
        rows = await store.get_stage_outputs_for_cycle("r2", 1)
        assert len(rows) == 1
        assert rows[0]["summary"] == "new"
        assert rows[0]["metadata"]["v"] == 2

    async def test_insert_cycle_idempotent_for_resume(self, store: ExperimentalistStore):
        """On resume the controller re-enters a cycle whose row already exists;
        insert_cycle must not raise on the duplicate (UNIQUE run_id, cycle_id)."""
        await store.insert_run("rcyc", "{}", thread_id=SWEEP_THREAD)
        await store.insert_cycle("rcyc", 1)
        await store.finish_cycle("rcyc", 1, status="ok", best_metric_value=42.0)
        # Re-insert same cycle (resume path) — must be a no-op, not an error.
        await store.insert_cycle("rcyc", 1)
        cycles = await store.get_cycles("rcyc")
        assert len(cycles) == 1
        # Existing finished row preserved (INSERT OR IGNORE kept it).
        assert cycles[0]["best_metric_value"] == 42.0

    async def test_fallback_columns(self, store: ExperimentalistStore):
        await store.insert_run("r3", "{}", thread_id=SWEEP_THREAD)
        await store.insert_cycle("r3", 1)
        await store.insert_stage_output(
            run_id="r3", cycle_id=1, stage_order=2, stage_name="design",
            summary="fb", metadata={},
            fallback_used=True, fallback_reason="HTTP 503",
            fallback_from="design.llm",
        )
        rows = await store.get_stage_outputs_for_cycle("r3", 1)
        assert rows[0]["fallback_used"] is True
        assert rows[0]["fallback_reason"] == "HTTP 503"
        assert rows[0]["fallback_from"] == "design.llm"

    async def test_get_hypotheses_for_run_attaches_verdicts(
        self, store: ExperimentalistStore,
    ):
        await store.insert_run("r4", "{}", thread_id=SWEEP_THREAD)
        await store.insert_cycle("r4", 1)
        await store.insert_cycle("r4", 2)
        h = {
            "_id": "h-1", "knob": "num_shift", "claim": "c",
            "mechanism": "m" * 10, "expected_direction": "up",
            "expected_pct": 5, "falsifier": "f" * 10, "confidence": 0.7,
        }
        await store.insert_stage_output(
            run_id="r4", cycle_id=1, stage_order=1, stage_name="hypothesize",
            summary="", metadata={"hypotheses": [h]},
        )
        await store.insert_stage_output(
            run_id="r4", cycle_id=1, stage_order=5, stage_name="reflect",
            summary="",
            metadata={
                "verdict": "provisional_confirmed",
                "effect_size_pct": 6.2,
                "hypothesis_id": "h-1",
            },
        )
        # Same hyp re-emitted next cycle, upgraded
        await store.insert_stage_output(
            run_id="r4", cycle_id=2, stage_order=1, stage_name="hypothesize",
            summary="", metadata={"hypotheses": [h]},
        )
        await store.insert_stage_output(
            run_id="r4", cycle_id=2, stage_order=5, stage_name="reflect",
            summary="",
            metadata={
                "verdict": "confirmed",
                "effect_size_pct": 7.0,
                "hypothesis_id": "h-1",
            },
        )
        hyps = await store.get_hypotheses_for_run("r4")
        # One row per (cycle, hyp) — hyp emitted twice
        assert len(hyps) == 2
        # Both rows attach the same verdict list for "h-1"
        assert [v["verdict"] for v in hyps[0]["verdicts"]] == [
            "provisional_confirmed", "confirmed",
        ]


# ────────────────────── hypothesis id ──────────────────────

class TestHypothesisId:
    def test_deterministic(self):
        h = {"knob": "num_shift", "expected_direction": "up", "mechanism": "abc"}
        assert hypothesis_id(h) == hypothesis_id(dict(h))
        assert hypothesis_id(h).startswith("h-")

    def test_passthrough_when_id_present(self):
        assert hypothesis_id({"_id": "h-custom"}) == "h-custom"


# ────────────────────── controller hook ──────────────────────

class TestControllerStageHook:
    async def test_hook_persists_each_stage(self, tmp_path: Path):
        js = await make_job_store(tmp_path)
        await seed_thread(js, SWEEP_THREAD)
        store = ExperimentalistStore(js)
        try:
            from topdown_agent.runtime.experimentalist.config import RunConfig
            cfg = RunConfig.from_dict({"thread_id": SWEEP_THREAD, 
                "run_id": "rctrl",
                "dataset_path": str(tmp_path / "fake.msalign"),
                "fasta_path": str(tmp_path / "fake.fasta"),
                "goal": {"threshold": {
                    "metric": "proteoform_pass_count", "op": ">=", "value": 1e9,
                }},
                "budget": {
                    "max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0,
                    "max_disk_gb": 1.0,
                },
            })
            stages = [
                StubStage(name=n, return_value=StageOutput(
                    summary=f"{n} done", metadata={"i": idx},
                ))
                for idx, n in enumerate([
                    "gap", "hypothesize", "design",
                    "acquire", "execute", "reflect",
                ])
            ]
            ctrl = RunController(
                cfg, store, CheckpointManager(tmp_path), stages,
                output_dir=tmp_path,
            )
            await ctrl.create()
            await ctrl.start(max_cycles=1)

            rows = await store.get_stage_outputs_for_cycle("rctrl", 1)
            assert len(rows) == 6
            assert [r["stage_name"] for r in rows] == [
                "gap", "hypothesize", "design", "acquire", "execute", "reflect",
            ]
            assert [r["stage_order"] for r in rows] == [0, 1, 2, 3, 4, 5]
            assert rows[0]["metadata"]["i"] == 0
        finally:
            await js.close()
