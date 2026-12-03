"""Extra SweepManager tests covering the 5 frontend-panel methods."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread, state_db_file
from topdown_agent.runtime.experimentalist.agent_bridge import SweepManager
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

SWEEP_THREAD = "t-sweep"


@pytest.fixture
async def setup(tmp_path: Path):
    db = state_db_file(tmp_path)
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    store = ExperimentalistStore(js)
    outputs = tmp_path / "out"
    outputs.mkdir()
    sm = SweepManager(store=store, db_path=db, outputs_root=outputs)
    yield sm, store, outputs
    await js.close()


class TestListCycles:
    async def test_decodes_stage_outputs(self, setup):
        sm, store, _ = setup
        await store.insert_run("r", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
        await store.insert_cycle("r", 1)
        await store.finish_cycle(
            "r", 1, status="ok",
            stage_outputs={"acquire": {"proposals": [1, 2]}},
            best_metric_value=10.0,
        )
        cycles = await sm.list_cycles("r")
        assert len(cycles) == 1
        assert cycles[0]["stage_outputs"]["acquire"]["proposals"] == [1, 2]
        assert "stage_outputs_json" not in cycles[0]

    async def test_empty_for_unknown_run(self, setup):
        sm, *_ = setup
        assert await sm.list_cycles("nope") == []


class TestReadConfig:
    async def test_returns_text_and_parsed(self, setup, tmp_path):
        sm, store, outputs = setup
        (outputs / "r").mkdir()
        (outputs / "r" / "config.yaml").write_text("run_id: r\nbudget:\n  max_cpu_hours: 1.0\n")
        result = await sm.read_config("r")
        assert "run_id: r" in result["yaml_text"]
        assert result["parsed"]["budget"]["max_cpu_hours"] == 1.0

    async def test_missing_raises(self, setup):
        sm, *_ = setup
        with pytest.raises(FileNotFoundError):
            await sm.read_config("nope")


class TestGetParamAxes:
    async def test_groups_by_param_with_unique_values(self, setup):
        sm, store, _ = setup
        await store.insert_run("r", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
        await store.insert_cycle("r", 1)
        await store.insert_proposal(
            "p1", "r", 1, "acquire", "toppic.run",
            {"mass_error_tolerance": 10, "num_shift": 0},
            "r1", {"risk": "safe"},
        )
        await store.insert_proposal(
            "p2", "r", 1, "acquire", "toppic.run",
            {"mass_error_tolerance": 15, "num_shift": 0},
            "r2", {"risk": "safe"},
        )
        await store.insert_proposal(
            "p3", "r", 1, "acquire", "toppic.run",
            {"mass_error_tolerance": 20, "num_shift": 1},
            "r3", {"risk": "safe"},
        )
        axes = await sm.get_param_axes("r")
        by_name = {a["name"]: a for a in axes}
        assert "mass_error_tolerance" in by_name
        assert sorted(by_name["mass_error_tolerance"]["values"]) == [10, 15, 20]
        assert sorted(by_name["num_shift"]["values"]) == [0, 1]

    async def test_drops_single_value_param(self, setup):
        sm, store, _ = setup
        await store.insert_run("r", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
        await store.insert_cycle("r", 1)
        await store.insert_proposal(
            "p1", "r", 1, "acquire", "toppic.run",
            {"only_one": 1}, "r", {},
        )
        await store.insert_proposal(
            "p2", "r", 1, "acquire", "toppic.run",
            {"only_one": 1}, "r", {},
        )
        axes = await sm.get_param_axes("r")
        assert axes == []  # only one unique value

    async def test_empty_for_no_proposals(self, setup):
        sm, *_ = setup
        assert await sm.get_param_axes("nope") == []


class TestSoftDelete:
    async def test_marks_deleted_and_hides_from_list(self, setup):
        sm, store, _ = setup
        await store.insert_run("a", "{}", state="COMPLETED", thread_id=SWEEP_THREAD)
        await store.insert_run("b", "{}", state="COMPLETED", thread_id=SWEEP_THREAD)
        await sm.soft_delete("a")

        visible = await sm.list_runs()
        ids = {r["run_id"] for r in visible}
        assert ids == {"b"}

        # Still queryable directly + visible with include_deleted=True
        all_runs = await store.list_runs(include_deleted=True)
        assert {r["run_id"] for r in all_runs} == {"a", "b"}
        a = await store.get_run("a")
        assert a["hidden_at"] is not None

    async def test_unknown_raises(self, setup):
        sm, *_ = setup
        with pytest.raises(ValueError, match="not found"):
            await sm.soft_delete("nope")


class TestGetResultsPresetEligibility:
    async def test_reports_eligible_for_holdout_tuned_run(self, setup):
        sm, store, outputs = setup
        ws = outputs.parent / "ws"
        run_dir = ws / ".msryzen" / "runs" / "r-ok"
        run_dir.mkdir(parents=True)
        await store.insert_run("r-ok", "{}", state="COMPLETED", thread_id=SWEEP_THREAD, outputs_dir=str(run_dir))
        (run_dir / "results.json").write_text(
            json.dumps(
                {
                    "run_id": "r-ok",
                    "adopted_config": {"toppic": {"mass_error_tolerance": 10}},
                    "verification": {
                        "decision": "tuned",
                        "validation": "holdout",
                        "heldout_resolvable": True,
                        "suspect": False,
                        "heldout_paired": {"gained": 20, "lost": 3, "p_gain": 0.001},
                    },
                    "final": {"pfm": 500, "status": "ok", "decision": "tuned"},
                }
            ),
            encoding="utf-8",
        )
        res = await sm.get_results("r-ok", workspace_root=str(ws))
        assert res is not None
        assert res["preset_eligible"] is True
        assert res["preset_ineligible_reason"] is None

    async def test_reports_ineligible_when_validation_none(self, setup):
        sm, store, outputs = setup
        await store.insert_run("r-none", "{}", state="COMPLETED", thread_id=SWEEP_THREAD)
        run_dir = outputs / "r-none"
        run_dir.mkdir(parents=True)
        (run_dir / "results.json").write_text(
            json.dumps(
                {
                    "run_id": "r-none",
                    "adopted_config": {"toppic": {"mass_error_tolerance": 10}},
                    "verification": {
                        "decision": "tuned",
                        "validation": "none",
                        "heldout_resolvable": True,
                        "suspect": False,
                    },
                }
            ),
            encoding="utf-8",
        )
        res = await sm.get_results("r-none")
        assert res is not None
        assert res["preset_eligible"] is False
        assert isinstance(res["preset_ineligible_reason"], str) and res["preset_ineligible_reason"]


class TestResultsEligibilityByWorkspace:
    async def test_eligibility_follows_the_workspace_that_owns_the_run(self, setup, tmp_path):
        sm, store, _ = setup
        ws = tmp_path / "ws"
        run_dir = ws / ".msryzen" / "runs" / "r-ws"
        run_dir.mkdir(parents=True)
        await store.insert_run("r-ws", "{}", state="COMPLETED", thread_id=SWEEP_THREAD, outputs_dir=str(run_dir))
        (run_dir / "results.json").write_text(json.dumps({
            "run_id": "r-ws", "adopted_config": {"toppic": {"mass_error_tolerance": 10}},
            "verification": {"decision": "tuned", "validation": "holdout",
                             "heldout_resolvable": True, "suspect": False},
        }), encoding="utf-8")
        mine = await sm.get_results("r-ws", workspace_root=str(ws))
        other = await sm.get_results("r-ws", workspace_root=str(tmp_path / "other"))
        assert mine["preset_eligible"] is True and mine["preset_ineligible_reason"] is None
        assert other["preset_eligible"] is False
        assert "workspace" in other["preset_ineligible_reason"]
