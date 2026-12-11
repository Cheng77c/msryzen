"""g6fixZ2 (DEC-384): the hand-over of an AutoSearch result.

Goal optional; the identity rule and the trial trajectory reach the model in the result;
no real search is started (the fake clock/tools of the wall-budget tests stand in).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.experimentalist import evidence as E
from topdown_agent.runtime.experimentalist.agent_bridge import _build_config_yaml
from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager
from topdown_agent.runtime.experimentalist.config import RunConfig
from topdown_agent.runtime.experimentalist.controller import CycleStop, RunController, StubStage
from topdown_agent.runtime.experimentalist.goal_dsl import parse_goal
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

from .test_agent_tools_wiring import fake_adapter  # noqa: F401  (fixture)
from .test_joint_pipeline import _BASE, _joint_stage
from .test_wall_budget_fake_tools import (
    Clock,
    Costed,
    Proposer,
    TimedTopfd,
    TimedToppic,
    _score,
)

SWEEP_THREAD = "t-sweep"


def _cfg(tmp_path, *, with_goal: bool, max_wall: float = 40.0) -> RunConfig:
    data = {**_BASE, "thread_id": SWEEP_THREAD, "run_id": "z2-1", "mode": "joint",
            "mzml_path": str(tmp_path / "sample.mzML"),
            "budget": {"max_cpu_hours": 1000, "max_wall_clock_hours": max_wall, "max_disk_gb": 1}}
    if not with_goal:
        data.pop("goal")
    return RunConfig.from_dict(data)


@pytest.fixture
async def store(tmp_path: Path):
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    yield ExperimentalistStore(js)
    await js.close()


async def _run(tmp_path, store, *, with_goal: bool, max_wall: float = 40.0):
    clock = Clock()
    stage = _joint_stage(tmp_path, TimedToppic(clock, 1.0, _score), TimedTopfd(clock, 0.0),
                         validation="holdout", split_salt="s", depth_gate=3)
    cfg = _cfg(tmp_path, with_goal=with_goal, max_wall=max_wall)
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    stages = [StubStage(name="gap"), StubStage(name="hypothesize"), StubStage(name="design"),
              Proposer(None), Costed(stage, 1.0), StubStage(name="reflect")]
    ctl = RunController(cfg, store, CheckpointManager(out), stages, output_dir=out, clock=clock)
    await ctl.create()
    reason = await ctl.start(max_cycles=200)
    return reason, out, json.loads((out / "results.json").read_text())


# ── Z2-2: the goal may be left out ───────────────────────────────────────────

def test_a_config_without_goal_parses_and_never_reports_the_goal_met():
    cfg = _cfg(Path("/x"), with_goal=False)
    assert cfg.goal.evaluate(object()) is False          # nothing to compare: never met
    assert cfg.goal.progress_pct(object()) == 0.0
    assert parse_goal(None).evaluate(object()) is False


def test_a_config_with_goal_is_unchanged():
    cfg = _cfg(Path("/x"), with_goal=True)
    assert type(cfg.goal).__name__ == "GoalThreshold"


def test_the_rendered_yaml_without_goal_round_trips():
    import yaml
    text = _build_config_yaml(
        run_id="r", dataset_path="/d/x_ms2.msalign", fasta_path="/f.fa", feature_path=None,
        goal=None, max_cpu_hours=1, max_wall_clock_hours=1, max_disk_gb=1, aggregate="median",
        mzml_path=None, confirmation_runs=1, thread_id="")
    data = yaml.safe_load(text)
    assert "goal" not in data
    RunConfig.from_dict(data)


async def test_a_run_without_goal_ends_on_budget(tmp_path, store):
    reason, _out, res = await _run(tmp_path, store, with_goal=False)
    assert reason == CycleStop.BUDGET_EXHAUSTED
    assert res["verification"]["decision"] == "tuned"


async def test_a_run_with_goal_keeps_its_old_stop(tmp_path, store):
    reason, _out, _res = await _run(tmp_path, store, with_goal=True)      # _BASE goal: >= 1
    assert reason == CycleStop.GOAL_MET


def test_the_http_body_and_tool_schema_accept_no_goal():
    from types import SimpleNamespace

    from langchain_core.utils.function_calling import convert_to_openai_tool

    from topdown_agent.agent.tools import build_agent_tools
    from topdown_agent.api.sweeps import StartSweepBody

    assert StartSweepBody(fasta_path="/f.fa", mzml_path="/x.mzML").goal_value is None
    tool = next(t for t in build_agent_tools(SimpleNamespace(_workspace_root="/tmp"))
                if t.name == "start_autosearch")
    fn = convert_to_openai_tool(tool)["function"]
    assert "goal_value" not in fn["parameters"].get("required", [])
    text = fn["parameters"]["properties"]["goal_value"]["description"]
    assert "省略" in text and "无明确目标" in text


async def test_start_autosearch_without_goal_value_passes_no_goal(fake_adapter, monkeypatch):
    import topdown_agent.runtime.experimentalist.agent_bridge as ab
    from topdown_agent.agent.tools import build_agent_tools

    captured: dict = {}

    class _Res:
        run_id = "autosearch-z2"; pid = 1
        outputs_dir = "/tmp/x"; config_path = "/tmp/x/c.yaml"; log_path = "/tmp/x/r.log"

    async def fake_start_run(self, **kwargs):
        captured.update(kwargs)
        return _Res()

    monkeypatch.setattr(ab.SweepManager, "start_run", fake_start_run, raising=True)
    tool = next(t for t in build_agent_tools(fake_adapter) if t.name == "start_autosearch")
    out = await tool.coroutine(dataset_path="x_ms2.msalign", fasta_path="db.fasta",
                               config={"configurable": {"thread_id": "t-1"}})
    assert json.loads(out)["ok"] is True
    assert captured["goal"] is None


async def test_start_autosearch_with_goal_value_keeps_the_threshold(fake_adapter, monkeypatch):
    import topdown_agent.runtime.experimentalist.agent_bridge as ab
    from topdown_agent.agent.tools import build_agent_tools

    captured: dict = {}

    class _Res:
        run_id = "autosearch-z2"; pid = 1
        outputs_dir = "/tmp/x"; config_path = "/tmp/x/c.yaml"; log_path = "/tmp/x/r.log"

    async def fake_start_run(self, **kwargs):
        captured.update(kwargs)
        return _Res()

    monkeypatch.setattr(ab.SweepManager, "start_run", fake_start_run, raising=True)
    tool = next(t for t in build_agent_tools(fake_adapter) if t.name == "start_autosearch")
    await tool.coroutine(dataset_path="x_ms2.msalign", fasta_path="db.fasta", goal_value=1800.0,
                         config={"configurable": {"thread_id": "t-1"}})
    assert captured["goal"] == {"threshold": {"metric": "proteoform_pass_count", "op": ">=",
                                              "value": 1800.0}}


# ── Z2-4: the identity rule is in the result ─────────────────────────────────

async def test_result_states_the_identity_rule_the_code_uses(tmp_path, store):
    _reason, _out, res = await _run(tmp_path, store, with_goal=False)
    assert res["proteoform_identity_rule"] == E.IDENTITY_RULE
    assert str(E.MASS_MATCH_DA) in res["proteoform_identity_rule"]
    assert "accession" in res["proteoform_identity_rule"]


def test_the_rule_text_is_built_from_the_matching_constants():
    # the tolerance in the sentence is the tolerance mcnemar() defaults to
    import inspect
    assert inspect.signature(E.mcnemar).parameters["tol"].default == E.MASS_MATCH_DA
    assert f"{E.MASS_MATCH_DA} Da" in E.IDENTITY_RULE


# ── Z2-3: trajectory.tsv ─────────────────────────────────────────────────────

async def test_finalize_writes_one_trajectory_row_per_trial(tmp_path, store):
    _reason, out, res = await _run(tmp_path, store, with_goal=False)
    path = out / "trajectory.tsv"
    assert path.is_file() and res["trajectory_file"] == str(path)
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(rows) == res["n_trials"] >= 4
    assert list(rows[0]) == ["cycle", "trial_id", "split", "role", "metric", "incumbent"]
    assert sum(1 for r in rows if r["role"] == "final" and r["split"] == "full") == 1
    assert rows[0]["role"] == "baseline" and rows[0]["incumbent"] == "1"
    # the cycle-1 tolerance-5 candidate wins on every split and replaces the incumbent
    assert any(r["incumbent"] == "1" and r["role"] != "baseline" for r in rows)
    assert all(r["metric"] != "" for r in rows)


# ── review round 1 ───────────────────────────────────────────────────────────

async def test_a_failed_trajectory_write_still_leaves_results_json(tmp_path, store, monkeypatch):
    def boom(self):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(RunController, "_write_trajectory", boom)
    reason, out, res = await _run(tmp_path, store, with_goal=False)
    assert res["stop_reason"] == reason
    assert res["final"] is not None and "adopted_config" in res
    assert res["trajectory_file"] is None and "No space" in res["trajectory_error"]
    assert (out / "candidate_modifications.json").is_file()


async def test_the_incumbent_column_is_explained_in_the_result(tmp_path, store):
    _r, _out, res = await _run(tmp_path, store, with_goal=False)
    note = res["trajectory_incumbent_note"]
    assert "not the final adoption" in note and "adopted_config" in note


def test_the_rule_names_the_mass_column_and_the_missing_mass_case():
    assert "'Proteoform mass' column" in E.IDENTITY_RULE
    assert "no readable mass" in E.IDENTITY_RULE
