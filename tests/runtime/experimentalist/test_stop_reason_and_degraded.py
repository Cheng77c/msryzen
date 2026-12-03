"""A run must report why it stopped, and a degraded cycle must leave a record.

Both surfaced in the 43-sample benchmark and again in the SW620 case run.
Fifteen runs were labelled `wall_clock_hit` while the wall was hours away — they
had simply reached `--max-cycles`. And a cycle that degrades aborts the stage
loop, so nothing after the failing stage is persisted and the reason lives only
in the log: reading the database, cycles 10, 12 and 15 of a fifteen-cycle run
simply do not exist, and the best-value trace reads 9 → 11 → 13.
"""
from __future__ import annotations

import csv
import json

import pytest

from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager
from topdown_agent.runtime.experimentalist.controller import CycleStop
from topdown_agent.runtime.experimentalist.controller import RunController, StageOutput, StubStage
from topdown_agent.runtime.experimentalist.trials import Ledger

from .test_wall_budget_fake_tools import Clock, Proposer, _setup, store  # noqa: F401


class TestStopReasonNaming:
    def test_cycle_cap_has_its_own_reason(self):
        assert hasattr(CycleStop, "CYCLE_CAP_HIT")
        assert CycleStop.CYCLE_CAP_HIT == "cycle_cap_hit"
        assert CycleStop.CYCLE_CAP_HIT != CycleStop.WALL_CLOCK_HIT

    def test_wall_clock_reason_still_exists_for_the_real_wall(self):
        assert CycleStop.WALL_CLOCK_HIT == "wall_clock_hit"


class TestDegradedCycleLeavesARecord:
    def test_failure_is_rendered_as_a_stage_output(self):
        """The controller records the failing stage and the exception."""
        from topdown_agent.runtime.experimentalist.controller import (
            degradation_record,
        )
        out = degradation_record("execute", RuntimeError("all toppic proposals failed"))
        assert out.summary.startswith("degraded")
        assert "execute" in out.summary
        assert out.metadata["failed_stage"] == "execute"
        assert "all toppic proposals failed" in out.metadata["error"]

    def test_record_names_the_stage_even_for_an_unnamed_failure(self):
        from topdown_agent.runtime.experimentalist.controller import (
            degradation_record,
        )
        out = degradation_record("gap", ValueError())
        assert out.metadata["failed_stage"] == "gap"
        assert out.metadata["error_type"] == "ValueError"


class _FailAfterWinner(Proposer):
    def __init__(self, *, last_failure=None):
        super().__init__()
        self.last_failure = last_failure

    async def run(self, state, prior):
        if state.cycle_id >= 2:
            if state.cycle_id == 4 and self.last_failure:
                await self.last_failure(state)
            raise RuntimeError("synthetic exploration failure")
        return await super().run(state, prior)


async def _degraded_run(tmp_path, store, monkeypatch, *, last_failure=None, before_start=None):
    clock = Clock()
    cfg, stages, out = _setup(tmp_path, clock, toppic_h=0.01, max_wall=20.0)
    stages[3] = _FailAfterWinner(last_failure=last_failure)
    controller = RunController(cfg, store, CheckpointManager(out), stages, output_dir=out, clock=clock)
    await controller.create()
    notices = []
    update = store.update_run_state

    async def observe(run_id, state, **kwargs):
        if state == "ABORTED":
            path = out / "results.json"
            notices.append(json.loads(path.read_text()) if path.exists() else None)
        return await update(run_id, state, **kwargs)

    monkeypatch.setattr(store, "update_run_state", observe)
    if before_start:
        await before_start(controller, stages, clock)
    reason = await controller.start(max_cycles=12)
    result = json.loads((out / "results.json").read_text())
    with (out / "trajectory.tsv").open() as fh:
        trajectory = list(csv.DictReader(fh, delimiter="\t"))
    return controller, stages, clock, out, reason, result, trajectory, notices


async def test_degraded_winner_is_paired_before_terminal_notice(tmp_path, store, monkeypatch):
    ctl, stages, clock, out, reason, result, rows, notices = await _degraded_run(
        tmp_path, store, monkeypatch)
    assert reason == result["stop_reason"] == "degraded_limit"
    assert (await store.get_run(ctl.config.run_id))["state"] == "ABORTED"
    cycles = await store.get_cycles(ctl.config.run_id)
    assert [c["status"] for c in cycles] == ["ok", "degraded", "degraded", "degraded"]
    failed = await store.get_stage_outputs_for_cycle(ctl.config.run_id, 4)
    assert any("synthetic exploration failure" in str(item) for item in failed)
    ver = result["verification"]
    assert ver["decision"] == "tuned" and ver["heldout_paired"]["gained"] == 6
    assert ver["baseline_heldout"] is not None and ver["incumbent_heldout"] is not None
    pair = [row for row in rows if row["role"] == "verify"]
    assert len(pair) == 2 and all(row["split"] == "B" for row in pair)
    assert notices == [result]
    assert CheckpointManager(out).load_latest().verification == ver
    # A second finalization reuses the same pair and full result.
    before = len(stages[4]._inner.runner.calls)
    await ctl._finalize()
    assert len(stages[4]._inner.runner.calls) == before


async def test_degraded_insufficient_budget_is_unverified(tmp_path, store, monkeypatch):
    clock_holder = {}

    async def spend_remaining(state):
        clock_holder["clock"].hours(20)

    async def setup(ctl, stages, clock):
        clock_holder["clock"] = clock

    ctl, stages, clock, out, reason, result, rows, notices = await _degraded_run(
        tmp_path, store, monkeypatch, last_failure=spend_remaining, before_start=setup)
    assert reason == "degraded_limit"
    assert result["verification"]["decision"] == "unverified"
    assert "budget" in result["verification"]["reason"]
    assert not [row for row in rows if row["role"] == "verify"]
    assert notices == [result]


async def test_degraded_needs_the_full_estimate_to_fit(tmp_path, store, monkeypatch):
    holder = {}

    async def consume_time(state):
        for row in state.trials:
            if row["split"] == "A":
                row["cost_seconds"] = {"toppic": 3 * 3600}
        holder["clock"].hours(9)

    async def setup(ctl, stages, clock):
        holder["clock"] = clock

    ctl, stages, clock, out, reason, result, rows, notices = await _degraded_run(
        tmp_path, store, monkeypatch, last_failure=consume_time, before_start=setup)
    assert reason == "degraded_limit"
    assert result["verification"]["decision"] == "unverified"
    assert not [row for row in rows if row["role"] == "verify"]


async def test_degraded_identity_change_is_an_error(tmp_path, store, monkeypatch):
    async def change_input(state):
        (tmp_path / "db.fasta").write_text(">changed\nABC\n")

    ctl, stages, clock, out, reason, result, rows, notices = await _degraded_run(
        tmp_path, store, monkeypatch, last_failure=change_input)
    assert reason == "degraded_limit"
    assert result["verification"]["decision"] == "error"
    assert "differ" in result["verification"]["reason"]
    assert not [row for row in rows if row["role"] == "verify"]


async def test_degraded_noncomparable_run_does_not_verify(tmp_path, store, monkeypatch):
    async def mark_uncertain(state):
        state.comparability_uncertain = True

    ctl, stages, clock, out, reason, result, rows, notices = await _degraded_run(
        tmp_path, store, monkeypatch, last_failure=mark_uncertain)
    assert result["verification"]["decision"] in {"unverified", "error"}
    assert "compar" in result["verification"]["reason"].lower()
    assert not [row for row in rows if row["role"] == "verify"]


async def test_degraded_reuses_a_checkpointed_half_of_pair(tmp_path, store, monkeypatch):
    stage_holder = {}

    async def save_first(state):
        stage, checkpoint = stage_holder["stage"], stage_holder["checkpoint"]
        base = Ledger(state.trials).get(state.baseline_id)
        await stage._verify(state, base, "baseline")
        checkpoint.save(state)

    async def setup(ctl, stages, clock):
        stage_holder.update(stage=stages[4]._inner, checkpoint=ctl.checkpoint)

    ctl, stages, clock, out, reason, result, rows, notices = await _degraded_run(
        tmp_path, store, monkeypatch, last_failure=save_first, before_start=setup)
    pair = [row for row in rows if row["role"] == "verify"]
    assert len(pair) == 2 and all(row["split"] == "B" for row in pair)
    assert result["verification"]["decision"] == "tuned"
    assert len([c for c, cwd in stages[4]._inner.runner.calls if "verify" in cwd.parts]) == 2


async def test_degraded_verification_failure_is_unverified(tmp_path, store, monkeypatch):
    async def setup(ctl, stages, clock):
        runner = stages[4]._inner.runner
        original = runner.run

        def fail_incumbent(cmd, cwd, timeout):
            if "verify" in cwd.parts and cwd.name.startswith("incumbent-"):
                from topdown_agent.runtime.experimentalist.stages.execute import ToppicRunResult
                runner.calls.append((list(cmd), cwd))
                return ToppicRunResult(returncode=1, stderr="synthetic verification failure")
            return original(cmd, cwd, timeout)

        monkeypatch.setattr(runner, "run", fail_incumbent)

    ctl, stages, clock, out, reason, result, rows, notices = await _degraded_run(
        tmp_path, store, monkeypatch, before_start=setup)
    assert result["verification"]["decision"] in {"unverified", "error"}
    assert "verification" in result["verification"]["reason"]
    assert result["verification"].get("heldout_paired") is None
    assert notices == [result]
    before = len(stages[4]._inner.runner.calls)
    await ctl._finalize()
    assert len(stages[4]._inner.runner.calls) == before


async def test_explicit_abort_does_not_verify(tmp_path, store, monkeypatch):
    async def abort(ctl, stages, clock):
        await ctl.request_abort()

    ctl, stages, clock, out, reason, result, rows, notices = await _degraded_run(
        tmp_path, store, monkeypatch, before_start=abort)
    assert reason == "user_requested"
    assert not [row for row in rows if row["role"] == "verify"]


async def test_degraded_without_baseline_explains_missing_verification(tmp_path, store):
    clock = Clock()
    cfg, stages, out = _setup(tmp_path, clock, toppic_h=0.01, max_wall=20.0)

    class Fail:
        name = "execute"

        async def run(self, state, prior):
            raise RuntimeError("synthetic exploration failure")

    stages[4] = Fail()
    ctl = RunController(cfg, store, CheckpointManager(out), stages, output_dir=out, clock=clock)
    await ctl.create()
    assert await ctl.start(max_cycles=12) == "degraded_limit"
    result = json.loads((out / "results.json").read_text())
    assert result["verification"]["decision"] in {"unverified", "error"}
    assert "baseline" in result["verification"]["reason"].lower()
