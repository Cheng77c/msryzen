"""Tests for SweepManager — agent-facing API.

We test the DB-backed parts directly. Subprocess spawning is tested via a
short smoke that uses --max-cycles 1 + a config that no-op completes fast.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from topdown_agent.runtime.experimentalist.agent_bridge import SweepManager
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from tests.helpers.state import make_job_store, state_db_file, seed_thread

SWEEP_THREAD = "t-sweep"


MINI_GOAL = {"threshold": {"metric": "proteoform_pass_count", "op": ">=", "value": 99999}}


@pytest.fixture
async def setup(tmp_path: Path):
    db = state_db_file(tmp_path)
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    store = ExperimentalistStore(js)
    outputs = tmp_path / "out"
    outputs.mkdir()
    sm = SweepManager(store=store, db_path=db, outputs_root=outputs)
    yield sm, store, outputs, db
    await js.close()


class TestStatusList:
    async def test_status_unknown_returns_none(self, setup):
        sm, *_ = setup
        assert (await sm.get_status("nope")) is None

    async def test_list_returns_empty(self, setup):
        sm, *_ = setup
        assert await sm.list_runs() == []

    async def test_list_thread_ownership_is_opt_in(self, setup):
        sm, store, *_ = setup
        await seed_thread(store.job_store, "thread-a")
        await store.insert_run("owned", "{}", state="COMPLETED", thread_id="thread-a")
        await store.insert_run("other", "{}", state="COMPLETED", thread_id=SWEEP_THREAD)

        default_runs = await sm.list_runs(thread_id="thread-a")
        assert {run["run_id"] for run in default_runs} == {"owned"}
        assert all("thread_id" not in run for run in default_runs)

        runs = await sm.list_runs(thread_id="thread-a", include_thread_id=True)
        assert [(run["run_id"], run["thread_id"]) for run in runs] == [("owned", "thread-a")]

    async def test_status_for_existing_run(self, setup):
        sm, store, outputs, db = setup
        await store.insert_run("r1", json.dumps({"x": 1}), state="RUNNING", thread_id=SWEEP_THREAD)
        await store.insert_cycle("r1", 1)
        await store.finish_cycle("r1", 1, status="ok", best_metric_value=42.0)
        s = await sm.get_status("r1")
        assert s is not None
        assert s["state"] == "RUNNING"
        assert s["cycles_total"] == 1
        assert s["cycles_completed"] == 1


class TestCycleProgress:
    async def test_baseline_phase_before_any_cycle(self, setup):
        sm, store, *_ = setup
        await store.insert_run("rb", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
        cp = (await sm.get_status("rb"))["cycle_progress"]
        assert cp["phase"] == "baseline" and cp["cycle_id"] is None

    async def test_stage_and_trials_of_the_open_round(self, setup):
        sm, store, outputs, _ = setup
        await store.insert_run("rc", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
        await store.insert_cycle("rc", 1)
        await store.finish_cycle("rc", 1, status="ok", best_metric_value=1.0)
        await store.insert_cycle("rc", 2)
        names = ["gap", "hypothesize", "design", "acquire"]
        pool = [{"changes": {"toppic.num_shift": 2}, "status": "selected"},
                {"changes": {"topfd.use_msdeconv": True}, "status": "selected"},
                {"changes": {"x": 1}, "status": "rejected"}]
        for order, name in enumerate(names):
            await store.insert_stage_output(
                run_id="rc", cycle_id=2, stage_order=order, stage_name=name, summary=name,
                metadata={"block": "toppic", "pool": pool} if name == "acquire" else {})
        run_dir = sm._dir_for("rc", await store.get_run("rc"))
        run_dir.mkdir(parents=True, exist_ok=True)
        lines = [{"work_dir": str(run_dir / "cycle_00002" / "p-aa")},
                 {"work_dir": str(run_dir / "cycle_00002" / "p-aa")},   # same trial, second tool
                 {"work_dir": str(run_dir / "cycle_00001" / "p-old")},  # earlier round
                 {"work_dir": str(run_dir / "artifacts" / "topfd" / "k.tmp")}]
        (run_dir / "stage-diagnostics.jsonl").write_text("\n".join(map(json.dumps, lines)) + "\n")
        cp = (await sm.get_status("rc"))["cycle_progress"]
        assert (cp["phase"], cp["cycle_id"], cp["stage_current"]) == ("cycle", 2, "execute")
        assert cp["stages_done"] == names
        assert (cp["trials_planned"], cp["trials_done"], cp["block"]) == (2, 1, "toppic")
        assert cp["trial_changes"][1] == {"topfd.use_msdeconv": True}

    async def test_absent_when_not_running(self, setup):
        sm, store, *_ = setup
        await store.insert_run("rd", "{}", state="COMPLETED", thread_id=SWEEP_THREAD)
        assert (await sm.get_status("rd"))["cycle_progress"] is None


class TestPauseAbort:
    async def test_pause_running(self, setup):
        sm, store, *_ = setup
        await store.insert_run("r", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
        r = await sm.pause("r")
        assert r["ok"]
        assert r["new_state"] == "PAUSED"
        assert (await store.get_run("r"))["state"] == "PAUSED"

    async def test_abort_running(self, setup):
        sm, store, *_ = setup
        await store.insert_run("r", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
        r = await sm.abort("r")
        assert r["ok"]
        assert (await store.get_run("r"))["state"] == "ABORTED"

    async def test_pause_terminal_run(self, setup):
        sm, store, *_ = setup
        await store.insert_run("r", "{}", state="COMPLETED", thread_id=SWEEP_THREAD)
        r = await sm.pause("r")
        assert not r["ok"]
        assert "terminal" in r["reason"]

    async def test_signal_unknown_raises(self, setup):
        sm, *_ = setup
        with pytest.raises(ValueError, match="not found"):
            await sm.pause("nope")


class TestScratch:
    async def test_scratch_for_run_with_no_outputs(self, setup):
        sm, *_ = setup
        assert await sm.read_scratch("r-noexist") == []

    async def test_scratch_returns_entries(self, setup):
        sm, store, outputs, _ = setup
        await store.insert_run("r", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
        # Manually create a scratch entry
        from topdown_agent.runtime.experimentalist.scratch import ScratchPad
        sp = ScratchPad(outputs / "r", "r")
        sp.append(1, "toppic", "high_leverage", "test content", "ev1")
        entries = await sm.read_scratch("r")
        assert len(entries) == 1
        assert entries[0]["tool"] == "toppic"


class TestRegisterWait:
    """L10-F6: the registration wait follows the runner's liveness instead of a tight fixed timer."""

    @pytest.fixture
    def clock(self, monkeypatch):
        import types

        import topdown_agent.runtime.experimentalist.agent_bridge as ab
        now = [0.0]

        async def fake_sleep(s):
            now[0] += s

        monkeypatch.setattr(ab, "time", types.SimpleNamespace(monotonic=lambda: now[0]))
        monkeypatch.setattr(ab.asyncio, "sleep", fake_sleep)
        return now

    @staticmethod
    def _sm(tmp_path, get_run):
        class _Store:
            pass
        store = _Store()
        store.get_run = get_run
        return SweepManager(store=store, db_path=tmp_path / "db", outputs_root=tmp_path)

    async def test_registers_after_six_seconds_still_succeeds(self, tmp_path, monkeypatch, clock):
        import topdown_agent.runtime.experimentalist.agent_bridge as ab
        monkeypatch.setattr(ab, "_runner_pid_state", lambda _d: "alive")
        stopped = []

        async def fake_stop(d):
            stopped.append(d)

        monkeypatch.setattr(ab, "_stop_runner", fake_stop)

        async def get_run(_rid):
            return {"run_id": "r"} if clock[0] >= 6.0 else None

        await self._sm(tmp_path, get_run)._poll_registered("r", tmp_path, tmp_path / "runner.log")
        assert 6.0 <= clock[0] < 7.0 and not stopped

    async def test_exited_before_register_fails_fast_with_log_tail(self, tmp_path, monkeypatch, clock):
        import topdown_agent.runtime.experimentalist.agent_bridge as ab
        monkeypatch.setattr(ab, "_runner_pid_state", lambda _d: "dead")

        async def fake_stop(d):
            return False

        monkeypatch.setattr(ab, "_stop_runner", fake_stop)
        log = tmp_path / "runner.log"
        log.write_text("Traceback\nValueError: boom\n")

        async def get_run(_rid):
            return None

        with pytest.raises(RuntimeError, match=r"(?s)did not register run r.*ValueError: boom"):
            await self._sm(tmp_path, get_run)._poll_registered("r", tmp_path, log)
        assert clock[0] < 1.0

    async def test_absent_pid_state_ends_at_the_ceiling(self, tmp_path, monkeypatch, clock):
        import topdown_agent.runtime.experimentalist.agent_bridge as ab
        monkeypatch.setattr(ab, "_runner_pid_state", lambda _d: "absent")

        async def fake_stop(d):
            return False

        monkeypatch.setattr(ab, "_stop_runner", fake_stop)

        async def get_run(_rid):
            return None

        with pytest.raises(RuntimeError, match="did not register run r"):
            await self._sm(tmp_path, get_run)._poll_registered("r", tmp_path, tmp_path / "none.log")
        assert ab.REGISTER_WAIT_SECONDS >= 30.0
        assert ab.REGISTER_WAIT_SECONDS <= clock[0] < ab.REGISTER_WAIT_SECONDS + 1.0
