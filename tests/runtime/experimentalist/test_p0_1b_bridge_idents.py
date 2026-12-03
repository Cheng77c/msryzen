"""P0-1b fix round 1: the run_id check lives in the bridge, not only in the HTTP layer.

The agent tools call SweepManager directly, so a run_id such as ``../victim`` must be refused
there, before any directory is made, read or written. A runner spawn is stubbed, so a missing
check shows up as a recorded spawn, never as a real process.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tests.helpers.state import make_job_store, seed_thread, state_db_file
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.path_bounds import PathBoundsError
from topdown_agent.runtime.experimentalist import agent_bridge
from topdown_agent.runtime.experimentalist.agent_bridge import SweepManager
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.workspace import layout

SWEEP_THREAD = "t-sweep"

GOAL = {"threshold": {"metric": "proteoform_pass_count", "op": ">=", "value": 5}}


def _bad_ids(victim: Path) -> list[str]:
    return ["../victim", str(victim), "..\\victim", "..\\..\\victim", "C:\\victim", "\\\\host\\share\\x",
            "ok\n", "CON", "nul", "Lpt1", "a\x00b"]


@pytest.fixture
async def mgr(tmp_path: Path, monkeypatch):
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    out = tmp_path / "out"
    out.mkdir()
    victim = tmp_path / "victim"
    victim.mkdir()
    spawned: list = []

    async def fake_spawn(**kw):
        spawned.append(kw)
        kw["outputs_dir"].mkdir(parents=True, exist_ok=True)
        return 4242

    monkeypatch.setattr(agent_bridge, "_spawn_runner", fake_spawn)
    monkeypatch.setattr(SweepManager, "_store_args", lambda self: ["--db", "x"])
    sm = SweepManager(store=ExperimentalistStore(js), db_path=state_db_file(tmp_path), outputs_root=out)
    yield sm, victim, out, spawned, js
    await js.close()


def _fasta(tmp_path: Path) -> str:
    f = tmp_path / "x.fasta"
    f.write_text(">a\nPEPTIDE\n")
    return str(f)


async def test_start_run_refuses_a_bad_run_id_before_any_file_operation(mgr, tmp_path):
    sm, victim, out, spawned, _ = mgr
    fasta = _fasta(tmp_path)
    for bad in _bad_ids(victim):
        with pytest.raises(PathBoundsError):
            await sm.start_run(dataset_path=str(tmp_path / "d.msalign"), fasta_path=fasta, goal=GOAL,
                               max_cpu_hours=1, max_wall_clock_hours=1, run_id=bad)
    assert not spawned
    assert sorted(p.name for p in victim.iterdir()) == []
    assert sorted(p.name for p in out.iterdir()) == []


async def test_reads_and_steering_refuse_a_bad_run_id(mgr):
    sm, victim, out, _, _ = mgr
    (victim / "runner.log").write_text("SECRET")
    for bad in _bad_ids(victim):
        for call in (sm._run_dir(bad), sm.read_scratch(bad), sm.read_log_tail(bad),
                     sm.inject_steering(bad, "go left"), sm.list_steering(bad), sm.read_config(bad),
                     sm.get_results(bad)):
            with pytest.raises(PathBoundsError):
                await call
    assert sorted(p.name for p in victim.iterdir()) == ["runner.log"]


async def test_case_only_difference_is_a_duplicate_on_every_platform(mgr, tmp_path):
    sm, _, out, spawned, js = mgr
    await sm._store.insert_run("Run-A", "{}", state="COMPLETED", thread_id=SWEEP_THREAD)
    with pytest.raises(ValueError, match="已存在"):
        await sm.start_run(dataset_path=str(tmp_path / "d.msalign"), fasta_path=_fasta(tmp_path), goal=GOAL,
                           max_cpu_hours=1, max_wall_clock_hours=1, run_id="run-a")
    assert not spawned


async def test_a_legacy_run_does_not_break_the_listing(mgr):
    """A row stored under an id the rule now refuses (no outputs_dir column: the legacy shape)."""
    sm, victim, out, _, _ = mgr
    await sm._store.insert_run("legacy.run v1", "{}", state="COMPLETED", thread_id=SWEEP_THREAD)
    await sm._store.insert_run("autosearch-0123456789", "{}", state="COMPLETED", thread_id=SWEEP_THREAD)
    # the reaper looks at these first
    await sm._store.insert_run("legacy.running.v1", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
    rows = await sm.list_runs()
    assert {r["run_id"] for r in rows} == {"legacy.run v1", "autosearch-0123456789",
                                           "legacy.running.v1"}
    await sm.thread_activity()
    with pytest.raises(PathBoundsError):
        await sm.read_scratch("legacy.run v1")


@pytest.fixture
async def agent_tools(tmp_path: Path):
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    jm = MagicMock()
    jm._store = js
    adapter = MagicMock(spec=AgentAdapter)
    adapter._jm = jm
    adapter._workspace_root = tmp_path / "ws"
    adapter._workspace_root.mkdir(exist_ok=True)
    yield {t.name: t for t in build_agent_tools(adapter)}, adapter._workspace_root, tmp_path
    await js.close()


async def test_agent_tools_refuse_a_bad_run_id(agent_tools, monkeypatch):
    tools, ws, tmp_path = agent_tools
    victim = tmp_path / "victim"
    victim.mkdir()
    spawned: list = []

    async def fake_spawn(**kw):
        spawned.append(kw)
        return 4242

    monkeypatch.setattr(agent_bridge, "_spawn_runner", fake_spawn)
    monkeypatch.setattr(SweepManager, "_store_args", lambda self: ["--db", "x"])
    fasta = _fasta(tmp_path)
    for bad in _bad_ids(victim):
        outs = [
            await tools["start_autosearch"].coroutine(
                fasta_path=fasta, goal_value=5, dataset_path=str(tmp_path / "d.msalign"), run_id=bad),
            await tools["inspect_autosearch"].coroutine(view="scratch", run_id=bad),
            await tools["inspect_autosearch"].coroutine(view="trace", run_id=bad, kind="log"),
            await tools["control_autosearch"].coroutine(run_id=bad, action="steer", directive="x"),
        ]
        for o in outs:
            assert json.loads(o)["ok"] is False, (bad, o[:200])
    assert not spawned
    assert sorted(p.name for p in victim.iterdir()) == []
    assert not (ws / "autosearch_runs").exists()
    assert not (ws / layout.PRODUCT_RUNS_DIR).exists() or not [p for p in (ws / layout.PRODUCT_RUNS_DIR).iterdir()]
