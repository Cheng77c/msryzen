"""AutoSearch preparation, scheduling, and background-result integration."""
from __future__ import annotations

import asyncio
import gzip
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tests.helpers.state import state_db_file
import yaml
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from topdown_agent.agent import continuation, permissions, run_wake
from topdown_agent.runtime.experimentalist import agent_bridge
from topdown_agent.runtime.experimentalist.config import RunConfig
from tests.agent.test_continuation_review_a2 import CFG, call, decision, setup_graph, state  # noqa: F401


def config(**changes):
    return {"run_id": "sample", "mode": "joint", "mzml_path": "/x.mzML", "fasta_path": "/f.fa",
            "budget": {"max_cpu_hours": 1, "max_wall_clock_hours": 1, "max_disk_gb": 1}, **changes}


@pytest.mark.parametrize("changes,term", [
    ({"mzml_path": "/x.raw"}, "msconvert"),
    ({"mzml_path": "/x.wiff"}, "msconvert"),
    ({"mzml_path": "/x.d"}, "msconvert"),
    ({"mode": "toppic", "mzml_path": None, "dataset_path": "/x.raw"}, "msalign"),
    ({"fasta_path": "/third.raw"}, "fasta"),
    ({"mzml_path": "/same.fa", "fasta_path": "/same.fa"}, "same"),
])
def test_config_rejects_wrong_formats_and_conflicts(changes, term):
    with pytest.raises(ValueError, match=f"(?i){term}"):
        RunConfig.from_dict(config(**changes))


@pytest.mark.parametrize("body", [b"", b"\x00\x01binary", b" ACDE\n"])
def test_config_rejects_existing_invalid_fasta(tmp_path, body):
    fasta = tmp_path / "database.FASTA"
    fasta.write_bytes(body)
    with pytest.raises(ValueError, match="(?i)fasta"):
        RunConfig.from_dict(config(fasta_path=str(fasta)))


def test_config_accepts_case_and_virtual_paths(tmp_path):
    fasta = tmp_path / "database.FaA"
    fasta.write_bytes(b" \n\t>one\nACDE\n")
    assert RunConfig.from_dict(config(mzml_path="/x.MzXmL", fasta_path=str(fasta))).fasta_path == fasta
    assert RunConfig.from_dict(config(mode="toppic", mzml_path=None, dataset_path="/x.MSALIGN")).dataset_path.name == "x.MSALIGN"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["missing_spectrum", "empty_spectrum", "missing_fasta", "empty_fasta", "bad_fasta"])
async def test_spawn_checks_real_inputs_before_any_output(tmp_path, monkeypatch, kind):
    spectrum = tmp_path / "one.mzML"
    fasta = tmp_path / "one.fa"
    spectrum.write_bytes(b"<mzML/>")
    fasta.write_bytes(b">P1\nACDE\n")
    if kind == "missing_spectrum":
        spectrum.unlink()
    elif kind == "empty_spectrum":
        spectrum.write_bytes(b"")
    elif kind == "missing_fasta":
        fasta.unlink()
    elif kind == "empty_fasta":
        fasta.write_bytes(b"")
    else:
        fasta.write_bytes(b"binary")
    launch = AsyncMock(return_value=123)
    monkeypatch.setattr(agent_bridge, "_launch_runner", launch)
    out = tmp_path / "outputs" / "sample"
    with pytest.raises(ValueError):
        await agent_bridge._spawn_runner(outputs_dir=out, config_path=out / "config.yaml",
            config_yaml=yaml.safe_dump(config(mzml_path=str(spectrum), fasta_path=str(fasta))),
            log_path=out / "runner.log", cmd=["unused"], cwd=str(tmp_path))
    assert not out.exists()
    launch.assert_not_awaited()


@pytest.mark.asyncio
async def test_manager_mock_spawn_keeps_virtual_paths_and_rejects_raw(tmp_path, monkeypatch):
    store = SimpleNamespace(list_runs=AsyncMock(return_value=[]), get_run=AsyncMock(return_value={"run_id": "sample"}))
    manager = agent_bridge.SweepManager(store, state_db_file(tmp_path), tmp_path / "runs")
    monkeypatch.setattr(manager, "_store_args", lambda: [])
    spawn = AsyncMock(return_value=123)
    monkeypatch.setattr(agent_bridge, "_spawn_runner", spawn)
    kw = dict(fasta_path="/f.fa", goal=None, max_cpu_hours=1, max_wall_clock_hours=1, run_id="sample")
    result = await manager.start_run(mzml_path="/x.mzML", **kw)
    assert result.pid == 123
    with pytest.raises(ValueError, match="(?i)msconvert"):
        await manager.start_run(mzml_path="/x.raw", **kw)
    assert spawn.await_count == 1


@pytest.mark.asyncio
async def test_manager_checks_input_files_off_the_event_loop(tmp_path, monkeypatch):
    fasta = tmp_path / "db.fa"
    fasta.write_text(">entry\nACDE\n")
    store = SimpleNamespace(list_runs=AsyncMock(return_value=[]), get_run=AsyncMock(return_value={}))
    manager = agent_bridge.SweepManager(store, state_db_file(tmp_path), tmp_path / "runs")
    monkeypatch.setattr(manager, "_store_args", lambda: [])
    monkeypatch.setattr(agent_bridge, "_spawn_runner", AsyncMock(return_value=123))
    original = RunConfig.from_dict
    threads = []
    def checked(cls, data):
        threads.append(threading.get_ident())
        return original(data)
    monkeypatch.setattr(RunConfig, "from_dict", classmethod(checked))
    await manager.start_run(mzml_path="/x.mzML", fasta_path=str(fasta), goal=None,
                            max_cpu_hours=1, max_wall_clock_hours=1, run_id="sample")
    assert threads and threads[0] != threading.get_ident()


@pytest.mark.asyncio
@pytest.mark.parametrize("waiting", [True, False])
async def test_abort_during_admission_stops_a_runner_that_already_left_the_queue(tmp_path, monkeypatch, waiting):
    out = tmp_path / "sample"
    out.mkdir()
    if waiting:
        (out / "queue.json").write_text('{"queued": true}')
    row = {"run_id": "sample", "state": "CREATED", "outputs_dir": str(out)}
    store = SimpleNamespace(get_run=AsyncMock(return_value=row), update_run_state=AsyncMock())
    manager = agent_bridge.SweepManager(store, tmp_path / "jobs.db", tmp_path)
    stop = AsyncMock(return_value=True)
    monkeypatch.setattr(agent_bridge, "_stop_runner", stop)
    assert (await manager.abort("sample"))["ok"]
    assert stop.await_count == (0 if waiting else 1)


@pytest.mark.asyncio
async def test_thread_activity_counts_only_live_queued_runs(tmp_path, monkeypatch):
    waiting = tmp_path / "waiting"
    stale = tmp_path / "stale"
    missing = tmp_path / "missing"
    for directory in (waiting, stale, missing):
        directory.mkdir()
    for directory in (waiting, stale):
        (directory / "queue.json").write_text('{"queued": true}')
    rows = [{"run_id": name, "thread_id": "t1", "state": state, "outputs_dir": str(tmp_path / name)}
            for name, state in (("waiting", "CREATED"), ("stale", "CREATED"),
                                ("missing", "CREATED"), ("running", "RUNNING"))]
    store = SimpleNamespace(list_runs=AsyncMock(return_value=rows))
    manager = agent_bridge.SweepManager(store, tmp_path / "jobs.db", tmp_path)
    monkeypatch.setattr(manager, "_maybe_reap", AsyncMock(side_effect=lambda row: row))
    monkeypatch.setattr(agent_bridge, "_runner_pid_state", lambda path: "dead" if path == stale else "alive")
    assert (await manager.thread_activity())["t1"]["running"] == 2


@pytest.mark.asyncio
async def test_start_autosearch_reports_invalid_input(tmp_path, monkeypatch):
    from topdown_agent.agent.tools import sweep
    from topdown_agent.runtime import plan_run
    from topdown_agent.runtime.experimentalist import budget_estimate
    from topdown_agent.workspace.paths import PathContext, RootRef
    store = SimpleNamespace(list_runs=AsyncMock(return_value=[]), get_run=AsyncMock(return_value={}))
    manager = agent_bridge.SweepManager(store, state_db_file(tmp_path), tmp_path / "runs")
    monkeypatch.setattr(manager, "_store_args", lambda: [])
    monkeypatch.setattr(agent_bridge, "_spawn_runner", AsyncMock(return_value=123))
    monkeypatch.setattr(agent_bridge, "SweepManager", lambda **kw: manager)
    monkeypatch.setattr(plan_run, "pending_sample_lists", AsyncMock(return_value=[]))
    monkeypatch.setattr(budget_estimate, "estimate_first_round", lambda *a, **k: None)
    (tmp_path / "one.raw").touch()
    (tmp_path / "f.fa").write_text(">fixture\nACDE\n")
    ctx = PathContext("t", RootRef("ws", tmp_path), {"ws": tmp_path}, None)
    adapter = SimpleNamespace(_workspace_root=tmp_path, path_context=AsyncMock(return_value=ctx),
                              _jm=SimpleNamespace(_store=SimpleNamespace(_db_path=tmp_path / "jobs.db")))
    tool = next(t for t in sweep.build_sweep_tools(adapter) if t.name == "start_autosearch")
    result = json.loads(await tool.ainvoke({"mzml_path": "one.raw", "fasta_path": "f.fa"},
                                          {"configurable": {"thread_id": "t"}}))
    assert result["ok"] is False and result["error_code"] == "INPUT_NEEDS_CONVERSION"
    assert "msconvert" in result["message"].lower()


async def eventually(predicate, timeout=8):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if predicate():
            return
        await asyncio.sleep(0.05)
    pytest.fail("timed out waiting for queue event")


async def child_eventually(predicate, child=None):
    """Poll until the condition holds; no fixed ceiling, because a fresh interpreter's start-up time depends on
    machine load. Fails at once if the watched child has exited without the condition becoming true (pytest's
    own --timeout still bounds a genuine hang)."""
    while not predicate():
        if child is not None and child.poll() is not None and not predicate():
            pytest.fail(f"child exited with {child.returncode} before the expected queue event")
        await asyncio.sleep(0.05)


_QUEUE_WORKER = r'''
import asyncio, json, os, pathlib, sys, time
from topdown_agent.runtime.experimentalist.queue_gate import queue_slot
base, name = pathlib.Path(sys.argv[1]), sys.argv[2]
parent = os.getppid()
out = base / name
out.mkdir()
class Store:
    async def get_run(self, run_id):
        return {"state": (out / "state").read_text()}
async def main():
    (out / "state").write_text("CREATED")
    async with queue_slot(Store(), name, out, base / "queue") as acquired:
        if acquired:
            (out / "started").write_text(str(time.monotonic()))
            # Held until the test signals release; no fixed holding period, so machine load cannot free the
            # slot early. Only exit if the test process is gone (parent changed), so orphans never linger.
            while not (out / "release").exists() and os.getppid() == parent:
                await asyncio.sleep(.05)
            (out / "finished").write_text(str(time.monotonic()))
    (out / "exited").write_text("ok")
asyncio.run(main())
'''


@pytest.mark.asyncio
async def test_queue_serial_fifo_and_abort_cross_process(tmp_path, monkeypatch):
    importlib.import_module("topdown_agent.runtime.experimentalist.queue_gate")
    monkeypatch.delenv("AUTOSEARCH_MAX_CONCURRENT", raising=False)
    children = []
    try:
        for name in ("first", "second", "third", "fourth"):
            # cwd pinned to the repo root: the child imports topdown_agent from its working directory,
            # so the test must not depend on where pytest was started.
            children.append(subprocess.Popen([sys.executable, "-c", _QUEUE_WORKER, str(tmp_path), name],
                                             cwd=str(Path(__file__).resolve().parents[2])))
            await child_eventually(lambda: (tmp_path / name / ("started" if name == "first" else "queue.json")).exists(), children[-1])
        assert (tmp_path / "second/state").read_text() == "CREATED"
        assert json.loads((tmp_path / "second/queue.json").read_text())["queued"] is True
        assert not (tmp_path / "second/started").exists()
        (tmp_path / "fourth/state").write_text("ABORTED")
        await child_eventually(lambda: (tmp_path / "fourth/exited").exists(), children[3])
        assert not (tmp_path / "fourth/started").exists()
        assert not (tmp_path / "fourth/queue.json").exists()
        (tmp_path / "first/release").touch()
        await child_eventually(lambda: (tmp_path / "second/started").exists(), children[1])
        assert float((tmp_path / "second/started").read_text()) >= float((tmp_path / "first/finished").read_text())
        assert not (tmp_path / "third/started").exists()
        (tmp_path / "second/release").touch()
        await child_eventually(lambda: (tmp_path / "third/started").exists(), children[2])
        assert float((tmp_path / "third/started").read_text()) >= float((tmp_path / "second/finished").read_text())
        (tmp_path / "third/release").touch()
        await child_eventually(lambda: all((tmp_path / name / "exited").exists() for name in ("first", "second", "third", "fourth")))
        for p in children:
            await child_eventually(lambda: p.poll() is not None)
        assert all(p.returncode == 0 for p in children)
    finally:
        for name in ("first", "second", "third", "fourth"):
            if (tmp_path / name).exists():
                (tmp_path / name / "release").touch()
        for child in children:
            child.wait(timeout=15)


@pytest.mark.asyncio
async def test_cli_queue_created_status_and_budget(tmp_path, monkeypatch):
    from contextlib import asynccontextmanager, nullcontext
    from topdown_agent.cli import run as cli
    rows, release, entered = {}, asyncio.Event(), []
    class Store:
        async def insert_run(self, run_id, *a, **kw):
            rows[run_id] = {"run_id": run_id, "state": "CREATED", "outputs_dir": kw["outputs_dir"],
                "created_at": "now", "started_at": None, "finished_at": None, "comparability_uncertain": 0}
        async def get_run(self, run_id): return rows.get(run_id)
        async def get_cycles(self, run_id): return []
    store = Store()
    @asynccontextmanager
    async def open_store(args): yield store
    class Controller:
        def __init__(self, cfg, store, ckpt, stages, output_dir): self.cfg, self.cycle_id = cfg, 0
        async def create(self): await store.insert_run(self.cfg.run_id, "{}", outputs_dir=str(tmp_path / "runs" / self.cfg.run_id))
        async def start(self, max_cycles=None):
            rows[self.cfg.run_id]["state"] = "RUNNING"
            entered.append((self.cfg.run_id, time.monotonic()))
            if self.cfg.run_id == "one": await release.wait()
            rows[self.cfg.run_id]["state"] = "COMPLETED"
            return "done"
    monkeypatch.setattr(cli, "_open_store", open_store)
    monkeypatch.setattr(cli, "RunController", Controller)
    monkeypatch.setattr(cli, "_make_stages", lambda *a: [])
    monkeypatch.setattr(cli, "_heartbeat", lambda *a: nullcontext())
    monkeypatch.delenv("AUTOSEARCH_MAX_CONCURRENT", raising=False)
    tasks = []
    try:
        for ident in ("one", "two", "three"):
            conf = tmp_path / f"{ident}.yaml"
            conf.write_text(yaml.safe_dump(config(run_id=ident)))
            args = SimpleNamespace(config=conf, outputs=tmp_path / "runs", db=state_db_file(tmp_path), backend=None,
                                   max_cycles=1, thread="t-queue")
            tasks.append(asyncio.create_task(cli.cmd_start(args)))
            await eventually(lambda: ident in rows)
            if ident == "one": await eventually(lambda: len(entered) == 1)
            else: await eventually(lambda: (tmp_path / "runs" / ident / "queue.json").exists())
        manager = agent_bridge.SweepManager(store, state_db_file(tmp_path), tmp_path / "runs")
        status = await manager.get_status("two")
        assert status["state"] == "CREATED" and status["queued"] is True and status["started_at"] is None
        rows["three"]["state"] = "ABORTED"
        await asyncio.wait_for(tasks[2], timeout=3)
        assert [x[0] for x in entered] == ["one"]
        waited = time.monotonic()
        release.set()
        await asyncio.gather(*tasks)
        assert [x[0] for x in entered] == ["one", "two"]
        assert entered[1][1] >= waited
        assert (await manager.get_status("two"))["queued"] is False
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_resume_queue_respects_new_pause_and_bridge_cancel(tmp_path, monkeypatch):
    from contextlib import asynccontextmanager, nullcontext
    from topdown_agent.cli import run as cli
    from topdown_agent.runtime.experimentalist.queue_gate import queue_slot
    rows = {"hold": {"state": "CREATED"}, "resume": {"state": "PAUSED"}}
    class Store:
        async def get_run(self, ident): return rows[ident]
        async def update_run_state(self, ident, state, **kwargs): rows[ident]["state"] = state
    store = Store()
    @asynccontextmanager
    async def open_store(args): yield store
    class Controller:
        def __init__(self, *args, **kwargs): self.cycle_id = 0
        async def resume_from_checkpoint(self): pass
        async def start(self, **kwargs): pytest.fail("paused resume was started")
    monkeypatch.setattr(cli, "_open_store", open_store)
    monkeypatch.setattr(cli, "RunController", Controller)
    monkeypatch.setattr(cli, "_make_stages", lambda *a: [])
    monkeypatch.setattr(cli, "_heartbeat", lambda *a: nullcontext())
    conf = tmp_path / "config.yaml"
    conf.write_text(yaml.safe_dump(config(run_id="resume")))
    args = SimpleNamespace(config=conf, run_id="resume", outputs=tmp_path / "runs", db=state_db_file(tmp_path),
                           backend=None, max_cycles=None, from_bridge=False)
    async with queue_slot(store, "hold", tmp_path / "hold", tmp_path / "state" / ".autosearch_queue") as acquired:
        assert acquired
        task = asyncio.create_task(cli.cmd_resume(args))
        await eventually(lambda: (tmp_path / "runs/resume/queue.json").exists())
        assert rows["resume"]["state"] == "CREATED"
        rows["resume"]["state"] = "PAUSED"
        assert await asyncio.wait_for(task, 3) == 0
        assert rows["resume"]["state"] == "PAUSED"
        assert not (tmp_path / "runs/resume/queue.json").exists()
    args.from_bridge = True
    assert await cli.cmd_resume(args) == 0
    assert rows["resume"]["state"] == "PAUSED"


def test_queue_directory_and_concurrency_config(tmp_path, monkeypatch):
    from topdown_agent.runtime.experimentalist.queue_gate import queue_directory, _limit
    # The queue is in the state directory, outside the versioned data directory of --db.
    args = SimpleNamespace(db=tmp_path / "state/db-v1/jobs.db", outputs=tmp_path / "outputs")
    assert queue_directory(args) == tmp_path / "state/.autosearch_queue"
    args.db = None
    assert queue_directory(args) == tmp_path / "outputs/.autosearch_queue"
    monkeypatch.setenv("AUTOSEARCH_MAX_CONCURRENT", "2")
    assert _limit() == 2
    monkeypatch.setenv("AUTOSEARCH_MAX_CONCURRENT", "0")
    with pytest.raises(ValueError, match="positive"):
        _limit()


@pytest.mark.asyncio
async def test_two_configured_queue_slots(tmp_path, monkeypatch):
    from topdown_agent.runtime.experimentalist.queue_gate import queue_slot
    monkeypatch.setenv("AUTOSEARCH_MAX_CONCURRENT", "2")
    store = SimpleNamespace(get_run=AsyncMock(return_value={"state": "CREATED"}))
    queue = tmp_path / "queue"
    async with queue_slot(store, "a", tmp_path / "a", queue) as a:
        async with queue_slot(store, "b", tmp_path / "b", queue) as b:
            assert a and b
            assert not (tmp_path / "a/queue.json").exists()
            assert not (tmp_path / "b/queue.json").exists()


@pytest.mark.asyncio
async def test_waiting_time_does_not_consume_controller_wall_budget(tmp_path, monkeypatch):
    from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager
    from topdown_agent.runtime.experimentalist.controller import CycleStop, RunController
    from topdown_agent.runtime.experimentalist.queue_gate import queue_slot
    monkeypatch.delenv("AUTOSEARCH_MAX_CONCURRENT", raising=False)
    clock = [0.0]
    rows = {"hold": {"state": "CREATED"}, "sample": {"state": "CREATED"}}
    class Store:
        async def get_run(self, ident): return rows[ident]
        async def mark_started(self, ident): rows[ident]["state"] = "RUNNING"
    store = Store()
    ctl = RunController(RunConfig.from_dict(config()), store, CheckpointManager(tmp_path / "checkpoint"),
                        [None] * 6, clock=lambda: clock[0])
    async def bootstrap():
        clock[0] += 60
        ctl._tick_wall()
        return CycleStop.USER_REQUESTED
    monkeypatch.setattr(ctl, "_bootstrap", bootstrap)
    async def run():
        async with queue_slot(store, "sample", tmp_path / "sample", tmp_path / "queue") as admitted:
            assert admitted
            await ctl.start()
    async with queue_slot(store, "hold", tmp_path / "hold", tmp_path / "queue") as admitted:
        assert admitted
        task = asyncio.create_task(run())
        await eventually(lambda: (tmp_path / "sample/queue.json").exists())
        clock[0] = 10 * 3600
        assert rows["sample"]["state"] == "CREATED" and ctl._budget.used_wall_clock_hours == 0
    await asyncio.wait_for(task, 3)
    assert ctl._budget.used_wall_clock_hours == pytest.approx(60 / 3600)


def workflow_history(status="COMPLETED", notice_job="job-1"):
    job = "job-1"
    submission = {"ok": True, "kind": "submission", "status": "RUNNING", "job_ref": {"job_id": job}, "data": {"job_group_id": job}}
    terminal = {"ok": status == "COMPLETED", "kind": "run_result", "status": status,
                "job_ref": {"job_id": job}, "data": {"job_group_id": job,
                "steps": [{"tool": "msconvert", "status": "COMPLETED", "output_files": ["converted/one.mzML"]}]}}
    return [HumanMessage(id="request", content="转换谱图并运行搜索"),
        AIMessage(content="", tool_calls=[{"name": "run_workflow", "args": {"action": "start"}, "id": "call-1"}]),
        ToolMessage(name="run_workflow", tool_call_id="call-1", content=json.dumps(submission)),
        HumanMessage(id=run_wake.notice_id(notice_job), content=run_wake.notice_text(json.dumps(terminal)))]


class Response:
    def __init__(self, data): self.data = data
    def raise_for_status(self): pass
    def iter_content(self, chunk_size):
        for i in range(0, len(self.data), 7): yield self.data[i:i + 7]
    def close(self): pass


@pytest.mark.parametrize("compressed", [True, False])
def test_uniprot_streams_fasta_and_counts(tmp_path, monkeypatch, compressed):
    from topdown_agent.uniprot import service
    body = b" \n>one\nACDE\n>two\nAAAA\n"
    session = Mock()
    session.get.return_value = Response(gzip.compress(body) if compressed else body)
    monkeypatch.setattr(service, "_get_session", lambda: session)
    path = tmp_path / "db" / "human.fasta"
    result = service.download_fasta("(organism_id:9606) AND (reviewed:true)", path)
    assert path.read_bytes() == body and result["entry_count"] == 2 and result["bytes"] == len(body)
    assert session.get.call_args.kwargs["stream"] is True
    assert "stream" in session.get.call_args.args[0]


@pytest.mark.parametrize("body", [b"", b" \n", b"sequence\n", b"\x00>bad\n"])
def test_uniprot_invalid_result_preserves_existing_file(tmp_path, monkeypatch, body):
    from topdown_agent.uniprot import service
    session = Mock()
    session.get.return_value = Response(gzip.compress(body))
    monkeypatch.setattr(service, "_get_session", lambda: session)
    path = tmp_path / "db.fa"
    path.write_bytes(b">old\nAA\n")
    with pytest.raises(ValueError, match="(?i)fasta"):
        service.download_fasta("x", path)
    assert path.read_bytes() == b">old\nAA\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["db.fa"]


def test_uniprot_download_limit_preserves_existing_file(tmp_path, monkeypatch):
    from topdown_agent.uniprot import service
    session = Mock()
    session.get.return_value = Response(gzip.compress(b">one\n" + b"A" * 200))
    monkeypatch.setattr(service, "_get_session", lambda: session)
    monkeypatch.setattr(service, "_FASTA_MAX_BYTES", 32, raising=False)
    path = tmp_path / "db.fa"
    path.write_bytes(b">old\nAA\n")
    with pytest.raises(ValueError, match="(?i)size"):
        service.download_fasta("x", path)
    assert path.read_bytes() == b">old\nAA\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["db.fa"]


def test_skill_preflight_gate_text():
    text = (Path(__file__).resolve().parents[2] / "topdown_agent/skills/autosearch/SKILL.md").read_text()
    for term in ("## 调用哪个脚本", "INPUT_NEEDS_CONVERSION", "FASTA_PATH_NOT_FASTA",
                 "msconvert", "wait=True", "uniprot_search", "reviewed:true",
                 "organism_id:9606", "FIFO", "budget_from_user=True", "max_wall_clock_hours=8"):
        assert term in text


def test_policy_and_autosearch_tool_definition_contracts():
    from langchain_core.utils.function_calling import convert_to_openai_tool
    from topdown_agent.agent.tool_registry import OP_POLICY, TOOL_POLICY
    from topdown_agent.agent.tools import build_agent_tools
    from tests.agent.test_g26_tc_tool_text import KEY_RULES
    from tests.agent.test_tool_policy import _READ_ONLY_TOOLS
    assert (len(TOOL_POLICY), len(_READ_ONLY_TOOLS), len(OP_POLICY)) == (37, 13, 38)
    tool = next(t for t in build_agent_tools(SimpleNamespace(_workspace_root="/tmp")) if t.name == "start_autosearch")
    definition = json.dumps(convert_to_openai_tool(tool), ensure_ascii=False)
    assert len(definition) < 2960
    assert all(phrase in definition for phrase in KEY_RULES["start_autosearch"])
