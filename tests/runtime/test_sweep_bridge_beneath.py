"""Confinement and symlink attack tests for experimentalist control plane and CLI (L2b-F12b)."""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX beneath_io/fcntl test")
import yaml

from tests.helpers.state import make_job_store, seed_thread, state_db_file, state_env
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import sweep as sweep_tools
from topdown_agent.cli import run as cli_run
from topdown_agent.db.bootstrap import SCHEMA_VERSION
from topdown_agent.path_bounds import PathBoundsError
from topdown_agent.platform_layer import supervisor
from topdown_agent.platform_layer.file_lock import LockTimeout
from topdown_agent.repos.threads import locate
from topdown_agent.runtime import deletion_gate
from topdown_agent.runtime import session_delete as sdel
from topdown_agent.runtime.backend_lock import hold_data_dir
from topdown_agent.runtime.experimentalist import (
    agent_bridge,
    bridge_views,
    budget_estimate,
    queue_gate,
    runner_proc,
    steering,
)
from topdown_agent.runtime.experimentalist import config as exp_config
from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager, RunState
from topdown_agent.runtime.experimentalist.remote_store import RPC_PATH
from topdown_agent.runtime.experimentalist.scratch import ScratchPad
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.memory import evidence
from topdown_agent.service import beneath_io, runner, toolsandbox, toolsandbox_host
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.specs import ToolSpec

needs_bwrap = pytest.mark.skipif(not toolsandbox.available(), reason="bubblewrap not installed")
HOST_SECRET_TEXT = "HOST_SECRET_DATA\n"
_BAD_CFG_ERRS = (
    cli_run.CliError, toolsandbox_host.ProgramLocationRefused, PathBoundsError, beneath_io.BeneathPathError, ValueError,
)

def _no_id_yaml(fa: Any, mz: Any, tid: str = "t1", **ov: Any) -> str:
    cfg = {"fasta_path": str(fa), "mzml_path": str(mz), "thread_id": tid,
           "budget": {"max_cpu_hours": 1, "max_wall_clock_hours": 1, "max_disk_gb": 1}, **ov}
    return yaml.safe_dump(cfg, sort_keys=False)

def _start_ns(db: Any, cfg: Any, out: Any, thread: str | None, ws: Any = None,
              *, backend: Any = None) -> SimpleNamespace:
    return SimpleNamespace(db=str(db) if db is not None else None, backend=backend, config=str(cfg),
                           outputs=str(out) if out is not None else None, thread=thread, max_cycles=1,
                           **({"anchor": [str(ws)]} if ws is not None else {}))

def _resume_ns(db: Any, rid: str, cfg: Any, out: Any, ws: Any = None, *, backend: Any = None,
               from_bridge: bool = False) -> SimpleNamespace:
    return SimpleNamespace(db=str(db) if db is not None else None, backend=backend, run_id=rid, config=str(cfg),
                           outputs=str(out) if out is not None else None, max_cycles=2, from_bridge=from_bridge,
                           **({"anchor": [str(ws)]} if ws is not None else {}))

async def _pause_resume(exp: ExperimentalistStore, rid: str, ns: SimpleNamespace) -> None:
    await exp.update_run_state(rid, "PAUSED", expected_state="COMPLETED"); assert await cli_run.cmd_resume(ns) == 0

@pytest.fixture(autouse=True)
def _isolate_default_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state_env(monkeypatch, tmp_path); monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))

@pytest_asyncio.fixture
async def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:9")
    s = await make_job_store(tmp_path); yield s; await s.close()

def _make_world(tmp_path: Path, *, symlink_ws: bool = False) -> dict[str, Path]:
    (host_dir := tmp_path / "host_victim").mkdir(parents=True, exist_ok=True)
    host_secret, host_json, host_yaml = host_dir / "secret.txt", host_dir / "leak.json", host_dir / "secret.yaml"
    host_secret.write_text(HOST_SECRET_TEXT, encoding="utf-8")
    host_json.write_text(json.dumps({"queued": True, "secret": "LEAKED", "final": {"pfm": 99},
                                     "stop_reason": "LEAKED"}), encoding="utf-8")
    host_yaml.write_text("run_id: host_leak\nfasta_path: /tmp/f.fa\n", encoding="utf-8")
    (real_ws := tmp_path / "real_ws").mkdir(parents=True, exist_ok=True); ws = real_ws
    if symlink_ws:
        (tmp_path / "w").mkdir(parents=True, exist_ok=True); (ws := tmp_path / "w" / "ws2").symlink_to(real_ws)
    (runs := ws / ".msryzen" / "runs").mkdir(parents=True, exist_ok=True)
    (fasta := ws / "f.fa").write_text(">P1\nACDE\n", encoding="utf-8")
    (mzml := ws / "d.mzML").write_text("<mzML/>", encoding="utf-8")
    return {"host_dir": host_dir, "host_secret": host_secret, "host_json": host_json, "host_yaml": host_yaml,
            "ws": ws, "real_ws": real_ws, "runs": runs, "fasta": fasta, "mzml": mzml}

def _sample_state(run_id: str) -> RunState:
    return RunState(
        run_id=run_id, cycle_id=1, baseline_id="t0", incumbent_id="t0",
        best_metric_values={"proteoform_pass_count": 12.0}, cycle_wall_hours=[0.5],
        trials=[{"trial_id": "t0", "cycle_id": 1, "config": {}, "split": "A",
                 "role": "baseline", "status": "ok", "cost_seconds": {"toppic": 1800.0}}])

def _snapshot_mtimes(env: dict[str, Path]) -> dict[str, int]:
    return {k: env[k].stat().st_mtime_ns for k in ("host_secret", "host_json", "host_yaml")}

def _assert_host_untouched(env: dict[str, Path], before: dict[str, int]) -> None:
    assert env["host_secret"].read_text(encoding="utf-8") == HOST_SECRET_TEXT
    assert json.loads(env["host_json"].read_text(encoding="utf-8"))["secret"] == "LEAKED"
    assert "host_leak" in env["host_yaml"].read_text(encoding="utf-8") and _snapshot_mtimes(env) == before

class _FakeHandle:
    def __init__(self, pid: int = 987654) -> None: self.pid, self.returncode = pid, None
    async def wait(self) -> SimpleNamespace:
        await asyncio.sleep(0); return SimpleNamespace(reason="exited", exit_code=0, wall_seconds=0.0)
    async def stop(self) -> SimpleNamespace:
        self.returncode = 0; return SimpleNamespace(reason="cancelled", exit_code=0, wall_seconds=0.0)

def _assert_refused_dir_symlinks(env: dict[str, Path], link_run: Path) -> None:
    link_run.symlink_to(env["host_dir"])
    for fn in (lambda: steering.inject_steering(link_run, "pwn"), lambda: steering.request_finish(link_run),
               lambda: CheckpointManager(link_run).save(_sample_state("link_run")),
               lambda: ScratchPad(link_run, "link_run").append(1, "toppic", "high_leverage", "x", "ev")):
        with pytest.raises(beneath_io.BeneathPathError): fn()
    assert not any((env["host_dir"] / n).exists()
                   for n in ("steering.jsonl", "finish.requested", "checkpoints", "scratch.md"))

def _assert_refused_file_symlinks(env: dict[str, Path], r1: Path, r2: Path) -> None:
    for name, key in (("steering.jsonl", "host_secret"), ("finish.requested", "host_secret"),
                      ("checkpoints", "host_dir"), ("scratch.md", "host_secret"), ("config.yaml", "host_yaml")):
        (r1 / name).symlink_to(env[key])
    (r2 / "checkpoints").mkdir(parents=True); (r2 / "checkpoints" / "cycle_00001.json").symlink_to(env["host_json"])
    calls = (lambda: steering.inject_steering(r1, "dir"), lambda: steering.read_steering(r1),
             lambda: steering.request_finish(r1), lambda: steering.finish_requested(r1),
             lambda: CheckpointManager(r1).save(_sample_state("r1")), lambda: CheckpointManager(r1).load_latest(),
             lambda: CheckpointManager(r1).list_cycles(), lambda: CheckpointManager(r2).load_latest(),
             lambda: CheckpointManager(r2).delete_cycle(1), lambda: ScratchPad(r1, "r1").list(),
             lambda: ScratchPad(r1, "r1").append(1, "toppic", "high_leverage", "x", "ev"),
             lambda: exp_config.RunConfig.from_yaml(r1 / "config.yaml"))
    for call in calls:
        with pytest.raises(beneath_io.BeneathPathError): call()
    assert env["host_json"].exists()

def test_steering_checkpoint_scratch_config_refuse_symlinks(tmp_path: Path) -> None:
    env = _make_world(tmp_path); before, ws, runs = _snapshot_mtimes(env), env["ws"], env["runs"]
    (r1 := runs / "r1").mkdir(); (r2 := runs / "r2").mkdir()
    with beneath_io.anchor_scope(ws):
        _assert_refused_dir_symlinks(env, runs / "link_run"); _assert_refused_file_symlinks(env, r1, r2)
    (ws_bad := tmp_path / "ws_bad").mkdir(); (ws_bad / ".msryzen").symlink_to(env["host_dir"])
    (env["host_dir"] / "runs" / "r1").mkdir(parents=True)
    (env["host_dir"] / "runs" / "r1" / "config.yaml").write_text("run_id: host_leak\n", encoding="utf-8")
    with beneath_io.anchor_scope(ws_bad), pytest.raises(beneath_io.BeneathPathError):
        exp_config.RunConfig.from_yaml(ws_bad / ".msryzen" / "runs" / "r1" / "config.yaml")
    _assert_host_untouched(env, before)

def _setup_bridge_symlink_dir(env: dict[str, Path]) -> tuple[Path, Path]:
    (sw := env["runs"] / "sw_files").mkdir(); (sw_pid := env["runs"] / "sw_pid").mkdir()
    for name, key in (("runner.log", "host_secret"), ("config.yaml", "host_yaml"), ("steering.jsonl", "host_secret"),
                      ("results.json", "host_json"), ("abort_reason.json", "host_json"),
                      ("stage-diagnostics.jsonl", "host_secret"), ("queue.json", "host_json")):
        (sw / name).symlink_to(env[key])
    (pid_victim := env["host_dir"] / "pid_victim.txt").write_text(f"{os.getpid()}\n", encoding="utf-8")
    (sw_pid / "runner.pid").symlink_to(pid_victim)
    return sw, sw_pid

async def _assert_bridge_writes_refused(
    sm: agent_bridge.SweepManager, env: dict[str, Path], ws: Path, sw: Path, sw_pid: Path) -> None:
    (env["runs"] / "sw_link").symlink_to(env["host_dir"])
    with pytest.raises(beneath_io.BeneathPathError):
        await sm.start_run(mzml_path=str(env["mzml"]), fasta_path=str(env["fasta"]), goal=None,
                           max_cpu_hours=1.0, max_wall_clock_hours=1.0, run_id="sw_link", thread_id="t-sweep")
    assert not (env["host_dir"] / "config.yaml").exists()
    for outputs_dir, mode in ((sw, "wb"), (sw_pid, "ab")):
        with pytest.raises(beneath_io.BeneathPathError):
            await agent_bridge._launch_runner(outputs_dir=outputs_dir, log_path=outputs_dir / "runner.log",
                                              log_mode=mode, cmd=["true"], cwd=str(ws))
    with pytest.raises(beneath_io.BeneathPathError): await sm.inject_steering("sw_files", "x")
    bridge_views._write_abort_reason(sw, "pwn")

@pytest.mark.asyncio
async def test_bridge_runner_proc_and_views_refuse_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: ExperimentalistStore) -> None:
    env = _make_world(tmp_path); before, ws, runs = _snapshot_mtimes(env), env["ws"], env["runs"]
    await seed_thread(store, "t-sweep", ws)
    sm = agent_bridge.SweepManager(ExperimentalistStore(store), state_db_file(tmp_path), runs)
    sw, sw_pid = _setup_bridge_symlink_dir(env)
    monkeypatch.setattr(agent_bridge.proc, "spawn", AsyncMock(return_value=_FakeHandle()))
    await _assert_bridge_writes_refused(sm, env, ws, sw, sw_pid)
    for call in (sm.read_config("sw_files"), sm.list_steering("sw_files")):
        with pytest.raises(beneath_io.BeneathPathError): await call
    assert "HOST_SECRET_DATA" not in await sm.read_log_tail("sw_files")
    assert agent_bridge._log_tail(sw / "runner.log", 10) == "(no runner log)"
    assert await sm.get_results("sw_files") is None
    assert (bridge_views._load_yaml(sw / "config.yaml") == {}
            and bridge_views._read_json_file(sw / "results.json") is None)
    assert bridge_views._read_abort_reason(sw) is None and bridge_views._stage_resource_records(sw)["recent"] == []
    assert bridge_views._cycle_trials_done(sw, 1) == 0 and agent_bridge._is_queued(sw) is False
    assert agent_bridge._runner_pid_state(sw_pid) == "absent" and agent_bridge._terminate_runner(sw_pid) is False
    _assert_host_untouched(env, before)

def _check_queue_and_budget_symlinks(env: dict[str, Path], tmp_path: Path) -> None:
    ws, runs = env["ws"], env["runs"]
    for dname, target, key, fn in (
        (".autosearch_queue", "queue.lock", "host_secret", lambda q: queue_gate._new_ticket(q)),
        (".q_counter", "counter", "host_secret", lambda q: queue_gate._new_ticket(q)),
        (".q_claim", "ticket-00000000000000000001.json", "host_json",
         lambda q: queue_gate._claim(q, q / "ticket-00000000000000000002.json", 1)),
    ):
        (qd := ws / dname).mkdir(); (qd / target).symlink_to(env[key])
        with pytest.raises(beneath_io.BeneathPathError): fn(qd)
    (env["host_dir"] / "config.yaml").write_text(
        f"run_id: evil\nmode: joint\nmzml_path: {env['mzml']}\nfasta_path: {env['fasta']}\n", encoding="utf-8")
    (evil_ck := env["host_dir"] / "checkpoints").mkdir(exist_ok=True)
    (evil_ck / "cycle_00001.json").write_text(json.dumps(_sample_state("evil").to_json_dict()), encoding="utf-8")
    (runs / "evil_dir").symlink_to(env["host_dir"])
    with beneath_io.anchor_scope(ws):
        assert budget_estimate.estimate_first_round(
            runs, mode="joint", mzml_path=str(env["mzml"]), fasta_path=str(env["fasta"])) is None
    (ws_link := tmp_path / "ws_qlink").mkdir(); (ws_link / ".msryzen").symlink_to(env["host_dir"])
    qpath = queue_gate.queue_directory(SimpleNamespace(db=None, outputs=str(ws_link / ".msryzen" / "runs")))
    assert qpath.parent == ws_link / ".msryzen" / "runs"

@pytest.mark.asyncio
async def test_queue_budget_evidence_cli_and_sweep_tool_refuse_symlinks(tmp_path: Path, store: Any) -> None:
    env = _make_world(tmp_path)
    before, ws, runs, exp = _snapshot_mtimes(env), env["ws"], env["runs"], ExperimentalistStore(store)
    _check_queue_and_budget_symlinks(env, tmp_path); (r_q := runs / "r_q").mkdir(); (r_ev := runs / "r_ev").mkdir()
    (r_q / "queue.json").symlink_to(env["host_json"]); (r_ev / "results.json").symlink_to(env["host_json"])
    with pytest.raises(beneath_io.BeneathPathError):
        async with queue_gate.queue_slot(exp, "r_q", r_q, ws / ".q_slot_real"):
            pass
    with beneath_io.anchor_scope(ws):
        assert evidence._read_sweep_results(str(runs), "r_ev") is None
    (ws_cli := tmp_path / "ws_cli").mkdir(); (ws_cli / ".msryzen").symlink_to(env["host_dir"])
    await seed_thread(store, "t-cli", ws_cli)
    (cfg_path := tmp_path / "cli_run.yaml").write_text(_tamper_yaml(env, "cli-bad", "t-cli"), encoding="utf-8")
    args = SimpleNamespace(db=str(state_db_file(tmp_path)), backend=None, config=str(cfg_path),
                           outputs=None, thread="t-cli", max_cycles=None)
    with pytest.raises(beneath_io.BeneathPathError):
        await cli_run.cmd_start(args)
    assert not (env["host_dir"] / "runs" / "cli-bad").exists()
    adapter = SimpleNamespace(_workspace_root=ws_cli, _jm=SimpleNamespace(_store=store))
    tool = next(t for t in sweep_tools.build_sweep_tools(adapter) if t.name == "inspect_autosearch")
    res = json.loads(await tool.ainvoke({"view": "list"}, {"configurable": {"thread_id": "t-cli"}}))
    assert res["ok"] is False and not (env["host_dir"] / "runs").exists()
    with (beneath_io.anchor_scope(ws), pytest.raises(beneath_io.BeneathPathError)):
        await cli_run._end_for_invalid_models(exp, exp_config.RunConfig.from_yaml(cfg_path), r_ev, RuntimeError("bad"),
                                              insert=True)
    _assert_host_untouched(env, before)

@pytest.mark.asyncio
async def test_normal_paths_work_under_symlinked_workspace_and_db_realpath(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any) -> None:
    env = _make_world(tmp_path, symlink_ws=True)
    ws, real_ws, runs, exp = env["ws"], env["real_ws"], env["runs"], ExperimentalistStore(store)
    await seed_thread(store, "t-sym", real_ws); sm = agent_bridge.SweepManager(exp, state_db_file(tmp_path), runs)
    run_id, run_dir = "sym-run-1", runs / "sym-run-1"

    async def fake_spawn(kind, argv, **kw):
        _ = kind, argv; await exp.insert_run(run_id, "{}", outputs_dir=str(run_dir), thread_id="t-sym")
        return _FakeHandle(123456)

    monkeypatch.setattr(agent_bridge.proc, "spawn", fake_spawn)
    res = await sm.start_run(mzml_path=str(env["mzml"]), fasta_path=str(env["fasta"]), goal=None,
                           max_cpu_hours=1.0, max_wall_clock_hours=1.0, run_id=run_id, thread_id="t-sym")
    assert res.run_id == run_id and (real_ws / ".msryzen" / "runs" / run_id / "config.yaml").is_file()
    await sm.inject_steering(run_id, "focus on ptm")
    assert await sm.list_steering(run_id) and "run_id" in (await sm.read_config(run_id))["parsed"]
    with beneath_io.anchor_scope(ws):
        steering.request_finish(run_dir); assert steering.finish_requested(run_dir) is True
        ckpt = CheckpointManager(run_dir); ckpt.save(_sample_state(run_id))
        assert ckpt.list_cycles() == [1] and ckpt.load_latest() is not None
        pad = ScratchPad(run_dir, run_id); pad.append(1, "toppic", "high_leverage", "note", "ev")
        assert len(pad.list()) == 1 and exp_config.RunConfig.from_yaml(run_dir / "config.yaml").run_id == run_id
    assert (await sm.get_status(run_id))["run_id"] == run_id
    with beneath_io.anchor_scope(real_ws):
        assert evidence._read_sweep_results(str(runs), run_id) is None

async def _run_bwrap_sh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ws: Path, tw_root: Path, work: Path,
                        sh_cmd: str, run_id: str) -> None:
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state")); monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(tw_root))
    monkeypatch.delenv("STUDIO_TOOL_SANDBOX_DISABLED", raising=False)
    spec = ToolSpec(
        name="msconvert", default_binary="/bin/sh", version="1", supported_input_extensions=(), param_defs={},
        expected_output_patterns=(), build_command=lambda _p, _i, _o: ["/bin/sh", "-c", sh_cmd],
    )
    cfg = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
    out = await runner.run_tool_process(
        spec, (), work, {"binary_path": "/bin/sh", "run_id": run_id, "_workspace_root": str(ws)}, cfg)
    assert out.status == "completed", out.error_message

@needs_bwrap
@pytest.mark.asyncio
async def test_bwrap_sandbox_preplanted_experimentalist_symlinks_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any) -> None:
    env, sessions = _make_world(tmp_path), tmp_path / "sessions"
    before, ws = _snapshot_mtimes(env), sessions / "mine"; runs = ws / ".msryzen" / "runs"
    run_dir, work = runs / "r_bw", runs / "r_bw" / "work"; work.mkdir(parents=True)
    await seed_thread(store, "t-bw", ws)
    sh_cmd = (
        f'ln -s "{env["host_secret"]}" ../runner.log; ln -s "{env["host_yaml"]}" ../config.yaml; '
        f'ln -s "{env["host_secret"]}" ../steering.jsonl; ln -s "{env["host_secret"]}" ../finish.requested; '
        f'ln -s "{env["host_dir"]}" ../checkpoints; ln -s "{env["host_secret"]}" ../scratch.md; '
        f'ln -s "{env["host_json"]}" ../queue.json; ln -s "{env["host_json"]}" ../results.json; '
        f'ln -s "{env["host_dir"]}" ../../outputs_link; echo done > ok.txt'
    )
    await _run_bwrap_sh(tmp_path, monkeypatch, ws, sessions, work, sh_cmd, "bw-r")
    sm = agent_bridge.SweepManager(ExperimentalistStore(store), state_db_file(tmp_path), runs)
    with beneath_io.anchor_scope(ws):
        with pytest.raises(beneath_io.BeneathPathError):
            await agent_bridge._launch_runner(outputs_dir=run_dir, log_path=run_dir / "runner.log", log_mode="wb",
                                              cmd=["true"], cwd=str(ws))
        for fn in (lambda: exp_config.RunConfig.from_yaml(run_dir / "config.yaml"),
                   lambda: steering.inject_steering(run_dir, "x"), lambda: steering.request_finish(run_dir),
                   lambda: CheckpointManager(run_dir).save(_sample_state("r_bw")),
                   lambda: ScratchPad(run_dir, "r_bw").append(1, "toppic", "high_leverage", "x", "ev"),
                   lambda: steering.inject_steering(runs / "outputs_link", "x")):
            with pytest.raises(beneath_io.BeneathPathError):
                fn()
        assert agent_bridge._is_queued(run_dir) is False and await sm.get_results("r_bw") is None
        assert evidence._read_sweep_results(str(runs), "r_bw") is None
    _assert_host_untouched(env, before)

def _spawn_waiter(argv: list[str], *, new_session: bool = True) -> subprocess.Popen[bytes]:
    return subprocess.Popen(argv, start_new_session=new_session)

def _spawn_cfg_waiter(cfg: Path) -> subprocess.Popen[bytes]:
    return _spawn_waiter([sys.executable, "-c", "import time; time.sleep(30)", "-m", "topdown_agent.cli.run",
                          "start", "--config", str(cfg)])

def _stop_procs(*procs: subprocess.Popen[bytes]) -> None:
    for p in procs:
        if p.poll() is None:
            with contextlib.suppress(OSError):
                os.killpg(p.pid, signal.SIGKILL)
            if p.poll() is None:
                p.kill()
        p.wait(timeout=5)

@pytest.mark.asyncio
async def test_cli_start_resume_and_queue_work_under_symlinked_ws_and_state_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env, state_holder = _make_world(tmp_path, symlink_ws=True), tmp_path / "state_holder"
    ws, runs = env["ws"], env["runs"]
    js = await make_job_store(state_holder); await seed_thread(js, "t-sym", env["real_ws"]); await js.close()
    (link_state := tmp_path / "link_state").symlink_to(state_holder / "state")
    link_db, cfg_path = link_state / f"db-v{SCHEMA_VERSION}" / "jobs.db", ws / "sym_cli.yaml"
    cfg_path.write_text(_tamper_yaml(env, "sym-cli-1", "t-sym"), encoding="utf-8"); _stub_cli(monkeypatch)
    assert await cli_run.cmd_start(_start_ns(link_db, cfg_path, runs, None)) == 0; rdir = runs / "sym-cli-1"
    assert (rdir / "config.yaml").is_file() and (rdir / "checkpoints" / "cycle_00001.json").is_file()
    js2 = await make_job_store(state_holder)
    await ExperimentalistStore(js2).update_run_state("sym-cli-1", "PAUSED", expected_state="COMPLETED")
    await js2.close()
    assert await cli_run.cmd_resume(
        _resume_ns(link_db, "sym-cli-1", rdir / "config.yaml", None, from_bridge=False)) == 0
    assert (rdir / "checkpoints" / "cycle_00002.json").is_file()

@pytest.mark.asyncio
async def test_sweep_tools_ensure_run_base_and_view_report_under_symlinked_ws(tmp_path: Path, store: Any) -> None:
    env = _make_world(tmp_path, symlink_ws=True); ws, real_ws = env["ws"], env["real_ws"]
    (fresh_parent := tmp_path / "fresh_real_ws").mkdir(); (fresh_link_dir := tmp_path / "w_fresh").mkdir()
    (fresh_ws := fresh_link_dir / "ws_fresh").symlink_to(fresh_parent); await seed_thread(store, "t-sym", real_ws)
    adapter = MagicMock(spec=AgentAdapter)
    adapter._jm, adapter._workspace_root = SimpleNamespace(_store=store), fresh_ws
    adapter.get_workspace_for_thread = AsyncMock(return_value=SimpleNamespace(root=real_ws))
    tool = next(t for t in sweep_tools.build_sweep_tools(adapter) if t.name == "inspect_autosearch")
    assert json.loads(await tool.ainvoke({"view": "list"}, {"configurable": {"thread_id": "t-sym"}}))["ok"] is True
    assert (fresh_ws / ".msryzen" / "runs").is_dir()
    (run_dir := ws / ".msryzen" / "runs" / "sym-rep-1").mkdir(parents=True)
    (cfg_path := run_dir / "config.yaml").write_text(_tamper_yaml(env, "sym-rep-1", "t-sym"), encoding="utf-8")
    (run_dir / "results.json").write_text(json.dumps({
        "run_id": "sym-rep-1", "final": {"pfm": 12}, "verification": {"decision": "tuned"}}), encoding="utf-8")
    exp = ExperimentalistStore(store)
    await exp.insert_run("sym-rep-1", "{}", state="CREATED", outputs_dir=str(run_dir), thread_id="t-sym")
    await exp.mark_started("sym-rep-1")
    await exp.update_run_state("sym-rep-1", "COMPLETED", expected_state="RUNNING", finished_at=True)
    proc = _spawn_cfg_waiter(cfg_path)
    try:
        (run_dir / "runner.pid").write_text(str(proc.pid), encoding="ascii")
        assert json.loads(await tool.ainvoke({"view": "report", "run_id": "sym-rep-1"},
                                            {"configurable": {"thread_id": "t-sym"}}))["data"]["finalized"] is False
    finally:
        _stop_procs(proc)
    assert json.loads(await tool.ainvoke({"view": "report", "run_id": "sym-rep-1"},
                                        {"configurable": {"thread_id": "t-sym"}}))["data"]["finalized"] is True

def test_terminate_runner_verifies_pid_leader_and_matching_config(
    tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    (this_dir := tmp_path / "this_run").mkdir(); (other_dir := tmp_path / "other_run").mkdir()
    (this_cfg := this_dir / "config.yaml").write_text("run_id: this\n", encoding="utf-8")
    (other_cfg := other_dir / "config.yaml").write_text("run_id: other\n", encoding="utf-8")
    child_pid_file = tmp_path / "child.pid"
    helper_script = (
        "import subprocess, sys, time; c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)', "
        "'topdown_agent.cli.run', 'start', '--config', sys.argv[2]]); "
        "open(sys.argv[1], 'w').write(str(c.pid)); c.wait()"
    )
    helper = _spawn_waiter([sys.executable, "-c", helper_script, str(child_pid_file), str(this_cfg)])
    other_runner, same_runner = _spawn_cfg_waiter(other_cfg), _spawn_cfg_waiter(this_cfg)
    no_cfg_runner = _spawn_waiter([sys.executable, "-c", "import time; time.sleep(30)", "topdown_agent.cli.run"])
    plain_proc = _spawn_waiter([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        deadline = time.monotonic() + 10.0
        while not (child_pid_file.exists() and child_pid_file.read_text(encoding="ascii").strip()):
            assert time.monotonic() < deadline; time.sleep(0.05)
        non_leader_pid = int(child_pid_file.read_text(encoding="ascii"))
        with caplog.at_level(logging.WARNING):
            for bad_pid in (0, -1, non_leader_pid, other_runner.pid, no_cfg_runner.pid, plain_proc.pid):
                (this_dir / "runner.pid").write_text(str(bad_pid), encoding="ascii")
                assert agent_bridge._terminate_runner(this_dir) is False
        assert "refusing to terminate" in caplog.text
        assert all(p.poll() is None for p in (helper, other_runner, no_cfg_runner, plain_proc))
        (this_dir / "runner.pid").write_text(str(same_runner.pid), encoding="ascii")
        assert agent_bridge._terminate_runner(this_dir) is True and same_runner.wait(timeout=5) != 0
    finally:
        _stop_procs(helper, other_runner, no_cfg_runner, plain_proc, same_runner)

def _assert_fd_flock_blocks(qdir: Path) -> None:
    import fcntl

    with open(qdir / "queue.lock", "a+b") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with pytest.raises(LockTimeout), queue_gate._exclusive_beneath(qdir, "queue.lock", timeout=0.0):
                pass
        finally:
            fcntl.flock(held.fileno(), fcntl.LOCK_UN)

def test_derive_workspace_candidates_and_queue_gate_fd_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _make_world(tmp_path, symlink_ws=True); ws, real_ws = env["ws"], env["real_ws"]
    assert runner_proc.derive_workspace_candidates(None, ws / ".msryzen" / "runs" / "r1") == ()
    assert runner_proc.derive_workspace_candidates(real_ws, ws / ".msryzen" / "runs" / "r1") == (real_ws, ws)
    (qdir := ws / ".q_fd").mkdir(); (qbad := ws / ".q_bad").mkdir()
    monkeypatch.setattr(queue_gate, "exclusive",
                        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("path exclusive")), raising=False)
    with beneath_io.anchor_scope(ws), queue_gate.reserved_ticket(qdir) as ticket:
        assert ticket.name.startswith("ticket-"); _assert_fd_flock_blocks(qdir)
    (qbad / "queue.lock").symlink_to(env["host_secret"])
    with beneath_io.anchor_scope(ws), pytest.raises(beneath_io.BeneathPathError):
        queue_gate._new_ticket(qbad)

@contextlib.contextmanager
def _rpc_ctx(exp: ExperimentalistStore, loop: asyncio.AbstractEventLoop) -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != RPC_PATH:
                self.send_response(404); return self.end_headers()
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            coro = getattr(exp, req["op"])(*req.get("args", []), **req.get("kwargs", {}))
            out = json.dumps({"result": asyncio.run_coroutine_threadsafe(coro, loop).result(15)},
                             default=str).encode("utf-8")
            self.send_response(200); self.send_header("Content-Length", str(len(out)))
            self.end_headers(); self.wfile.write(out)

        def log_message(self, *_a: object) -> None: pass

    srv = HTTPServer(("127.0.0.1", 0), Handler); threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_port}"
    finally:
        srv.shutdown(); srv.server_close()

def _cli_tail(cmd: list[str]) -> list[str]:
    return cmd[cmd.index("topdown_agent.cli.run") + 1:]

@pytest.mark.asyncio
async def test_backend_remote_store_start_and_resume_under_symlinked_ws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any) -> None:
    env = _make_world(tmp_path, symlink_ws=True)
    ws, real_ws, runs, exp = env["ws"], env["real_ws"], env["runs"], ExperimentalistStore(store)
    await seed_thread(store, "t-sym", real_ws); hold_data_dir(tmp_path / "state"); _stub_cli(monkeypatch)
    captured_cmds: list[list[str]] = []

    async def fake_launch(*, outputs_dir: Path, cmd: list[str], **_kw: Any) -> int:
        captured_cmds.append(list(cmd))
        assert await asyncio.to_thread(contextvars.Context().run, cli_run.main, _cli_tail(cmd)) == 0
        return 111 + len(captured_cmds)

    monkeypatch.setattr(agent_bridge, "_launch_runner", fake_launch)
    with _rpc_ctx(exp, asyncio.get_running_loop()) as url:
        monkeypatch.setenv("LANGGRAPH_API_URL", url)
        sm = agent_bridge.SweepManager(exp, state_db_file(tmp_path), runs)
        res = await sm.start_run(mzml_path=str(env["mzml"]), fasta_path=str(env["fasta"]), goal=None,
                               max_cpu_hours=1.0, max_wall_clock_hours=1.0, max_cycles=1,
                               run_id="sym-rpc-1", thread_id="t-sym")
        assert "--backend" in captured_cmds[0]
        assert (ws / ".msryzen" / "runs" / res.run_id / "checkpoints" / "cycle_00001.json").is_file()
        await exp.update_run_state("sym-rpc-1", "PAUSED", expected_state="COMPLETED")
        await sm.resume("sym-rpc-1", max_cycles=2); assert "--backend" in captured_cmds[1]
        assert (ws / ".msryzen" / "runs" / res.run_id / "checkpoints" / "cycle_00002.json").is_file()
        monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "empty_state"))
        with pytest.raises(beneath_io.BeneathPathError):
            await cli_run.cmd_start(
                _start_ns(None, ws / ".msryzen/runs/sym-rpc-1/config.yaml", runs, "t-sym", backend=url))

@pytest.mark.asyncio
async def test_kill_runner_under_symlinked_ws_and_missing_anchor_refusal(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, store: Any) -> None:
    env, other_root = _make_world(tmp_path, symlink_ws=True), tmp_path / "other_root"
    ws, real_ws, runs, exp = env["ws"], env["real_ws"], env["runs"], ExperimentalistStore(store)
    other_root.mkdir(); await seed_thread(store, "t-sym", real_ws)
    sm = agent_bridge.SweepManager(exp, state_db_file(tmp_path), other_root)
    run_dir, del_dir = runs / "r-kill-sym", runs / "r-del-sym"
    for d, rid in ((run_dir, "r-kill-sym"), (del_dir, "r-del-sym")):
        d.mkdir(parents=True); (d / "config.yaml").write_text(f"run_id: {rid}\n", encoding="utf-8")
    proc, del_proc = _spawn_cfg_waiter(run_dir / "config.yaml"), _spawn_cfg_waiter(del_dir / "config.yaml")
    await seed_thread(store, "t-del", real_ws)
    await exp.insert_run("r-del-sym", "{}", state="PAUSED", outputs_dir=str(del_dir), thread_id="t-del")
    try:
        (run_dir / "runner.pid").write_text(str(proc.pid), encoding="ascii")
        async with store.transaction() as tx:
            await tx.execute("DELETE FROM threads WHERE thread_id = ?", ("t-sym",))
        assert await sm.kill_runner(run_dir, timeout=5.0) is True and proc.wait(timeout=2) != 0
        (del_dir / "runner.pid").write_text(str(del_proc.pid), encoding="ascii"); deletion_gate.clear()
        sv = sdel.Services(store, get_sweep_manager=lambda: sm, stop_timeout=5.0, poll=0.02, sleep=lambda _: None)
        assert (await sdel.delete(sv, "t-del")).status == "deleted" and del_proc.wait(timeout=2) != 0
    finally:
        deletion_gate.clear(); _stop_procs(proc, del_proc)
    unreg_real, unreg_ws, bad_pid_dir = tmp_path / "unreg_real", tmp_path / "unreg_ws", runs / "r-bad-pid"
    unreg_real.mkdir(); unreg_ws.symlink_to(unreg_real)
    (unreg_run := unreg_ws / ".msryzen" / "runs" / "r-unreg").mkdir(parents=True)
    bad_pid_dir.mkdir(); (bad_pid_dir / "runner.pid").symlink_to(env["host_secret"])
    with caplog.at_level(logging.WARNING):
        assert await sm.kill_runner(unreg_run, timeout=0.5) is False
    assert ("refusing" in caplog.text or "kill_runner" in caplog.text) and await sm.kill_runner(
        bad_pid_dir, workspace_root=ws, timeout=0.5) is False

@pytest.mark.asyncio
async def test_watch_unregistered_autosearch_threads_anchor_under_symlinked_ws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any) -> None:
    env = _make_world(tmp_path, symlink_ws=True); await seed_thread(store, "t-watch", env["real_ws"])
    sm = agent_bridge.SweepManager(ExperimentalistStore(store), state_db_file(tmp_path), env["runs"])
    (run_dir := env["runs"] / "r-watch-sym").mkdir(parents=True)
    dead_proc = subprocess.Popen([sys.executable, "-c", "pass"]); dead_proc.wait(timeout=5)
    (run_dir / "runner.pid").write_text(str(dead_proc.pid), encoding="ascii")
    monkeypatch.setattr(agent_bridge, "AUTOSEARCH_REGISTER_TIMEOUT_SECONDS", 5.0)
    await sm.finish_cancelled_wake("t-watch", {
        "before_ids": set(), "res": SimpleNamespace(run_id="r-watch-sym", outputs_dir=str(run_dir))})
    await asyncio.sleep(0.35)
    async with store.read() as db, db.execute(
        "SELECT state, error_code FROM runs WHERE run_id = ?", ("r-watch-sym",)) as cur:
        assert tuple(await cur.fetchone() or ()) == ("FAILED", "SPAWN_UNREGISTERED")

def test_terminate_runner_refuses_symlink_config_and_start_time_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _make_world(tmp_path); (r1 := env["runs"] / "r1").mkdir(); (r2 := env["runs"] / "r2").mkdir()
    (r1 / "config.yaml").write_text("run_id: r1\n", encoding="utf-8")
    (r2 / "config.yaml").symlink_to(r1 / "config.yaml")
    p2, p1 = _spawn_cfg_waiter(r2 / "config.yaml"), _spawn_cfg_waiter(r1 / "config.yaml")
    try:
        (r1 / "runner.pid").write_text(str(p2.pid), encoding="ascii")
        with beneath_io.anchor_scope(env["ws"]):
            assert agent_bridge._terminate_runner(r1) is False and p2.poll() is None
        (r1 / "runner.pid").write_text(str(p1.pid), encoding="ascii")
        ticks = iter([100, 200]); monkeypatch.setattr(supervisor, "_start_ticks", lambda _pid: next(ticks))
        with beneath_io.anchor_scope(env["ws"]):
            assert agent_bridge._terminate_runner(r1) is False and p1.poll() is None
    finally:
        _stop_procs(p1, p2)

@pytest.mark.asyncio
async def test_registered_ws_for_paths_stops_top_down_and_refuses_jump(tmp_path: Path, store: Any) -> None:
    ws1, ws2, jump, exp = tmp_path / "ws1", tmp_path / "ws2", tmp_path / "ws1" / "jump", ExperimentalistStore(store)
    ws1.mkdir(); ws2.mkdir(); jump.symlink_to(ws2)
    await seed_thread(store, "t1", ws1); await seed_thread(store, "t2", ws2)
    (j_runs := jump / ".msryzen" / "runs").mkdir(parents=True); (j_runs / "r2").mkdir()
    (ws2 / "jump_cfg.yaml").write_text(
        _tamper_yaml({"mzml": Path("/d.mzML"), "fasta": Path("/f.fa")}, "jump-run", "t2"), encoding="utf-8")
    j_cfg = jump / "jump_cfg.yaml"; assert await cli_run._registered_ws_for_paths(exp, j_runs, j_cfg) == ws1.resolve()
    with pytest.raises(beneath_io.BeneathPathError):
        await cli_run.cmd_start(_start_ns(state_db_file(tmp_path), j_cfg, j_runs, None))

def _tamper_yaml(env: dict[str, Path], bad_id: str, tid: str = "t-id", **overrides: Any) -> str:
    mode = overrides.pop("mode", "joint")
    payload: dict[str, Any] = {
        "run_id": bad_id, "mode": mode, "fasta_path": str(overrides.pop("fasta_path", env["fasta"])), "thread_id": tid,
        "budget": {"max_cpu_hours": 1, "max_wall_clock_hours": 1, "max_disk_gb": 1}}
    if mode in ("topfd", "joint"):
        payload["mzml_path"] = str(overrides.pop("mzml_path", env["mzml"]))
    elif "dataset_path" in overrides:
        payload["dataset_path"] = str(overrides.pop("dataset_path"))
    payload.update({k: str(v) if isinstance(v, Path) else v for k, v in overrides.items()})
    return yaml.safe_dump(payload, sort_keys=False)

@pytest.mark.asyncio
async def test_tampered_config_run_id_and_outputs_outside_anchor_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, store: Any) -> None:
    env, abs_esc, db = _make_world(tmp_path), tmp_path / "abs_esc", str(state_db_file(tmp_path))
    before, ws, runs = _snapshot_mtimes(env), env["ws"], env["runs"]
    await seed_thread(store, "t-id", ws); _stub_cli(monkeypatch)
    for idx, bad_id in enumerate((str(env["host_dir"]), "../../host_victim", str(abs_esc))):
        (cfg_p := runs / f"bad_{idx}.yaml").write_text(_tamper_yaml(env, bad_id), encoding="utf-8")
        with pytest.raises(PathBoundsError):
            exp_config.RunConfig.from_yaml(cfg_p)
        with caplog.at_level(logging.WARNING), pytest.raises((PathBoundsError, beneath_io.BeneathPathError)):
            await cli_run.cmd_start(_start_ns(db, cfg_p, runs, "t-id", ws))
    good_cfg = exp_config.RunConfig.from_dict(yaml.safe_load(_tamper_yaml(env, "ok", "t-id")))
    monkeypatch.setattr(exp_config.RunConfig, "from_yaml",
                        classmethod(lambda cls, *_a, **_kw: dataclasses.replace(good_cfg, run_id=str(env["host_dir"]))))
    with pytest.raises((PathBoundsError, beneath_io.BeneathPathError)):
        await cli_run.cmd_start(_start_ns(db, runs / "bad_0.yaml", runs, "t-id", ws))
    monkeypatch.setattr(exp_config.RunConfig, "from_yaml", classmethod(lambda cls, *_a, **_kw: good_cfg))
    with pytest.raises(beneath_io.BeneathPathError):
        await cli_run.cmd_start(_start_ns(db, runs / "bad_0.yaml", env["host_dir"], "t-id", ws))
    _assert_host_untouched(env, before)
    assert not (env["host_dir"] / "checkpoints").exists() and not abs_esc.exists()

@needs_bwrap
@pytest.mark.asyncio
async def test_bwrap_cold_start_tampered_config_run_id_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any) -> None:
    env, abs_esc = _make_world(tmp_path), tmp_path / "abs_esc_bw"
    before, ws, runs = _snapshot_mtimes(env), env["ws"], env["runs"]; (runs / "r_cs" / "work").mkdir(parents=True)
    await seed_thread(store, "t-cs", ws); _stub_cli(monkeypatch)
    bads = (str(env["host_dir"]), "../../host_victim_bw", str(abs_esc))
    sh = "\n".join(f"cat <<'EOF' > ../c{i}.yaml\n{_tamper_yaml(env, b, 't-cs')}EOF" for i, b in enumerate(bads))
    await _run_bwrap_sh(tmp_path, monkeypatch, ws, tmp_path, runs / "r_cs" / "work", sh, "cs")
    for i in range(len(bads)):
        with pytest.raises((PathBoundsError, beneath_io.BeneathPathError)):
            await cli_run.cmd_start(_start_ns(state_db_file(tmp_path), runs / "r_cs" / f"c{i}.yaml", runs, "t-cs", ws))
    _assert_host_untouched(env, before)
    assert not (env["host_dir"] / "checkpoints").exists() and not abs_esc.exists()

@pytest.mark.asyncio
async def test_kill_runner_refuses_unregistered_dir_and_outside_workspace(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, store: Any) -> None:
    env = _make_world(tmp_path); await seed_thread(store, "t-kr", env["ws"])
    sm = agent_bridge.SweepManager(ExperimentalistStore(store), state_db_file(tmp_path), env["runs"])
    unreg, outside, procs = tmp_path / "unreg_ws" / ".msryzen" / "runs" / "r1", tmp_path / "outside_run", []
    try:
        for d in (unreg, outside):
            d.mkdir(parents=True); (d / "config.yaml").write_text("run_id: r\n", encoding="utf-8")
            procs.append(p := _spawn_cfg_waiter(d / "config.yaml"))
            (d / "runner.pid").write_text(str(p.pid), encoding="ascii")
        with caplog.at_level(logging.WARNING):
            assert await sm.kill_runner(unreg, timeout=0.3) is False
            assert await sm.kill_runner(outside, workspace_root=env["ws"], timeout=0.3) is False
        assert "refusing kill_runner" in caplog.text and all(p.poll() is None for p in procs)
    finally:
        _stop_procs(*procs)

@pytest.mark.asyncio
async def test_start_refuses_cross_ws_jump_and_reads_symlink_evidence(tmp_path: Path, store: Any) -> None:
    ws1, ws2, exp = tmp_path / "ws1", tmp_path / "ws2", ExperimentalistStore(store)
    ws1.mkdir(); (ws2 / ".msryzen" / "runs").mkdir(parents=True)
    await seed_thread(store, "t1", ws1); await seed_thread(store, "t2", ws2); (jump := ws1 / "jump").symlink_to(ws2)
    (cfg := ws1 / "t2_cfg.yaml").write_text(
        _tamper_yaml({"mzml": tmp_path / "d.mzML", "fasta": tmp_path / "f.fa"}, "jump-run", "t2"), encoding="utf-8")
    assert await runner_proc.resolve_run_anchors(exp, "t2", jump / ".msryzen" / "runs") == (ws2.resolve(),)
    with pytest.raises(beneath_io.BeneathPathError):
        await cli_run.cmd_start(_start_ns(state_db_file(tmp_path), cfg, jump / ".msryzen" / "runs", None))
    assert not (ws2 / ".msryzen" / "runs" / "jump-run").exists(); env = _make_world(tmp_path, symlink_ws=True)
    await seed_thread(store, "t-ev", env["real_ws"]); (env["runs"] / "r_ev").mkdir(parents=True)
    (env["runs"] / "r_ev" / "results.json").write_text(json.dumps({"final": {"pfm": 42}}), encoding="utf-8")
    assert evidence._read_sweep_results(str(env["ws"]), ".msryzen/runs/r_ev",
                                         workspace_root=str(env["real_ws"])) == {"final": {"pfm": 42}}

async def _setup_sessions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any) -> dict[str, Any]:
    sessions, ws1, ws2 = tmp_path / "sessions", tmp_path / "sessions" / "ws1", tmp_path / "sessions" / "ws2"
    for p in (tmp_path / "state" / "secrets" / "models", ws1 / ".msryzen" / "runs", ws2 / ".msryzen" / "runs"):
        p.mkdir(parents=True)
    (secret_fa := tmp_path / "state" / "secrets" / "models" / "models.fa").write_text(
        ">SECRET\nACDE\n", encoding="utf-8")
    for p, txt in ((ws1 / "f.fa", ">W1\nACDE\n"), (ws1 / "d.mzML", "<mzML/>"), (ws2 / "s2.fa", ">W2\nACDE\n"),
                   (ws2 / "s2.mzML", "<mzML/>"), (ws2 / "s2.msalign", "BEGIN\nEND\n"), (ws2 / "s2.feature", "F\n")):
        p.write_text(txt, encoding="utf-8")
    (ws1 / "probe.fa").symlink_to(secret_fa); await seed_thread(store, "t1", ws1); await seed_thread(store, "t2", ws2)
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(sessions)); monkeypatch.setenv("STUDIO_WORKSPACE", str(ws1))
    return {"sessions": sessions, "ws1": ws1, "ws2": ws2, "secret_fa": secret_fa, "runs1": ws1 / ".msryzen" / "runs",
            "runs2": ws2 / ".msryzen" / "runs", "fasta": ws1 / "f.fa", "mzml": ws1 / "d.mzML"}

@pytest.mark.asyncio
async def test_config_and_start_refuse_tampered_input_paths_via_host_read_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any) -> None:
    d = await _setup_sessions(tmp_path, monkeypatch, store); ws1, ws2, runs1 = d["ws1"], d["ws2"], d["runs1"]
    (tmp_path / "host_victim").mkdir(); (tmp_path / "ext_data").mkdir()
    (host_fa := tmp_path / "host_victim" / "host.fa").write_text(">HOST\nACDE\n", encoding="utf-8")
    (ext_fa := tmp_path / "ext_data" / "ext.fa").write_text(">EXT\nACDE\n", encoding="utf-8")
    async with store.transaction() as tx:
        await locate(tx, "t1", str(ext_fa), {str(ext_fa): str(ext_fa.resolve())})
    for bad in (lambda: exp_config.validate_input_file(ws1 / "probe.fa", fasta=True),
                lambda: exp_config.RunConfig.from_yaml(
                    _write_cfg(runs1 / "p_dir" / "config.yaml", d, "p-dir", "t1", fasta_path=ws1 / "probe.fa"))):
        with pytest.raises(toolsandbox_host.ProgramLocationRefused):
            bad()
    _stub_cli(monkeypatch)
    bads = ({"fasta_path": ws1 / "probe.fa"}, {"fasta_path": ws2 / "s2.fa"}, {"fasta_path": host_fa},
            {"mzml_path": ws2 / "s2.mzML"}, {"feature_path": ws2 / "s2.feature"},
            {"mode": "toppic", "dataset_path": ws2 / "s2.msalign"}, {"fasta_path": "../../host_victim/host.fa"})
    for idx, ov in enumerate(bads):
        cfg = _write_cfg(runs1 / f"bad_in_{idx}" / "config.yaml", d, f"bad-in-{idx}", "t1", **ov)
        with pytest.raises(_BAD_CFG_ERRS):
            await cli_run.cmd_start(_start_ns(state_db_file(tmp_path), cfg, runs1, "t1", ws1))
    ok_ext = _write_cfg(runs1 / "ext_ok" / "config.yaml", d, "ext-ok", "t1", fasta_path=ext_fa)
    assert await cli_run.cmd_start(_start_ns(state_db_file(tmp_path), ok_ext, runs1, "t1", ws1)) == 0

def _stub_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STAGES_STUB", "1"); monkeypatch.setattr(cli_run, "_setup_runner_logging", lambda: None)

def _write_cfg(path: Path, env: dict[str, Path], rid: str, tid: str, **overrides: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_tamper_yaml(env, rid, tid, **overrides), encoding="utf-8"); return path

@pytest.mark.asyncio
async def test_start_passes_thread_verifies_outputs_and_refuses_thread_mismatch_db_and_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any) -> None:
    d = await _setup_sessions(tmp_path, monkeypatch, store)
    ws1, runs1, exp, db = d["ws1"], d["runs1"], ExperimentalistStore(store), state_db_file(tmp_path)
    seen_cmds: list[list[str]] = []

    async def fake_spawn(**kw: Any) -> int:
        seen_cmds.append(list(kw["cmd"]))
        await exp.insert_run("r-ok-th", "{}", state="CREATED", outputs_dir=str(runs1 / "r-ok-th"), thread_id="t1")
        return 321

    monkeypatch.setattr(agent_bridge, "_spawn_runner", fake_spawn); sm = agent_bridge.SweepManager(exp, db, runs1)
    await sm.start_run(mzml_path=str(d["mzml"]), fasta_path=str(d["fasta"]), goal=None,
                       max_cpu_hours=1.0, max_wall_clock_hours=1.0, run_id="r-ok-th", thread_id="t1")
    idx_t = seen_cmds[0].index("--thread"); assert seen_cmds[0][idx_t:idx_t + 2] == ["--thread", "t1"]
    _stub_cli(monkeypatch)
    with _rpc_ctx(exp, asyncio.get_running_loop()) as url:
        cfg_t2 = _write_cfg(runs1 / "cs_t2" / "config.yaml", d, "cs-t2", "t2")
        for use_be, th in ((False, "t1"), (False, "t2"), (True, "t1"), (True, "t2")):
            with pytest.raises((cli_run.CliError, beneath_io.BeneathPathError)):
                await cli_run.cmd_start(_start_ns(db, cfg_t2, runs1, th, ws1, backend=(url if use_be else None)))
        async with store.read() as conn, conn.execute("SELECT COUNT(*) FROM sweep_runs WHERE run_id = 'cs-t2'") as cur:
            assert (await cur.fetchone())[0] == 0

async def _assert_resume_tampers_refused(db: Path, backend: str | None, cfg: Path, d: dict[str, Any],
                                        tampers: tuple[tuple[str, str, dict[str, Any]], ...]) -> None:
    for rid, tid, ov in tampers:
        cfg.write_text(_tamper_yaml(d, rid, tid, **ov), encoding="utf-8")
        with pytest.raises(_BAD_CFG_ERRS):
            await cli_run.cmd_resume(_resume_ns(db, "r-res", cfg, d["runs1"], d["ws1"], backend=backend))

@pytest.mark.asyncio
async def test_resume_verifies_config_json_and_refuses_tampered_paths_and_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any) -> None:
    d = await _setup_sessions(tmp_path, monkeypatch, store)
    ws1, ws2, runs1, exp, db = d["ws1"], d["ws2"], d["runs1"], ExperimentalistStore(store), state_db_file(tmp_path)
    cfg = _write_cfg(runs1 / "r_res" / "config.yaml", d, "r-res", "t1"); _stub_cli(monkeypatch)
    assert await cli_run.cmd_start(_start_ns(db, cfg, runs1, "t1", ws1)) == 0
    await exp.update_run_state("r-res", "PAUSED", expected_state="COMPLETED")
    stage_calls: list[Any] = []; monkeypatch.setattr(cli_run, "_make_stages", lambda c, o: stage_calls.append(c) or [])
    tampers = (("other-run", "t1", {}), ("r-res", "t2", {}), ("r-res", "t1", {"fasta_path": ws2 / "s2.fa"}),
               ("r-res", "t1", {"fasta_path": ws1 / "probe.fa"}), ("r-res", "t1", {"mzml_path": ws2 / "s2.mzML"}))
    with _rpc_ctx(exp, asyncio.get_running_loop()) as url:
        for use_be in (False, True):
            await _assert_resume_tampers_refused(db, url if use_be else None, cfg, d, tampers)
        assert not stage_calls and (await exp.get_run("r-res"))["state"] == "PAUSED"

@needs_bwrap
@pytest.mark.asyncio
async def test_bwrap_tampered_config_fields_and_normal_symlinked_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any) -> None:
    d = await _setup_sessions(tmp_path, monkeypatch, store)
    ws1, ws2, runs1, exp, db = d["ws1"], d["ws2"], d["runs1"], ExperimentalistStore(store), state_db_file(tmp_path)
    (tmp_path / "host_victim").mkdir(exist_ok=True); (runs1 / "bw_p1" / "work").mkdir(parents=True)
    (host_fa := tmp_path / "host_victim" / "hv.fa").write_text(">HV\nACDE\n", encoding="utf-8")
    (sym_ws := tmp_path / "sym_ws").symlink_to(ws1)
    res_bad = (("other-id", "t1", {}), ("bw-ok", "t2", {}), ("bw-ok", "t1", {"fasta_path": runs1 / "probe_bw.fa"}),
               ("bw-ok", "t1", {"fasta_path": ws2 / "s2.fa"}), ("bw-ok", "t1", {"mzml_path": ws2 / "s2.mzML"}),
               ("bw-ok", "t1", {"feature_path": host_fa}), ("bw-ok", "t1", {"fasta_path": "../../host_victim/hv.fa"}))
    sh = [f'ln -s "{d["secret_fa"]}" ../../probe_bw.fa',
          *(f"cat <<'EOF' > ../t{i}.yaml\n{_tamper_yaml(d, r, t, **ov)}EOF" for i, (r, t, ov) in enumerate(res_bad))]
    await _run_bwrap_sh(tmp_path, monkeypatch, ws1, d["sessions"], runs1 / "bw_p1" / "work", "\n".join(sh), "bw-d1042")
    _stub_cli(monkeypatch)
    with _rpc_ctx(exp, asyncio.get_running_loop()) as url:
        for i in range(1, len(res_bad)):
            with pytest.raises(_BAD_CFG_ERRS):
                await cli_run.cmd_start(_start_ns(db, runs1 / "bw_p1" / f"t{i}.yaml", runs1, "t1", ws1, backend=url))
        ok_cfg = _write_cfg(runs1 / "bw_ok" / "config.yaml", d, "bw-ok", "t1",
                            fasta_path=sym_ws / "f.fa", mzml_path=sym_ws / "d.mzML")
        assert await cli_run.cmd_start(_start_ns(db, ok_cfg, runs1, "t1", ws1, backend=url)) == 0
        await exp.update_run_state("bw-ok", "PAUSED", expected_state="COMPLETED")
        for i in range(len(res_bad)):
            with pytest.raises(_BAD_CFG_ERRS):
                await cli_run.cmd_resume(_resume_ns(db, "bw-ok", runs1 / "bw_p1" / f"t{i}.yaml",
                                                    runs1, ws1, backend=url))
        assert await cli_run.cmd_resume(_resume_ns(db, "bw-ok", ok_cfg, runs1, ws1, backend=url)) == 0

@pytest.mark.asyncio
async def test_multi_ws_config_and_start_run_validate_inside_host_read_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any) -> None:
    d = await _setup_sessions(tmp_path, monkeypatch, store)
    ws1, ws2, runs1, exp, db = d["ws1"], d["ws2"], d["runs1"], ExperimentalistStore(store), state_db_file(tmp_path)
    (sym_ws := tmp_path / "sym_ws").symlink_to(ws1); (tmp_path / "ext_data").mkdir()
    (ext_fa := tmp_path / "ext_data" / "ext.fa").write_text(">EXT\nACDE\n", encoding="utf-8")
    (ws2 / "bad_hdr.fa").write_text("NOT_A_FASTA\n", encoding="utf-8")
    async with store.transaction() as tx:
        await locate(tx, "t1", str(ext_fa), {str(ext_fa): str(ext_fa.resolve())})
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws2)); _stub_cli(monkeypatch)
    for rid, cfg_p, th in (
        ("ws-cfg-1", _write_cfg(ws1 / "sweep.yaml", d, "ws-cfg-1", "t1", fasta_path=sym_ws / "f.fa"), None),
        ("ext-cfg-1", _write_cfg(tmp_path / "ext.yaml", d, "ext-cfg-1", "t1",
                                 fasta_path=ext_fa, mzml_path=sym_ws / "d.mzML"), "t1"),
    ):
        assert await cli_run.cmd_start(_start_ns(db, cfg_p, None, th)) == 0
        await _pause_resume(exp, rid, _resume_ns(db, rid, cfg_p, None))

    async def fake_spawn(**kw: Any) -> int:
        rid = yaml.safe_load(kw["config_yaml"])["run_id"]
        await exp.insert_run(rid, "{}", state="CREATED", outputs_dir=str(kw["outputs_dir"]), thread_id="t1"); return 654

    monkeypatch.setattr(agent_bridge, "_spawn_runner", fake_spawn); sm = agent_bridge.SweepManager(exp, db, runs1)
    res = await sm.start_run(mzml_path=str(sym_ws / "d.mzML"), fasta_path=str(sym_ws / "f.fa"), goal=None,
                             max_cpu_hours=1.0, max_wall_clock_hours=1.0, run_id="sm-sym-1", thread_id="t1")
    assert res.run_id == "sm-sym-1"
    for bad_fa in (ws2 / "bad_hdr.fa", ws1 / "probe.fa"):
        with pytest.raises(exp_config.ScopedInputRefused):
            await sm.start_run(mzml_path=str(ws1 / "d.mzML"), fasta_path=str(bad_fa), goal=None,
                               max_cpu_hours=1.0, max_wall_clock_hours=1.0, run_id="sm-bad", thread_id="t1")

@pytest.mark.asyncio
async def test_resume_accepts_omitted_run_id_symlink_paths_and_inferred_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any) -> None:
    d = await _setup_sessions(tmp_path, monkeypatch, store)
    ws1, exp, db = d["ws1"], ExperimentalistStore(store), state_db_file(tmp_path)
    (sym_ws := tmp_path / "sym_ws").symlink_to(ws1); _stub_cli(monkeypatch)
    (no_id_p := ws1 / "no_id.yaml").write_text(_no_id_yaml(ws1 / "f.fa", ws1 / "d.mzML"), encoding="utf-8")
    assert await cli_run.cmd_start(_start_ns(db, no_id_p, None, None)) == 0
    rid = (await exp.list_runs(thread_id="t1"))[0]["run_id"]
    stored_cfg = json.loads((await exp.get_run(rid))["config_json"])
    stored_cfg.pop("mode", None); stored_cfg["fasta_path"] = str(ws1 / "f.fa") + "/"
    async with store.transaction() as tx:
        await tx.execute("UPDATE sweep_runs SET config_json = ? WHERE run_id = ?", (json.dumps(stored_cfg), rid))
    (sym_cfg := ws1 / "sym_no_id.yaml").write_text(
        _no_id_yaml(sym_ws / "." / "f.fa", sym_ws / "d.mzML", run_id=""), encoding="utf-8")
    await _pause_resume(exp, rid, _resume_ns(db, rid, sym_cfg, None))
    await exp.update_run_state(rid, "PAUSED", expected_state="COMPLETED")
    for ov in ({"run_id": "wrong-id"}, {"mode": "topfd"}, {"fasta_path": str(ws1 / "probe.fa")}):
        (bad_p := ws1 / "bad_res.yaml").write_text(_no_id_yaml(ws1 / "f.fa", ws1 / "d.mzML", **ov), encoding="utf-8")
        with pytest.raises(_BAD_CFG_ERRS):
            await cli_run.cmd_resume(_resume_ns(db, rid, bad_p, None))

@pytest.mark.asyncio
async def test_cli_start_and_resume_honor_explicit_db_registered_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any) -> None:
    d = await _setup_sessions(tmp_path, monkeypatch, store)
    ws1, runs1, exp, db = d["ws1"], d["runs1"], ExperimentalistStore(store), state_db_file(tmp_path)
    (other_state := tmp_path / "other_state").mkdir(); monkeypatch.setenv("STUDIO_STATE_DIR", str(other_state))
    (ext_data := tmp_path / "ext_data").mkdir(); (host_v := tmp_path / "host_victim").mkdir(exist_ok=True)
    (ext_fa := ext_data / "ext.fa").write_text(">EXT\nACDE\n"); (ext_mz := ext_data / "ext.mzML").write_text("<mzML/>")
    (host_fa := host_v / "host.fa").write_text(">HOST\nACDE\n")
    async with store.transaction() as tx:
        await locate(tx, "t1", str(ext_fa), {str(ext_fa): str(ext_fa.resolve())})
    other_js = await make_job_store(other_state)
    try:
        await seed_thread(other_js, "t1", ws1)
        async with other_js.transaction() as tx:
            await locate(tx, "t1", str(host_fa), {str(host_fa): str(host_fa.resolve())})
    finally:
        await other_js.close()
    _stub_cli(monkeypatch)
    ok_cfg = _write_cfg(runs1 / "ext_db" / "config.yaml", d, "ext-db-1", "t1", fasta_path=ext_fa, mzml_path=ext_mz)
    assert await cli_run.cmd_start(_start_ns(db, ok_cfg, runs1, "t1", ws1)) == 0
    with _rpc_ctx(exp, asyncio.get_running_loop()) as url:
        await _pause_resume(exp, "ext-db-1", _resume_ns(db, "ext-db-1", ok_cfg, runs1, ws1, backend=url))
    bad_cfg = _write_cfg(runs1 / "ext_bad" / "config.yaml", d, "ext-bad-1", "t1", fasta_path=host_fa)
    with pytest.raises(_BAD_CFG_ERRS):
        await cli_run.cmd_start(_start_ns(db, bad_cfg, runs1, "t1", ws1))

@pytest.mark.asyncio
async def test_symlink_custom_outputs_and_nested_workspaces_work_without_jump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any) -> None:
    env = _make_world(tmp_path, symlink_ws=True)
    before, ws, real_ws, exp = _snapshot_mtimes(env), env["ws"], env["real_ws"], ExperimentalistStore(store)
    await seed_thread(store, "t-cust", real_ws); _stub_cli(monkeypatch)
    custom_out, db = ws / "custom_out", state_db_file(tmp_path)
    cfg = _write_cfg(real_ws / "cust.yaml", env, "cust-1", "t-cust")
    assert await cli_run.cmd_start(_start_ns(db, cfg, custom_out, "t-cust")) == 0
    assert (custom_out / "cust-1" / "config.yaml").is_file()
    await _pause_resume(exp, "cust-1", _resume_ns(db, "cust-1", cfg, real_ws / "custom_out"))
    (ws / "evil_out").symlink_to(env["host_dir"])
    with pytest.raises(beneath_io.BeneathPathError):
        await cli_run.cmd_start(_start_ns(db, cfg, ws / "evil_out", "t-cust"))
    _assert_host_untouched(env, before)
    nest, sub = tmp_path / "nest", tmp_path / "nest" / "sub"; (sub / ".msryzen" / "runs").mkdir(parents=True)
    await seed_thread(store, "t-parent", nest); await seed_thread(store, "t-child", sub)
    (sub / "f.fa").write_text(">P\nACDE\n"); (sub / "d.mzML").write_text("<mzML/>")
    s_env = {"fasta": sub / "f.fa", "mzml": sub / "d.mzML"}
    sub_cfg = _write_cfg(sub / "sweep.yaml", s_env, "sub-1", "t-child")
    outer_cfg = _write_cfg(nest / "outer.yaml", s_env, "outer-1", "t-child")
    assert await cli_run.cmd_start(_start_ns(db, sub_cfg, None, None)) == 0
    await _pause_resume(exp, "sub-1", _resume_ns(db, "sub-1", sub_cfg, None)); (nest / "jump").symlink_to(sub)
    for c_p, o_p, tid in ((outer_cfg, None, "t-child"), (sub_cfg, nest / "jump" / "out", "t-child"),
                          (sub_cfg, sub / ".msryzen" / "runs", "t-parent")):
        with pytest.raises(beneath_io.BeneathPathError): await cli_run.cmd_start(_start_ns(db, c_p, o_p, tid))

@needs_bwrap
@pytest.mark.asyncio
async def test_bwrap_compatible_flows_and_tampered_no_id_config_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any) -> None:
    d = await _setup_sessions(tmp_path, monkeypatch, store)
    ws1, ws2, runs1, exp, db = d["ws1"], d["ws2"], d["runs1"], ExperimentalistStore(store), state_db_file(tmp_path)
    (runs1 / "bw_c" / "work").mkdir(parents=True); (sym_ws := tmp_path / "sym_ws").symlink_to(ws1)
    bads = ((ws1 / "probe.fa", "t1"), (ws2 / "s2.fa", "t1"), (ws1 / "f.fa", "t2"))
    sh = [*(f"cat <<'EOF' > ../b{i}.yaml\n{_no_id_yaml(fa, ws1 / 'd.mzML', tid)}EOF"
            for i, (fa, tid) in enumerate(bads)),
          f"cat <<'EOF' > ../../../../sweep.yaml\n{_no_id_yaml(sym_ws / 'f.fa', ws1 / 'd.mzML')}EOF"]
    await _run_bwrap_sh(tmp_path, monkeypatch, ws1, d["sessions"], runs1 / "bw_c" / "work", "\n".join(sh), "bw-d1044")
    _stub_cli(monkeypatch)
    with _rpc_ctx(exp, asyncio.get_running_loop()) as url:
        for i in range(len(bads)):
            with pytest.raises(_BAD_CFG_ERRS):
                await cli_run.cmd_start(_start_ns(db, runs1 / "bw_c" / f"b{i}.yaml", runs1, "t1", ws1, backend=url))
        assert await cli_run.cmd_start(_start_ns(db, ws1 / "sweep.yaml", sym_ws / "bw_out", None, backend=url)) == 0
        rid = (await exp.list_runs(thread_id="t1"))[0]["run_id"]
        await _pause_resume(exp, rid, _resume_ns(db, rid, ws1 / "sweep.yaml", sym_ws / "bw_out", backend=url))

@pytest.mark.asyncio
async def test_cli_start_accepts_workspace_root_and_relative_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any) -> None:
    d = await _setup_sessions(tmp_path, monkeypatch, store)
    ws1, ws2, exp, db = d["ws1"], d["ws2"], ExperimentalistStore(store), state_db_file(tmp_path)
    _stub_cli(monkeypatch); (ws1 / "jump").symlink_to(ws2); (sym_ws := tmp_path / "sym_ws").symlink_to(ws1)
    for rid, out_p, cwd_p in (("ws-root-1", ws1, tmp_path), ("sym-root-1", sym_ws, tmp_path),
                              ("rel-sub-1", Path("rel_out"), ws1), ("rel-dot-1", Path("."), ws1)):
        monkeypatch.chdir(cwd_p); cfg = _write_cfg(ws1 / f"{rid}.yaml", d, rid, "t1")
        assert await cli_run.cmd_start(_start_ns(db, cfg, out_p, "t1")) == 0
        await _pause_resume(exp, rid, _resume_ns(db, rid, cfg, out_p))
        assert (out_p / rid / "checkpoints" / "cycle_00002.json").is_file()
    for bad_out, cwd_p, tid in ((Path("jump"), ws1, "t1"), (Path("jump/out"), ws1, "t1"),
                                (Path("ws1/jump"), d["sessions"], "t2"), (Path("ws1/jump/out"), d["sessions"], "t2")):
        monkeypatch.chdir(cwd_p)
        ov = {"fasta_path": ws2 / "s2.fa", "mzml_path": ws2 / "s2.mzML"} if tid == "t2" else {}
        cfg = _write_cfg((ws2 if tid == "t2" else ws1) / f"jump_{tid}.yaml", d, f"jump-{tid}", tid, **ov)
        with pytest.raises(beneath_io.BeneathPathError):
            await cli_run.cmd_start(_start_ns(db, cfg, bad_out, tid))
    assert not list((ws2 / ".msryzen" / "runs").iterdir()) and not (ws2 / "jump-t2").exists()

async def _run_rel_sr(exp: ExperimentalistStore, db: Any, rid: str, cfg: Any, out_rel: Path, exp_dir: Path,
                      *, tid: str = "t1", backend: str | None = None, use_main: bool = False) -> None:
    if use_main:
        s_a = ["--db", str(db), "start", "--config", str(cfg), "--outputs", str(out_rel), "--max-cycles", "1"]
        r_a = ["--db", str(db), "resume", rid, "--config", str(cfg), "--outputs", str(out_rel), "--max-cycles", "2"]
        assert await asyncio.to_thread(cli_run.main, [*s_a, *(("--thread", tid) if tid else ())]) == 0
        await exp.update_run_state(rid, "PAUSED", expected_state="COMPLETED")
        assert await asyncio.to_thread(cli_run.main, r_a) == 0
    else:
        assert await cli_run.cmd_start(_start_ns(db, cfg, out_rel, tid, backend=backend)) == 0
        await _pause_resume(exp, rid, _resume_ns(db, rid, cfg, out_rel, backend=backend))
    row = await exp.get_run(rid)
    assert row is not None and os.path.realpath(row["outputs_dir"]) == os.path.realpath(exp_dir)
    assert (exp_dir / "checkpoints" / "cycle_00002.json").is_file()

@pytest.mark.asyncio
async def test_cli_start_and_resume_relative_outputs_across_cwds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any) -> None:
    d = await _setup_sessions(tmp_path, monkeypatch, store)
    ws1, ws2, exp, db = d["ws1"], d["ws2"], ExperimentalistStore(store), state_db_file(tmp_path)
    _stub_cli(monkeypatch); (sub := ws1 / "sub").mkdir(); (ws1 / "jump").symlink_to(ws2)
    env_sym = _make_world(tmp_path, symlink_ws=True); sym_ws = env_sym["ws"]
    await seed_thread(store, "t-sym", env_sym["real_ws"])
    for rid, cwd_p, cfg_s, out_s, exp_dir, tid, use_main in (
        ("ext-rel-1", d["sessions"], "ws1/ext1.yaml", "ws1/rel_out", ws1 / "rel_out/ext-rel-1", "t1", False),
        ("ext-root-1", d["sessions"], "ws1/ext2.yaml", "ws1", ws1 / "ext-root-1", "t1", True),
        ("sub-rel-1", sub, "../sub1.yaml", "rel_out", sub / "rel_out/sub-rel-1", "t1", False),
        ("sub-dot-1", sub, "../sub2.yaml", ".", sub / "sub-dot-1", "t1", False),
        ("sub-up-1", sub, "../sub3.yaml", "../up_out", ws1 / "up_out/sub-up-1", "t1", False),
        ("sym-runs-1", tmp_path, "w/ws2/sym1.yaml", "w/ws2/.msryzen/runs", sym_ws / ".msryzen/runs/sym-runs-1",
         "t-sym", False),
        ("sym-rel-1", tmp_path, "w/ws2/sym2.yaml", "w/ws2/rel_out", sym_ws / "rel_out/sym-rel-1", "t-sym", True),
        ("sym-root-1", tmp_path, "w/ws2/sym3.yaml", "w/ws2", sym_ws / "sym-root-1", "t-sym", False),
    ):
        monkeypatch.chdir(cwd_p); _write_cfg(cwd_p / cfg_s, env_sym if tid == "t-sym" else d, rid, tid)
        db_arg = Path(os.path.relpath(db, cwd_p)) if use_main else db
        await _run_rel_sr(exp, db_arg, rid, Path(cfg_s), Path(out_s), exp_dir, tid=tid, use_main=use_main)
    monkeypatch.chdir(tmp_path); be_cfg = _write_cfg(sym_ws / "sym_be.yaml", env_sym, "sym-be-1", "t-sym")
    with _rpc_ctx(exp, asyncio.get_running_loop()) as url:
        await _run_rel_sr(exp, db, "sym-be-1", Path("w/ws2/sym_be.yaml"), Path("w/ws2/.msryzen/runs"),
                          sym_ws / ".msryzen/runs/sym-be-1", tid="t-sym", backend=url)
        monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "empty_state"))
        with pytest.raises(beneath_io.BeneathPathError):
            await cli_run.cmd_start(_start_ns(None, be_cfg, Path("w/ws2/.msryzen/runs"), "t-sym", backend=url))
    monkeypatch.chdir(d["sessions"])
    with pytest.raises(beneath_io.BeneathPathError):
        await cli_run.cmd_start(_start_ns(db, ws1 / "ext1.yaml", Path("ws1/jump/.msryzen/runs"), "t1"))
    monkeypatch.chdir(sub)
    bad_cfg = _write_cfg(sub / "bad_rel.yaml", d, "bad-sub", "t1", fasta_path="../../host_victim/hv.fa")
    for out_bad, cfg_bad in ((Path("rel_out"), bad_cfg), ("", ws1 / "ext1.yaml")):
        with pytest.raises(_BAD_CFG_ERRS):
            await cli_run.cmd_start(_start_ns(db, cfg_bad, out_bad, "t1"))
    assert not (ws2 / ".msryzen" / "runs" / "ext-rel-1").exists()
