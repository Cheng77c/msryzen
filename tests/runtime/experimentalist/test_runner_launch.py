"""The sweep runner is a TASK of `platform_layer.proc` (desk-S2B3, design §3, §3.1).

Its liveness comes from the launcher handle of the backend that started it,
not from /proc (which Windows does not have); abort ends its whole tree through
that handle. A runner an earlier backend started is, on Windows, gone with that
backend (the job's control channel was that process); on POSIX it may have
outlived it and the pidfile + /proc still tell, as before.

The simulated-Windows tests flip `IS_WINDOWS` in agent_bridge and proc and
replace the launcher's start with a fake handle; the real launcher runs the
same sweep on winpc (tests/runtime/test_sweep_runner_windows.py).
"""
from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
import textwrap
import time
from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread, state_db_file
from topdown_agent import platform_layer
from topdown_agent.platform_layer import proc
from topdown_agent.runtime.experimentalist import agent_bridge as ab
from topdown_agent.runtime.experimentalist.agent_bridge import SweepManager
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

SWEEP_THREAD = "t-sweep"

_ON_WINDOWS = sys.platform == "win32"
NO_SUCH_PID = 2147480000   # not in /proc: what a Windows pid looks like to it
CLEAR_S = 15.0


class FakeHandle:
    """What `proc.spawn` returns, without a process."""

    kind = proc.Kind.TASK

    def __init__(self, pid: int = NO_SUCH_PID) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self.stopped = 0
        self._ended = asyncio.Event()

    def end(self, code: int = 0) -> None:
        self.returncode = code
        self._ended.set()

    async def wait(self) -> proc.Outcome:
        await self._ended.wait()
        return proc.Outcome(reason=proc.EXITED, exit_code=self.returncode, wall_seconds=0.0)

    async def stop(self) -> proc.Outcome:
        self.stopped += 1
        self.end(1)
        return proc.Outcome(reason=proc.CANCELLED, exit_code=1, wall_seconds=0.0)


@pytest.fixture(autouse=True)
def _fresh_registry(monkeypatch):
    waiters: set = set()
    monkeypatch.setattr(ab, "_RUNNERS", {})
    monkeypatch.setattr(ab, "_WAITERS", waiters)
    yield
    for w in list(waiters):   # a fake runner that never ended
        w.cancel()


@pytest.fixture
def windows(monkeypatch) -> list[tuple]:
    """Take the Windows branch; proc.spawn records and hands back a FakeHandle."""
    for mod in (platform_layer, ab):
        monkeypatch.setattr(mod, "IS_WINDOWS", True)
    launched: list[tuple] = []

    async def fake_spawn(kind, argv, **kw):
        handle = FakeHandle()
        launched.append((kind, list(argv), kw, handle))
        if "resume" in argv and "--from-bridge" in argv:
            # A real resumed runner records its queue admission before the receipt.
            (Path(kw["stdout"].name).parent / "queue.json").write_text('{"queued": true}')
        return handle

    monkeypatch.setattr(proc, "spawn", fake_spawn)
    return launched


@pytest.fixture
async def manager(tmp_path: Path, monkeypatch):
    # This process opened the state, so it holds the state directory: it is the backend.
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:9")
    db = state_db_file(tmp_path)
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    store = ExperimentalistStore(js)
    outputs = tmp_path / "out"
    outputs.mkdir()
    yield SweepManager(store=store, db_path=db, outputs_root=outputs), store, outputs
    await js.close()


def _config_yaml(outputs_dir: Path) -> str:
    spectrum = outputs_dir.parent / "input.msalign"
    fasta = outputs_dir.parent / "input.fasta"
    return (f"run_id: r\ndataset_path: {spectrum}\nfasta_path: {fasta}\n"
            "budget: {max_cpu_hours: 1, max_wall_clock_hours: 1, max_disk_gb: 1}\n")


async def _spawn(outputs_dir: Path, cmd: list[str]) -> int:
    outputs_dir.parent.mkdir(parents=True, exist_ok=True)
    (outputs_dir.parent / "input.msalign").write_text("BEGIN IONS\nEND IONS\n")
    (outputs_dir.parent / "input.fasta").write_text(">p\nACDE\n")
    return await ab._spawn_runner(
        outputs_dir=outputs_dir, config_path=outputs_dir / "config.yaml",
        config_yaml=_config_yaml(outputs_dir), log_path=outputs_dir / "runner.log", cmd=cmd,
        cwd=str(outputs_dir.parent),
    )


# ── the real thing, POSIX ────────────────────────────────────────────────────


def _gone(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return True
    return stat.rsplit(")", 1)[1].split()[0] == "Z"


_TREE = textwrap.dedent("""
    import subprocess, sys, time
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    open(sys.argv[1], "w").write(str(child.pid))
    time.sleep(120)
""")


@pytest.mark.skipif(_ON_WINDOWS, reason="POSIX process tree; winpc: test_sweep_runner_windows.py")
async def test_abort_ends_the_runners_whole_tree_within_15s(tmp_path):
    out = tmp_path / "r"
    gpid_file = tmp_path / "grandchild.pid"
    pid = await _spawn(out, [sys.executable, "-c", _TREE, str(gpid_file), "topdown_agent.cli.run"])
    try:
        deadline = time.monotonic() + 20
        while not (gpid_file.exists() and gpid_file.read_text()):
            assert time.monotonic() < deadline, "precondition: the grandchild never started"
            await asyncio.sleep(0.05)
        gpid = int(gpid_file.read_text())
        assert not _gone(pid) and not _gone(gpid)            # the tree is really there
        assert ab._runner_pid_state(out) == "alive"

        started = time.monotonic()
        assert await ab._stop_runner(out) is True
        while not (_gone(pid) and _gone(gpid)):
            assert time.monotonic() - started < CLEAR_S, "the tree outlived the abort"
            await asyncio.sleep(0.1)
        assert ab._runner_pid_state(out) == "dead"
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pid, signal.SIGKILL)


# ── resume never leaves two runners (S5) ──────────────────────────────────────


async def _paused_with_live_runner(windows, manager):
    sm, store, outputs = manager
    await store.insert_run("r", "{}", state="PAUSED", outputs_dir=str(outputs / "r"), thread_id=SWEEP_THREAD)
    await _spawn(outputs / "r", [sys.executable, "-c", "pass"])
    return sm, store, outputs, windows[0][3]


def _alive_runners(windows) -> int:
    return sum(1 for *_, h in windows if h.returncode is None)


async def test_resume_stops_a_paused_runner_that_will_not_leave_before_starting_the_next(
    windows, manager, monkeypatch,
):
    monkeypatch.setattr(ab, "RESUME_GRACE_SECONDS", 0.3)
    sm, store, outputs, old = await _paused_with_live_runner(windows, manager)
    await sm.resume("r")                      # the old runner is mid-cycle: still alive
    assert old.stopped == 1 and old.returncode is not None
    assert len(windows) == 2 and _alive_runners(windows) == 1


async def test_resume_waits_for_a_paused_runner_that_leaves_on_its_own(
    windows, manager, monkeypatch,
):
    monkeypatch.setattr(ab, "RESUME_GRACE_SECONDS", 5.0)
    sm, store, outputs, old = await _paused_with_live_runner(windows, manager)
    asyncio.get_running_loop().call_later(0.5, old.end, 0)   # reaches its cycle boundary
    await sm.resume("r")
    assert old.stopped == 0                  # nobody had to stop it
    assert len(windows) == 2 and _alive_runners(windows) == 1


async def test_resume_does_not_replace_a_runner_that_is_running_as_it_should(windows, manager):
    sm, store, outputs = manager
    await store.insert_run("r", "{}", state="RUNNING", outputs_dir=str(outputs / "r"), thread_id=SWEEP_THREAD)
    await _spawn(outputs / "r", [sys.executable, "-c", "pass"])
    with pytest.raises(ValueError, match="live runner"):
        await sm.resume("r")
    assert len(windows) == 1 and _alive_runners(windows) == 1


async def test_two_resumes_at_once_end_with_one_runner(windows, manager, monkeypatch):
    monkeypatch.setattr(ab, "RESUME_GRACE_SECONDS", 0.3)
    sm, store, outputs, old = await _paused_with_live_runner(windows, manager)
    results = await asyncio.gather(sm.resume("r"), sm.resume("r"), return_exceptions=True)
    assert _alive_runners(windows) == 1
    assert sum(isinstance(x, Exception) for x in results) == 1   # the second finds it running
