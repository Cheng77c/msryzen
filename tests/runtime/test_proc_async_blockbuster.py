"""PROC-ASYNC: Proc.start / stop on the Linux supervisor must not touch the disk on the event
loop, and a cancel at any point of start() must leave no tool, env file or fd behind.

langgraph dev installs blockbuster, which turns os.unlink / mkstemp / open / blocking os.write
on the loop into BlockingError. Cancels here are real (task.cancel() while start() is parked at
the await); nothing raises CancelledError by itself. Only this test's private tmp dir and this
process's fds are inspected. Card: /share/jubao/c2-logs/exec/phase2/proc-async/CARD.md.
"""
from __future__ import annotations

import asyncio
import os
import signal
import sys
import tempfile
import threading
import time
import uuid
from contextlib import suppress

import psutil
import pytest

from topdown_agent.platform_layer import proc
from topdown_agent.platform_layer.proc import Kind, spawn
from topdown_agent.service.limits import ResourceLimits

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux supervisor")
ENV = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8"}


def _tool(mark: str, secs: int = 30) -> list[str]:
    return [sys.executable, "-c", f"import time;time.sleep({secs})", mark]


def _marked(mark: str) -> list[int]:
    out = []
    for p in psutil.process_iter(["cmdline"]):
        with suppress(psutil.Error):
            if mark in (p.info["cmdline"] or []):
                out.append(p.pid)
    return out


def _nfds() -> int:
    return len(os.listdir("/proc/self/fd"))


def _files(d) -> list[str]:
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


@pytest.fixture
def mark():
    m = "pa-" + uuid.uuid4().hex[:10]
    yield m
    for pid in _marked(m):                      # only processes this test started
        with suppress(psutil.Error):
            psutil.Process(pid).kill()


@pytest.fixture
def blockbuster():
    queue = pytest.importorskip("langgraph_runtime_inmem.queue")
    bb = queue._enable_blockbuster()
    try:
        yield
    finally:
        bb.deactivate()


@pytest.fixture
def private_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(proc, "_ENV_DIRS", {}, raising=False)
    return tmp_path


async def _snap(tmp) -> tuple[list[str], int]:
    return await asyncio.to_thread(lambda: (_env_leftovers(tmp), _nfds()))


def _env_leftovers(tmp) -> list[str]:
    left = []
    for d in os.listdir(tmp):
        full = os.path.join(tmp, d)
        if os.path.isdir(full) and d.startswith("supervisor-env"):
            left += [os.path.join(d, f) for f in os.listdir(full)]
        elif d.startswith("supervisor-env"):
            left.append(d)
    return sorted(left)


async def _settled(tmp, fds0, mark, secs=12.0):
    """Wait (bounded) until no marked process, no env file, and the fd count is back."""
    deadline = time.monotonic() + secs
    while True:
        procs = await asyncio.to_thread(_marked, mark)
        files, fds = await _snap(tmp)
        if not procs and not files and fds <= fds0:
            return
        if time.monotonic() > deadline:
            raise AssertionError(f"leftover: procs={procs} files={files} fds={fds}>{fds0}")
        await asyncio.sleep(0.1)


async def _cancel_at(coro, ready: "asyncio.Event | threading.Event", private_tmp, mark, *,
                     delay=0.3, release=None):
    fds0 = (await _snap(private_tmp))[1]
    task = asyncio.ensure_future(coro)
    if isinstance(ready, asyncio.Event):
        await asyncio.wait_for(ready.wait(), 10)
    else:
        await asyncio.to_thread(ready.wait, 10)
    await asyncio.sleep(delay)
    assert not task.done()
    task.cancel()
    if release is not None:
        release()
    with pytest.raises(asyncio.CancelledError):
        await task
    await _settled(private_tmp, fds0, mark)


# ── B1: stop() / watchdog under blockbuster ─────────────────────────────────────

@pytest.mark.asyncio
async def test_stop_and_wall_limit_under_blockbuster(blockbuster, private_tmp, mark):
    fds0 = (await _snap(private_tmp))[1]
    h = await spawn(Kind.TASK, _tool(mark), env=ENV, cwd=str(private_tmp))
    assert (await h.stop()).reason == "cancelled"
    await _settled(private_tmp, fds0, mark)
    h = await spawn(Kind.TASK, _tool(mark, 6), env=ENV, cwd=str(private_tmp),
                    limits=ResourceLimits(wall_seconds=1))
    t0 = time.monotonic()
    out = await h.wait()
    assert out.reason == "limit:WALL" and time.monotonic() - t0 < 4, out


@pytest.mark.asyncio
async def test_supervised_task_runs_with_blockbuster_on(blockbuster, private_tmp):
    h = await spawn(Kind.TASK, [sys.executable, "-c", "print('ok')"], env=ENV, cwd=str(private_tmp))
    out = await h.wait()
    assert out.exit_code == 0, out
    assert await asyncio.to_thread(_env_leftovers, private_tmp) == []


# ── N3: a real cancel at every point of start() ────────────────────────────────

@pytest.mark.asyncio
async def test_cancel_while_preparing(blockbuster, private_tmp, mark, monkeypatch):
    gate, started = threading.Event(), threading.Event()
    real = proc._prepare_supervisor_files_sync

    def slow(*a, **k):
        started.set()
        gate.wait(10)
        return real(*a, **k)

    monkeypatch.setattr(proc, "_prepare_supervisor_files_sync", slow)
    await _cancel_at(spawn(Kind.TASK, _tool(mark), env=ENV, cwd=str(private_tmp)),
                     started, private_tmp, mark, delay=0.1, release=gate.set)


@pytest.mark.asyncio
async def test_cancel_after_prepare_before_start(blockbuster, private_tmp, mark, monkeypatch):
    ready = asyncio.Event()

    async def parked(*a, **k):
        ready.set()
        await asyncio.sleep(60)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", parked)
    await _cancel_at(spawn(Kind.TASK, _tool(mark), env=ENV, cwd=str(private_tmp)),
                     ready, private_tmp, mark)


@pytest.mark.asyncio
async def test_status_pipe_setup_failing_leaves_nothing(blockbuster, private_tmp, mark, monkeypatch):
    """The status pipe is read through ``add_reader`` (no await, so no cancel can land there:
    PROC-UVLOOP); when that step fails, the supervisor is started already and must be ended and
    every fd closed."""
    loop = asyncio.get_running_loop()
    real = loop.add_reader
    hit = []

    def failing(fd, cb, *a):
        if cb.__qualname__.startswith("_StatusPipe"):
            hit.append(fd)
            raise OSError("add_reader failed")
        return real(fd, cb, *a)

    monkeypatch.setattr(loop, "add_reader", failing, raising=False)
    fds0 = (await _snap(private_tmp))[1]
    with pytest.raises(OSError, match="add_reader failed"):
        await spawn(Kind.TASK, _tool(mark), env=ENV, cwd=str(private_tmp))
    assert hit
    await _settled(private_tmp, fds0, mark)


@pytest.mark.asyncio
async def test_cancel_while_waiting_for_started(blockbuster, private_tmp, mark, monkeypatch):
    """The supervisor is slow to report: the handle exists, the tool maybe not yet."""
    script = proc.supervisor_command()[-1]
    code = ("import sys,time,runpy;time.sleep(1.5);s=sys.argv[1];sys.argv=sys.argv[1:];"
            "runpy.run_path(s,run_name='__main__')")
    monkeypatch.setattr(proc, "supervisor_command",
                        lambda: [sys.executable, "-I", "-c", code, script])
    await _cancel_at(spawn(Kind.TASK, _tool(mark), env=ENV, cwd=str(private_tmp)),
                     _ready(), private_tmp, mark, delay=0.6)


def _ready() -> asyncio.Event:
    ev = asyncio.Event()
    ev.set()
    return ev


@pytest.mark.asyncio
async def test_cancel_after_started_before_return(blockbuster, private_tmp, mark, monkeypatch):
    """The tool runs and "started" is in; the cancel lands in the env-file removal."""
    inside = threading.Event()
    real = proc._unlink

    def slow(path):
        inside.set()
        time.sleep(1.0)
        real(path)

    monkeypatch.setattr(proc, "_unlink", slow)
    await _cancel_at(spawn(Kind.TASK, _tool(mark), env=ENV, cwd=str(private_tmp)),
                     inside, private_tmp, mark, delay=0.2)


# ── N4: the default thread pool being busy must not stall start ────────────────

@pytest.mark.asyncio
async def test_start_not_queued_behind_default_pool(blockbuster, private_tmp, mark):
    gate = threading.Event()
    loop = asyncio.get_running_loop()
    busy = [loop.run_in_executor(None, gate.wait, 6) for _ in range(40)]
    await asyncio.sleep(0.2)
    try:
        t0 = time.monotonic()
        h = await asyncio.wait_for(spawn(Kind.TASK, _tool(mark, 1), env=ENV, cwd=str(private_tmp)), 4)
        took = time.monotonic() - t0
        assert took < 2.0, took
        await h.stop()
    finally:
        gate.set()
        await asyncio.gather(*busy)


# ── N2: the env file lives in a private 0700 dir; stale ones are swept ────────

@pytest.mark.asyncio
async def test_env_dir_private_and_stale_swept(private_tmp, mark):
    stale = private_tmp / "supervisor-env-d-999999999-dead"
    stale.mkdir()
    (stale / "supervisor-env-x.json").write_text("{}")
    live_other = private_tmp / f"supervisor-env-d-{os.getppid()}-live"
    live_other.mkdir()
    h = await spawn(Kind.TASK, [sys.executable, "-c", "pass"], env=ENV, cwd=str(private_tmp))
    await h.wait()
    assert not stale.exists()
    assert live_other.exists()                  # another live process's dir is not touched
    mine = [d for d in os.listdir(private_tmp) if d.startswith(f"supervisor-env-d-{os.getpid()}-")]
    assert len(mine) == 1 and (os.stat(private_tmp / mine[0]).st_mode & 0o777) == 0o700
