"""PROC-UVLOOP: under uvloop (the loop of ``langgraph dev``) a supervised start must neither
fail with EBADF nor abort the process, and the callers of ``run_sync`` (on threads) work.

Root cause (EBADF-INV): ``loop.connect_read_pipe(file)`` under uvloop closes the descriptor in
libuv and then closes the file object again — a second ``close`` of a number that another
thread may already have reused. The stress runs in a child process (a libuv abort must not take
pytest with it). Card: /share/jubao/c2-logs/exec/phase2/proc-uvloop/CARD.md.
"""
from __future__ import annotations

import ast
import asyncio
import errno
import json
import os
import pathlib
import subprocess
import sys

import pytest

from topdown_agent.platform_layer import proc
from topdown_agent.service.execution import launch

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux supervisor")
REPO = pathlib.Path(__file__).resolve().parents[2]
CHILD = pathlib.Path(__file__).with_name("uvloop_stress_child.py")


def _run_child(seconds: int) -> tuple[int, dict, str]:
    pytest.importorskip("uvloop")
    env = {k: v for k, v in os.environ.items() if k != "STUDIO_STATE_DIR"}
    env["REPO_ROOT"] = str(REPO)
    cp = subprocess.run([sys.executable, str(CHILD), str(seconds)], env=env, capture_output=True,
                        text=True, timeout=seconds + 90)
    lines = [ln for ln in cp.stdout.splitlines() if ln.startswith("{")]
    return cp.returncode, (json.loads(lines[-1]) if lines else {}), cp.stderr[-600:]


@pytest.fixture(scope="module")
def child():
    return _run_child(20)


def test_uvloop_concurrent_spawn_and_cancel_has_no_ebadf_and_no_abort(child):
    rc, out, err = child
    stats = out.get("stats", {})
    assert rc == 0, f"child ended with {rc} (134 = SIGABRT): {err}"
    assert stats.get("EBADF", 0) == 0, (stats, out.get("errors"))
    assert not [k for k in stats if k.startswith("spawn_error")], (stats, out.get("errors"))
    assert stats.get("spawn_ok", 0) > 50 and stats.get("spawn_cancelled", 0) > 50, stats
    assert out["fd_after"] - out["fd_before"] <= 20, out      # nothing leaks, a failed fork least of all


def test_run_sync_callers_work_on_threads_under_uvloop(child):
    rc, out, err = child
    stats = out.get("stats", {})
    assert rc == 0, f"child ended with {rc}: {err}"
    for name in ("doctor", "hookkit", "toppic", "wine_prefix"):
        assert stats.get(name + "_ok", 0) > 5, (name, stats, out.get("errors"))
        assert stats.get(name + "_FAIL", 0) == 0, (name, out.get("errors"))


def test_every_run_sync_caller_is_covered():
    """A new ``run_sync`` caller must be added to the stress child (it runs on a thread under uvloop)."""
    callers = set()
    for path in (REPO / "topdown_agent").rglob("*.py"):
        if path == REPO / "topdown_agent/platform_layer/proc.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr == "run_sync":
                callers.add(str(path.relative_to(REPO)))
    assert callers == {"topdown_agent/tools_doctor.py", "topdown_agent/service/hookkit.py",
                       "topdown_agent/runtime/experimentalist/stages/execute.py",
                       "topdown_agent/wine_prefix.py"}


async def test_status_pipe_is_closed_once_and_feeds_the_reader():
    loop = asyncio.get_running_loop()
    r, w = os.pipe()
    reader = asyncio.StreamReader()
    pipe = proc._StatusPipe(loop, r, reader)
    os.write(w, b'{"a":1}\n')
    assert await asyncio.wait_for(reader.readline(), 5) == b'{"a":1}\n'
    os.close(w)
    assert await asyncio.wait_for(reader.readline(), 5) == b""
    pipe.close()                                   # a second close is a no-op, not a stray close
    pipe.close()
    with pytest.raises(OSError):
        os.fstat(r)                                # closed exactly once and not reopened


async def test_invalid_pass_fd_is_a_not_started_ebadf(monkeypatch):
    real = proc._prepare_supervisor_files

    async def broken(env):
        env_file, ctl_r, ctl_w, st_r, st_w = await real(env)
        os.close(st_w)                             # what a stray close elsewhere leaves behind
        return env_file, ctl_r, ctl_w, st_r, st_w

    monkeypatch.setattr(proc, "_prepare_supervisor_files", broken)
    with pytest.raises(proc.SpawnFailed) as caught:
        await proc.spawn(proc.Kind.TASK, ["/bin/true"], env={"PATH": "/bin"}, cwd="/tmp")
    assert proc.not_started_ebadf(caught.value)


def test_not_started_ebadf_judgement_table():
    plain = OSError(errno.EBADF, "bad")
    marked = OSError(errno.EBADF, "bad")
    marked.not_started = True
    other = OSError(errno.ENOENT, "gone")
    other.not_started = True
    out = proc.Outcome(reason=proc.SPAWN_FAILED, exit_code=None, wall_seconds=0.0, error="x")
    spawn_failed = proc.SpawnFailed(out, not_started=True)
    spawn_failed.__cause__ = OSError(errno.EBADF, "bad")
    after_start = proc.SpawnFailed(out)            # launcher_lost etc.: a process existed
    after_start.__cause__ = OSError(errno.EBADF, "bad")
    assert [proc.not_started_ebadf(e) for e in (plain, marked, other, spawn_failed, after_start)] == \
        [False, True, False, True, False]


@pytest.mark.parametrize("failures,expect_calls,expect_raise", [
    ([("ebadf_not_started",)], 2, False),
    ([("ebadf_not_started",), ("ebadf_not_started",)], 2, True),
    ([("ebadf_started",)], 1, True),
    ([("enoent",)], 1, True),
])
async def test_runner_retries_only_a_not_started_ebadf_once(monkeypatch, failures, expect_calls, expect_raise):
    calls = []

    def make(kind):
        exc = OSError(errno.ENOENT if kind == "enoent" else errno.EBADF, "x")
        if kind == "ebadf_not_started":
            exc.not_started = True
        return exc

    async def fake_spawn(*a, **kw):
        calls.append(1)
        if len(calls) <= len(failures):
            raise make(failures[len(calls) - 1][0])
        return "handle"

    monkeypatch.setattr(proc, "spawn", fake_spawn)
    if expect_raise:
        with pytest.raises(OSError):
            await launch._spawn_retrying(proc.Kind.TASK, ["x"])
    else:
        assert await launch._spawn_retrying(proc.Kind.TASK, ["x"]) == "handle"
    assert len(calls) == expect_calls


@pytest.mark.timeout(60)
async def test_run_sync_on_the_loop_thread_does_not_wait_for_a_suspended_spawn(monkeypatch):
    """CX-R: a coroutine suspended in its spawn while the same loop thread calls ``run_sync``
    (which joins a thread of its own) must not deadlock; a process-wide spawn lock did."""
    real = asyncio.create_subprocess_exec
    inside = asyncio.Event()

    async def slow(*a, **kw):
        inside.set()
        await asyncio.sleep(3)
        return await real(*a, **kw)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", slow)
    suspended = asyncio.ensure_future(proc.spawn(proc.Kind.TASK, ["/bin/true"], env={"PATH": "/bin"}, cwd="/tmp"))
    await asyncio.wait_for(inside.wait(), 5)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", real)
    outcome, out, _ = proc.run_sync(["/bin/sh", "-c", "echo hi"], env={"PATH": "/bin"}, cwd="/tmp")
    assert outcome.exit_code == 0 and out == b"hi\n"
    suspended.cancel()
    await asyncio.gather(suspended, return_exceptions=True)


async def test_run_sync_from_a_thread_spawns_on_the_main_loop_and_calls_on_line_in_the_thread(monkeypatch):
    import threading
    main_thread = threading.get_ident()
    seen = {"spawn": [], "line": []}
    real_spawn = proc.spawn

    async def spying(*a, **kw):
        seen["spawn"].append(threading.get_ident())
        return await real_spawn(*a, **kw)

    monkeypatch.setattr(proc, "spawn", spying)
    proc.register_main_loop(asyncio.get_running_loop())
    try:
        def work():
            got = []
            outcome, out, _ = proc.run_sync(
                ["/bin/sh", "-c", "echo a; echo b"], env={"PATH": "/bin"}, cwd="/tmp",
                on_line=lambda ln: (got.append(ln), seen["line"].append(threading.get_ident())))
            return threading.get_ident(), outcome, out, got

        worker, outcome, out, got = await asyncio.to_thread(work)
    finally:
        proc.unregister_main_loop(asyncio.get_running_loop())
    assert outcome.exit_code == 0 and out == b"a\nb\n" and got == [b"a\n", b"b\n"]
    assert seen["spawn"] == [main_thread]                  # the main loop forked
    assert set(seen["line"]) == {worker} and worker != main_thread     # on_line stayed on the caller


async def test_run_sync_on_line_that_raises_ends_the_process_on_the_main_loop():
    import time
    proc.register_main_loop(asyncio.get_running_loop())
    try:
        def boom(_line):
            raise ValueError("on_line failed")

        def work():
            t0 = time.monotonic()
            with pytest.raises(ValueError):
                proc.run_sync(["/bin/sh", "-c", "echo a; sleep 60"], env={"PATH": "/bin"}, cwd="/tmp", on_line=boom)
            return time.monotonic() - t0

        assert await asyncio.wait_for(asyncio.to_thread(work), 40) < 30
    finally:
        proc.unregister_main_loop(asyncio.get_running_loop())


def test_main_loop_that_ends_during_a_run_gives_a_cancelled_outcome_not_a_hang():
    import threading
    import time
    loop = asyncio.new_event_loop()
    ready = threading.Event()
    t = threading.Thread(target=lambda: (loop.call_soon(ready.set), loop.run_forever()), daemon=True)
    t.start()
    ready.wait(5)
    proc.register_main_loop(loop)
    box = {}
    try:
        w = threading.Thread(target=lambda: box.update(r=proc.run_sync(
            ["/bin/sh", "-c", "sleep 60"], env={"PATH": "/bin"}, cwd="/tmp")))
        w.start()
        time.sleep(1.5)
        loop.call_soon_threadsafe(lambda: [x.cancel() for x in asyncio.all_tasks(loop)])
        w.join(30)
        assert not w.is_alive(), "run_sync hung when the main loop ended"
        assert box["r"][0].reason == proc.CANCELLED, box
    finally:
        proc.unregister_main_loop(loop)
        loop.call_soon_threadsafe(loop.stop)
        t.join(10)
        loop.close()


async def test_create_failure_after_the_fork_started_is_not_a_not_started_ebadf(monkeypatch):
    async def failing(*a, **kw):
        raise OSError(errno.EBADF, "stdio connect failed after the fork")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", failing)
    with pytest.raises(proc.SpawnFailed) as caught:
        await proc.spawn(proc.Kind.TASK, ["/bin/true"], env={"PATH": "/bin"}, cwd="/tmp")
    assert not proc.not_started_ebadf(caught.value)     # a process may exist: no second start
