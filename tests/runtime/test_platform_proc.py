"""platform_layer.proc, POSIX side: the same behaviour the service has today.

Each "equivalence" test runs the existing code (runner._kill_group_async — kept
here verbatim since the runner now goes through proc —
kernel_host.kill_process_tree, the runner's prlimit/setrlimit choice) and the
platform layer against the same real process and compares what the process
saw. Every test first proves its precondition (the grandchild exists, the
output is there) before judging the outcome. On Windows these are skipped one
by one (tests/_platform_skips.py, PROC_POSIX); the Windows half is
test_platform_proc_windows.py.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import signal
import sys
import textwrap
import time
from contextlib import suppress
from pathlib import Path

import pytest

from topdown_agent.platform_layer import proc
from topdown_agent.platform_layer.proc import Kind, SpawnFailed, spawn
from topdown_agent.service.limits import ResourceLimits, build_prlimit_prefix

ENV = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8"}

# A process that records the signals it gets, ignores SIGTERM, and starts a
# grandchild that writes its pid, so a test can tell whether the tree is gone.
_TREE = textwrap.dedent("""
    import os, signal, subprocess, sys, time
    from pathlib import Path
    out = Path(sys.argv[1])
    def on_term(signum, frame):
        with open(out / "signals", "a") as fh:
            fh.write("TERM\\n")
        if sys.argv[2] == "obey":
            sys.exit(0)
    signal.signal(signal.SIGTERM, on_term)
    g = subprocess.Popen([sys.executable, "-c",
        "import os,time,pathlib,sys; pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(600)",
        str(out / "grandchild")])
    print("ready", flush=True)
    while True:
        time.sleep(0.05)
""")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # a zombie still answers kill(0); it is gone for our purpose
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().split(")")[-1].split()[0] != "Z"
    except OSError:
        return False


async def _grandchild(out: Path) -> int:
    for _ in range(400):
        f = out / "grandchild"
        if f.exists() and f.read_text():
            pid = int(f.read_text())
            assert _alive(pid)                # precondition: the tree really exists
            return pid
        await asyncio.sleep(0.05)
    raise AssertionError("grandchild never started")


async def _gone(pid: int, within: float = 15.0) -> bool:
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        if not _alive(pid):
            return True
        await asyncio.sleep(0.05)
    return False


async def _start_tree(kind: Kind, tmp_path: Path, mode: str = "ignore", **kw):
    h = await spawn(kind, [sys.executable, "-c", _TREE, str(tmp_path), mode],
                    env=ENV, cwd=tmp_path, **kw)
    assert (await h.stdout.readline()).strip() == b"ready"
    return h, await _grandchild(tmp_path)


# ── spawning: argv, environment, session ────────────────────────────────────


class _Captured(Exception):
    pass


@pytest.fixture
def captured(monkeypatch):
    seen: dict = {}

    async def fake_exec(*argv, **kwargs):
        seen["argv"], seen["kwargs"] = list(argv), kwargs
        raise _Captured

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    return seen


LIMITS = ResourceLimits(cpu_seconds=30, fsize_bytes=1 << 30, rss_bytes=1 << 40)


def _tool_argv(argv):
    """What a TASK hands the supervisor after ``--``: the tool chain."""
    assert argv[1] == "-I" and argv[2].endswith("supervisor.py")
    return argv[argv.index("--") + 1:]


@pytest.mark.parametrize("kind", [Kind.SESSION, Kind.SHARED])
async def test_limits_become_the_runners_prlimit_prefix(captured, kind, tmp_path):
    with pytest.raises(_Captured):
        await spawn(kind, ["/bin/true", "x"], env={"A": "1"}, cwd=tmp_path, limits=LIMITS)
    assert captured["argv"] == build_prlimit_prefix(LIMITS) + ["/bin/true", "x"]
    kw = captured["kwargs"]
    assert kw["start_new_session"] is True and kw["preexec_fn"] is None
    assert kw["env"] == {"A": "1"} and kw["cwd"] == str(tmp_path)


async def test_a_task_hands_the_supervisor_the_prlimit_chain(captured, tmp_path):
    with pytest.raises(_Captured):
        await spawn(Kind.TASK, ["/bin/true", "x"], env={"A": "1"}, cwd=tmp_path, limits=LIMITS)
    assert _tool_argv(captured["argv"]) == build_prlimit_prefix(LIMITS) + ["/bin/true", "x"]
    assert "--rlimit" not in captured["argv"]          # prlimit does it, on the tool
    kw = captured["kwargs"]
    assert kw["start_new_session"] is True and "preexec_fn" not in kw   # nothing on the supervisor
    assert kw["env"] == {} and kw["cwd"] == str(tmp_path)   # the tool's env goes by file


async def test_without_prlimit_a_task_falls_back_to_setrlimit_and_a_session_to_nothing(
        captured, monkeypatch, tmp_path):
    import topdown_agent.service.limits as limits_mod
    monkeypatch.setattr(limits_mod, "prlimit_available", lambda: False)
    with pytest.raises(_Captured):
        await spawn(Kind.TASK, ["/bin/true"], env={}, cwd=tmp_path, limits=LIMITS)
    # the limits go to the supervisor as arguments, to apply in the tool's child only
    assert _tool_argv(captured["argv"]) == ["/bin/true"]
    assert "preexec_fn" not in captured["kwargs"]
    assert captured["argv"][captured["argv"].index("--rlimit") + 1] == "core=0"
    assert any(a.startswith("cpu=30:") for a in captured["argv"])
    assert any(a == f"fsize={1 << 30}" for a in captured["argv"])
    with pytest.raises(_Captured):
        await spawn(Kind.SESSION, ["/bin/true"], env={}, cwd=tmp_path, limits=LIMITS)
    assert captured["argv"] == ["/bin/true"] and captured["kwargs"]["preexec_fn"] is None


async def test_no_limits_no_prefix(captured, tmp_path):
    with pytest.raises(_Captured):
        await spawn(Kind.TASK, ["/bin/true"], env={}, cwd=tmp_path)
    assert _tool_argv(captured["argv"]) == ["/bin/true"]


async def test_environment_is_exactly_what_was_given(tmp_path):
    h = await spawn(Kind.TASK, ["/usr/bin/env"], env={"ONLY": "this 值"}, cwd=tmp_path)
    out = await h.stdout.read()
    assert (await h.wait()).reason == proc.EXITED
    assert out.decode().splitlines() == ["ONLY=this 值"]


async def test_normal_exit_matches_running_it_directly(tmp_path):
    import subprocess
    argv = [sys.executable, "-c", "import sys; print('a\\nb'); sys.stderr.write('e'); sys.exit(3)"]
    direct = subprocess.run(argv, capture_output=True, env=ENV, cwd=tmp_path)
    h = await spawn(Kind.TASK, argv, env=ENV, cwd=tmp_path)
    out, err = await h.stdout.read(), await h.stderr.read()
    o = await h.wait()
    assert (o.reason, o.exit_code, out, err) == ("exited", direct.returncode, direct.stdout, direct.stderr)


async def test_spawn_failed(tmp_path):
    with pytest.raises(SpawnFailed) as exc:
        await spawn(Kind.TASK, [str(tmp_path / "no-such-program")], env=ENV, cwd=tmp_path)
    assert exc.value.outcome.reason == proc.SPAWN_FAILED
    assert "no-such-program" in exc.value.outcome.error


async def test_a_service_takes_no_limits(tmp_path):
    with pytest.raises(ValueError):
        await spawn(Kind.SERVICE, ["/bin/true"], env=ENV, cwd=tmp_path, limits=LIMITS)


# ── ending the tree: equivalent to the runner and to the kernel ─────────────


async def _existing_runner_kill(h, grace):
    """The runner's `_kill_group_async` as it was at master e2062a8b, verbatim
    (the runner now calls `proc` instead, desk-S2B1): the reference stays."""
    process = h._proc
    if process.returncode is not None:
        return
    if process.stdin is not None:
        with suppress(Exception):
            process.stdin.close()
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        await asyncio.wait_for(process.wait(), timeout=grace)
        return
    except asyncio.TimeoutError:
        pass
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    with suppress(asyncio.TimeoutError):
        await asyncio.wait_for(process.wait(), timeout=5)


async def _existing_kernel_kill(h, grace):
    from topdown_agent.service.kernel_host import kill_process_tree
    await kill_process_tree(h._proc)


async def _observe_end(kind, tmp_path, mode, end):
    """(signals the child saw, grandchild gone, seconds it took)."""
    h, gpid = await _start_tree(kind, tmp_path, mode, kill_grace_seconds=1.0)
    t0 = time.monotonic()
    await end(h)
    took = time.monotonic() - t0
    await h.wait()
    sig = (tmp_path / "signals").read_text() if (tmp_path / "signals").exists() else ""
    return sig, await _gone(gpid, 5), took


@pytest.mark.parametrize("mode", ["ignore", "obey"])
async def test_task_stop_equals_runner_kill(tmp_path, mode):
    a, b = tmp_path / "existing", tmp_path / "layer"
    a.mkdir(), b.mkdir()
    existing = await _observe_end(Kind.TASK, a, mode, lambda h: _existing_runner_kill(h, 1.0))
    layer = await _observe_end(Kind.TASK, b, mode, lambda h: h.stop())
    assert existing[:2] == layer[:2] == ("TERM\n", True)
    if mode == "ignore":   # SIGKILL only after the grace, in both
        assert existing[2] >= 1.0 and layer[2] >= 1.0
    else:
        assert existing[2] < 1.0 and layer[2] < 1.0


@pytest.mark.parametrize("kind", [Kind.SESSION, Kind.SHARED])
async def test_session_stop_equals_kernel_kill(tmp_path, kind):
    a, b = tmp_path / "existing", tmp_path / "layer"
    a.mkdir(), b.mkdir()
    existing = await _observe_end(kind, a, "ignore", lambda h: _existing_kernel_kill(h, 0))
    layer = await _observe_end(kind, b, "ignore", lambda h: h.stop())
    assert existing[:2] == layer[:2] == ("", True)       # SIGKILL at once, no TERM
    assert existing[2] < 1.0 and layer[2] < 1.0


async def test_stop_reports_cancelled(tmp_path):
    h, gpid = await _start_tree(Kind.TASK, tmp_path, "obey")
    o = await h.stop()
    assert o.reason == proc.CANCELLED and await _gone(gpid)


# ── limits ──────────────────────────────────────────────────────────────────


async def test_wall_limit_ends_the_tree(tmp_path):
    h, gpid = await _start_tree(Kind.TASK, tmp_path, "obey",
                                limits=ResourceLimits(wall_seconds=1))
    o = await h.wait()
    assert (o.reason, o.limit) == ("limit:WALL", "WALL")
    assert 1.0 <= o.wall_seconds < 5
    assert await _gone(gpid)


async def test_memory_is_the_runners_tree_rss_watchdog(tmp_path, monkeypatch):
    import threading
    import topdown_agent.service.limits as limits_mod
    calls: list[int] = []
    armed = threading.Event()

    def fake_tree_rss(pid):
        # over the limit only once the test has seen the whole tree alive and set `armed`: a
        # watchdog that trips earlier (the grandchild file exists a moment before the test looks)
        # would kill the tree under the precondition check
        if not armed.is_set():
            return 0
        calls.append(pid)
        return 8 << 30

    monkeypatch.setattr(limits_mod, "tree_rss_bytes", fake_tree_rss)
    h, gpid = await _start_tree(Kind.TASK, tmp_path, "obey",
                                limits=ResourceLimits(rss_bytes=1 << 30), rss_poll_seconds=0.2)
    try:
        armed.set()                              # the tree exists and was checked: now let it trip
        o = await asyncio.wait_for(h.wait(), 30)  # a watchdog that never trips is red, not a hang
    finally:
        with suppress(Exception):
            await asyncio.wait_for(h.stop(), 20)     # idempotent; reaps the tree if it never tripped
    assert (o.reason, o.peak_memory_bytes, o.memory_measure) == ("limit:MEM", 8 << 30, "rss_tree")
    assert calls and calls[0] == h.pid           # measured the whole tree from the root
    assert await _gone(gpid)


async def test_real_rss_under_the_limit_does_not_trip(tmp_path):
    h, gpid = await _start_tree(Kind.TASK, tmp_path, "obey",
                                limits=ResourceLimits(rss_bytes=1 << 40, wall_seconds=2),
                                rss_poll_seconds=0.2)
    o = await h.wait()
    assert o.reason == "limit:WALL" and o.peak_memory_bytes and o.peak_memory_bytes > 0


@pytest.mark.skipif(not shutil.which("prlimit"), reason="needs prlimit(1)")
async def test_cpu_limit_reads_as_limit_cpu(tmp_path):
    h = await spawn(Kind.TASK, [sys.executable, "-c", "while True: pass"], env=ENV, cwd=tmp_path,
                    limits=ResourceLimits(cpu_seconds=1))
    o = await asyncio.wait_for(h.wait(), 30)
    assert (o.reason, o.exit_code) == ("limit:CPU", -signal.SIGXCPU)


@pytest.mark.skipif(not shutil.which("prlimit"), reason="needs prlimit(1)")
async def test_file_size_limit_reads_as_limit_fsize(tmp_path):
    h = await spawn(Kind.TASK, ["/bin/sh", "-c", "exec head -c 4194304 /dev/zero > big"],
                    env=ENV, cwd=tmp_path, limits=ResourceLimits(fsize_bytes=1 << 20))
    o = await asyncio.wait_for(h.wait(), 30)
    assert (o.reason, o.exit_code) == ("limit:FSIZE", -signal.SIGXFSZ)
    assert (tmp_path / "big").stat().st_size == 1 << 20


# ── business stdin is not a control channel ─────────────────────────────────

_ECHO = textwrap.dedent("""
    import sys
    for line in sys.stdin:
        print("echo:" + line.strip(), flush=True)
    print("bye", flush=True)
""")


async def test_session_talks_many_rounds_and_stdin_eof_is_not_cancel(tmp_path):
    h = await spawn(Kind.SESSION, [sys.executable, "-c", _ECHO], env=ENV, cwd=tmp_path,
                    stdin=proc.PIPE)
    for i in range(5):
        h.stdin.write(f"{i}\n".encode())
        await h.stdin.drain()
        assert await h.stdout.readline() == f"echo:{i}\n".encode()
    h.stdin.close()
    assert await h.stdout.readline() == b"bye\n"
    o = await h.wait()
    assert (o.reason, o.exit_code) == ("exited", 0)
