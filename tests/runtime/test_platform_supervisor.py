"""P0-3a: the Linux supervisor (platform_layer/supervisor.py), residual cleanup by identity
(platform_layer/residual.py) and the Windows-side pieces that run on Linux.

Every scenario starts real processes through the real ``proc.spawn`` chain (and, for A1, a
real separate "backend" process that is SIGKILLed); nothing about proc or the runner is
replaced. Each test proves its precondition (the tree exists) before judging the outcome and
kills whatever it started, by pid, when it ends. Card: /share/jubao/c2-logs/exec/phase1/p0-3a.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from contextlib import suppress
from pathlib import Path

import psutil
import pytest

from topdown_agent.platform_layer import proc
from topdown_agent.platform_layer.proc import Kind, spawn
from topdown_agent.service.limits import ResourceLimits

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux supervisor")

REPO = str(Path(__file__).resolve().parents[2])
ENV = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8"}
HAS_SUPERVISOR = hasattr(proc, "supervisor_command")

# leader (obeys or ignores SIGTERM) + g1 in the same group that ignores SIGTERM + g2 that
# ignores SIGTERM and leaves the group (setsid), the way wine's wineserver does. Both have
# their stdio on /dev/null: holding the tool's pipe would let the old (unsupervised) cancel
# clear the tree by accident after its grace, and hide the bug this test is for (P0-3a review B4). g1 is "the
# tree"; g2 is what the supervisor leaves alone by design (see the test for it).
_TREE = textwrap.dedent("""
    import os, signal, subprocess, sys, time
    from pathlib import Path
    out, mode = Path(sys.argv[1]), sys.argv[2]
    GC = ("import os,signal,sys,time,pathlib;signal.signal(signal.SIGTERM,signal.SIG_IGN);"
          "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()));time.sleep(600)")
    subprocess.Popen([sys.executable, "-c", GC, str(out / "g1")],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.Popen([sys.executable, "-c", GC, str(out / "g2")], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if mode == "ignore":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    else:
        signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
    print("ready", flush=True)
    while True:
        time.sleep(0.05)
""")


def _alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


async def _pids(out: Path, names=("g1", "g2")) -> list[int]:
    for _ in range(600):
        if all((out / n).exists() and (out / n).read_text() for n in names):
            pids = [int((out / n).read_text()) for n in names]
            assert all(_alive(p) for p in pids)       # precondition: the tree exists
            return pids
        await asyncio.sleep(0.05)
    raise AssertionError("the tree never started")


async def _all_gone(pids, within=15.0) -> bool:
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        if not any(_alive(p) for p in pids):
            return True
        await asyncio.sleep(0.05)
    return False


@pytest.fixture
def reaper():
    """Pids a test started: killed (by pid, never by name) when it ends."""
    pids: list[int] = []
    yield pids
    for pid in pids:
        with suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGKILL)


async def _tree(out: Path, mode: str, reaper, **kw):
    if "result_path" in inspect.signature(spawn).parameters:       # (absent before P0-3a)
        kw["result_path"] = out / "res.json"
    h = await spawn(Kind.TASK, [sys.executable, "-c", _TREE, str(out), mode],
                    env=ENV, cwd=out, **kw)
    reaper.append(h.pid)
    assert (await h.stdout.readline()).strip() == b"ready"
    pids = await _pids(out)
    reaper.extend(pids)
    return h, pids


# ── A1: the backend is SIGKILLed ──────────────────────────────────────────────

_BACKEND = textwrap.dedent("""
    import asyncio, inspect, json, os, sys
    from topdown_agent.platform_layer import proc
    TREE = sys.argv[2]
    async def main():
        out = sys.argv[1]
        kw = {}
        if "result_path" in inspect.signature(proc.spawn).parameters:
            kw["result_path"] = out + "/res.json"
        h = await proc.spawn(proc.Kind.TASK, [sys.executable, "-c", TREE, out, "ignore"],
                             env={"PATH": os.environ["PATH"]}, cwd=out, **kw)
        print(json.dumps({"pid": h.pid, "identity": getattr(h, "identity", None)}), flush=True)
        await asyncio.sleep(600)
    asyncio.run(main())
""")


async def test_a1_backend_sigkill_takes_the_tool_tree_with_it(tmp_path, reaper):
    backend = subprocess.Popen([sys.executable, "-c", _BACKEND, str(tmp_path), _TREE],
                               stdout=subprocess.PIPE, env={**os.environ, "PYTHONPATH": REPO})
    reaper.append(backend.pid)
    try:
        info = json.loads(backend.stdout.readline())
        tool = info["pid"]
        reaper.append(tool)
        g = await _pids(tmp_path)
        reaper.extend(g)
        assert _alive(tool)
        os.kill(backend.pid, signal.SIGKILL)          # the backend dies, nothing is told
        backend.wait()
        assert await _all_gone([tool, g[0]], within=10), "the tool tree outlived its backend"
        res = tmp_path / "res.json"
        for _ in range(100):
            if res.exists():
                break
            await asyncio.sleep(0.05)
        rec = json.loads(res.read_text())
        assert rec["reason"] == "parent_lost" and rec["tree_cleared"] is True
        sup = info["identity"]["supervisor_pid"]
        assert await _all_gone([sup], within=5)       # and the supervisor itself ended
    finally:
        with suppress(Exception):
            backend.stdout.close()


# ── A2: cancel ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("mode", ["obey", "ignore"])
async def test_a2_cancel_clears_the_whole_tree(tmp_path, reaper, mode):
    h, g = await _tree(tmp_path, mode, reaper, kill_grace_seconds=1.0)
    o = await h.stop()
    assert o.reason == "cancelled"
    assert await _all_gone([h.pid, g[0]], within=5), "something outlived the cancel"
    if HAS_SUPERVISOR:
        assert o.tree_cleared is True
        assert json.loads((tmp_path / "res.json").read_text())["reason"] == "cancelled"


# ── A3: limits read the same as before ──────────────────────────────────────


async def test_a3_wall_cpu_fsize_reasons(tmp_path):
    wall = await spawn(Kind.TASK, [sys.executable, "-c", "import time; time.sleep(60)"], env=ENV,
                       cwd=tmp_path, limits=ResourceLimits(wall_seconds=1))
    o = await asyncio.wait_for(wall.wait(), 30)
    assert (o.reason, o.limit) == ("limit:WALL", "WALL") and 1.0 <= o.wall_seconds < 6
    cpu = await spawn(Kind.TASK, [sys.executable, "-c", "while True: pass"], env=ENV, cwd=tmp_path,
                      limits=ResourceLimits(cpu_seconds=1))
    o = await asyncio.wait_for(cpu.wait(), 30)
    assert (o.reason, o.exit_code) == ("limit:CPU", -signal.SIGXCPU)
    fs = await spawn(Kind.TASK, ["/bin/sh", "-c", "exec head -c 4194304 /dev/zero > big"], env=ENV,
                     cwd=tmp_path, limits=ResourceLimits(fsize_bytes=1 << 20))
    o = await asyncio.wait_for(fs.wait(), 30)
    assert (o.reason, o.exit_code) == ("limit:FSIZE", -signal.SIGXFSZ)
    assert (tmp_path / "big").stat().st_size == 1 << 20


# ── A4: memory is measured on the grandchild ────────────────────────────────

_HOG = textwrap.dedent("""
    import subprocess, sys, time
    from pathlib import Path
    out = Path(sys.argv[1])
    subprocess.Popen([sys.executable, "-c",
        "import os,sys,time,pathlib; pathlib.Path(sys.argv[1]).write_text(str(os.getpid()));"
        "b=bytearray(300*1024*1024); b[::4096]=b'x'*len(b[::4096]); time.sleep(600)", str(out / "hog")])
    print("ready", flush=True)
    time.sleep(600)
""")


async def test_a4_memory_watchdog_measures_the_grandchild_and_clears_the_tree(tmp_path, reaper):
    h = await spawn(Kind.TASK, [sys.executable, "-c", _HOG, str(tmp_path)], env=ENV, cwd=tmp_path,
                    limits=ResourceLimits(rss_bytes=150 << 20), rss_poll_seconds=0.2)
    reaper.append(h.pid)
    o = await asyncio.wait_for(h.wait(), 60)
    hog = int((tmp_path / "hog").read_text())
    reaper.append(hog)
    assert o.reason == "limit:MEM" and o.peak_memory_bytes > 150 << 20   # only the grandchild is that big
    assert await _all_gone([h.pid, hog], within=5)


# ── A5: residual cleanup by identity ────────────────────────────────────────

needs_sup = pytest.mark.skipif(not HAS_SUPERVISOR, reason="needs the supervisor (identity)")


@needs_sup
async def test_a5_matching_identity_is_terminated_even_without_the_supervisor(tmp_path, reaper):
    from topdown_agent.platform_layer.residual import is_alive, terminate_residual
    h, g = await _tree(tmp_path, "ignore", reaper)
    ident = dict(h.identity)
    assert is_alive(ident)
    os.kill(ident["supervisor_pid"], signal.SIGKILL)         # the wrapper itself is SIGKILLed too
    await asyncio.sleep(0.3)
    assert _alive(h.pid) and all(_alive(p) for p in g[:1])   # orphans, still running
    out = terminate_residual(ident)
    assert await _all_gone([h.pid, g[0]], within=5), out
    assert {t["what"] for t in out["terminated"]} >= {"tool"} and not is_alive(ident)


@needs_sup
async def test_a5_live_supervisor_and_group_are_both_ended(tmp_path, reaper):
    from topdown_agent.platform_layer.residual import terminate_residual
    h, g = await _tree(tmp_path, "ignore", reaper)
    out = terminate_residual(h.identity)
    assert [t["what"] for t in out["terminated"]][0] == "supervisor"
    assert await _all_gone([h.pid, g[0], h.identity["supervisor_pid"]], within=5), out


@needs_sup
@pytest.mark.parametrize("shift", [-100.0, 100.0])
async def test_a5b_reused_pid_with_another_creation_time_is_never_terminated(tmp_path, reaper, shift):
    from topdown_agent.platform_layer.residual import is_alive, terminate_residual
    h, g = await _tree(tmp_path, "ignore", reaper)
    fake = dict(h.identity)
    fake["supervisor_ctime"] += shift
    fake["tool_ctime"] += shift
    out = terminate_residual(fake)
    await asyncio.sleep(0.5)
    assert out["terminated"] == [] and out["skipped"], out
    assert _alive(h.pid) and _alive(h.identity["supervisor_pid"]) and all(_alive(p) for p in g)
    assert not is_alive(fake)                               # nothing here is "that" process
    assert is_alive(h.identity)
    await h.stop()


@needs_sup
async def test_a5c_another_boot_touches_nothing(tmp_path, reaper):
    from topdown_agent.platform_layer.residual import is_alive, terminate_residual
    h, g = await _tree(tmp_path, "ignore", reaper)
    fake = {**h.identity, "boot_id": "00000000-0000-0000-0000-000000000000"}
    out = terminate_residual(fake)
    assert out["terminated"] == [] and out["skipped"][0]["reason"] == "boot_id_differs"
    assert not is_alive(fake) and _alive(h.pid) and all(_alive(p) for p in g)
    await h.stop()


@needs_sup
async def test_identity_uses_psutil_creation_times(tmp_path, reaper):
    h, _ = await _tree(tmp_path, "obey", reaper)
    i = h.identity
    assert i["platform"] == "linux" and i["tool_pgid"] == h.pid != i["supervisor_pid"]
    for pid_key, ct_key in (("supervisor_pid", "supervisor_ctime"), ("tool_pid", "tool_ctime")):
        assert abs(psutil.Process(i[pid_key]).create_time() - i[ct_key]) <= 0.011
    assert os.getpgid(i["supervisor_pid"]) == i["supervisor_pid"]      # two groups, two sessions
    assert os.getsid(h.pid) == h.pid != os.getsid(i["supervisor_pid"])
    await h.stop()


# ── A6: no prlimit: the limit is on the tool, not on the supervisor ─────────


@needs_sup
async def test_a6_without_prlimit_limits_go_to_the_tool_only(tmp_path, monkeypatch, reaper):
    import topdown_agent.service.limits as limits_mod
    monkeypatch.setattr(limits_mod, "prlimit_available", lambda: False)
    h = await spawn(Kind.TASK, [sys.executable, "-c", "import time; print('r', flush=True); time.sleep(60)"],
                    env=ENV, cwd=tmp_path, limits=ResourceLimits(cpu_seconds=7, fsize_bytes=1 << 30))
    reaper.append(h.pid)
    assert (await h.stdout.readline()).strip() == b"r"

    def limits_of(pid):
        return {ln.split("  ")[0]: ln for ln in Path(f"/proc/{pid}/limits").read_text().splitlines()}
    tool, sup = limits_of(h.pid), limits_of(h.identity["supervisor_pid"])
    assert "7" in tool["Max cpu time"].split()[3] and "unlimited" in sup["Max cpu time"]
    assert str(1 << 30) in tool["Max file size"] and "unlimited" in sup["Max file size"]
    await h.stop()
    cpu = await spawn(Kind.TASK, [sys.executable, "-c", "while True: pass"], env=ENV, cwd=tmp_path,
                      limits=ResourceLimits(cpu_seconds=1))
    o = await asyncio.wait_for(cpu.wait(), 30)
    assert (o.reason, o.exit_code) == ("limit:CPU", -signal.SIGXCPU)


# ── A7: PTY ───────────────────────────────────────────────────────────────────


async def test_a7_pty_output_is_complete_and_eof_is_prompt(tmp_path):
    from topdown_agent.service.execution import launch
    from topdown_agent.service.models import ToolServiceConfig
    code = ("import sys,time\nfor i in range(20000): print('line', i)\n"
            "print('END', time.time(), flush=True)\n")
    handle, reader, cleanup = await launch._spawn_step(
        [sys.executable, "-c", code], cwd=str(tmp_path), env=ENV, use_pty=True, limits=None,
        config=ToolServiceConfig())
    buf = b""
    try:
        while True:
            try:
                chunk = await asyncio.wait_for(reader.read(65536), 10)
            except OSError:
                break                                   # pty master EIO = EOF
            if not chunk:
                break
            buf += chunk
        got = time.time()
        lines = buf.decode().splitlines()
        assert lines[:2] == ["line 0", "line 1"] and lines[-2] == "line 19999"
        assert len(lines) == 20001 and lines[-1].startswith("END")
        assert got - float(lines[-1].split()[1]) < 1.0, "EOF came late"
        assert (await handle.wait()).exit_code == 0
    finally:
        cleanup()


# ── DEC-012d, items 1-3 ───────────────────────────────────────────────────────


@needs_sup
@pytest.mark.parametrize(
    "sig",
    [s for s in (signal.SIGTERM, signal.SIGINT, getattr(signal, "SIGHUP", None)) if s is not None],
)
async def test_d12d1_a_signal_to_the_supervisor_is_a_cancel_and_it_outlives_nothing(tmp_path, reaper, sig):
    h, g = await _tree(tmp_path, "ignore", reaper, kill_grace_seconds=1.5)
    sup = h.identity["supervisor_pid"]
    t0 = time.monotonic()
    os.kill(sup, sig)
    await asyncio.sleep(0.5)
    assert _alive(sup) and _alive(h.pid)                    # still waiting out the grace
    o = await asyncio.wait_for(h.wait(), 15)
    assert time.monotonic() - t0 >= 1.5 and o.reason == "cancelled"
    assert await _all_gone([h.pid, sup, g[0]], within=3)


@needs_sup
async def test_d12d2_the_supervisor_has_no_core_dumps(tmp_path, reaper):
    h, _ = await _tree(tmp_path, "obey", reaper)
    line = [x for x in Path(f"/proc/{h.identity['supervisor_pid']}/limits").read_text().splitlines()
            if x.startswith("Max core file size")][0]
    assert line.split()[4:6] == ["0", "0"]
    await h.stop()


@needs_sup
async def test_d12d3_the_interpreter_comes_from_the_launchers_discovery(monkeypatch):
    monkeypatch.setenv(proc.LAUNCHER_PYTHON_ENV, "/opt/bundled/python")
    cmd = proc.supervisor_command()
    assert cmd[0] == "/opt/bundled/python" and cmd[1] == "-I" and cmd[2].endswith("platform_layer/supervisor.py")


# ── the backstop when the supervisor does not answer ─────────────────────────


@needs_sup
async def test_backstop_kills_both_groups_when_the_supervisor_is_stuck(tmp_path, reaper, monkeypatch):
    monkeypatch.setattr(proc._SupervisedHandle, "_TERM_WAIT_S", 0.5)
    h, g = await _tree(tmp_path, "ignore", reaper, kill_grace_seconds=0.2)
    sup = h.identity["supervisor_pid"]
    os.kill(sup, signal.SIGSTOP)                            # alive but deaf
    o = await asyncio.wait_for(h.stop(), 20)
    # the backstop reaches the two groups it knows; g[1] left the group (setsid) and is the
    # documented limit of this last resort (the supervisor's subreaper sweep is what normally gets it)
    assert await _all_gone([h.pid, sup, g[0]], within=5)
    assert o.reason in ("cancelled", proc.LAUNCHER_LOST)


@needs_sup
async def test_spawn_failed_for_a_missing_program(tmp_path):
    with pytest.raises(proc.SpawnFailed) as e:
        await spawn(Kind.TASK, ["/no/such/program"], env=ENV, cwd=tmp_path)
    assert e.value.outcome.reason == proc.SPAWN_FAILED and "/no/such/program" in e.value.outcome.error


@needs_sup
async def test_group_members_left_by_an_exited_tool_are_ended(tmp_path, reaper):
    code = ("import subprocess,sys; subprocess.Popen([sys.executable,'-c','import time;time.sleep(600)'],"
            "stdout=subprocess.DEVNULL); print('bye')")
    h = await spawn(Kind.TASK, [sys.executable, "-c", code], env=ENV, cwd=tmp_path)
    reaper.append(h.pid)
    await h.stdout.read()
    o = await asyncio.wait_for(h.wait(), 15)
    assert o.reason == "exited" and len(o.detail["killed_pids"]) == 1
    reaper.extend(o.detail["killed_pids"])
    assert await _all_gone(o.detail["killed_pids"], within=3)


@needs_sup
async def test_a_descendant_that_left_the_group_is_left_alone_by_design(tmp_path, reaper):
    """wine: wineserver / services.exe / explorer.exe leave the tool's group (measured, see REPORT)
    and are shared by concurrent runs of one WINEPREFIX; ending the run must not end them."""
    h, g = await _tree(tmp_path, "obey", reaper, kill_grace_seconds=1.0)
    await h.stop()
    assert await _all_gone([h.pid, g[0]], within=5)
    assert _alive(g[1])                 # g[1] setsid-ed away: not this run's tree


@needs_sup
async def test_a_task_that_outlives_the_backend_is_not_supervised(tmp_path, reaper):
    """The AutoSearch runner (agent_bridge) is found again by a later backend: not tied to this one."""
    h = await spawn(Kind.TASK, [sys.executable, "-c", "import time; print('r', flush=True); time.sleep(60)"],
                    env=ENV, cwd=tmp_path, outlives_backend=True)
    reaper.append(h.pid)
    assert (await h.stdout.readline()).strip() == b"r"
    assert h.identity is None and type(h) is proc._PosixHandle
    assert os.getpid() == psutil.Process(h.pid).ppid()       # a plain child of this process
    await h.stop()


# ── overhead (printed by -s, asserted loosely) ──────────────────────────────


@needs_sup
async def test_overhead_of_the_supervisor_per_task(tmp_path, capsys):
    async def one() -> float:
        t0 = time.monotonic()
        h = await spawn(Kind.TASK, ["/bin/true"], env=ENV, cwd=tmp_path)
        await h.stdout.read()
        await h.wait()
        return time.monotonic() - t0
    await one()
    times = sorted([await one() for _ in range(15)])
    with capsys.disabled():
        print(f"\nOVERHEAD per task (spawn+wait of /bin/true): median {times[7]*1000:.0f} ms, "
              f"max {times[-1]*1000:.0f} ms")
    assert times[7] < 1.0


# ── Windows pieces that can be checked on Linux (A8, mocks) ────────────────


def test_a8_winlaunch_result_file_is_fsynced(monkeypatch, tmp_path):
    from topdown_agent.platform_layer import winlaunch
    synced = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(fd), real(fd))[1])
    winlaunch._write_json_file(str(tmp_path / "r.json"), {"reason": "exited"})
    assert synced and json.loads((tmp_path / "r.json").read_text()) == {"reason": "exited"}


async def test_a8_runner_makes_the_run_dir_and_names_the_result_by_run_id(tmp_path):
    from topdown_agent.service.execution import launch
    p = await launch._step_result_path(tmp_path / "node", "run-abc", 2)
    assert p == tmp_path / "node" / ".run" / "proc-run-abc-2.json" and p.parent.is_dir()


# ── review fixes (REVIEW.md B1-B3, non-blocking 1 and 2) ─────────────────────


@needs_sup
async def test_b1_backend_with_high_fd_numbers(tmp_path):
    import resource
    if resource.getrlimit(resource.RLIMIT_NOFILE)[0] < 4096:
        pytest.skip("needs RLIMIT_NOFILE >= 4096")
    held = [os.open(os.devnull, os.O_RDONLY) for _ in range(1100)]       # pipes now get fd >= 1100
    try:
        h = await spawn(Kind.TASK, ["/bin/sh", "-c", "sleep 0.5; echo tool-done"], env=ENV, cwd=tmp_path)
        out = await h.stdout.read()
        o = await asyncio.wait_for(h.wait(), 15)
        assert max(held) >= 1024 and out.strip() == b"tool-done"
        assert (o.reason, o.exit_code) == ("exited", 0), o
    finally:
        for fd in held:
            os.close(fd)


_ESCAPEE_HOLDS_STDOUT = textwrap.dedent("""
    import subprocess, sys, time
    # a daemonised helper (wineserver-like) that keeps our stdout/stderr open
    e = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(%(hold)s)"], start_new_session=True)
    open(%(pidfile)r, "w").write(str(e.pid))
    print("done", flush=True)
    time.sleep(%(tail)s)
""")


@needs_sup
async def test_b3_wait_does_not_depend_on_a_descendant_closing_stdout(tmp_path, reaper):
    code = _ESCAPEE_HOLDS_STDOUT % {"hold": 8, "tail": 0.3, "pidfile": str(tmp_path / "escapee.pid")}
    h = await spawn(Kind.TASK, [sys.executable, "-c", code], env=ENV, cwd=tmp_path)
    reaper.append(h.pid)
    try:
        assert (await h.stdout.readline()).strip() == b"done"
        t0 = time.monotonic()
        o = await asyncio.wait_for(h.wait(), 3)          # the escapee lives 8 s; wait() must not
        assert o.reason == "exited" and time.monotonic() - t0 < 2
    finally:
        h.release_pipes()      # the escapee still holds them: close the transport before the loop does
    reaper.append(int((tmp_path / "escapee.pid").read_text()))


@needs_sup
async def test_b3_cancel_takes_effect_while_a_descendant_holds_stdout(tmp_path, reaper):
    code = _ESCAPEE_HOLDS_STDOUT % {"hold": 20, "tail": 600, "pidfile": str(tmp_path / "escapee.pid")}
    h = await spawn(Kind.TASK, [sys.executable, "-c", code], env=ENV, cwd=tmp_path, kill_grace_seconds=0.5)
    reaper.append(h.pid)
    try:
        assert (await h.stdout.readline()).strip() == b"done"
        t0 = time.monotonic()
        o = await asyncio.wait_for(h.stop(), 5)
        assert o.reason == "cancelled" and time.monotonic() - t0 < 2.0
    finally:
        h.release_pipes()      # the escapee still holds them: close the transport before the loop does
    reaper.append(int((tmp_path / "escapee.pid").read_text()))


@needs_sup
async def test_exit_code_is_passed_through_like_winlaunch(tmp_path):
    h = await spawn(Kind.TASK, ["/bin/sh", "-c", "exit 7"], env=ENV, cwd=tmp_path)
    await h.stdout.read()
    await h.stderr.read()
    o = await asyncio.wait_for(h.wait(), 15)
    assert (o.exit_code, h.returncode) == (7, 7)
    h = await spawn(Kind.TASK, [sys.executable, "-c", "import os,signal; os.kill(os.getpid(), signal.SIGKILL)"],
                    env=ENV, cwd=tmp_path)
    await h.stdout.read()
    await h.stderr.read()
    o = await asyncio.wait_for(h.wait(), 15)
    assert (o.exit_code, h.returncode) == (-9, -9)            # as before the supervisor existed


@needs_sup
async def test_environment_bytes_that_are_not_utf8_pass_through(tmp_path):
    bad = os.fsdecode(b"a\xffb")
    h = await spawn(Kind.TASK, [sys.executable, "-c", "import os,sys; sys.stdout.buffer.write(os.environb[b'BAD'])"],
                    env={**ENV, "BAD": bad}, cwd=tmp_path)
    out = await h.stdout.read()
    assert out == b"a\xffb" and (await h.wait()).exit_code == 0


# ── B2: pid namespace and stricter residual matching ─────────────────────────

_STRANGE_GROUP = textwrap.dedent("""
    import os, sys, time
    out = sys.argv[1]
    pid = os.fork()
    if pid == 0:                       # L: a session/group leader that exits, leaving D
        os.setsid()
        d = os.fork()
        if d == 0:
            open(out, "w").write(str(os.getpid()))
            time.sleep(600)
            os._exit(0)
        os._exit(0)
    os.waitpid(pid, 0)
""")


def _strange_group(tmp_path, reaper):
    """D: a live process in a group whose leader L is gone. Returns (L, D)."""
    f = tmp_path / "d.pid"
    subprocess.run([sys.executable, "-c", _STRANGE_GROUP, str(f)], check=True)
    for _ in range(100):
        if f.exists() and f.read_text():
            break
        time.sleep(0.05)
    d = int(f.read_text())
    reaper.append(d)
    return os.getpgid(d), d


@needs_sup
def test_b2_stale_identity_never_kills_a_stranger_in_a_group_whose_leader_is_gone(tmp_path, reaper):
    from topdown_agent.platform_layer import residual
    leader, d = _strange_group(tmp_path, reaper)
    assert _alive(d) and not _alive(leader)
    ns = os.stat("/proc/self/ns/pid").st_ino
    stale = {"platform": "linux", "boot_id": residual.current_boot_id(), "pid_ns": ns, "tool_pid_ns": ns,
             "supervisor_pid": None, "supervisor_ctime": None, "tool_pgid": leader, "tool_sid": leader,
             "tool_ctime": psutil.Process(d).create_time() - 3600}
    out = residual.terminate_residual(stale)
    assert out["terminated"] == [] and _alive(d), out
    assert residual.is_alive(stale) is False


@needs_sup
async def test_b2_another_pid_namespace_is_never_touched(tmp_path, reaper):
    from topdown_agent.platform_layer.residual import is_alive, terminate_residual
    h, g = await _tree(tmp_path, "ignore", reaper)
    assert h.identity["pid_ns"] == h.identity["tool_pid_ns"] == os.stat("/proc/self/ns/pid").st_ino
    assert h.identity["tool_sid"] == h.pid
    fake = {**h.identity, "pid_ns": h.identity["pid_ns"] + 1, "tool_pid_ns": h.identity["tool_pid_ns"] + 1}
    out = terminate_residual(fake)
    assert out["terminated"] == [] and out["skipped"][0]["reason"] == "pid_ns_differs"
    assert not is_alive(fake) and _alive(h.pid) and _alive(g[0]) and _alive(h.identity["supervisor_pid"])
    gone = {k: v for k, v in h.identity.items() if k not in ("pid_ns", "tool_pid_ns")}
    assert terminate_residual(gone)["terminated"] == [] and not is_alive(gone)      # missing = unknown
    await h.stop()


@needs_sup
def test_b2_the_pid_namespace_id_differs_inside_unshare_while_boot_id_does_not(tmp_path):
    """The reviewer's container-restart case: pids restart from 1, boot_id stays, the namespace changes."""
    outer = os.stat("/proc/self/ns/pid").st_ino
    code = ("import os; print(os.getpid(), os.stat('/proc/self/ns/pid').st_ino, "
            "open('/proc/sys/kernel/random/boot_id').read().strip())")
    r = subprocess.run(["unshare", "--user", "--map-root-user", "--pid", "--fork", sys.executable, "-c", code],
                       capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"unshare unavailable: {r.stderr.strip()}")
    pid, ns, boot = r.stdout.split()
    from topdown_agent.platform_layer.residual import current_boot_id
    assert pid == "1" and int(ns) != outer and boot == current_boot_id()
