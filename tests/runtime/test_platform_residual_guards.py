"""DEC-029: terminate_residual refuses, whatever the identity says, to signal init, the caller's own
group/session, the caller, its ancestors, or a "supervisor" that is not ours.

Background: a wrong identity once SIGKILLed supervisord (pid 14), which took the proxy and every
session of the machine with it. So NO test here sends a real signal to any process of the system:
os.kill / os.killpg (and the Windows terminate call) are replaced by recorders, and every case
asserts that nothing was recorded. Each guard also has a case that removes it and shows the
signal WOULD have been sent (rule 17: the criterion catches the error it is for).
Scenarios run in a child process (the caller's own group/ancestry is what is being tested).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import psutil
import pytest

REPO = str(Path(__file__).resolve().parents[2])
pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux scenarios")

_SCENARIO = textwrap.dedent("""
    import json, os, subprocess, sys, time
    import psutil
    from topdown_agent.platform_layer import residual
    scenario, mutate = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "")
    # The scenario runs in a new session; validate that process, not pytest's parent.
    assert os.getpgrp() > 1 and os.getsid(0) > 1
    real_kill, real_killpg = os.kill, os.killpg
    calls = []
    os.kill = lambda pid, sig: calls.append(["kill", pid, int(sig)])
    os.killpg = lambda pgid, sig: calls.append(["killpg", pgid, int(sig)])
    if mutate in getattr(residual, "GUARDS", {}):
        del residual.GUARDS[mutate]
    if mutate == "supervisor_cmdline":
        residual.SUPERVISOR_CHECK.clear()

    def base(**kw):
        ns = residual.current_pid_ns()
        d = {"platform": "linux", "boot_id": residual.current_boot_id(), "pid_ns": ns, "tool_pid_ns": ns}
        d.update(kw)
        return d

    def ct(pid):
        return psutil.Process(pid).create_time()

    sleepers = []
    def sleeper():
        p = subprocess.Popen(["sleep", "60"], start_new_session=True)
        sleepers.append(p)
        return p.pid

    if scenario == "pid1":
        victim = sleeper()
        residual._group_members = lambda ident: ([victim], None)      # what a corrupt row would "find"
        residual._recheck_and_kill = lambda pid, ident: (os.kill(pid, 9), True)[1]   # ... and "verify"
        ident = base(tool_pgid=1, tool_sid=1, tool_pid=None, tool_ctime=ct(1), supervisor_pid=None)
    elif scenario == "pid0":
        ident = base(tool_pgid=0, tool_sid=0, tool_pid=0, tool_ctime=1.0, supervisor_pid=0, supervisor_ctime=1.0)
    elif scenario == "supervisor_pid1":
        ident = base(tool_pgid=None, supervisor_pid=1, supervisor_ctime=ct(1))
    elif scenario == "own_group":
        sib = subprocess.Popen(["sleep", "60"]); sleepers.append(sib)      # same group as the caller
        me = os.getpid()
        assert os.getpgrp() == me == os.getsid(0)
        ident = base(tool_pgid=me, tool_sid=me, tool_pid=None, tool_ctime=ct(me), supervisor_pid=None)
    elif scenario == "caller_session":
        g = subprocess.Popen(["sleep", "60"], process_group=0); sleepers.append(g)   # own group, caller's session
        ident = base(tool_pgid=g.pid, tool_sid=os.getsid(0), tool_pid=None, tool_ctime=ct(g.pid), supervisor_pid=None)
    elif scenario in ("ancestor", "parent_as_supervisor"):
        a = os.getppid()                           # the outer layer: its own session and group
        if scenario == "ancestor":
            ident = base(tool_pgid=a, tool_sid=a, tool_pid=a, tool_ctime=ct(a), supervisor_pid=None)
        else:
            ident = base(tool_pgid=None, supervisor_pid=a, supervisor_ctime=ct(a))
    elif scenario == "cmdline":
        s = sleeper()                              # a live group leader that is not our supervisor
        ident = base(tool_pgid=None, supervisor_pid=s, supervisor_ctime=ct(s))
    elif scenario == "self_as_supervisor":
        me = os.getpid()
        ident = base(tool_pgid=None, supervisor_pid=me, supervisor_ctime=ct(me))
    else:
        raise SystemExit("unknown " + scenario)
    out = residual.terminate_residual(ident)
    for p in sleepers:
        real_kill(p.pid, 9); p.wait()
    print(json.dumps({"calls": calls, "out": out, "me": os.getpid()}))
""")

_OUTER = textwrap.dedent("""
    import subprocess, sys
    r = subprocess.run([sys.executable, "-c", sys.argv[1], *sys.argv[2:]], start_new_session=True,
                       capture_output=True, text=True)
    sys.stdout.write(r.stdout); sys.stderr.write(r.stderr)
""")


def _run(scenario: str, mutate: str = "", layered: bool = False) -> dict:
    env = {**os.environ, "PYTHONPATH": REPO}
    cmd = [sys.executable, "-c", _OUTER, _SCENARIO, scenario, mutate] if layered else \
          [sys.executable, "-c", _SCENARIO, scenario, mutate]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, start_new_session=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


# ── nothing is signalled ─────────────────────────────────────────────────────

CASES = [("pid1", False), ("pid0", False), ("supervisor_pid1", False), ("own_group", False),
         ("caller_session", False), ("ancestor", True), ("parent_as_supervisor", True),
         ("cmdline", False), ("self_as_supervisor", False)]


@pytest.mark.parametrize("scenario,layered", CASES)
def test_no_signal_is_sent(scenario, layered):
    res = _run(scenario, layered=layered)
    assert res["calls"] == [], res
    assert res["out"]["terminated"] == []


def test_the_refusal_names_its_guard():
    assert _run("pid1")["out"]["skipped"][0]["reason"] == "guard:pid_le_1"
    assert _run("own_group")["out"]["skipped"][0]["reason"] == "guard:callers_group"
    assert _run("caller_session")["out"]["skipped"][0]["reason"] == "guard:callers_group"
    assert _run("ancestor", layered=True)["out"]["skipped"][0]["reason"] == "guard:caller_or_ancestor"
    assert _run("cmdline")["out"]["skipped"][0]["reason"] == "guard:supervisor_cmdline"


# ── rule 17: take the guard away and the signal would have gone out ──────────

MUTATIONS = [("pid_le_1", "pid1", False), ("callers_group", "own_group", False),
             ("callers_group", "caller_session", False),
             ("caller_or_ancestor", "ancestor", True), ("supervisor_cmdline", "cmdline", False)]


@pytest.mark.parametrize("guard,scenario,layered", MUTATIONS)
def test_without_the_guard_the_signal_would_be_sent(guard, scenario, layered):
    res = _run(scenario, mutate=guard, layered=layered)
    assert res["calls"], f"removing {guard} changed nothing: the case does not test it ({res})"
