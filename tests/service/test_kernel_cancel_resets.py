"""Cancelling one kernel call resets the session (design §3.1, desk-S2B1).

The code may still be running when the call is cancelled, and nothing short of
ending the session's tree stops it: the kernel is killed with everything it
started, and the next call gets a new interpreter (``restarted``, variables
gone). Another thread's kernel is not touched. Real bwrap, as test_kernel_host.
"""
from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path

import pytest

from topdown_agent.service import kernel_host

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed"),
]


@pytest.fixture(autouse=True)
async def _no_leaked_kernels():
    yield
    await kernel_host.shutdown_all()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"


def _pids_with_marker(marker: bytes) -> list[int]:
    """Pids whose command line holds *marker*; a process that exits while we
    scan /proc is simply not one of them."""
    found = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            if marker in Path(f"/proc/{name}/cmdline").read_bytes():
                found.append(int(name))
        except OSError:
            continue
    return found


async def test_a_cancelled_call_resets_the_session_and_only_that_one(tmp_path):
    ws, other_ws = tmp_path / "ws", tmp_path / "other"
    ws.mkdir()
    other_ws.mkdir()
    k, other = kernel_host.PythonKernel(str(ws)), kernel_host.PythonKernel(str(other_ws))
    call = None
    try:
        assert (await k.execute("x = 41")).ok
        assert (await other.execute("y = 7")).ok
        # The sandbox has its own pid namespace: the grandchild reports the pid
        # this side sees through /proc, found by the marker in its command line.
        call = asyncio.ensure_future(k.execute(
            "import subprocess, sys, time\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)  # s2b1-gc'])\n"
            "open('started', 'w').write('1')\n"
            "time.sleep(600)\n", timeout_s=600))
        # Wait for the state, not for a number of ticks: under load the sandbox
        # takes arbitrarily long to come up. A call that ended early is the
        # failure to report (the hang guard is pytest-timeout).
        while not (ws / "started").exists():
            assert not call.done(), f"the call ended before its code ran: {call.result()}"
            await asyncio.sleep(0.05)
        gc = _pids_with_marker(b"s2b1-gc")
        kernel_pid = k._proc.pid
        assert gc and _alive(gc[0]) and _alive(kernel_pid), "precondition: the tree is up"

        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        while _alive(gc[0]) or _alive(kernel_pid):
            await asyncio.sleep(0.05)

        r = await k.execute("x")
        assert r.restarted and not r.ok and "NameError" in (r.error or ""), r
        r = await other.execute("y")
        assert r.ok and r.value == "7" and not r.restarted, r
    finally:
        # A failed precondition leaves the call running, and close() would wait
        # on it for its whole 600 s limit: end it first.
        if call is not None and not call.done():
            call.cancel()
            await asyncio.gather(call, return_exceptions=True)
        await k.close()
        await other.close()
