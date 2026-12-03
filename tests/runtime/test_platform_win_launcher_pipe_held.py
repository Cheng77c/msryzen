"""POSIX ``proc.run_sync`` pipe-drain bounds and error cancellation tests."""
from __future__ import annotations

import gc
import logging
import os
import signal
import sys
import time

import pytest

from topdown_agent.platform_layer import proc


def _orphan_code(pidfile, marker, seconds=8):
    return ("import subprocess,sys;"
            f"c=subprocess.Popen([sys.executable,'-c','import time;time.sleep({seconds})  # {marker}'],"
            "start_new_session=True);"
            f"open({str(pidfile)!r},'w').write(str(c.pid))")


def _end_orphan(pidfile, marker):
    pid = int(pidfile.read_text())
    assert pid > 1 and pid not in (os.getpid(), os.getpgrp())
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            mine = marker.encode() in f.read()
    except OSError:
        mine = False
    if mine:
        os.kill(pid, signal.SIGKILL)


@pytest.mark.skipif(sys.platform == "win32", reason="models the held pipe with a POSIX orphan")
def test_run_sync_does_not_wait_for_an_orphan_that_holds_the_output(monkeypatch, tmp_path):
    """runner.pump's rule: once the program is gone the pipes get a limit. Before it, the
    reading ran to end of file first and the new limit in wait() was never reached."""
    monkeypatch.setattr(proc, "_RUN_SYNC_DRAIN_S", 1.0, raising=False)
    pidfile, marker = tmp_path / "orphan.pid", "x4_runsync_orphan"
    code = _orphan_code(pidfile, marker, seconds=10) + ";print('hello', flush=True)"
    try:
        t0 = time.monotonic()
        outcome, out, err = proc.run_sync([sys.executable, "-c", code],
                                          env={"PATH": os.environ["PATH"]}, cwd=tmp_path)
        elapsed = time.monotonic() - t0
    finally:
        _end_orphan(pidfile, marker)
    assert elapsed < 6, elapsed
    assert outcome.reason == "exited" and outcome.exit_code == 0
    assert out == b"hello\n"                       # what came before the limit is kept


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process model")
def test_run_sync_ends_the_process_when_on_line_raises(tmp_path):
    pidfile = tmp_path / "tool.pid"
    code = ("import os,time,sys;"
            f"open({str(pidfile)!r},'w').write(str(os.getpid()));"
            "print('first', flush=True); time.sleep(30)  # x4_online_tool")

    def on_line(line):
        raise ValueError("on_line failed")

    t0 = time.monotonic()
    with pytest.raises(ValueError, match="on_line failed"):
        proc.run_sync([sys.executable, "-c", code], env={"PATH": os.environ["PATH"]},
                      cwd=tmp_path, on_line=on_line)
    pid = int(pidfile.read_text())
    assert pid > 1 and pid not in (os.getpid(), os.getpgrp())
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                with open(f"/proc/{pid}/stat") as f:
                    if f.read().split(")")[1].split()[0] == "Z":
                        break
            except OSError:
                break
            time.sleep(0.1)
        else:
            raise AssertionError("the tool is still running after run_sync raised")
    finally:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                if b"x4_online_tool" in f.read():
                    os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    assert time.monotonic() - t0 < 25


@pytest.mark.skipif(sys.platform == "win32", reason="models the held pipe with a POSIX orphan")
def test_run_sync_drain_timeout_retrieves_gathered_reader_cancellation(monkeypatch, tmp_path, caplog):
    """When pipe draining times out, cancelling the reader tasks must not leave
    ``_GatheringFuture exception was never retrieved`` in the event loop's exception handler."""
    monkeypatch.setattr(proc, "_RUN_SYNC_DRAIN_S", 0.2, raising=False)
    pidfile, marker = tmp_path / "orphan.pid", "x4_runsync_gather_exc"
    code = _orphan_code(pidfile, marker, seconds=10) + ";print('hello', flush=True)"
    with caplog.at_level(logging.ERROR, logger="asyncio"):
        try:
            outcome, out, _ = proc.run_sync(
                [sys.executable, "-c", code],
                env={"PATH": os.environ["PATH"]},
                cwd=tmp_path,
            )
        finally:
            _end_orphan(pidfile, marker)
        gc.collect()
    assert outcome.reason == "exited" and outcome.exit_code == 0
    assert out == b"hello\n"
    asyncio_errors = [r.getMessage() for r in caplog.records if r.name == "asyncio"]
    assert not asyncio_errors, asyncio_errors
