"""Regression: aborting a sweep must forcefully stop the detached runner.

Before this, ``abort`` only set the cooperative ABORTED flag (observed at a
cycle boundary), so a runner stuck mid-cycle kept going and the UI still
showed RUNNING. ``_terminate_runner`` reads the spawn-time pidfile and
SIGTERMs the process group, guarding against PID reuse.
"""
from __future__ import annotations

import subprocess
import sys
import time

import pytest

from topdown_agent.runtime.experimentalist.agent_bridge import _terminate_runner


def _wait_dead(proc: subprocess.Popen, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return True
        time.sleep(0.05)
    return proc.poll() is not None


def test_no_pidfile_is_noop(tmp_path):
    assert _terminate_runner(tmp_path) is False


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-group pidfile termination")
def test_kills_matching_runner(tmp_path):
    # Dummy detached process whose argv carries the runner marker and --config,
    # mirroring the real ``python -m topdown_agent.cli.run start --config ...`` invocation.
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("run_id: test\n", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import time; time.sleep(30)",
            "-m",
            "topdown_agent.cli.run",
            "start",
            "--config",
            str(cfg_path),
        ],
        start_new_session=True,
    )
    (tmp_path / "runner.pid").write_text(str(proc.pid))
    try:
        assert _terminate_runner(tmp_path) is True
        assert _wait_dead(proc), "runner should be terminated"
    finally:
        if proc.poll() is None:
            proc.kill()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-group pidfile termination")
def test_skips_pid_reuse(tmp_path):
    # A live process that is NOT our runner (no marker in cmdline) must be left
    # untouched even if the pidfile happens to point at it.
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
    )
    (tmp_path / "runner.pid").write_text(str(proc.pid))
    try:
        assert _terminate_runner(tmp_path) is False
        time.sleep(0.3)
        assert proc.poll() is None, "unrelated process must not be signalled"
    finally:
        proc.kill()


def test_stale_pid_is_noop(tmp_path):
    # Pidfile points at a PID that no longer exists.
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    (tmp_path / "runner.pid").write_text(str(proc.pid))
    assert _terminate_runner(tmp_path) is False
