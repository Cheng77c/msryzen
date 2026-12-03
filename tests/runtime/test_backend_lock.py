"""One backend process per data directory (design §2): the lock itself."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from topdown_agent.runtime.backend_lock import hold_data_dir

REPO = Path(__file__).resolve().parents[2]


def _hold_in_child(data_dir: Path, *, then_sleep: bool) -> subprocess.Popen:
    code = (
        "import sys, time\n"
        "from topdown_agent.runtime.backend_lock import hold_data_dir\n"
        f"hold_data_dir({str(data_dir)!r})\n"
        "print('HELD', flush=True)\n"
        + ("time.sleep(600)\n" if then_sleep else "")
    )
    return subprocess.Popen(
        [sys.executable, "-c", code], cwd=REPO, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )


def test_same_process_may_take_it_twice(tmp_path: Path) -> None:
    hold_data_dir(tmp_path / "state")
    hold_data_dir(tmp_path / "state")  # the checkpointer, then the graph build


def test_second_process_is_refused_with_the_holder_named(tmp_path: Path) -> None:
    hold_data_dir(tmp_path / "state")
    child = _hold_in_child(tmp_path / "state", then_sleep=False)
    out, err = child.communicate(timeout=60)
    assert child.returncode != 0, out
    assert "DataDirBusy" in err
    assert "已被另一个进程占用" in err
    assert f"pid={os.getpid()}" in err


def test_a_killed_holder_does_not_leave_the_lock_behind(tmp_path: Path) -> None:
    child = _hold_in_child(tmp_path / "state", then_sleep=True)
    try:
        assert child.stdout.readline().strip() == "HELD"
        refused = _hold_in_child(tmp_path / "state", then_sleep=False)
        refused.communicate(timeout=60)
        assert refused.returncode != 0  # held while the child lives
        child.kill()  # SIGKILL / TerminateProcess
        child.wait(timeout=30)
        t0 = time.monotonic()
        hold_data_dir(tmp_path / "state")  # the OS released it with the handle
        assert time.monotonic() - t0 < 1
    finally:
        if child.poll() is None:
            child.kill()
        child.communicate()
