"""Many PTY runs at once under a flaky /proc: none may fail for it.

Production 2026-10-08 (load ~200): 28 msconvert runs fanned out at once, two
were recorded FAILED ("list index out of range", "[Errno 9] Bad file
descriptor") although the program went on to write a complete mzML. The cause
is the RSS watchdog: ``psutil.Process.children()`` reads /proc/<pid>/stat of
every process on the host and lets a torn read through raw; the exception
ended the watchdog task and ``handle.wait()`` re-raised it into the runner's
generic handler.
"""
from __future__ import annotations

import asyncio
import errno
import io
import os
import sys
from pathlib import Path

import psutil._pslinux as pslinux
import pytest

from topdown_agent.service import limits
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import ToolSpec

_CHILD = (
    "import sys, time\n"
    "for i in range(1, 6):\n"
    "    sys.stdout.write('writing spectra: %d/5\\r' % i); sys.stdout.flush()\n"
    "    time.sleep(0.15)\n"
    "print('done')\n"
)


def _spec() -> ToolSpec:
    return ToolSpec(
        name="msconvert", default_binary="python", version="test",
        supported_input_extensions=(), param_defs={}, expected_output_patterns=(),
        build_command=lambda params, inputs, out: [sys.executable, "-c", _CHILD],
        hooks={"parse_progress": lambda *a, **k: None, "validate_inputs": lambda inputs, params: None},
        tty_output=True,
    )


def _torn_stat_reads(monkeypatch: pytest.MonkeyPatch, fail: str) -> None:
    """Every second /proc/<pid>/stat read of psutil's ppid_map is torn."""
    real, seen = pslinux.open_binary, []

    def open_binary(name, *a, **k):  # noqa: ANN001, ANN002, ANN003
        pid = str(name).split("/")[-2]                  # /proc/<pid>/stat, not /proc/stat
        if (str(name).endswith("/stat") and pid.isdigit() and str(name) not in seen
                and os.getpid() != int(pid)):
            seen.append(str(name))
            if len(seen) % 2:
                if fail == "empty":
                    return io.BytesIO(b"")
                raise OSError(errno.EBADF, os.strerror(errno.EBADF))
        return real(name, *a, **k)

    monkeypatch.setattr(pslinux, "open_binary", open_binary)


@pytest.mark.parametrize("fail", ["empty", "ebadf"])
def test_tree_rss_survives_torn_proc_read(monkeypatch: pytest.MonkeyPatch, fail: str) -> None:
    _torn_stat_reads(monkeypatch, fail)
    for _ in range(4):
        assert limits.tree_rss_bytes(os.getpid()) >= 0


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", ["empty", "ebadf"])
async def test_concurrent_pty_runs_survive_flaky_proc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: str,
) -> None:
    _torn_stat_reads(monkeypatch, fail)
    config = ToolServiceConfig(
        heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0,
        limits_default={"rss_bytes_abs": 64 * 1024**3},   # watchdog on, never trips
    )
    results = await asyncio.gather(*(
        run_tool_process(_spec(), (), tmp_path / f"r{i}", {"binary_path": "python"}, config)
        for i in range(28)))
    failed = [(r.error_code, r.error_message) for r in results if r.status != "completed"]
    assert not failed, failed
