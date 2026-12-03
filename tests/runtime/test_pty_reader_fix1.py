"""Fix round 1 (review N1): a PTY reader must not lose output the child wrote just
before it exited. The child is this test's own process; no signal is sent."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from topdown_agent.service.execution import launch
from topdown_agent.service.models import ToolServiceConfig

N = 20000


async def _read_all(delay: float, pause: float) -> int:
    cfg = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
    handle, reader, cleanup = await launch._spawn_step(
        [sys.executable, "-c", f"import sys; sys.stdout.write('x' * {N})"],
        cwd="/tmp", env={"PATH": "/usr/bin:/bin"}, use_pty=True, limits=None,
        config=cfg)
    got = 0
    await asyncio.sleep(delay)              # the pump has not started reading
    while True:
        try:
            chunk = await asyncio.wait_for(reader.read(4096), 5)
        except OSError:                     # what runner.pump does with the EIO
            chunk = b""
        if not chunk:
            break
        got += len(chunk)
        await asyncio.sleep(pause)          # the pump awaits other things between reads
    await handle.wait()
    cleanup()
    return got


@pytest.mark.asyncio
@pytest.mark.parametrize("delay,pause", [(0, 0), (0.3, 0), (0, 0.05)])
async def test_everything_the_child_wrote_is_read(delay: float, pause: float) -> None:
    assert [await _read_all(delay, pause) for _ in range(3)] == [N, N, N]
