"""The wrapper stdout/stderr merge: bounded buffering, failures end the stream, tasks kept on the context."""
from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from typing import Any

import pytest

from topdown_agent.service.execution import launch


class _Endless:
    """A source that always has more output, counting how much was taken from it."""

    def __init__(self) -> None:
        self.taken = 0

    async def read(self, n: int) -> bytes:
        await asyncio.sleep(0)
        self.taken += n
        return b"x" * n


class _Script:
    def __init__(self, chunks: list[bytes | BaseException]) -> None:
        self._chunks = list(chunks)

    async def read(self, n: int) -> bytes:
        await asyncio.sleep(0)
        if not self._chunks:
            return b""
        item = self._chunks.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def _ctx() -> Any:
    return SimpleNamespace(stderr_tail=b"", stream_tasks=())


async def _read_all(reader: Any) -> bytes:
    out = b""
    while chunk := await asyncio.wait_for(reader.read(4096), timeout=2.0):
        out += chunk
    return out


async def test_merge_buffers_a_bounded_amount_when_nobody_reads() -> None:
    ctx, chatty = _ctx(), _Endless()
    _reader, cleanup = launch._merge_stderr(ctx, chatty, _Script([]), lambda: None)
    for _ in range(500):
        await asyncio.sleep(0)
    taken = chatty.taken
    for _ in range(500):
        await asyncio.sleep(0)
    cleanup()
    assert chatty.taken == taken
    assert taken <= 16 * 1024 * 1024


async def test_merge_keeps_both_streams_and_the_stderr_tail() -> None:
    ctx = _ctx()
    reader, cleanup = launch._merge_stderr(ctx, _Script([b"out\n"]), _Script([b"err\n", b"last\n"]), lambda: None)
    data = await _read_all(reader)
    cleanup()
    assert sorted(data.splitlines()) == [b"err", b"last", b"out"]
    assert ctx.stderr_tail == b"err\nlast\n"


async def test_source_failure_is_logged_and_ends_the_stream(caplog: pytest.LogCaptureFixture) -> None:
    ctx = _ctx()
    caplog.set_level(logging.WARNING)
    reader, cleanup = launch._merge_stderr(
        ctx, _Endless(), _Script([b"err\n", OSError("pipe gone")]), lambda: None,
    )
    # stdout never ends on its own: only the stderr failure can end the stream.
    await asyncio.wait_for(_drain_until_eof(reader), timeout=2.0)
    cleanup()
    assert any(r.exc_info and "pipe gone" in str(r.exc_info[1]) for r in caplog.records)


async def _drain_until_eof(reader: Any) -> None:
    while await reader.read(65536):
        pass


async def test_merge_tasks_are_kept_on_the_context_and_cancelled_by_cleanup() -> None:
    ctx = _ctx()
    _reader, cleanup = launch._merge_stderr(ctx, _Endless(), _Endless(), lambda: None)
    tasks = ctx.stream_tasks
    assert tasks and all(isinstance(t, asyncio.Task) for t in tasks)
    cleanup()
    await asyncio.sleep(0)
    assert all(t.done() for t in tasks)
