"""Track this process's database users through their final asynchronous writes."""
from __future__ import annotations

import asyncio
from typing import TypeVar

_Task = TypeVar("_Task", bound=asyncio.Future)
_tasks: set[asyncio.Future] = set()
GRACE_SECONDS = 5.0
CANCEL_SECONDS = 5.0
#: How long a runner stopping its tool for the shutdown waits for it (L3 §2.7 A3): well inside
#: ``CANCEL_SECONDS``, so the result record is written before the stores close.
SHUTDOWN_STOP_SECONDS = 3.0
# The event loop whose server is stopping. A stop belongs to one loop: the server's.
_stopping_loop: asyncio.AbstractEventLoop | None = None


def begin_shutdown() -> None:
    """The server on this loop is stopping (the first step of the lifespan's exit, L3 §2.4).

    From now on a cancellation of a run is the stop, not the user's: runs are recorded
    INTERRUPTED, and no new run is recorded.
    """
    global _stopping_loop
    _stopping_loop = asyncio.get_running_loop()


def shutting_down() -> bool:
    """Whether the server running the current event loop is stopping."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return False
    return loop is _stopping_loop


def track(task: _Task) -> _Task:
    """Keep the task, including callback-created finalizers, until it finishes."""
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return task


async def drain() -> bool:
    """Allow bounded completion, then bounded cancellation. False keeps stores open.

    Recheck after callbacks: a cancelled runner can create its closing write only
    after the runner itself is done. Only registered tasks on this loop are ours.
    """
    loop = asyncio.get_running_loop()

    def pending() -> set[asyncio.Future]:
        return {t for t in _tasks if t.get_loop() is loop and not t.done()}

    async def wait_until(deadline: float) -> bool:
        while True:
            await asyncio.sleep(0)
            waiting = pending()
            if not waiting:
                # A task can finish in this turn, leaving its done callbacks
                # queued for the next one. Let them register their finalizers.
                await asyncio.sleep(0)
                waiting = pending()
                if not waiting:
                    return True
            remaining = deadline - loop.time()
            if remaining <= 0:
                return False
            await asyncio.wait(waiting, timeout=remaining)

    if await wait_until(loop.time() + GRACE_SECONDS):
        return True
    for task in pending():
        task.cancel()
    return await wait_until(loop.time() + CANCEL_SECONDS)
