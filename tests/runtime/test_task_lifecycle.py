"""Draining includes finalizers registered by completed tasks' callbacks."""

import asyncio

import pytest

from topdown_agent.runtime import task_lifecycle


@pytest.mark.parametrize("cancelled", [False, True])
async def test_drain_waits_for_callback_created_finalizer_chain(cancelled):
    release = asyncio.Event()
    completed = []
    tasks = []

    async def running():
        await release.wait()

    async def final_write(index):
        await asyncio.sleep(0)
        completed.append(index)

    def finish_callback(_):
        if len(completed) < 3:
            child = task_lifecycle.track(
                asyncio.create_task(final_write(len(completed)))
            )
            tasks.append(child)
            child.add_done_callback(finish_callback)

    parent = task_lifecycle.track(asyncio.create_task(running()))
    tasks.append(parent)
    parent.add_done_callback(finish_callback)
    await asyncio.sleep(0)
    try:
        if cancelled:
            parent.cancel()
        else:
            release.set()
        assert await task_lifecycle.drain()
        assert completed == [0, 1, 2], (
            "Drain returned before callback finalizers finished"
        )
    finally:
        release.set()
        # Each awaited task can append the next finalizer to this same list.
        for task in tasks:
            await asyncio.gather(task, return_exceptions=True)
            await asyncio.sleep(0)
