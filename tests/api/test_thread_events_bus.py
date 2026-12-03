"""Tests for the in-process thread event bus (topdown_agent.api.thread_events)."""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import gc
import inspect
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from blockbuster import blockbuster_ctx

from topdown_agent.runtime.thread_events import Event, current_version, publish, subscribe


def test_event_dataclass_and_public_signatures() -> None:
    assert dataclasses.is_dataclass(Event)
    assert [f.name for f in dataclasses.fields(Event)] == ["version", "thread_id", "topic", "gap"]

    ev = Event(version=1, thread_id="t-1", topic="request")
    assert ev.gap is False
    with pytest.raises(dataclasses.FrozenInstanceError):
        ev.version = 2  # type: ignore[misc]  reason: verify frozen dataclass immutability

    assert list(inspect.signature(subscribe).parameters) == []
    ver = current_version()
    assert isinstance(ver, int)
    assert ver >= 0


async def test_version_monotonic_across_topics() -> None:
    base = current_version()
    async with contextlib.aclosing(subscribe()) as sub:
        calls: list[tuple[str, Any]] = [
            ("t-1", "request"),
            ("t-2", "jobs"),
            ("t-1", "wake"),
            ("t-3", "goal"),
            ("t-2", "request"),
        ]
        versions = [publish(tid, topic) for tid, topic in calls]
        assert versions == [base + i for i in range(1, len(calls) + 1)]
        assert current_version() == base + len(calls)

        received = [await asyncio.wait_for(anext(sub), timeout=1.0) for _ in calls]
        expected = [
            Event(version=ver, thread_id=tid, topic=topic, gap=False)
            for ver, (tid, topic) in zip(versions, calls, strict=True)
        ]
        assert received == expected


@pytest.mark.parametrize("topic", ["request", "jobs", "wake", "goal"])
async def test_each_registered_topic_publishes_and_delivers(topic: Any) -> None:
    base = current_version()
    async with contextlib.aclosing(subscribe()) as sub:
        ver = publish("t-param", topic)
        assert ver == base + 1
        assert current_version() == ver
        ev = await asyncio.wait_for(anext(sub), timeout=1.0)
        assert ev == Event(version=ver, thread_id="t-param", topic=topic, gap=False)


@pytest.mark.parametrize("bad_topic", ["", "unknown", "REQUEST", "job", "thread", None, 123])
async def test_unknown_topic_rejected(bad_topic: Any) -> None:
    before = current_version()
    async with contextlib.aclosing(subscribe()) as sub:
        with pytest.raises(ValueError):
            publish("t-bad", bad_topic)
        assert current_version() == before

        ok_ver = publish("t-ok", "request")
        ev = await asyncio.wait_for(anext(sub), timeout=1.0)
        assert ev == Event(version=ok_ver, thread_id="t-ok", topic="request", gap=False)


async def test_queue_overflow_marks_gap() -> None:
    async with contextlib.aclosing(subscribe()) as sub:
        fit_versions = [publish("t-fit", "jobs") for _ in range(256)]
        fit_events = [await asyncio.wait_for(anext(sub), timeout=1.0) for _ in range(256)]
        assert [e.version for e in fit_events] == fit_versions
        assert all(not e.gap for e in fit_events)

        over_versions = [publish("t-over", "request") for _ in range(257)]
        over_events = [await asyncio.wait_for(anext(sub), timeout=1.0) for _ in range(256)]
        assert [e.version for e in over_events] == over_versions[1:]
        assert over_events[0].gap is True
        assert all(not e.gap for e in over_events[1:])

        clean_ver = publish("t-clean", "goal")
        clean_ev = await asyncio.wait_for(anext(sub), timeout=1.0)
        assert clean_ev == Event(version=clean_ver, thread_id="t-clean", topic="goal", gap=False)

        multi_versions = [publish("t-multi", "wake") for _ in range(261)]
        multi_events = [await asyncio.wait_for(anext(sub), timeout=1.0) for _ in range(256)]
        assert [e.version for e in multi_events] == multi_versions[5:]
        assert multi_events[0].gap is True
        assert all(not e.gap for e in multi_events[1:])


async def test_publish_never_blocks() -> None:
    async with (
        contextlib.aclosing(subscribe()) as slow_sub,
        contextlib.aclosing(subscribe()) as fast_sub,
    ):
        fast_events: list[Event] = []

        async def _consume_fast() -> None:
            async for ev in fast_sub:
                fast_events.append(ev)
                if len(fast_events) == 500:
                    return

        consumer = asyncio.create_task(_consume_fast())
        await asyncio.sleep(0)

        base = current_version()
        published: list[int] = []
        for idx in range(500):
            published.append(publish(f"t-{idx % 3}", "jobs"))
            if idx % 50 == 49:
                await asyncio.sleep(0)

        await asyncio.wait_for(consumer, timeout=2.0)
        assert published == [base + i for i in range(1, 501)]
        assert [e.version for e in fast_events] == published
        assert all(not e.gap for e in fast_events)

        slow_events = [await asyncio.wait_for(anext(slow_sub), timeout=1.0) for _ in range(256)]
        assert [e.version for e in slow_events] == published[-256:]
        assert slow_events[0].gap is True
        assert all(not e.gap for e in slow_events[1:])


async def test_multiple_subscribers_and_close_isolation() -> None:
    publish("t-before", "request")
    async with (
        contextlib.aclosing(subscribe()) as sub_a,
        contextlib.aclosing(subscribe()) as sub_b,
    ):
        v1 = publish("t-1", "jobs")
        assert (await asyncio.wait_for(anext(sub_a), timeout=1.0)).version == v1
        assert (await asyncio.wait_for(anext(sub_b), timeout=1.0)).version == v1

        await sub_a.aclose()
        with pytest.raises(StopAsyncIteration):
            await anext(sub_a)

        v2 = publish("t-2", "wake")
        assert (await asyncio.wait_for(anext(sub_b), timeout=1.0)).version == v2

    sub_c = subscribe()
    waiter = asyncio.create_task(anext(sub_c))
    await asyncio.sleep(0)
    await sub_c.aclose()
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(waiter, timeout=1.0)


async def test_cross_thread_publish_and_concurrent_monotonicity() -> None:
    async with contextlib.aclosing(subscribe()) as sub:
        waiter = asyncio.create_task(anext(sub))
        await asyncio.sleep(0)

        ver = await asyncio.to_thread(publish, "t-worker", "goal")
        ev = await asyncio.wait_for(waiter, timeout=1.0)
        assert ev == Event(version=ver, thread_id="t-worker", topic="goal", gap=False)

        base = current_version()

        def _publish_one(idx: int) -> int:
            return publish(f"t-{idx % 4}", "request")

        with ThreadPoolExecutor(max_workers=4) as pool:
            versions = list(pool.map(_publish_one, range(200)))

        assert sorted(versions) == [base + i for i in range(1, 201)]
        received = [await asyncio.wait_for(anext(sub), timeout=1.0) for _ in range(200)]
        assert [e.version for e in received] == sorted(versions)


def _subscribe_on_closed_loop() -> Any:
    loop = asyncio.new_event_loop()
    try:
        async def _run() -> Any:
            sub = subscribe()
            waiter = asyncio.create_task(anext(sub))
            await asyncio.sleep(0)
            publish("t-temp", "jobs")
            await waiter
            return sub

        return loop.run_until_complete(_run())
    finally:
        loop.close()


async def test_abandoned_subscription_and_closed_loop_do_not_break_publish() -> None:
    leaked_sub = await asyncio.to_thread(_subscribe_on_closed_loop)
    ver = publish("t-after-closed-loop", "request")
    assert current_version() >= ver
    del leaked_sub
    gc.collect()

    async def _break_early() -> None:
        async for _ in subscribe():
            break

    task = asyncio.create_task(_break_early())
    await asyncio.sleep(0)
    publish("t-break", "wake")
    await asyncio.wait_for(task, timeout=1.0)
    gc.collect()
    publish("t-after-gc", "goal")


async def test_subscribe_and_consume_under_blockbuster() -> None:
    with blockbuster_ctx():
        async with contextlib.aclosing(subscribe()) as sub:
            ver = publish("t-bb", "wake")
            ev = await asyncio.wait_for(anext(sub), timeout=1.0)
            assert ev == Event(version=ver, thread_id="t-bb", topic="wake", gap=False)
