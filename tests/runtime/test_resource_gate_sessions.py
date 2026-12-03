"""Admission rotates between sessions (DEC-377): one session's batch of runs must
not keep the others waiting behind it. Within a session, submission order holds."""
import asyncio

import pytest

from topdown_agent.runtime.resource_gate import ResourceGate


async def _settle(n: int = 6) -> None:
    for _ in range(n):
        await asyncio.sleep(0.005)


def _gate(cpus: int = 8) -> ResourceGate:
    return ResourceGate(cpus=cpus, poll_seconds=0.001)


@pytest.mark.asyncio
async def test_a_small_request_of_another_session_goes_after_the_first_release():
    """8 shares; session A submits 12 runs of 4, session B then one run of 2."""
    gate = _gate(8)
    a = [asyncio.create_task(gate.acquire(4, f"a/{i}", session="A")) for i in range(12)]
    await _settle()
    assert [t.done() for t in a[:3]] == [True, True, False]    # two of A hold all 8
    b = asyncio.create_task(gate.acquire(2, "b/0", session="B"))
    await _settle()
    assert not b.done()
    gate.release(4, "a/0")                                      # A's first one finishes
    await _settle()
    assert b.done() and await b == 2                            # B's turn, not A's third
    assert not a[2].done()
    for t in a:
        t.cancel()
    await asyncio.gather(*a, return_exceptions=True)


@pytest.mark.asyncio
async def test_admission_rotates_between_waiting_sessions():
    gate = _gate(8)
    blocker = await gate.acquire(5, "z/0", session="Z")
    order: list[str] = []

    async def run(session: str, i: int) -> None:
        label = f"{session}{i}"
        taken = await gate.acquire(5, label, session=session)
        order.append(label)
        await asyncio.sleep(0.003)
        gate.release(taken, label)

    tasks = []
    for session in "ABC":
        for i in range(1, 4):
            tasks.append(asyncio.create_task(run(session, i)))
    await _settle()
    gate.release(blocker, "z/0")
    await asyncio.wait_for(asyncio.gather(*tasks), 5)
    assert order == ["A1", "B1", "C1", "A2", "B2", "C2", "A3", "B3", "C3"]


@pytest.mark.asyncio
async def test_inside_a_session_runs_keep_their_submission_order():
    gate = _gate(8)
    blocker = await gate.acquire(8, "z/0", session="Z")
    order: list[str] = []

    async def run(label: str, need: int) -> None:
        taken = await gate.acquire(need, label, session="A")
        order.append(label)
        await asyncio.sleep(0.003)
        gate.release(taken, label)

    # a3 would fit beside a1, but does not pass a2.
    tasks = [asyncio.create_task(run("a1", 6)), asyncio.create_task(run("a2", 5)),
             asyncio.create_task(run("a3", 1))]
    await _settle()
    gate.release(blocker, "z/0")
    await asyncio.wait_for(asyncio.gather(*tasks), 5)
    assert order == ["a1", "a2", "a3"]


@pytest.mark.asyncio
async def test_runs_without_a_session_share_one_queue_and_take_part_in_the_rotation():
    gate = _gate(8)
    blocker = await gate.acquire(5, "z/0", session="Z")
    order: list[str] = []

    async def run(label: str, session: str | None) -> None:
        taken = await (gate.acquire(5, label) if session is None
                       else gate.acquire(5, label, session=session))
        order.append(label)
        await asyncio.sleep(0.003)
        gate.release(taken, label)

    tasks = [asyncio.create_task(run(n, s)) for n, s in
             [("n1", None), ("n2", None), ("a1", "A"), ("a2", "A")]]
    await _settle()
    gate.release(blocker, "z/0")
    await asyncio.wait_for(asyncio.gather(*tasks), 5)
    assert order == ["n1", "a1", "n2", "a2"]


@pytest.mark.asyncio
async def test_an_all_cores_request_is_not_starved_by_small_runs_of_other_sessions():
    gate = _gate(8)
    holder = await gate.acquire(5, "h/0", session="H")          # 3 free < half: all-cores waits
    order: list[str] = []
    live: list[asyncio.Task] = []

    async def run(label: str, need: int, session: str, hold: float = 0.0) -> None:
        taken = await gate.acquire(need, label, session=session)
        order.append(label)
        await asyncio.sleep(hold)
        gate.release(taken, label)

    live.append(asyncio.create_task(run("b1", 1, "B")))
    live.append(asyncio.create_task(run("c1", 1, "C")))
    await _settle()
    live.append(asyncio.create_task(run("big", 8, "A")))
    await _settle()
    # B and C keep submitting small runs that would each fit in the 3 free shares.
    for i in range(2, 8):
        live.append(asyncio.create_task(run(f"b{i}", 1, "B")))
        live.append(asyncio.create_task(run(f"c{i}", 1, "C")))
    await _settle(20)
    assert "big" not in order and order.count("b1") == 1
    gate.release(holder, "h/0")
    await asyncio.wait_for(asyncio.gather(*live), 5)
    big_at = order.index("big")
    assert big_at <= 3, order                                   # at most the two already ahead
    assert all(x in order[:big_at] for x in ("b1", "c1"))


@pytest.mark.asyncio
async def test_a_cancelled_waiter_leaves_the_rotation_and_gate_empties():
    gate = _gate(8)
    blocker = await gate.acquire(5, "z/0", session="Z")
    t = asyncio.create_task(gate.acquire(5, "a/0", session="A"))
    await _settle()
    t.cancel()
    await asyncio.gather(t, return_exceptions=True)
    assert gate.snapshot()["queue"] == []
    gate.release(blocker, "z/0")
    assert gate.admits_now(5) is True


@pytest.mark.asyncio
async def test_the_queue_note_counts_the_sessions_ahead_without_naming_them():
    gate = _gate(8)
    held = await gate.acquire(5, "z/0", session="Z")
    first = asyncio.create_task(gate.acquire(5, "grpA/x", session="thread-secret-1"))
    second = asyncio.create_task(gate.acquire(5, "grpB/y", session="thread-secret-2"))
    await _settle()
    assert "ahead" not in gate.queue_note(["grpA"])
    note = gate.queue_note(["grpB"])
    assert "1 other session(s) queued ahead" in note and "thread-secret" not in note
    gate.release(held, "z/0")
    t1 = await asyncio.wait_for(first, 1)
    gate.release(t1, "grpA/x")
    t2 = await asyncio.wait_for(second, 1)
    gate.release(t2, "grpB/y")
