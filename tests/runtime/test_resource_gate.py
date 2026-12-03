"""The admission gate for tool runs: CPU shares within the cores, memory headroom."""
import asyncio
from types import SimpleNamespace

import pytest

from topdown_agent.runtime.resource_gate import ResourceGate, cpu_shares


def test_cpu_shares_read_the_tools_thread_parameter():
    spec = SimpleNamespace(param_defs={"threads": SimpleNamespace(default=8)})
    assert cpu_shares(spec, {"threads": 32}, total=16) == 16
    assert cpu_shares(spec, {}, total=16) == 8           # the parameter's default
    assert cpu_shares(spec, {"threads": 0}, total=16) == 16   # 0 = all cores
    assert cpu_shares(SimpleNamespace(param_defs={}), {"max_threads": "4"}, total=16) == 4
    assert cpu_shares(SimpleNamespace(param_defs={}), {}, total=16) == 1


@pytest.mark.asyncio
async def test_a_run_waits_while_memory_is_short_but_one_always_goes(monkeypatch):
    gate = ResourceGate(cpus=8, poll_seconds=0.01)
    monkeypatch.setattr(gate, "_memory_ok", lambda: False)
    first = await asyncio.wait_for(gate.acquire(2), 1)   # nothing running: goes
    second = asyncio.create_task(gate.acquire(2))
    await asyncio.sleep(0.05)
    assert not second.done()                             # memory short: waits
    gate.release(first)
    assert await asyncio.wait_for(second, 1) == 2        # room again: goes
    assert gate.used == 2


def test_a_boolean_thread_flag_is_not_a_thread_count():
    """A flag set to False must not read as 0 = all cores."""
    spec = SimpleNamespace(param_defs={})
    assert cpu_shares(spec, {"threads": False}, total=16) == 1
    assert cpu_shares(spec, {"threads": False, "maxthreads": 6}, total=16) == 6


@pytest.mark.asyncio
async def test_a_large_request_is_not_passed_over_by_later_small_ones():
    # (A request for every core now scales to the free share — see PF-4 below —
    # so the large request here is 7 of 8, which still waits for its full size.)
    gate = ResourceGate(cpus=8, poll_seconds=0.01)
    small = await gate.acquire(4)
    big = asyncio.create_task(gate.acquire(7))          # waits for the small one
    await asyncio.sleep(0.03)
    late = asyncio.create_task(gate.acquire(2))         # 4+2 would fit, but queued behind
    await asyncio.sleep(0.03)
    assert not big.done() and not late.done()
    gate.release(small)
    assert await asyncio.wait_for(big, 1) == 7
    assert not late.done()
    gate.release(7)
    assert await asyncio.wait_for(late, 1) == 2


# --- PF-4 / DEC-035: an all-cores request scales to what is free ---------------

async def _settle(n: int = 5) -> None:
    for _ in range(n):
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_all_cores_request_goes_with_the_free_share_and_does_not_block_small_ones():
    """PF-4: two 4-share runs hold the gate, an all-cores request heads the queue
    with a 1-share request behind it. The all-cores one goes at once with what is
    free (120 of 128); the 1-share one goes when shares come back."""
    gate = ResourceGate(cpus=128, poll_seconds=0.005)
    a = await gate.acquire(4)
    b = await gate.acquire(4)
    big = asyncio.create_task(gate.acquire(128))
    await _settle()
    small = asyncio.create_task(gate.acquire(1))
    await _settle()
    assert big.done() and await big == 120
    assert gate.used == 128 and not small.done()
    gate.release(a)
    assert await asyncio.wait_for(small, 1) == 1
    assert gate.used == 125
    gate.release(b)
    gate.release(120)
    gate.release(1)
    assert gate.used == 0


@pytest.mark.asyncio
async def test_all_cores_request_waits_when_less_than_half_is_free():
    gate = ResourceGate(cpus=8, poll_seconds=0.005)
    held = await gate.acquire(5)                      # 3 free < ceil(8/2)
    big = asyncio.create_task(gate.acquire(8))
    await _settle()
    assert not big.done()
    gate.release(held)                                # used == 0: goes, leaves one share
    assert await asyncio.wait_for(big, 1) == 7


@pytest.mark.asyncio
async def test_all_cores_request_still_needs_memory_unless_nothing_runs(monkeypatch):
    gate = ResourceGate(cpus=8, poll_seconds=0.005)
    monkeypatch.setattr(gate, "_memory_ok", lambda: False)
    held = await gate.acquire(2)
    big = asyncio.create_task(gate.acquire(8))
    await _settle()
    assert not big.done()
    gate.release(held)
    assert await asyncio.wait_for(big, 1) == 7


@pytest.mark.asyncio
async def test_two_all_cores_requests_do_not_overlap():
    gate = ResourceGate(cpus=8, poll_seconds=0.005)
    first = await gate.acquire(8)
    second = asyncio.create_task(gate.acquire(8))
    await _settle()
    assert first == 7 and not second.done()
    gate.release(first)
    assert await asyncio.wait_for(second, 1) == 7
    # An explicit thread count above the cores clamps to all cores too.
    third = asyncio.create_task(gate.acquire(64))
    await _settle()
    assert not third.done()
    gate.release(7)
    assert await asyncio.wait_for(third, 1) == 7


@pytest.mark.asyncio
async def test_interleaved_callers_never_overbook_the_gate():
    """What is taken is decided in the same synchronous stretch as the check, so
    however callers interleave, used never exceeds total and returns to 0."""
    gate = ResourceGate(cpus=16, poll_seconds=0.001)
    peak = 0
    shares_asked = [16, 1, 4, 16, 2, 8, 16, 1, 3, 16, 5, 1]

    async def one(shares: int, i: int) -> None:
        nonlocal peak
        taken = await gate.acquire(shares, label=f"g/s{i}")
        peak = max(peak, gate.used)
        assert gate.used <= gate.total
        await asyncio.sleep(0.003 * (i % 3))
        gate.release(taken, label=f"g/s{i}")

    await asyncio.wait_for(
        asyncio.gather(*(one(s, i) for i, s in enumerate(shares_asked))), 10)
    assert gate.used == 0 and peak <= 16
    assert gate.snapshot()["holders"] == [] and gate.snapshot()["queue"] == []


def test_a_double_release_is_logged_and_clamped(caplog):
    gate = ResourceGate(cpus=8)
    gate.used = 4
    gate.release(4)
    with caplog.at_level("ERROR", logger="topdown_agent.runtime.resource_gate"):
        gate.release(4)
    assert gate.used == 0
    assert any("release" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_head_of_queue_wait_is_logged_once_a_minute(caplog):
    now = [1000.0]
    gate = ResourceGate(cpus=8, poll_seconds=0.002)
    gate._clock = lambda: now[0]
    held = await gate.acquire(6, label="g/holder")
    big = asyncio.create_task(gate.acquire(8, label="g/crystalc"))
    caplog.set_level("WARNING", logger="topdown_agent.runtime.resource_gate")

    def waits() -> list[str]:
        return [r.getMessage() for r in caplog.records if "g/crystalc" in r.getMessage()]

    await _settle()
    assert waits() == []                              # not yet a minute
    now[0] += 61
    await _settle()
    assert len(waits()) == 1
    msg = waits()[0]
    for part in ("need=8", "used=6", "total=8", "memory_ok=", "g/holder"):
        assert part in msg
    await _settle()
    assert len(waits()) == 1                          # one per minute, not per poll
    now[0] += 60
    await _settle()
    assert len(waits()) == 2
    gate.release(held, label="g/holder")
    await asyncio.wait_for(big, 1)
    gate.release(7, label="g/crystalc")


@pytest.mark.asyncio
async def test_snapshot_reports_queue_and_holders():
    now = [500.0]
    gate = ResourceGate(cpus=8, poll_seconds=0.002)
    gate._clock = lambda: now[0]
    taken = await gate.acquire(6, label="g1/search")
    waiting = asyncio.create_task(gate.acquire(4, label="g1/rescore[Q1]"))
    await _settle()
    now[0] += 30
    snap = gate.snapshot()
    assert snap["total"] == 8 and snap["used"] == 6
    assert snap["queue"] == [{"label": "g1/rescore[Q1]", "need": 4, "waited_s": 30.0}]
    assert len(snap["holders"]) == 1
    assert snap["holders"][0]["label"] == "g1/search" and snap["holders"][0]["taken"] == 6
    assert isinstance(snap["holders"][0]["since"], str)
    gate.release(taken, label="g1/search")
    assert await asyncio.wait_for(waiting, 1) == 4
    gate.release(4, label="g1/rescore[Q1]")


@pytest.mark.asyncio
async def test_cancelling_a_waiter_or_a_holder_leaves_the_gate_empty():
    gate = ResourceGate(cpus=8, poll_seconds=0.002)
    held = await gate.acquire(8, label="g/holder")
    waiter = asyncio.create_task(gate.acquire(2, label="g/waiter"))
    await _settle()
    assert [q["label"] for q in gate.snapshot()["queue"]] == ["g/waiter"]
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert gate.snapshot()["queue"] == []
    gate.release(held, label="g/holder")             # a holder cancelled: its release runs
    snap = gate.snapshot()
    assert snap["used"] == 0 and snap["holders"] == [] and snap["queue"] == []


@pytest.mark.asyncio
async def test_a_second_all_cores_request_waits_for_the_first_even_when_half_is_free():
    """Verifier's case: small 4, all-cores A takes the other 4, all-cores B queues.
    The small one returning frees 4 >= ceil(8/2), but B must still wait for A."""
    gate = ResourceGate(cpus=8, poll_seconds=0.005)
    small = await gate.acquire(4)
    a = await gate.acquire(8)
    assert a == 4
    b = asyncio.create_task(gate.acquire(8))
    await _settle()
    gate.release(small)
    await _settle()
    assert not b.done() and gate.used == 4
    gate.release(a)
    assert await asyncio.wait_for(b, 1) == 7
    gate.release(7)
    assert gate.used == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", range(30))
async def test_random_interleaving_keeps_the_gate_consistent(seed):
    import random
    rng = random.Random(seed)
    gate = ResourceGate(cpus=8, poll_seconds=0.001)
    viol: list[str] = []
    all_cores: set[int] = set()          # callers asking for every core, now holding

    def check() -> None:
        if gate.used < 0 or gate.used > gate.total:
            viol.append(f"used={gate.used}")
        if len(all_cores) > 1:
            viol.append("two all-cores holders")

    async def one(i: int) -> None:
        await asyncio.sleep(rng.random() * 0.01)
        shares = rng.choice([1, 2, 4, 8, 8, 16])
        taken = await gate.acquire(shares, label=f"g/{i}")
        if shares >= gate.total:
            all_cores.add(i)
        check()
        await asyncio.sleep(rng.random() * 0.01)
        check()
        all_cores.discard(i)
        gate.release(taken, label=f"g/{i}")
        check()

    await asyncio.wait_for(asyncio.gather(*(one(i) for i in range(14))), 20)
    assert viol == [] and gate.used == 0 and gate._holders == [] and not gate._queue


# --- V3: an all-cores run leaves the last share to the smallest runs -----------

@pytest.mark.asyncio
async def test_a_one_thread_run_is_admitted_while_an_all_cores_run_holds_the_gate():
    """G6 run 6: an all-cores run found the gate empty and took every share; a
    one-thread run behind it waited for hours. The all-cores run now leaves one."""
    now = [0.0]
    gate = ResourceGate(cpus=8, poll_seconds=0.002)
    gate._clock = lambda: now[0]
    big = await gate.acquire(8, label="g/big")
    assert big == 7 and gate.used == 7                     # not the last share
    now[0] += 3 * 3600                                     # hours later, still running
    small = await asyncio.wait_for(gate.acquire(1, label="g/small"), 1)
    assert small == 1 and gate.used == 8                   # never above the cores
    second = asyncio.create_task(gate.acquire(1, label="g/second"))
    await _settle()
    assert not second.done() and gate.used <= gate.total   # the spare share is one, not more
    gate.release(small, label="g/small")
    assert await asyncio.wait_for(second, 1) == 1
    gate.release(1, label="g/second")
    gate.release(big, label="g/big")
    assert gate.used == 0


@pytest.mark.asyncio
async def test_a_single_core_host_still_runs_an_all_cores_request():
    gate = ResourceGate(cpus=1, poll_seconds=0.002)
    assert await asyncio.wait_for(gate.acquire(1), 1) == 1


@pytest.mark.asyncio
async def test_queue_note_names_the_holder_and_the_wait_without_thread_ids():
    now = [100.0]
    gate = ResourceGate(cpus=8, poll_seconds=0.002)
    gate._clock = lambda: now[0]
    assert gate.queue_note(["grpA"]) == ""                 # nobody waits: no note
    held = await gate.acquire(6, label="grpB/search")
    waiting = asyncio.create_task(gate.acquire(4, label="grpA/rescore"))
    await _settle()
    now[0] += 95
    note = gate.queue_note(["grpA"])
    assert "Queued for CPU" in note and "job group grpB (step search)" in note
    assert "waited 95 s" in note and "not a failure" in note
    assert gate.queue_note(["grpZ"]) == ""                 # another run's wait is not this run's
    gate.release(held, label="grpB/search")
    assert await asyncio.wait_for(waiting, 1) == 4
    gate.release(4, label="grpA/rescore")


def test_cpu_shares_uses_default_threads_when_param_and_spec_default_are_none() -> None:
    spec = SimpleNamespace(param_defs={"threads": SimpleNamespace(default=None)})
    assert cpu_shares(spec, {}, total=16) == 1
    assert cpu_shares(spec, {}, total=16, default_threads=6) == 6
    assert cpu_shares(spec, {}, total=4, default_threads=6) == 4
    assert cpu_shares(spec, {"threads": 2}, total=16, default_threads=6) == 2


@pytest.mark.asyncio
async def test_dag_runner_admit_passes_service_default_threads_to_cpu_shares(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.helpers.state import make_job_store, seed_thread
    from tests.runtime.test_step_identity_fix1 import _Step, _stub, _Template
    from topdown_agent.runtime import dag_runner, resource_gate
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore
    from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
    from topdown_agent.service.service import ToolService

    topfd_bin = _stub(tmp_path / "topfd", "v1")
    mzml = tmp_path / "sample.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")

    svc = ToolService(ToolServiceConfig(
        binaries={"topfd": ToolBinaryConfig(binary=str(topfd_bin), version="1.8.1")},
        default_threads=6,
        heartbeat_interval=0.05,
        log_flush_interval=0.05,
        kill_grace_seconds=1.0,
    ))
    seen_need: list[int] = []
    gate = ResourceGate(cpus=16, poll_seconds=0.002)
    real_admits_now = gate.admits_now

    def spy_admits_now(need: int) -> bool:
        seen_need.append(need)
        return real_admits_now(need)

    monkeypatch.setattr(gate, "admits_now", spy_admits_now)
    monkeypatch.setattr(resource_gate, "GATE", gate)

    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, "t-admit", tmp_path)
        jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
        tpl = _Template(id="t-deconv", steps=[_Step("deconv", "topfd")], edges=[])
        ref = await dag_runner.submit_workflow(
            jm, template=tpl, raw_files=[str(mzml)], fasta_path=None,
            output_root=tmp_path / "out", thread_id="t-admit",
        )
        assert ref.steps[0].status == "COMPLETED"
    finally:
        await store.close()

    assert seen_need == [6]
