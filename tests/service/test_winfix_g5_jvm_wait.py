"""WINFIX-G5 B: a JVM start that is short only because running JVM jobs hold their heaps waits.

winpc (fe3cc3ad, 63.6 GiB, about 41.9 GiB free): two MSFragger searches of the LFQ template
started together. The first leased its whole -Xmx (37 GB, DEC-089); the second, built 30 ms
later, saw 41.9 - 37 GiB free and was refused ("needs about 2 GB of heap against at most
1 GB here"). Nothing was counted twice: the lease is the first JVM's real ceiling. But the
default sizing gives one JVM the whole machine (max_concurrency 1) and nothing made the
second wait for it. Now it waits for a lease to be given back, then sizes itself again.
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from tests.service.test_jvm_memory_fix1 import GIB, PY, _cfg, _clean, _readings, _run  # noqa: F401
from tests.service.test_msfragger_memory import _fasta, _params, out_dir  # noqa: F401
from topdown_agent.service import limits, specs
from topdown_agent.service.specs import ToolSpec


async def test_second_msfragger_built_while_the_first_holds_its_heap_waits_not_fails(tmp_path, out_dir, monkeypatch):
    from topdown_agent.runtime import resource_gate
    from topdown_agent.service import jvm_heap
    from topdown_agent.service.executors import script as wrapper_exec
    _readings(monkeypatch, 41.9)
    first, lease = limits.lease_heap(limits.HeapDecision("msfragger-closed", 44, 2))
    assert first == 37                                  # as on winpc: the first takes the machine
    spec = specs.TOOL_SPECS["msfragger-closed"]
    decl = spec.pack.meta["resources"]["jvm_heap"]
    plan = jvm_heap.evaluate_jvm_heap(decl, jvm_heap.JvmHeapInputs(tool=spec.name, params={}, inputs=()))
    waiter = asyncio.create_task(resource_gate.GATE.lease_jvm_heap(plan))
    await asyncio.sleep(0.15)
    assert not waiter.done()                            # waiting for the first lease, not refused
    lease.release()
    second = await asyncio.wait_for(waiter, 5)
    assert second is not None
    try:
        assert jvm_heap.heap_mb_to_gb(second.granted_mb) >= 8
    finally:
        second.release()
    mz = tmp_path / "a.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")
    res = wrapper_exec.dry_run(spec, _params(_fasta(tmp_path / "db.fasta")), (mz,), out_dir)
    assert any(a.startswith("-Xmx") for a in res.inner_argv)


def test_short_even_with_nothing_held_is_refused_at_once():
    lease = limits.HeapLease(2)
    limits._LEASES[lease.id] = lease
    try:
        with pytest.raises(limits.InsufficientMemoryError) as err:
            limits._fit("msfragger-closed", 8, 5 * GIB, 2 * GIB, limits.lease_releases())
        assert not isinstance(err.value, limits.HeapsHeld)
        assert "可用内存不足" in str(err.value)
    finally:
        lease.release()


def _timed_spec() -> ToolSpec:
    show = "import sys,time; print(sys.argv[1], time.time(), flush=True); time.sleep(1.0); print(time.time())"
    return ToolSpec(
        name="ionquant", default_binary=PY, version="0", supported_input_extensions=(), param_defs={},
        expected_output_patterns=(),
        build_command=lambda p, i, out: (limits.note_decision(limits.HeapDecision("ionquant", 25, 8))
                                         or [PY, "-c", show, "-Xmx25G"]))


async def test_two_jobs_started_together_run_one_after_the_other(monkeypatch, tmp_path):
    _readings(monkeypatch, 30)                          # room for one 25 GB heap, not two
    a, b = await asyncio.gather(_run(_timed_spec(), tmp_path, tag="a"), _run(_timed_spec(), tmp_path, tag="b"))
    assert a.status == "completed" and b.status == "completed", (a.error_message, b.error_message)
    spans = []
    for r in (a, b):
        flag, start, end = Path(r.log_file).read_text().split()
        assert flag == "-Xmx25G"
        spans.append((float(start), float(end)))
    (s1, e1), (s2, e2) = sorted(spans)
    assert s2 >= e1, f"both 25 GB heaps were promised at once: {spans}"
    assert limits._LEASES == {}


async def test_cancel_while_waiting_for_memory_starts_nothing(monkeypatch, tmp_path):
    _readings(monkeypatch, 30)
    holder = limits.HeapLease(25)
    limits._LEASES[holder.id] = holder
    cancel = asyncio.Event()
    started = time.monotonic()
    from topdown_agent.service.runner import run_tool_process
    job = asyncio.ensure_future(run_tool_process(
        _timed_spec(), (), tmp_path / "out-c", {"binary_path": PY, "run_id": "c"}, _cfg(),
        cancel_requested=cancel))
    await asyncio.sleep(0.5)
    assert not job.done()                               # waiting, not refused
    cancel.set()
    res = await asyncio.wait_for(job, 10)
    holder.release()
    assert res.status == "cancelled" and time.monotonic() - started < 10
    log = Path(res.log_file).read_text() if res.log_file and Path(res.log_file).exists() else ""
    assert "-Xmx" not in log
    assert limits._LEASES == {}
