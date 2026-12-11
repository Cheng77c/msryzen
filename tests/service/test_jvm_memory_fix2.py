"""WIN-FIX-F 修复二轮（cx 复查 CX-2）：取消不留租约、每次启动实际 -Xmx 进运行记录与参数记录、
DEC-089 租约保留整段 -Xmx 直到进程退出（不再按 RSS 抵扣）。"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from tests.service.test_jvm_memory_fix1 import GIB, _cfg, _clean, _readings, _run, _two_pass_spec  # noqa: F401  reason: pytest fixtures and helpers imported by name
from tests.service.test_msfragger_memory import cap48, out_dir  # noqa: F401  (fixtures)
from topdown_agent.runtime import param_record
from topdown_agent.service import limits

# --- 1 取消：准入线程登记的租约要能收回 ---------------------------------------------------

async def test_cancel_while_admitting_leaves_no_lease(monkeypatch, tmp_path):
    def slow_read():
        time.sleep(0.5)                       # the admission thread is busy when the run is cancelled
        return 30 * GIB
    monkeypatch.setattr(limits, "available_mem_bytes", slow_read)
    task = asyncio.ensure_future(_run(_two_pass_spec(limits.HeapDecision("ionquant", 25, 8)), tmp_path))
    await asyncio.sleep(0.2)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    await asyncio.sleep(1.0)                  # the thread finishes and registers (old code: for good)
    assert limits._LEASES == {}, "a cancelled admission left a lease behind"
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: 30 * GIB)
    heap, lease = limits.lease_heap(limits.HeapDecision("ionquant", 25, 8))
    assert heap == 25                         # nothing is held against the next start
    lease.release()


# --- 2 记录：每次启动实际用的 -Xmx -----------------------------------------------------------

async def test_every_round_records_the_heap_it_really_started_with(monkeypatch, tmp_path):
    _readings(monkeypatch, 20, 40)            # round 1 squeezed to 17, round 2 gets the full 30
    res = await _run(_two_pass_spec(limits.HeapDecision("ionquant", 30, 4, requested_gb=30)),
                     tmp_path, params={"ram_gb": 30})
    assert res.status == "completed", res.error_message
    assert Path(res.log_file).read_text().split() == ["-Xmx17G", "-Xmx30G"]
    ex = res.metadata["execution"]
    assert [h["started_gb"] for h in ex["heap"]] == [17, 30]
    assert [h["planned_gb"] for h in ex["heap"]] == [30, 30]
    flags = [[a for a in s["run"] if a.startswith("-Xmx")] for s in ex["plan"]]
    assert flags == [["-Xmx17G"], ["-Xmx30G"]]              # the plan in the record is what started
    assert "-Xmx17G" in ex["argv"][0] and "-Xmx30G" in ex["argv"][0]
    assert res.params_used["ram_gb"] == 30                  # the last round's heap


async def test_default_heap_lowered_is_a_system_override_in_the_params(monkeypatch, tmp_path):
    _readings(monkeypatch, 20)                # no ram_gb asked for: the tool's own default is lowered
    res = await _run(_two_pass_spec(limits.HeapDecision("ionquant", 30, 4)), tmp_path)
    assert res.status == "completed", res.error_message
    assert res.params_used["ram_gb"] == 17
    adjusted = param_record.tool_adjustments({}, res.params_used, {"ram_gb"},
                                             heap=res.metadata["execution"]["heap"])
    assert adjusted == [{"k": "ram_gb", "from": None, "to": 17, "reason": "TOOL_ADJUSTED",
                         "by": "system", "rounds": [17, 17]}]


def test_param_record_shows_both_rounds_when_the_last_equals_the_request():
    heap = [{"planned_gb": 30, "started_gb": 17}, {"planned_gb": 30, "started_gb": 30}]
    adjusted = param_record.tool_adjustments({"ram_gb": 30}, {"ram_gb": 30}, {"ram_gb": 1}, heap=heap)
    assert adjusted == [{"k": "ram_gb", "from": 30, "to": 30, "reason": "TOOL_ADJUSTED",
                         "by": "system", "rounds": [17, 30]}]


def test_param_record_is_silent_when_every_round_started_as_planned():
    heap = [{"planned_gb": 30, "started_gb": 30}, {"planned_gb": 30, "started_gb": 30}]
    assert param_record.tool_adjustments({"ram_gb": 30}, {"ram_gb": 30}, {"ram_gb": 1}, heap=heap) == []


# --- 3 DEC-089 租约保留整段 -Xmx，不按 RSS 抵扣 -------------------------------------------------

def test_a_running_jvm_keeps_its_whole_heap_leased_whatever_it_has_grown_to(monkeypatch):
    rss = {"v": 25}                           # the JVM already holds all of its heap resident
    monkeypatch.setattr(limits, "tree_rss_bytes", lambda pid: rss["v"] * GIB, raising=False)
    monkeypatch.setattr(limits.psutil, "pid_exists", lambda pid: True)
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: int((40 - rss["v"]) * GIB))
    one, lease1 = limits.lease_heap(limits.HeapDecision("x", 25, 4))
    getattr(lease1, "attach", lambda pid: None)(4242)
    with pytest.raises(limits.InsufficientMemoryError):     # 15 free, all 25 still held: nothing is left
        limits.lease_heap(limits.HeapDecision("x", 25, 4))
    lease1.release()


# --- 2b 构建时就被压低的默认堆也要记（它比声明/估算的想要值小） ------------------------------------

def test_size_heap_remembers_what_the_sizing_wanted_before_free_memory_cut_it(monkeypatch):
    limits._jvm_sections.cache_clear()
    decision = limits.size_heap(8, tool="ionquant", total_mem_bytes=64 * GIB, available_bytes=10 * GIB)
    assert decision.heap_gb < decision.wanted_gb and decision.requested_gb is None


async def test_a_default_heap_cut_when_the_command_was_built_is_a_system_adjustment(monkeypatch, tmp_path):
    _readings(monkeypatch, 40)                # free enough now: the cut was made at build time
    res = await _run(_two_pass_spec(limits.HeapDecision("ionquant", 6, 4, wanted_gb=33)), tmp_path)
    assert res.status == "completed", res.error_message
    assert [(h["planned_gb"], h["started_gb"]) for h in res.metadata["execution"]["heap"]] == [(33, 6), (33, 6)]
    assert res.params_used["ram_gb"] == 6


async def test_msfragger_heap_cut_by_free_memory_remembers_the_budget_it_was_cut_from(
    tmp_path, out_dir, cap48, monkeypatch,
):
    from tests.service.test_msfragger_memory import _fasta, _params
    from topdown_agent.runtime import resource_gate
    from topdown_agent.service import jvm_heap, specs
    from topdown_agent.service.executors import script as wrapper_exec
    _readings(monkeypatch, 20)                # the budget (cap 48) allows 34; only ~17 fits
    spec = specs.TOOL_SPECS["msfragger-closed"]
    decl = spec.pack.meta["resources"]["jvm_heap"]
    plan = jvm_heap.evaluate_jvm_heap(decl, jvm_heap.JvmHeapInputs(tool=spec.name, params={}, inputs=()))
    assert plan.planned_mb == 34 * 1024
    lease = await resource_gate.GATE.lease_jvm_heap(plan)
    assert lease is not None
    try:
        heap_gb = jvm_heap.heap_mb_to_gb(lease.granted_mb)
        assert heap_gb < 20
    finally:
        lease.release()
    mz = tmp_path / "a.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")
    res = wrapper_exec.dry_run(spec, _params(_fasta(tmp_path / "db.fasta"), ram_gb=heap_gb), (mz,), out_dir)
    assert f"-Xmx{heap_gb}G" in res.inner_argv
