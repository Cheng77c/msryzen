"""WIN-FIX-F 修复一轮（cx 首轮 CX-1）：逐个 JVM 启动前现读、回退取已知最小读数、显式 ram_gb 受限、
并发合计不超过可用量、最低需求按估算器（msfragger）/声明值一半（其余）。"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.service import limits, specs, stepplan
from topdown_agent.service import msfragger_memory as mm
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import ToolSpec
from topdown_agent.service.tooldefs import hooks_module

GIB = 1024**3
PY = sys.executable
TOTAL = int(63.6 * GIB)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    limits._jvm_sections.cache_clear()
    monkeypatch.setattr(limits, "_usable_mem_bytes", lambda: TOTAL)
    getattr(limits, "_LEASES", {}).clear()
    yield
    getattr(limits, "_LEASES", {}).clear()
    limits._jvm_sections.cache_clear()


def _readings(monkeypatch, *values):
    it = iter(values)
    last = [values[-1]]

    def read():
        try:
            last[0] = next(it)
        except StopIteration:
            pass
        return int(last[0] * GIB)
    monkeypatch.setattr(limits, "available_mem_bytes", read)


# --- 1 逐个 JVM 启动前现读（真实 runner，两段程序） -------------------------------

def _two_pass_spec(decision: limits.HeapDecision, mark: list | None = None) -> ToolSpec:
    def build(params, inputs, out):
        limits.note_decision(decision)
        show = "import sys,time; time.sleep(0.2); print(sys.argv[1])"
        return stepplan.StepPlan((
            stepplan.run([PY, "-c", show, f"-Xmx{decision.heap_gb}G"]),
            stepplan.run([PY, "-c", show, f"-Xmx{decision.heap_gb}G"])))
    return ToolSpec(name="ionquant", default_binary=PY, version="0", supported_input_extensions=(),
                    param_defs={}, expected_output_patterns=(), build_command=build,
                    hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda i, p: None})


def _cfg() -> ToolServiceConfig:
    return ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)


async def _run(spec, tmp_path, params=None, tag="t"):
    return await run_tool_process(spec, (), tmp_path / f"out-{tag}",
                                  {"binary_path": PY, "run_id": tag, **(params or {})}, _cfg())


async def test_each_jvm_of_a_plan_reads_free_memory_when_it_starts(monkeypatch, tmp_path):
    _readings(monkeypatch, 40, 14)          # free memory fell while pass 1 ran
    res = await _run(_two_pass_spec(limits.HeapDecision("ionquant", 20, 4)), tmp_path)
    assert res.status == "completed", res.error_message
    assert Path(res.log_file).read_text().split() == ["-Xmx20G", "-Xmx11G"]


async def test_a_start_with_too_little_free_refuses_in_words_and_starts_nothing(monkeypatch, tmp_path):
    _readings(monkeypatch, 40, 5)
    res = await _run(_two_pass_spec(limits.HeapDecision("ionquant", 20, 8)), tmp_path)
    assert res.status == "failed" and res.error_code == "RESOURCE_LIMIT_EXCEEDED"
    assert "可用内存不足" in res.error_message and "8 GB" in res.error_message
    assert Path(res.log_file).read_text().split() == ["-Xmx20G"]    # pass 2 never started


async def test_explicit_ram_gb_lowered_at_start_is_written_back_for_the_parameter_record(monkeypatch, tmp_path):
    _readings(monkeypatch, 20)
    res = await _run(_two_pass_spec(limits.HeapDecision("ionquant", 30, 4, requested_gb=30)),
                     tmp_path, params={"ram_gb": 30})
    assert res.status == "completed", res.error_message
    assert res.params_used["ram_gb"] == 17
    assert res.metadata["execution"]["heap"][0]["reason"] == "AVAILABLE_MEMORY"


# --- 2 回退不丢已知读数、总量读取异常也兜住 --------------------------------------------

def test_a_failing_commit_read_keeps_the_physical_reading(monkeypatch):
    import psutil

    monkeypatch.setattr(psutil, "virtual_memory",
                        lambda: SimpleNamespace(available=1 * GIB, total=8 * GIB))

    def boom():
        raise OSError("GlobalMemoryStatusEx failed")
    monkeypatch.setattr(limits, "_windows_commit_available_bytes", boom)
    assert limits.available_mem_bytes() == 1 * GIB      # not 4 GiB (half of the total)


def test_unreadable_total_never_raises_in_sizing(monkeypatch):
    def boom():
        raise RuntimeError("psutil")
    monkeypatch.setattr(limits, "_usable_mem_bytes", boom)
    assert limits.size_heap(8, tool="crystalc", available_bytes=None, total_mem_bytes=None).heap_gb >= 8


def test_msfragger_plan_survives_an_unreadable_total(monkeypatch, tmp_path):
    def boom():
        raise RuntimeError("psutil")
    monkeypatch.setattr(limits, "_usable_mem_bytes", boom)
    _readings(monkeypatch, 40)
    plan = hooks_module("msfragger-closed")._msfragger_memory_plan({}, "", tmp_path / "none.fasta", None)
    assert plan.feasible and plan.heap_gb >= 8


# --- 4 显式 ram_gb 也受可用内存约束（七个 JVM 工具共用 _jvm_ram） ---------------------------

@pytest.mark.parametrize("tool,declared", [("crystalc", 8), ("ionquant", 8), ("ptmshepherd", 16),
                                           ("diaumpire", 12), ("diatracer", 16), ("tmtintegrator", 16),
                                           ("msbooster", 16)])
def test_explicit_ram_gb_is_lowered_to_what_is_free_and_recorded(monkeypatch, tool, declared):
    _readings(monkeypatch, 20)
    params = {"ram_gb": 40}
    assert specs._jvm_ram(params.get("ram_gb"), declared, tool) == 17
    got = limits.take_decision()
    assert got.requested_gb == 40 and got.heap_gb == 17     # the runner writes ram_gb=17 into the run (TOOL_ADJUSTED)
    assert params == {"ram_gb": 40}, "the builder must not change what it was given"


def test_explicit_ram_gb_below_the_minimum_is_refused(monkeypatch):
    _readings(monkeypatch, 5)
    with pytest.raises(limits.InsufficientMemoryError):
        specs._jvm_ram({"ram_gb": 40}, 16, "diatracer")


def test_unset_ram_gb_is_not_recorded_as_requested(monkeypatch):
    _readings(monkeypatch, 20)
    params: dict = {}
    specs._jvm_ram(params.get("ram_gb"), 16, "diatracer")
    assert params == {} and limits.take_decision().requested_gb is None


# --- 5 并发：峰值合计不超过可用量 --------------------------------------------------------

def test_second_start_sees_the_first_ones_unused_heap(monkeypatch):
    _readings(monkeypatch, 40)
    one, lease1 = limits.lease_heap(limits.HeapDecision("msfragger-closed", 20, 8))
    two, lease2 = limits.lease_heap(limits.HeapDecision("msfragger-closed", 20, 8))
    assert one == 20 and two == 17                           # 40 - 20 (held) -> 20 free -> 17
    assert one + two <= 40 - 3
    lease1.release(); lease2.release()


async def test_two_real_jobs_admitted_together_do_not_promise_more_than_is_free(monkeypatch, tmp_path):
    _readings(monkeypatch, 30)                               # constant: neither job has grown yet
    spec = lambda: ToolSpec(  # noqa: E731
        name="ionquant", default_binary=PY, version="0", supported_input_extensions=(), param_defs={},
        expected_output_patterns=(),
        build_command=lambda p, i, out: (limits.note_decision(limits.HeapDecision("ionquant", 25, 8))
                                         or [PY, "-c", "import sys,time; time.sleep(1.5); print(sys.argv[1])", "-Xmx25G"]),
        hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda i, p: None})
    a, b = await asyncio.gather(_run(spec(), tmp_path, tag="a"), _run(spec(), tmp_path, tag="b"))
    started = [int(Path(r.log_file).read_text().split()[0][4:-1])
               for r in (a, b) if r.status == "completed"]
    # WINFIX-G5: the second waits for the first's lease instead of being refused; that the two
    # heaps are never promised at once is checked in test_winfix_g5_jvm_wait.
    assert started == [25, 25], [r.error_message for r in (a, b)]


# --- 6 最低需求：估算器（msfragger）与声明值一半（其余），文案数字与判定一致 ---------------------

def _estimate(peptides, mod):
    return mm.IndexEstimate(peptides=peptides, modified_peptides=mod, sampled_peptides=1000)


def test_msfragger_minimum_comes_from_the_estimator_at_the_planned_split():
    est = _estimate(80_000_000, 400_000_000)               # one part needs ~ 40 GB with its margin
    whole = mm.plan_memory(requested_gb=None, floor_gb=16, budget_bytes=200 * GIB, estimate=est,
                           split_available=True)
    assert whole.slices == 1 and whole.min_gb == int(-(-mm.heap_needed_gb(80_000_000, 400_000_000) // 1.25))
    cut = mm.plan_memory(requested_gb=None, floor_gb=16, budget_bytes=24 * GIB, estimate=est,
                         split_available=True)
    assert cut.slices > 1 and cut.min_gb < whole.min_gb     # a split lowers what one part needs


def test_tools_without_an_estimator_keep_half_of_the_declared_floor():
    assert limits.size_heap(16, tool="diatracer", available_bytes=30 * GIB, total_mem_bytes=TOTAL).min_gb == 8


def test_refusal_numbers_match_the_decision_boundary(monkeypatch):
    """文案里的「可用要在约 N GB 以上」就是判定线：N 放行，N-1 拒绝。"""
    need = limits.available_gib_for_heap(8)
    limits.require_fit("msfragger-closed", 8, need * GIB)
    with pytest.raises(limits.InsufficientMemoryError) as ei:
        limits.require_fit("msfragger-closed", 8, (need - 1) * GIB)
    assert f"约 {need} GB 以上" in str(ei.value) and "8 GB 的 Java 堆" in str(ei.value)
