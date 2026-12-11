"""WIN-FIX-F：JVM 堆同时受「启动时刻的可用内存」约束；JVM 内存失败时原话取对行。

真实故障（winpc，2026-10-05，g1x-winpc l2/msfmem）：总量 63.6 GB、可用约 20-40 GB，
堆按总量定成 -Xmx45G，JVM 起不来（页面文件太小），工具原话却引用了无关的
「ext folder with timsdata…」行。
"""
from __future__ import annotations

import pytest

from topdown_agent.runtime import resource_gate
from topdown_agent.service import failure_words, hookkit, jvm_heap, limits
from topdown_agent.service.specs import TOOL_SPECS

GIB = 1024**3
TOTAL = int(63.6 * GIB)


@pytest.fixture(autouse=True)
def _clean():
    limits._jvm_sections.cache_clear()
    yield
    limits._jvm_sections.cache_clear()


def test_heap_stays_within_available_minus_margin():
    """总量 63.6G、可用 20G：堆不超过 可用 - 余量（=17），而不是按总量的 44。"""
    heap = limits.default_ram_gb(8, total_mem_bytes=TOTAL, available_bytes=20 * GIB)
    assert heap <= 17
    assert heap == 17


def test_ample_free_memory_changes_nothing():
    assert limits.default_ram_gb(8, total_mem_bytes=TOTAL, available_bytes=60 * GIB) == 44


def test_refuses_below_minimum_need_with_written_error():
    """可用低于工具最低需求（声明 16 的一半=8）：不启动，书面说明需要多少/现有多少/怎么办。"""
    with pytest.raises(limits.InsufficientMemoryError) as ei:
        limits.default_ram_gb(16, total_mem_bytes=TOTAL, available_bytes=6 * GIB, tool="msfragger-closed")
    msg = str(ei.value)
    assert "8 GB" in msg and "6.0 GB" in msg and "msfragger-closed" in msg
    assert "关闭" in msg


def test_between_minimum_and_floor_runs_with_what_fits():
    """可用 12G（余量后 9）：低于声明 16 但够最低需求 8，用 9 起，不拒绝。"""
    assert limits.default_ram_gb(16, total_mem_bytes=TOTAL, available_bytes=12 * GIB) == 9


def test_reading_is_taken_at_each_call_not_cached(monkeypatch):
    """排队之后才启动：每次调用都读当时的可用量。"""
    reads = iter([40 * GIB, 20 * GIB])
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: next(reads))
    monkeypatch.setattr(limits, "_usable_mem_bytes", lambda: TOTAL)
    first = limits.default_ram_gb(8)
    second = limits.default_ram_gb(8)
    assert (first, second) == (36, 17)


def test_preview_neither_reads_nor_refuses(monkeypatch):
    """校验预览不启动任何东西：不读内存、不因内存报错。"""
    def boom():
        raise AssertionError("preview must not read free memory")
    monkeypatch.setattr(limits, "available_mem_bytes", boom)
    monkeypatch.setattr(limits, "_usable_mem_bytes", lambda: TOTAL)
    with hookkit.preview():
        assert limits.default_ram_gb(16) == 44


def test_unreadable_memory_falls_back_conservatively_and_never_raises(monkeypatch):
    """psutil 抛异常：不让提交整体失败；按可用 = 可用总量的一半（保守）。"""
    import psutil

    def bad(*a, **k):
        raise RuntimeError("psutil broke")
    monkeypatch.setattr(psutil, "virtual_memory", bad)
    monkeypatch.setattr(limits, "_usable_mem_bytes", lambda: TOTAL)
    assert limits.available_mem_bytes() == int(TOTAL * 0.5)


def test_windows_takes_the_smaller_of_physical_and_commit(monkeypatch):
    """winpc 现场：物理可用 42.9G，提交余量 38.8G；JVM 堆提交撞的是后者。"""
    from types import SimpleNamespace

    import psutil
    monkeypatch.setattr(psutil, "virtual_memory",
                        lambda: SimpleNamespace(available=int(42.9 * GIB), total=TOTAL))
    monkeypatch.setattr(limits, "_windows_commit_available_bytes", lambda: int(38.8 * GIB))
    got = limits.available_mem_bytes()
    assert got <= int(38.8 * GIB) + 1
    monkeypatch.setattr(limits, "_windows_commit_available_bytes", lambda: None)
    assert limits.available_mem_bytes() == int(42.9 * GIB)


async def test_msfragger_heap_follows_free_memory(monkeypatch, tmp_path):
    """msfragger：模板要 45G，可用 20G 时 -Xmx 压到 17；可用 50G 时给到 44（总量口径不变）。"""
    monkeypatch.setattr(limits, "_usable_mem_bytes", lambda: TOTAL)
    spec = TOOL_SPECS["msfragger-closed"]
    decl = spec.pack.meta["resources"]["jvm_heap"]
    params = {"ram_gb": 45}
    heaps = {}
    for free in (20, 50):
        monkeypatch.setattr(limits, "available_mem_bytes", lambda f=free: f * GIB)
        plan = jvm_heap.evaluate_jvm_heap(decl, jvm_heap.JvmHeapInputs(tool=spec.name, params=params, inputs=()))
        lease = await resource_gate.GATE.lease_jvm_heap(plan)
        assert lease is not None
        try:
            heaps[free] = jvm_heap.heap_mb_to_gb(lease.granted_mb)
        finally:
            lease.release()
    assert heaps[20] <= 17 and heaps[50] > heaps[20]


async def test_msfragger_refuses_when_nearly_nothing_is_free(monkeypatch, tmp_path):
    monkeypatch.setattr(limits, "_usable_mem_bytes", lambda: TOTAL)
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: 5 * GIB)
    spec = TOOL_SPECS["msfragger-closed"]
    decl = spec.pack.meta["resources"]["jvm_heap"]
    plan = jvm_heap.evaluate_jvm_heap(decl, jvm_heap.JvmHeapInputs(tool=spec.name, params={}, inputs=()))
    with pytest.raises(limits.InsufficientMemoryError):
        await resource_gate.GATE.lease_jvm_heap(plan)


# --- 原话选取：winpc 那次真实输出做样本 ------------------------------------

_WINPC_LOG = [
    "MSFragger version MSFragger-4.3",
    "2026-10-05 01:41:30 ERROR - JNA could not load native Bruker library",
    "2026-10-05 01:41:30 ERROR - The ext folder with timsdata-2-21-0-4.dll (Win) or libtimsdata-2-21-0-4.so (Linux) is needed. If you are using an old ext folder, please upgrade.",
    "OpenJDK 64-Bit Server VM warning: INFO: os::commit_memory(0x000001e29a000000, 3221225472, 0) failed; error='页面文件太小，无法完成操作。' (DOS error/errno=1455)",
    "#",
    "# There is insufficient memory for the Java Runtime Environment to continue.",
    "# Native memory allocation (mmap) failed to map 3221225472 bytes. Error detail: G1 virtual space",
    "# An error report file with more information is saved as:",
    "subprocess.CalledProcessError: Command '['C:\\\\ProgramData\\\\java.exe', '-Xmx45G', '-jar']' returned non-zero exit status 1.",
]


def test_memory_failure_quote_leads_with_the_memory_lines_and_keeps_the_rest_after():
    said = failure_words.tool_words(None, "/nonexistent",
                                    _WINPC_LOG + ["ERROR - cannot open the database file db.fasta"])
    assert "insufficient memory for the Java Runtime" in said
    assert "页面文件太小" in said
    assert "Native memory allocation" in said
    # the tool's other failure lines are not swallowed: they follow
    assert said.index("页面文件太小") < said.index("cannot open the database")


def test_without_a_memory_failure_other_error_lines_still_quoted():
    said = failure_words.tool_words(None, "/nonexistent", _WINPC_LOG[:3])
    assert "ext folder" in said


@pytest.mark.parametrize("line", [
    "There is insufficient memory for the Java Runtime Environment to continue.",
    "The paging file is too small for this operation to complete.",
    "Exception in thread \"main\" java.lang.OutOfMemoryError: Java heap space",
])
def test_each_memory_phrase_leads_the_quote(line):
    said = failure_words.tool_words(None, "/nonexistent",
                                    ["ERROR - ext folder with timsdata is needed", line])
    assert said.index(line.split()[1][:5]) < said.index("ext folder")


# --- cx 的样本：JVM 参数提示行不是内存失败，不能吞掉真正的错误 --------------------

_CX_LOG = ["INFO: use -XX:+HeapDumpOnOutOfMemoryError for diagnostics",
           "2026-10-05 02:49:17 ERROR - database file does not exist: db.fasta"]


def test_jvm_flag_hint_does_not_hide_the_real_error():
    said = failure_words.tool_words(None, "/nonexistent", _CX_LOG)
    assert "database file does not exist" in said


def test_flag_hint_beside_a_real_memory_failure_is_not_quoted_as_one():
    log = _CX_LOG + ["# There is insufficient memory for the Java Runtime Environment to continue."]
    said = failure_words.tool_words(None, "/nonexistent", log)
    assert said.startswith("# There is insufficient memory")
    assert "database file does not exist" in said


def test_hint_line_naming_the_oom_class_is_not_a_failure():
    log = ["INFO: a java.lang.OutOfMemoryError will write a dump: use -XX:+HeapDumpOnOutOfMemoryError",
           "2026-10-05 02:49:17 ERROR - database file does not exist: db.fasta"]
    said = failure_words.tool_words(None, "/nonexistent", log)
    assert said.startswith("INFO") is False or said.index("database") < said.index("INFO")
    assert "database file does not exist" in said
    assert not failure_words._is_memory_failure(log[0])
