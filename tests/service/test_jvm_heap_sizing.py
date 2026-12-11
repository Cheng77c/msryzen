"""JVM 堆默认值必须随机器内存伸缩,不能是固定数字。

真实故障(2026-07-31,作业 23136242/23136244/23136245):
Agent 按 Skill 建议把机型升到 c64_m128_cpu(128 GB)以防 OOM,MSFragger 仍然
``java.lang.OutOfMemoryError: Java heap space`` 挂掉。原因是 ``ram_gb`` 的
运行时兜底写死为 8,与机型无关——128 GB 的机器上 JVM 只拿到 8 GiB,
其余约 90 GiB 全程闲置。负载是 nonspecific 酶切 + NGLYCAN labile 搜索,
肽段索引本就极大,8 GiB 必炸。

同时暴露的第二处:``ParamDef("ram_gb", default=16)`` 声明 16,而行内兜底是 8。
ParamDef 的 default 只进 JSON schema(给 UI/Agent 看),运行时不会填进 params,
所以 Agent 不传该参数时赢的一直是 8——恰好是该 ParamDef 注释里点名"会 OOM"的值。

修法:兜底改为 ``max(工具声明的 default, 机器内存 * 安全比例)``。
显式传参仍然优先,机器小的时候不会低于工具原本声明的下限。
"""
from __future__ import annotations


from topdown_agent.service.limits import default_ram_gb
from topdown_agent.service import specs
import pytest


@pytest.fixture(autouse=True)
def _plenty_free_memory(monkeypatch):
    """这里模拟的是机器总量；启动时刻的可用内存另有测试（test_jvm_available_memory）。"""
    from topdown_agent.service import limits
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: 10**13)

GIB = 1024**3


def test_large_machine_scales_heap_up():
    """128 GB 机器上不能还是 8 GiB 堆——这正是 OOM 的直接原因。"""
    assert default_ram_gb(8, total_mem_bytes=128 * GIB) >= 64


def test_small_machine_keeps_declared_floor():
    """机器小的时候不得低于工具自己声明的默认值,避免把原本够用的配置改瘦。"""
    assert default_ram_gb(16, total_mem_bytes=8 * GIB) == 16


def test_leaves_headroom_for_offheap_and_os():
    """不能把整台机器的内存都给堆:JVM 堆外 + 系统还要活。"""
    sized = default_ram_gb(8, total_mem_bytes=128 * GIB)
    assert sized < 128, "堆不能等于或超过物理内存"
    assert sized <= int(128 * 0.8)


def test_monotonic_in_machine_size():
    """机器越大堆越大,不能出现升档反而变小。"""
    small = default_ram_gb(8, total_mem_bytes=32 * GIB)
    large = default_ram_gb(8, total_mem_bytes=128 * GIB)
    assert large > small


def test_result_is_int():
    """要拼进 ``-Xmx{n}G``,必须是整数,不能是 51.2 这种。"""
    assert isinstance(default_ram_gb(8, total_mem_bytes=100 * GIB), int)


def test_cgroup_cap_wins_over_host_meminfo(tmp_path, monkeypatch):
    """没有 lxcfs 时 /proc/meminfo 会露出宿主机内存,必须让 cgroup 限额说了算。

    否则按宿主机(比如 512 GiB)开堆,容器 cgroup 只有 32 GiB → 直接被 OOM kill,
    正是这个定档要防的那个后果。
    """
    from topdown_agent.service import limits

    cap = tmp_path / "memory.max"
    cap.write_text(str(32 * GIB))

    class FakeVM:
        total = 512 * GIB

    monkeypatch.setattr(limits.psutil, "virtual_memory", lambda: FakeVM())
    monkeypatch.setattr(limits.pathlib, "Path", lambda p: cap)

    assert limits._usable_mem_bytes() == 32 * GIB


def test_uncapped_cgroup_keeps_meminfo(tmp_path, monkeypatch):
    """cgroup v2 未设限时写的是字面量 ``max``,不能当成 0 把堆压到下限。"""
    from topdown_agent.service import limits

    cap = tmp_path / "memory.max"
    cap.write_text("max")

    class FakeVM:
        total = 64 * GIB

    monkeypatch.setattr(limits.psutil, "virtual_memory", lambda: FakeVM())
    monkeypatch.setattr(limits.pathlib, "Path", lambda p: cap)

    assert limits._usable_mem_bytes() == 64 * GIB


# ---------------------------------------------------------------------------
# 这里曾有 4 项测试，固定「把堆决策写进 fragger.params 注释」和「把堆值回写进
# params」两条诊断通道。两条**实测都是无效的**，测试却让它们看起来有保障：
#
#   · 注释通道:MSFragger 解析后重新输出规整的 key = value，注释被丢弃。
#     作业 23148271 的 stdout 里 `td_heap_decision` 命中 0 次。
#   · params 回写:声称「这份 dict 会进 summary.json」——实测 summary.json 里
#     `ram_gb` 出现 0 次。且回写给 build_command 引入了副作用，
#     同一 params 复用时会把上一次的堆固化下来(8 GiB 机器上因此拿到过 89 GiB)。
#
# 真正有效的观测通道:MSFragger 自己在 stdout 第一行打印
# `JVM started with N GB memory`。
#
# 两处实现与这 4 项测试已一并删除。留此说明是因为这个坑很容易重蹈——
# 下次想"给堆决策加个留痕"之前，先读这段。
# ---------------------------------------------------------------------------


def _normalized(tool: str, params: dict) -> dict:
    from topdown_agent.service.service import ToolService

    svc = ToolService()
    spec = _spec(tool)
    normalized, errors = svc._normalize_params(spec, params)
    assert not errors, errors
    return normalized


def _spec(tool: str):
    from topdown_agent.service import specs

    registry = getattr(specs, "TOOL_SPECS", None) or specs.SPECS
    return registry[tool]


def test_normalization_must_not_fill_ram_gb():
    """归一化**不得**给 ram_gb 填默认值，否则机型自适应永远轮不到。

    这是整个 bug 的根源:ParamDef 一旦声明 default，_normalize_params 就会把它
    写进 params，让 `params.get("ram_gb") or default_ram_gb(N)` 的 `or` 永远短路。
    谁要是给 ram_gb 重新加上 default，这条会立刻失败。
    """
    for tool in ("msfragger-closed", "peptideprophet", "msbooster"):
        assert "ram_gb" not in _normalized(tool, {}), (
            f"{tool} 的 ram_gb 又被填了默认值——机型自适应会重新变成死代码"
        )


def test_msfragger_heap_scales_with_machine_through_the_real_param_path(tmp_path):
    """128 GB 机型上 MSFragger 的 -Xmx 不能是 16G——这是作业 23148194 的 OOM 直因。"""
    from unittest.mock import patch

    from topdown_agent.service.executors import script as wrapper_exec

    mz = tmp_path / "x.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    params = _normalized("msfragger-closed", {})
    params.update(binary_path="/opt/f.jar", database_path="/opt/db.fas", _workspace_root=str(tmp_path))
    with patch("topdown_agent.service.limits._usable_mem_bytes",
               return_value=128 * GIB):
        cmd = wrapper_exec.dry_run(_spec("msfragger-closed"), params, (mz,), out).inner_argv
    xmx = next(t for t in cmd if t.startswith("-Xmx"))
    heap = int(xmx.removeprefix("-Xmx").rstrip("Gg"))
    assert heap >= 64, f"128 GB 机型上堆只有 {heap} GiB（作业 23148194 就是这样 OOM 的）"


def test_explicit_ram_gb_still_wins(tmp_path):
    """用户显式设定必须优先于机型自适应——不能把人为设的小堆偷偷放大。"""
    from unittest.mock import patch

    from topdown_agent.service.executors import script as wrapper_exec

    mz = tmp_path / "x.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    params = _normalized("msfragger-closed", {"ram_gb": 24})
    params.update(binary_path="/opt/f.jar", database_path="/opt/db.fas", _workspace_root=str(tmp_path))
    with patch("topdown_agent.service.limits._usable_mem_bytes",
               return_value=128 * GIB):
        cmd = wrapper_exec.dry_run(_spec("msfragger-closed"), params, (mz,), out).inner_argv
    assert "-Xmx24G" in cmd


def test_build_command_does_not_mutate_params(tmp_path):
    """build_command 不得改写传入的 params。

    曾经这里有一行 `params["ram_gb"] = ram_gb` 写回，理由是「runner 会把这个
    dict 带进 summary.json，便于事后追查堆是怎么定的」——实测 summary.json 里
    `ram_gb` 出现 0 次，该理由不成立。

    而副作用是真的:同一个 params 被复用时(节点验证脚本、未来任何按分片重复
    build 的路径)，第一次算出的堆会固化给后续调用——8 GiB 机器上因此拿到过
    89 GiB 的堆。堆大小必须每次按当时机型重算。
    """
    from unittest.mock import patch

    from topdown_agent.service.executors import script as wrapper_exec

    mz = tmp_path / "x.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    params = _normalized("msfragger-closed", {})
    params.update(binary_path="/opt/f.jar", database_path="/opt/db.fas", _workspace_root=str(tmp_path))
    before = dict(params)

    with patch("topdown_agent.service.limits._usable_mem_bytes",
               return_value=128 * GIB):
        wrapper_exec.dry_run(_spec("msfragger-closed"), params, (mz,), out)

    assert params == before, "build_command 改写了调用方的 params"


def test_heap_is_recomputed_per_machine_not_cached(tmp_path):
    """同一个 params 先后在两种机型上 build，堆必须各自按机型算。"""
    from unittest.mock import patch

    from topdown_agent.service.executors import script as wrapper_exec

    mz = tmp_path / "x.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")
    params = _normalized("msfragger-closed", {})
    params.update(binary_path="/opt/f.jar", database_path="/opt/db.fas", _workspace_root=str(tmp_path))

    def heap(mem_gib):
        out = tmp_path / f"out_{mem_gib}"
        out.mkdir(exist_ok=True)
        with patch("topdown_agent.service.limits._usable_mem_bytes",
                   return_value=mem_gib * GIB):
            cmd = wrapper_exec.dry_run(_spec("msfragger-closed"), params, (mz,), out).inner_argv
        x = next(t for t in cmd if t.startswith("-Xmx"))
        return int(x.removeprefix("-Xmx").rstrip("Gg"))

    big = heap(128)
    # 24 GiB: the job may use 19.2 GiB, so a 16 GB heap (the tool's floor) still
    # fits under the cap (MSF-MEM: below ~20 GiB the floor itself would be lowered).
    small = heap(24)
    assert big >= 64, f"128 GiB 机型堆只有 {big}"
    assert small == 16, f"24 GiB 机型该退到工具声明下限 16，实得 {small}（说明沿用了上一次的 {big}）"


# ── 并发定额与上限（债务 D1）────────────────────────────────────────────────
# 0.70 × 内存是**每进程**预算，暗含"同时只跑一个 JVM 工具"。252 GB 机器上它
# 给每个 MSFragger `-Xmx176G`，两个并发就承诺了 352 GB，cgroup 直接把它们杀掉。
# 所以预算要按最大并发数摊薄，再加一个单堆上限，两者都要有配置入口。

import pytest

from topdown_agent.service import limits


@pytest.fixture(autouse=True)
def _clean_jvm_config():
    """每项前后都清 `_jvm_sections` 的缓存，免得改过的 toml 串到别的测试。"""
    limits._jvm_sections.cache_clear()
    yield
    limits._jvm_sections.cache_clear()


def test_concurrency_splits_the_budget(monkeypatch):
    """允许 4 个 JVM 工具并发时，每个只拿四分之一——四个加起来才不超过预算。"""
    alone = default_ram_gb(8, total_mem_bytes=128 * GIB)
    monkeypatch.setenv(limits.JVM_MAX_CONCURRENCY_ENV, "4")
    shared = default_ram_gb(8, total_mem_bytes=128 * GIB)
    assert shared == int(128 * 0.70 / 4)
    assert 4 * shared <= int(128 * 0.70), "四个并发的总堆超过了整机预算"
    assert shared < alone, "并发定额没有起作用"


def test_cap_clamps_an_oversized_machine():
    """252 GB 机器上不能再开 176 GiB 的堆——这就是 D1 要治的那个数字。"""
    assert default_ram_gb(8, total_mem_bytes=252 * GIB) == limits.JVM_DEFAULT_HEAP_CAP_GB


def test_env_overrides_the_cap(monkeypatch):
    """环境变量是批处理脚本 / 容器规格唯一够得着的入口。"""
    monkeypatch.setenv(limits.JVM_HEAP_CAP_GB_ENV, "96")
    assert default_ram_gb(8, total_mem_bytes=252 * GIB) == 96


def test_toml_supplies_both_keys(tmp_path, monkeypatch):
    """tool_service.toml 的 [jvm] 段是随仓库走的那份配置。"""
    cfg = tmp_path / "tool_service.toml"
    cfg.write_text("[jvm]\nmax_concurrency = 2\nheap_cap_gb = 100\n", encoding="utf-8")
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    limits._jvm_sections.cache_clear()
    assert default_ram_gb(8, total_mem_bytes=252 * GIB) == int(252 * 0.70 / 2)  # 88 < 100
    assert default_ram_gb(8, total_mem_bytes=512 * GIB) == 100                  # 上限生效


def test_env_wins_over_toml(tmp_path, monkeypatch):
    cfg = tmp_path / "tool_service.toml"
    cfg.write_text("[jvm]\nheap_cap_gb = 100\n", encoding="utf-8")
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    monkeypatch.setenv(limits.JVM_HEAP_CAP_GB_ENV, "40")
    limits._jvm_sections.cache_clear()
    assert default_ram_gb(8, total_mem_bytes=252 * GIB) == 40


def test_a_tool_may_override_the_global_section(tmp_path, monkeypatch):
    """MSPathFinderT 那样吃内存的工具已经在 [tools.X.limits] 里放宽过 RSS，
    堆的上限同样要能按工具放宽。"""
    cfg = tmp_path / "tool_service.toml"
    cfg.write_text("[jvm]\nheap_cap_gb = 32\n\n[tools.msfragger-closed.jvm]\n"
                   "heap_cap_gb = 120\n", encoding="utf-8")
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    limits._jvm_sections.cache_clear()
    assert default_ram_gb(8, total_mem_bytes=252 * GIB) == 32
    assert default_ram_gb(8, total_mem_bytes=252 * GIB, tool="msfragger-closed") == 120


def test_declared_floor_survives_a_low_cap(monkeypatch):
    """上限压到工具声明值以下时，仍以声明值为准——沿用既有的"下限"语义，
    不让一个配置失误把原本够用的堆改瘦。"""
    monkeypatch.setenv(limits.JVM_HEAP_CAP_GB_ENV, "4")
    assert default_ram_gb(16, total_mem_bytes=252 * GIB) == 16


def test_nonsense_config_falls_back_to_the_defaults(monkeypatch):
    """并发数写成 0 会让堆除以零，写成 'many' 会抛 ValueError——
    定堆值不是能让工具起不来的地方。"""
    monkeypatch.setenv(limits.JVM_MAX_CONCURRENCY_ENV, "0")
    monkeypatch.setenv(limits.JVM_HEAP_CAP_GB_ENV, "many")
    assert default_ram_gb(8, total_mem_bytes=128 * GIB) == limits.JVM_DEFAULT_HEAP_CAP_GB


def test_the_chosen_heap_is_logged(caplog):
    """八个 JVM 工具里只有 MSFragger 自己打印堆大小，其余七个全靠这行日志。"""
    import logging
    with caplog.at_level(logging.INFO, logger="topdown_agent.service.limits"):
        default_ram_gb(8, total_mem_bytes=128 * GIB, tool="ionquant")
    logged = [r.getMessage() for r in caplog.records]
    assert any("-Xmx" in m and "ionquant" in m for m in logged), logged
