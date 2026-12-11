"""Bruker `.d` 是目录,只读源下必须能被 stage 到可写本地目录。

真实故障(2026-08-02):diaPASEF 用例在平台上 480 分钟跑不完、被掐断零产物,
而同一份 `.d`(798 MB)在本地 8 核只要 **1.94 分钟**,diaTracer 论文基准也只是
19.4 分钟/文件(32 核)。差 16 倍以上,不是工具慢。

根因:吃 `.d` 的工具 `staged_input_indexes` 全为空,直接从 `/bohr` 只读挂载读取。
Bruker `.d` 目录内含 `analysis.tdf`(SQLite,随机读)+ `analysis.tdf_bin`(大二进制,
大量 seek),在对象存储 FUSE 挂载上做这种随机 I/O 会慢几十倍;
先顺序拷到本地盘再处理,几十秒就能换掉几小时。

同时暴露一个真 bug:`_stage_input_path` 用 `shutil.copy2`,
**对目录直接抛 `IsADirectoryError`** —— 即便声明了 staging 也搬不动 `.d`。
"""
from __future__ import annotations

import os

import pytest

from tests._links import stands_for
from topdown_agent.service.execution import staging_io
from topdown_agent.service.execution.staging_io import _stage_input_path


def _readonly_parent(monkeypatch, parent):
    """模拟只读挂载:该目录写权限探测恒为 False(EROFS 语义,root 也不例外)。"""
    real_access = os.access

    def fake_access(path, mode, **kwargs):
        if mode == os.W_OK and os.fspath(path) == os.fspath(parent):
            return False
        return real_access(path, mode, **kwargs)

    monkeypatch.setattr(staging_io.os, "access", fake_access)


def test_readonly_bruker_d_directory_is_copied(tmp_path, monkeypatch):
    """只读源下的 `.d` 目录必须整体落地为真实目录,内容完整。"""
    mount = tmp_path / "bohr_mount"
    mount.mkdir()
    d = mount / "sample.d"
    d.mkdir()
    (d / "analysis.tdf").write_text("sqlite")
    (d / "analysis.tdf_bin").write_bytes(b"\x00" * 1024)
    nested = d / "sub"
    nested.mkdir()
    (nested / "extra.bin").write_bytes(b"\x01")

    _readonly_parent(monkeypatch, mount)

    out = tmp_path / "work"
    out.mkdir()
    staged = _stage_input_path(d, out)

    assert staged.is_dir(), "`.d` 必须落地成目录,不能是文件或软链"
    assert not staged.is_symlink(), "只读源下软链无意义——工具仍会走网络挂载读"
    assert (staged / "analysis.tdf").read_text() == "sqlite"
    assert (staged / "analysis.tdf_bin").stat().st_size == 1024
    assert (staged / "sub" / "extra.bin").exists(), "嵌套内容不能丢"


def test_writable_bruker_d_still_symlinks(tmp_path):
    """可写源保持软链,避免无谓地拷贝几 GB 的 `.d`。"""
    src_dir = tmp_path / "workdir"
    src_dir.mkdir()
    d = src_dir / "sample.d"
    d.mkdir()
    (d / "analysis.tdf").write_text("sqlite")

    out = tmp_path / "work"
    out.mkdir()
    staged = _stage_input_path(d, out)

    assert stands_for(staged, d)


def test_restaging_same_directory_refreshes_stale_copy(tmp_path, monkeypatch):
    """重复 stage 同一个 `.d` 不能复用中断/陈旧目录。"""
    mount = tmp_path / "bohr_mount"
    mount.mkdir()
    d = mount / "sample.d"
    d.mkdir()
    (d / "analysis.tdf").write_text("sqlite")

    _readonly_parent(monkeypatch, mount)

    out = tmp_path / "work"
    out.mkdir()
    from topdown_agent.service.execution.staging_io import _StagedPaths
    ledger = _StagedPaths(out)
    first = _stage_input_path(d, out, ledger=ledger)
    ledger.add(d, first)                    # what a run records after each item
    (first / "analysis.tdf").write_text("truncated")
    second = _stage_input_path(d, out, ledger=ledger)
    assert first == second
    assert (second / "analysis.tdf").read_text() == "sqlite"


def test_a_directory_nobody_recorded_is_not_deleted_to_restage(tmp_path, monkeypatch):
    """DEC-134: a real directory goes only when the ledger says this system built it."""
    mount = tmp_path / "bohr_mount"
    mount.mkdir()
    d = mount / "sample.d"
    d.mkdir()
    (d / "analysis.tdf").write_text("sqlite")
    _readonly_parent(monkeypatch, mount)
    out = tmp_path / "work"
    out.mkdir()
    first = _stage_input_path(d, out)
    (out / ".run" / "staging-created.json").unlink()    # DEC-140: a recorded copy is reclaimed; nobody recorded this one
    _stage_input_path(d, out)
    kept = list((out / ".staging-legacy").rglob("analysis.tdf"))
    assert len(kept) == 1 and kept[0].read_text() == "sqlite"
    assert (first / "analysis.tdf").read_text() == "sqlite" and (d / "analysis.tdf").exists()


@pytest.mark.parametrize("tool", ["diatracer", "diann"])
def test_d_capable_tools_stage_their_spectra(tool):
    """吃 `.d` 的工具必须声明 stage,否则会直接从只读挂载做随机 I/O。

    两个工具**不在**此列，各有其因:

    `msconvert` — 它的产物就是 `*.mzML`/`*.mzXML`，与自身输入扩展名重叠。
    staging 会让输入与输出撞同一路径，工具直接不写(实测 size/mtime 均不变)，
    convert 步 completed 却零产物(作业 23148885/23148936)。
    而 `.d` 的加速由 dia-features(diaTracer) 承担，六条 D16 证据无一经过 msconvert。
    由 test_staging_tools_never_have_output_patterns_overlapping_their_inputs 守住。

    `maxquant` — 它**有意**不声明 staging,由 `_build_maxquant_command` 自己复制
    真实文件，因为 MaxQuant 的 SDRF 仪器检测在软链 `.raw` 上会崩。
    那是既有的正确设计(见 test_maxquant_copies_inputs_itself)。
    """
    from topdown_agent.service import specs

    registry = getattr(specs, "TOOL_SPECS", None) or getattr(specs, "SPECS", None)
    spec = registry[tool]
    assert ".d" in spec.supported_input_extensions
    assert 0 in set(spec.staged_input_indexes), (
        f"{tool} 接受 .d 却不 stage 第 0 个输入——"
        "会直接读 /bohr 挂载,实测导致 480 分钟跑不完"
    )


def test_maxquant_declares_real_file_staging_for_bruker_d():
    """MaxQuant stages .d directories through platform place: real (no symlinks, which crash SDRF)."""
    from topdown_agent.service import specs

    registry = getattr(specs, "TOOL_SPECS", None) or getattr(specs, "SPECS", None)
    spec = registry["maxquant"]
    assert spec.staged_input_indexes == ()
    by_role = {slot.role: slot.place for slot in spec.inputs}
    assert by_role["spectra_bruker_d"] == "real"


def test_maxquant_platform_real_staging_handles_bruker_d(tmp_path):
    """Platform place: real staging copies a Bruker .d directory cleanly into output_dir."""
    from topdown_agent.runtime.models import InputSpec, InputType
    from topdown_agent.service import specs
    from topdown_agent.service.execution import staging_io

    d = tmp_path / "src" / "sample.d"
    d.mkdir(parents=True)
    (d / "analysis.tdf").write_text("sqlite")
    out = tmp_path / "out"
    out.mkdir()
    inp = InputSpec(path=str(d), input_type=InputType.PRIMARY, name=d.name)
    prepared, staged = staging_io._prepare_inputs(specs.TOOL_SPECS["maxquant"], (inp,), out, run_id="mq-d")
    dst = prepared[0]
    assert dst == out / "sample.d" and list(staged) == [dst]
    assert dst.is_dir() and not dst.is_symlink() and (dst / "analysis.tdf").read_text() == "sqlite"


def test_staged_directory_can_be_cleaned_up(tmp_path):
    """staged 的 `.d` 目录必须能被清理——`unlink()` 对目录会抛 IsADirectoryError。

    真实故障(2026-08-02,job 23147980):staging 修复让 `.d` 成功拷进工作目录、
    diaTracer 只花 1.25 分钟就跑完(对照修复前 480 分钟跑不完),
    但随后清理阶段崩在
    `IsADirectoryError: Is a directory: .../work/pasef_convert/xxx.d`
    ——整个作业因此失败。修 staging 却没修配套的清理,等于只做了一半。
    """
    from topdown_agent.service import staging

    out = tmp_path / "node"
    out.mkdir()
    d = out / "sample.d"
    d.mkdir()
    (d / "analysis.tdf").write_text("sqlite")
    staging.remove_staged(d, output_root=out, manifest=staging.manifest_of(out, d))
    assert not d.exists(), "目录形态的 staged 输入必须能被清理"

    f = out / "sample.mzML"
    f.write_text("spectra")
    staging.remove_staged(f, output_root=out, manifest=staging.manifest_of(out, f))
    assert not f.exists(), "文件形态照旧要能清理"

    # 已经不存在时静默返回,不抛——清理跑在 finally 里,不能掩盖真正的失败原因
    gone = out / "never-existed.d"
    assert staging.remove_staged(gone, output_root=out, manifest=staging.manifest_of(out, gone)) is False


# ---------------------------------------------------------------------------
# staged 输入不得混进产物
#
# 真实故障(作业 23148264, dag-03-r11):msconvert 声明了
# staged_input_indexes=(0,)(为让 `.d` 走本地盘),于是 mzML 输入的第 0 个也被
# 拷进了 work/convert/。_validate_msconvert_output 里写着 `del inputs`,
# 直接 glob 输出目录的 *.mzML,**把 staged 的输入当成了产物**;
# 清理阶段 _remove_staged 又把它删掉,于是下游拿到一个已被删除的路径:
#
#     InputError: spectra input does not exist:
#       /home/input_.../work/convert/spleen_dn09_rep1.mzML
#
# 这是 `.d` staging 修复引入的回归。修在 runner 层可一次覆盖所有工具——
# 逐个改 validate_output 既易漏又要求每个工具都记得排除。
# ---------------------------------------------------------------------------


def test_staging_tools_never_have_output_patterns_overlapping_their_inputs():
    """声明了 staging 的工具，产物模式不得与输入扩展名重叠。

    staging 把输入拷进**输出目录**。若该工具的产物又是同一类扩展名，两件事同时发生:

      1. 产物 glob 会把自己的输入捞回来当产物（作业 23148264）;
      2. 更致命——工具被要求把输出写到它正在读的那个文件上。
         实测 msconvert 在这种情况下直接不写:
             writing output file: /tmp/.../work/pxd000001.mzML
             运行后该文件 size/mtime 均未变
         于是 convert 步 completed 却零产物，下游报
         `required binding input from convert resolved no files`
         （作业 23148885/86/87/88、23148936）。

    这不是能靠过滤补救的——过滤只能决定那个文件算不算产物，
    而工具压根没产出东西。**唯一正确的做法是这类工具不要 staging。**

    msconvert 被 67 个模板使用，却从来不是 D16 的受益者
    （六条 `.d` 证据全部走 dia-features/diaTracer）——它的 staging 是投机加上去的，
    没解决任何已验证的问题，只带来了这个回归。
    """
    from topdown_agent.service import specs

    registry = getattr(specs, "TOOL_SPECS", None) or specs.SPECS
    offenders = []
    for name, spec in registry.items():
        if not getattr(spec, "staged_input_indexes", ()):
            continue
        exts = {e.lower() for e in (spec.supported_input_extensions or ())}
        for pattern in spec.expected_output_patterns or ():
            # 只看纯扩展名通配(*.mzML);带前后缀的(*_diatracer.mzML/report.tsv)
            # 不会与输入撞名。
            if pattern.startswith("*.") and f".{pattern[2:].lower()}" in exts:
                offenders.append(f"{name}: 输入含 {pattern[1:]}，产物模式 {pattern}")
    assert not offenders, (
        "这些工具的 staging 会让输入与产物撞名，工具将无法写出产物:\n  "
        + "\n  ".join(offenders)
    )


# ---------------------------------------------------------------------------
# 这里曾有 6 项测试，固定「把 staged 输入从产物列表里剔除」的过滤逻辑。
# 那条路走不通:过滤只能决定某个文件算不算产物，而真正的问题是工具在输入输出
# 撞路径时**压根没产出东西**(实测 msconvert 直接不写)。
#
# 正解是让这类工具不要 staging——由
# test_staging_tools_never_have_output_patterns_overlapping_their_inputs 守住。
# 过滤逻辑与这 6 项测试已一并删除。
# ---------------------------------------------------------------------------
