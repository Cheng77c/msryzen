"""只读源(Bohrium /bohr dataset 挂载)必须 copy 而非 symlink。

真实故障:MSFragger 在输入文件同目录写 ``<stem>_uncalibrated.mzBIN`` 和 ``.fragtmp``。
输入若是指向只读挂载的软链,写入会沿软链解析到只读真实路径 →
``Read-only file system`` → search 步 exit 1（2026-07-31 e2e job 23134399）。

软链**创建本身**在可写的 output_root 里是成功的,所以 ``except OSError`` 兜不住;
必须在 staging 前判断源目录是否可写。

判定用 ``os.access(src.parent, os.W_OK)``:对**只读挂载**的文件系统,即使进程是 root
也返回 False(EROFS),这正是 ``/bohr`` 数据集挂载的情形。注意它对**仅权限位只读**的目录
在 root 下会返回 True——所以下面用 monkeypatch 固定分支逻辑,不依赖运行用户。

该修复曾在另一分支(commit 1947a7d)实现但从未合入本分支,线上镜像因此仍会崩。
本测试固定住行为,防止再次丢失。
"""
from __future__ import annotations


import os
import stat

import pytest

from tests._links import stands_for
from topdown_agent.service.execution import staging_io
from topdown_agent.service.execution.staging_io import _stage_input_path


def test_readonly_source_is_copied_not_symlinked(tmp_path, monkeypatch):
    """源目录不可写时必须落地为真实文件,且旁边能写中间产物。"""
    source_dir = tmp_path / "bohr_mount"
    source_dir.mkdir()
    src = source_dir / "sample.mzML"
    src.write_text("spectra")

    real_access = os.access

    def fake_access(path, mode, **kwargs):
        # 模拟只读挂载:该目录的写权限探测恒为 False(EROFS 语义,root 也不例外)
        if mode == os.W_OK and os.fspath(path) == os.fspath(source_dir):
            return False
        return real_access(path, mode, **kwargs)

    monkeypatch.setattr(staging_io.os, "access", fake_access)

    output_root = tmp_path / "work"
    output_root.mkdir()
    staged = _stage_input_path(src, output_root)

    assert staged.exists()
    assert not staged.is_symlink(), "只读源必须 copy;软链会让工具写到只读真实路径上"
    assert staged.read_text() == "spectra"

    # 工具要能在 staged 文件旁边写中间产物(MSFragger 的 .fragtmp/_uncalibrated.mzBIN)
    sibling = staged.with_suffix(".fragtmp")
    sibling.write_text("scratch")
    assert sibling.exists()


def test_writable_source_still_symlinks(tmp_path):
    """可写源保持软链,避免无谓拷贝大谱图。"""
    source_dir = tmp_path / "workdir"
    source_dir.mkdir()
    src = source_dir / "sample.mzML"
    src.write_text("spectra")

    output_root = tmp_path / "work"
    output_root.mkdir()
    staged = _stage_input_path(src, output_root)

    assert stands_for(staged, src)


@pytest.mark.skipif(getattr(os, "geteuid", lambda: -1)() == 0, reason="root 无视目录权限位,只读挂载才触发 EROFS")
def test_permission_bits_readonly_dir_is_copied(tmp_path):
    """非 root 环境下,权限位只读的目录也应触发 copy 分支。"""
    source_dir = tmp_path / "mount"
    source_dir.mkdir()
    src = source_dir / "sample.mzML"
    src.write_text("spectra")
    source_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)

    output_root = tmp_path / "work"
    output_root.mkdir()
    try:
        staged = _stage_input_path(src, output_root)
        assert not staged.is_symlink()
    finally:
        source_dir.chmod(stat.S_IRWXU)
