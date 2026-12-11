"""Linux filesystem primitives in topdown_agent.platform_layer.fs."""
from __future__ import annotations

import inspect
import os
import stat
from pathlib import Path

import pytest

from topdown_agent.platform_layer import fs


def test_platform_fs_has_no_windows_branches() -> None:
    for name in ("IS_WINDOWS", "_clone_windows", "_FSCTL_DUPLICATE_EXTENTS_TO_FILE", "_CLONE_ALIGN", "_CLONE_CHUNK"):
        assert not hasattr(fs, name), name
    assert "before_copy" not in inspect.signature(fs.link_or_copy).parameters


def test_posix_makes_the_symlink_it_always_made(tmp_path):
    (tmp_path / "a.mzML").write_text("spectra")
    assert fs.link_or_copy("a.mzML", tmp_path / "rel") == "symlink"
    assert os.readlink(tmp_path / "rel") == "a.mzML"          # src as given, relative too
    assert fs.link_or_copy(tmp_path / "a.mzML", tmp_path / "abs") == "symlink"
    assert os.readlink(tmp_path / "abs") == str(tmp_path / "a.mzML")
    assert fs.link_or_copy(tmp_path / "missing", tmp_path / "dangling") == "symlink"
    with pytest.raises(FileExistsError):
        fs.link_or_copy(tmp_path / "a.mzML", tmp_path / "abs")


def test_posix_mkdtemp_is_tempfiles(tmp_path):
    d = Path(fs.mkdtemp(prefix="smoke-x-", dir=tmp_path))
    assert d.parent == tmp_path and d.name.startswith("smoke-x-")
    assert stat.S_IMODE(d.stat().st_mode) == 0o700


def test_win_extended_path_prefixes_only_long_drive_or_unc_paths() -> None:
    short = r"C:\short\file.txt"
    assert fs.win_extended_path(short) == short
    already = "\\\\?\\" + "a" * 260
    assert fs.win_extended_path(already) == already
    long_drive = "C:/dir/sub/../" + "a" * 255 + "/file.txt"
    assert fs.win_extended_path(long_drive) == "\\\\?\\C:\\dir\\" + "a" * 255 + "\\file.txt"
    long_unc = "\\\\server\\share\\" + "b" * 250 + "\\sub\\..\\x"
    assert fs.win_extended_path(long_unc) == "\\\\?\\UNC\\server\\share\\" + "b" * 250 + "\\x"


def test_lstat_change_time_ns_posix_returns_st_ctime_ns(tmp_path: Path) -> None:
    f = tmp_path / "x.txt"
    f.write_text("hi", encoding="utf-8")
    st = os.lstat(f)
    assert fs.lstat_change_time_ns(f, st) == st.st_ctime_ns


def test_win_change_time_ns_reads_file_basic_info_and_closes_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ctypes

    closed: list[int] = []

    class _FakeKernel:
        def __init__(self, handle: int, ok: int, change_time: int) -> None:
            self.handle = handle
            self.ok = ok
            self.change_time = change_time

        def CreateFileW(self, *_args):
            return self.handle

        def GetFileInformationByHandleEx(self, _h, _cls, ptr, _sz):
            info = ctypes.cast(ptr, ctypes.POINTER(fs._FileBasicInfo)).contents
            info.ChangeTime = self.change_time
            return self.ok

        def CloseHandle(self, handle):
            closed.append(handle)
            return 1

    f = tmp_path / "sample.out"
    f.write_text("data", encoding="utf-8")
    st = os.lstat(f)

    got = fs._win_change_time_ns(f, kernel=_FakeKernel(42, 1, fs._WIN_EPOCH_100NS + 123_456))
    assert got == 123_456 * 100 and closed == [42]

    closed.clear()
    assert fs._win_change_time_ns(f, kernel=_FakeKernel(fs._INVALID_HANDLE_VALUE, 1, 1)) is None
    assert closed == []

    assert fs._win_change_time_ns(f, kernel=_FakeKernel(99, 0, fs._WIN_EPOCH_100NS + 1)) is None
    assert closed == [99]

    closed.clear()
    assert fs._win_change_time_ns(f, kernel=_FakeKernel(77, 1, 0)) is None
    assert closed == [77]

    monkeypatch.setattr(fs.sys, "platform", "win32")
    monkeypatch.setattr(fs, "_win_change_time_ns", lambda _p: 999_999)
    assert fs.lstat_change_time_ns(f, st) == 999_999
    monkeypatch.setattr(fs, "_win_change_time_ns", lambda _p: None)
    assert fs.lstat_change_time_ns(f, st) == st.st_ctime_ns
