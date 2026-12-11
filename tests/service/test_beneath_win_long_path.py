"""Tests verifying Windows extended-length path handling in _beneath_win and beneath_io."""
from __future__ import annotations

import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests._links import symlink_or_skip
from topdown_agent.platform_layer import fd as fd_helpers
from topdown_agent.service import _beneath_win, beneath_io


def test_win_io_path_adds_extended_prefix_only_at_threshold() -> None:
    """_win_io_path prefixes >=240-char drive/UNC paths on Windows and leaves others unchanged."""
    short_drive = r"C:\Users\demo\short.txt"
    assert _beneath_win._win_io_path(short_drive, windows=True) == short_drive

    long_rel = "\\".join(["seg_" + "a" * 30 for _ in range(8)])
    long_drive = f"C:\\base\\{long_rel}\\file.json"
    assert len(long_drive) >= 240
    assert _beneath_win._win_io_path(long_drive, windows=True) == "\\\\?\\" + long_drive

    long_unc = f"\\\\srv\\share\\{long_rel}\\file.json"
    assert _beneath_win._win_io_path(long_unc, windows=True) == "\\\\?\\UNC\\" + long_unc[2:]

    already = "\\\\?\\" + long_drive
    slashed_verbatim = "//?/C:/base/" + long_rel.replace("\\", "/") + "/file.json"
    assert _beneath_win._win_io_path(already, windows=True) == already
    assert _beneath_win._win_io_path(slashed_verbatim, windows=True) == already
    assert _beneath_win._win_io_path(long_drive, windows=False) == long_drive


@pytest.mark.parametrize("bad_name", ["", ".", "..", ".. ", ". ", "   ", "..."])
def test_check_single_name_rejects_trailing_dots_and_spaces(bad_name: str) -> None:
    """Win32 strips trailing spaces/dots from components, so '.. ' must be refused."""
    with pytest.raises(beneath_io.BeneathPathError):
        _beneath_win._check_single_name(bad_name)


@pytest.mark.parametrize("force_win_backend", [False, True])
def test_beneath_io_write_and_read_text_beyond_max_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, force_win_backend: bool,
) -> None:
    """beneath_io atomic write, read, fstat_fd, and has_link_entry succeed >260 chars across backends."""
    if force_win_backend:
        monkeypatch.setattr(fd_helpers, "use_dir_fd", lambda: False)

    root = tmp_path / ("root_" + "r" * 40)
    root.mkdir()
    deep_dir = "d" * 60 + "/" + "e" * 60 + "/" + "f" * 60
    rel = f"{deep_dir}/" + "long_record_" + "x" * 80 + ".json"
    assert len(str(root / rel)) > 280

    beneath_io.write_text_atomic(root, rel, '{"ok": true}\n', mode=0o600, mkdir_parents=True, sync=True)
    assert beneath_io.read_text(root, rel) == '{"ok": true}\n'

    leaf_fd = beneath_io.open_read(root, rel)
    try:
        assert beneath_io.fstat_fd(leaf_fd).st_size == len('{"ok": true}\n')
    finally:
        os.close(leaf_fd)

    parent_dir = (root / deep_dir).resolve()
    parent_fd = beneath_io.open_dir(root, deep_dir)
    try:
        assert beneath_io.has_link_entry(parent_fd, parent_dir) is False
    finally:
        os.close(parent_fd)


def test_replace_win_file_clears_single_link_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows replace retries after clearing readonly on a single-link regular file."""
    src = tmp_path / "tmp.txt"
    dst = tmp_path / "dst.txt"
    src.write_text("new", encoding="utf-8")
    dst.write_text("old", encoding="utf-8")
    dst.chmod(stat.S_IREAD)
    try:
        modes_seen: list[int] = []
        attempts = {"n": 0}
        real_chmod = os.chmod

        def fake_chmod(p: str | os.PathLike[str], mode: int, **kwargs: object) -> None:
            modes_seen.append(mode)
            real_chmod(p, mode, **kwargs)  # type: ignore[arg-type]: forwards optional follow_symlinks keyword

        def flaky_replace(a: str | os.PathLike[str], b: str | os.PathLike[str]) -> None:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise PermissionError(13, "WinError 5 simulated")
            os.replace(a, b)

        monkeypatch.setattr(_beneath_win.os, "chmod", fake_chmod)
        _beneath_win._replace_win_file(
            str(src), str(dst), flaky_replace, beneath_io.BeneathPathError, windows=True,
        )
        assert attempts["n"] == 2
        assert modes_seen and (modes_seen[0] & stat.S_IWRITE)
        assert dst.read_text(encoding="utf-8") == "new"
    finally:
        if dst.exists():
            dst.chmod(stat.S_IREAD | stat.S_IWRITE)


def test_replace_win_file_guards_hardlinks_links_and_restores_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_replace_win_file never chmods hardlinks/symlinks and restores readonly on failure."""
    hard_src = tmp_path / "hard_tmp.txt"
    hard_dst = tmp_path / "hard_dst.txt"
    hard_src.write_text("x", encoding="utf-8")
    hard_dst.write_text("old", encoding="utf-8")
    os.link(hard_dst, tmp_path / "hard_peer.txt")
    chmod_calls: list[str] = []
    monkeypatch.setattr(_beneath_win.os, "chmod", lambda p, m: chmod_calls.append(str(p)))
    monkeypatch.setattr(
        _beneath_win.os, "stat",
        lambda p, follow_symlinks=False: SimpleNamespace(st_mode=stat.S_IFREG | stat.S_IREAD, st_nlink=2),
    )
    def deny(_a: str | os.PathLike[str], _b: str | os.PathLike[str]) -> None:
        raise PermissionError(13, "denied")
    with pytest.raises(PermissionError):
        _beneath_win._replace_win_file(
            str(hard_src), str(hard_dst), deny, beneath_io.BeneathPathError, windows=True,
        )
    assert chmod_calls == []

    link_dst = tmp_path / "link_dst.txt"
    symlink_or_skip(link_dst, tmp_path / "missing_target.txt")
    with pytest.raises(beneath_io.BeneathPathError):
        _beneath_win._replace_win_file(
            str(hard_src), str(link_dst), deny, beneath_io.BeneathPathError, windows=True,
        )
    assert chmod_calls == []

    restored: list[int] = []
    monkeypatch.setattr(_beneath_win.os, "chmod", lambda p, m: restored.append(m))
    ro_mode = stat.S_IFREG | stat.S_IREAD
    monkeypatch.setattr(
        _beneath_win.os, "stat",
        lambda p, follow_symlinks=False: SimpleNamespace(st_mode=ro_mode, st_nlink=1),
    )
    with pytest.raises(PermissionError):
        _beneath_win._replace_win_file(
            str(hard_src), str(hard_dst), deny, beneath_io.BeneathPathError, windows=True,
        )
    assert restored == [ro_mode | stat.S_IWRITE, ro_mode]
