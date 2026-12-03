"""Links in tests, where making a symbolic link may need a privilege (desk-WLINK).

A normal user's token on Windows has no SeCreateSymbolicLinkPrivilege
(WinError 1314). The product no longer makes symbolic links there
(platform_layer.fs.link_or_copy); the tests below keep their meaning:

- `symlink_or_skip`: a test that *makes* a symbolic link to show the product
  refuses to follow one. Where the token cannot make one there is nothing to
  refuse; it still runs on Linux and under the elevated token on winpc.
- `is_link` / `stands_for`: what the product staged is linked, not copied (to
  that input) — a symbolic link on POSIX, hard links on Windows.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from topdown_agent.platform_layer import IS_WINDOWS

ERROR_PRIVILEGE_NOT_HELD = 1314


def symlink_or_skip(link: str | os.PathLike[str], target: str | os.PathLike[str],
                    target_is_directory: bool = False) -> None:
    """``os.symlink(target, link)``; skip where this token may not make one."""
    try:
        os.symlink(target, link, target_is_directory)
    except OSError as exc:
        if getattr(exc, "winerror", None) == ERROR_PRIVILEGE_NOT_HELD:
            pytest.skip("建符号链接要 SeCreateSymbolicLinkPrivilege，普通用户令牌没有（WinError 1314）；"
                        "用例在 Linux 与提权令牌下照测")
        raise


def is_link(staged: Path) -> bool:
    """`staged` was linked, not copied: a symlink (POSIX), a hard link (Windows)."""
    if not IS_WINDOWS:
        return staged.is_symlink()
    return not staged.is_symlink() and staged.is_file() and os.stat(staged).st_nlink > 1


def stands_for(staged: Path, src: Path) -> bool:
    """`staged` is `src` itself: a symlink to it (POSIX), its hard links (Windows)."""
    if not IS_WINDOWS:
        return staged.is_symlink() and staged.resolve() == src.resolve()
    if staged.is_symlink():
        return False
    if src.is_dir():
        files = [p for p in src.rglob("*") if p.is_file()]
        return staged.is_dir() and bool(files) and all(
            (staged / f.relative_to(src)).is_file()
            and os.path.samefile(staged / f.relative_to(src), f) for f in files)
    return staged.is_file() and os.path.samefile(staged, src)
