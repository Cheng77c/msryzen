"""Tests verifying Windows no-getcwd path resolution in path_bounds."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from topdown_agent import path_bounds as pb


def test_resolve_windows_abs_never_calls_getcwd_and_resolves_links(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_resolve_windows_abs handles existing, missing, UNC, and link targets without os.getcwd."""
    monkeypatch.setattr(os, "getcwd", lambda: (_ for _ in ()).throw(AssertionError("os.getcwd called")))

    def fake_final(cur: str) -> str:
        norm = cur.rstrip("\\")
        mapping = {
            r"C:\base\sub": r"\\?\C:\real\sub",
            r"C:\base\unc_mount": r"\\?\UNC\srv\share\root",
            r"C:\escape": r"\\?\C:\real_escape",
        }
        if norm in mapping:
            return mapping[norm]
        raise FileNotFoundError(norm)

    def fake_is_link(cur: str) -> bool:
        return cur in {r"C:\base\dangling", r"C:\base\loop_a", r"C:\base\loop_b"}

    def fake_readlink(cur: str) -> str:
        if cur == r"C:\base\dangling":
            return r"\\?\C:\escape\missing"
        if cur == r"C:\base\loop_a":
            return r"C:\base\loop_b"
        if cur == r"C:\base\loop_b":
            return r"C:\base\loop_a"
        raise OSError(cur)

    resolved = pb._resolve_windows_abs(
        r"C:\base\sub\missing\file.md",
        finalpath_fn=fake_final,
        is_link_fn=fake_is_link,
        readlink_fn=fake_readlink,
    )
    assert str(resolved) == r"C:\real\sub\missing\file.md"

    unc_resolved = pb._resolve_windows_abs(
        r"C:\base\unc_mount\note.md",
        finalpath_fn=fake_final,
        is_link_fn=fake_is_link,
        readlink_fn=fake_readlink,
    )
    assert str(unc_resolved) == r"\\srv\share\root\note.md"

    dangling_resolved = pb._resolve_windows_abs(
        r"C:\base\dangling\leaf.md",
        finalpath_fn=fake_final,
        is_link_fn=fake_is_link,
        readlink_fn=fake_readlink,
    )
    assert str(dangling_resolved) == r"C:\real_escape\missing\leaf.md"

    with pytest.raises(RuntimeError, match="Symlink loop"):
        pb._resolve_windows_abs(
            r"C:\base\loop_a",
            finalpath_fn=fake_final,
            is_link_fn=fake_is_link,
            readlink_fn=fake_readlink,
        )


def test_is_within_nofollow_absolute_paths_never_call_getcwd_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Absolute Windows paths inside is_within_nofollow never invoke os.getcwd."""
    root = tmp_path / "state"
    (root / "memory" / "user").mkdir(parents=True)
    child = root / "memory" / "user" / "pref.md"
    outside = tmp_path / "other" / "pref.md"

    if os.name == "nt":
        monkeypatch.setattr(os, "getcwd", lambda: (_ for _ in ()).throw(AssertionError("os.getcwd called")))
        monkeypatch.setattr(pb.ntpath, "realpath", lambda *a, **k: (_ for _ in ()).throw(AssertionError("realpath")))

    assert pb.is_within_nofollow(root, child) is True
    assert pb.is_within_nofollow(root, outside) is False


def test_resolve_windows_abs_keeps_unreachable_symlink_target_for_escape_check() -> None:
    """Symlink targeting unreachable UNC or unmounted drive must return target, not norm."""
    def fail_final(cur: str) -> str:
        raise FileNotFoundError(cur)

    unc_escape = pb._resolve_windows_abs(
        r"C:\base\escape\leaf.md",
        finalpath_fn=fail_final,
        is_link_fn=lambda p: p == r"C:\base\escape",
        readlink_fn=lambda p: r"\\evil\share\dir",
    )
    assert str(unc_escape) == r"\\evil\share\dir\leaf.md"

    drive_escape = pb._resolve_windows_abs(
        r"C:\base\escape",
        finalpath_fn=fail_final,
        is_link_fn=lambda p: p == r"C:\base\escape",
        readlink_fn=lambda p: r"Z:\outside\dir",
    )
    assert str(drive_escape) == r"Z:\outside\dir"


def test_resolve_windows_abs_detects_mixed_case_and_nested_symlink_loop() -> None:
    """Mixed-case symlink self-loops stop immediately via normcase normalization."""
    calls: list[str] = []

    def fail_final(cur: str) -> str:
        raise FileNotFoundError(cur)

    def read_loop(cur: str) -> str:
        calls.append(cur)
        return r"C:\base\LOOP"

    with pytest.raises(RuntimeError, match="Symlink loop"):
        pb._resolve_windows_abs(
            r"C:\base\loop\report.html",
            finalpath_fn=fail_final,
            is_link_fn=lambda p: p.lower() == r"c:\base\loop",
            readlink_fn=read_loop,
        )
    assert len(calls) == 1


def test_is_within_rejects_windows_symlink_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """is_within routes through resolve_windows_path on Windows and rejects symlink loops."""
    from types import SimpleNamespace

    monkeypatch.setattr(pb.sys, "platform", "win32")
    monkeypatch.setattr(pb, "os", SimpleNamespace(**{**vars(os), "name": "nt"}))

    def fake_resolve(path: str | os.PathLike[str]) -> Path:
        text = os.fspath(path)
        if "loop" in text.lower():
            raise RuntimeError("Symlink loop")
        return Path(text)

    monkeypatch.setattr(pb, "resolve_windows_path", fake_resolve)
    assert pb.is_within(r"C:\ws", r"C:\ws\loop\report.html") is False


def test_unlink_ignoring_readonly_sets_win64_ctypes_and_uses_extended_path() -> None:
    """Win64 ctypes wrappers configure handle signatures and pass extended long paths."""
    import ctypes
    from types import SimpleNamespace

    fake_windll = SimpleNamespace(
        CreateFileW=lambda *a: None,
        SetFileInformationByHandle=lambda *a: 1,
        CloseHandle=lambda *a: 1,
    )
    configured = pb._win_unlink_kernel32(windll=lambda *_a, **_k: fake_windll)
    assert configured.CreateFileW.restype is ctypes.c_void_p
    assert len(configured.CreateFileW.argtypes) == 7
    assert configured.SetFileInformationByHandle.restype is ctypes.c_int
    assert configured.CloseHandle.argtypes == [ctypes.c_void_p]

    opened: list[str] = []
    disposed: list[tuple[int, int, int]] = []
    closed: list[int] = []

    class _Kernel:
        def __init__(self, handle: int, ok: int) -> None:
            self.handle = handle
            self.ok = ok

        def CreateFileW(self, path: str, *_args: object) -> int | None:
            opened.append(path)
            return self.handle

        def SetFileInformationByHandle(
            self, handle: int | None, info_cls: int, ptr: object, _sz: int,
        ) -> int:
            flags = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint32)).contents.value
            disposed.append((handle, info_cls, flags))
            return self.ok

        def CloseHandle(self, handle: int | None) -> int:
            closed.append(handle)
            return 1

    long_path = "C:\\dir\\" + "a" * 260 + "\\ro.dat"
    assert pb._unlink_ignoring_readonly(long_path, kernel=_Kernel(42, 1)) is True
    assert opened == ["\\\\?\\" + long_path]
    assert disposed == [(42, 21, 0x1 | 0x2 | 0x10)]
    assert closed == [42]

    opened.clear()
    closed.clear()
    invalid = ctypes.c_void_p(-1).value
    assert pb._unlink_ignoring_readonly(r"C:\short.dat", kernel=_Kernel(invalid, 1)) is False
    assert closed == []
