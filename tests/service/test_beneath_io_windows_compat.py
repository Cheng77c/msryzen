"""Tests for cross-platform non-dir_fd beneath_io and Windows dir handle support."""
from __future__ import annotations

import errno
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.common import atomic
from topdown_agent.platform_layer import fd as fd_helpers
from topdown_agent.runtime import auto_resume, run_io
from topdown_agent.runtime.experimentalist import runner_proc
from topdown_agent.service import _beneath_win, beneath_io


def _make_dir_fd_guard(orig, name: str):
    def _guard(*args, **kwargs):
        if any(kwargs.get(k) is not None for k in ("dir_fd", "src_dir_fd", "dst_dir_fd")):
            raise NotImplementedError(f"os.{name} received dir_fd in non-dir_fd mode")
        return orig(*args, **kwargs)
    return _guard


def _forbid_dir_fd(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force non-dir_fd mode and raise NotImplementedError if any stdlib call uses dir_fd."""
    monkeypatch.setattr(fd_helpers, "use_dir_fd", lambda: False)
    monkeypatch.setattr(beneath_io, "_O_DIRECTORY", 0)
    monkeypatch.setattr(_beneath_win, "_O_DIRECTORY", 0)
    if os.name == "nt":
        return

    def _sim_open_dir(path: str | os.PathLike[str]) -> int:
        raw = os.fspath(path)
        if not os.path.lexists(raw):
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), raw)
        if os.path.islink(raw):
            raise OSError(errno.ELOOP, "Refusing symlink or junction directory", raw)
        if not os.path.isdir(raw):
            raise OSError(errno.ENOTDIR, "Not a directory", raw)
        return os.open(raw, os.O_RDONLY)

    monkeypatch.setattr(fd_helpers, "open_dir_handle_windows", _sim_open_dir, raising=False)
    for attr in ("open", "stat", "mkdir", "rmdir", "unlink", "rename", "replace", "readlink"):
        monkeypatch.setattr(os, attr, _make_dir_fd_guard(getattr(os, attr), attr))


def test_beneath_io_all_ops_work_without_dir_fd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _forbid_dir_fd(monkeypatch)
    root = tmp_path / "ws"
    beneath_io.ensure_root_dir(root, anchor=tmp_path)
    sub = root / "sub" / "nested"
    beneath_io.ensure_root_dir(sub, anchor=root)
    assert sub.is_dir()

    beneath_io.mkdir_p(root, "a/b", anchor=root)
    assert (root / "a" / "b").is_dir()

    with beneath_io.open_root(root, anchor=tmp_path) as rfd:
        beneath_io.mkdir_child(rfd, "direct_child", 0o755)
        assert (root / "direct_child").is_dir()
        beneath_io.rename_child(rfd, "direct_child", rfd, "renamed_child")
        assert (root / "renamed_child").is_dir() and not (root / "direct_child").exists()
        beneath_io.rmdir_child(rfd, "renamed_child")
        assert not (root / "renamed_child").exists()

    beneath_io.write_bytes_atomic(root, "a/b/bin.dat", b"\x00\x01\x02", sync=True)
    assert beneath_io.read_bytes(root, "a/b/bin.dat") == b"\x00\x01\x02"
    beneath_io.write_json_atomic(root, "a/b/doc.json", {"ok": True})
    assert '"ok": true' in beneath_io.read_text(root, "a/b/doc.json")

    src_file = tmp_path / "ext.txt"
    src_file.write_text("copied-content", encoding="utf-8")
    beneath_io.copy_into_beneath(src_file, root, "a/copied.txt", preserve_stat=True)
    assert beneath_io.read_text(root, "a/copied.txt") == "copied-content"

    names = sorted(e.name for e in beneath_io.listdir(root, "a"))
    assert names == ["b", "copied.txt"]
    st = beneath_io.stat_entry(root, "a/copied.txt", follow=False)
    assert stat.S_ISREG(st.st_mode)
    assert beneath_io.stat_beneath(root, "a/copied.txt").st_size == len("copied-content")
    with os.fdopen(beneath_io.open_read_beneath(root, "a/copied.txt"), "rb") as fh:
        assert fh.read() == b"copied-content"
    with os.fdopen(beneath_io.open_write(root, "a/written.txt", mkdir_parents=False), "wb") as fh:
        fh.write(b"hello")
    assert beneath_io.read_bytes(root, "a/written.txt") == b"hello"

    beneath_io.write_final_records(root / "a", {"facts": {"n": 1}}, {"state": "DONE"})
    assert (root / "a" / ".run" / "status.json").is_file()

    walked = [(rel, sorted(e.name for e in entries)) for _d, rel, entries in beneath_io.walk_fd(root)]
    assert any(rel == "a/b" and "doc.json" in ents for rel, ents in walked)

    with beneath_io.open_root(root / "a", anchor=root) as afd:
        beneath_io.drop_child(afd, "written.txt")
        assert stat.S_ISDIR(beneath_io.fstat_fd(afd).st_mode)
    beneath_io.drop_entry(root, "a/copied.txt")
    assert not (root / "a" / "copied.txt").exists()


def test_beneath_io_refuses_symlinks_and_escapes_without_dir_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_dir_fd(monkeypatch)
    root, outside = tmp_path / "root", tmp_path / "outside"
    (root / "sub").mkdir(parents=True)
    outside.mkdir()
    (outside / "secret.txt").write_text("SECRET", encoding="utf-8")
    (root / "sub" / "ok.txt").write_text("OK", encoding="utf-8")
    try:
        (root / "dir_esc").symlink_to(outside, target_is_directory=True)
        (root / "sub" / "file_esc").symlink_to(outside / "secret.txt")
    except OSError:
        pytest.skip("symlinks unavailable on this host user")

    for bad_rel in ("dir_esc/secret.txt", "sub/file_esc", "../outside/secret.txt", "sub/../sub/ok.txt", "sub/C:evil"):
        with pytest.raises(beneath_io.BeneathPathError):
            beneath_io.open_read(root, bad_rel)
        with pytest.raises(beneath_io.BeneathPathError):
            beneath_io.write_text_atomic(root, bad_rel, "NO")

    with beneath_io.open_root(root) as rfd:
        with pytest.raises(beneath_io.BeneathPathError):
            beneath_io.drop_child(rfd, "C:evil")
        with pytest.raises(beneath_io.BeneathPathError):
            beneath_io.mkdir_child(rfd, "C:evil")
        beneath_io.drop_child(rfd, "dir_esc", repair_dir_perm=True)
        assert not (root / "dir_esc").exists() and outside.exists()

    from topdown_agent.service import toolsandbox_host

    (root / "okdir").mkdir(exist_ok=True)
    toolsandbox_host.check_host_dir_nofollow(root / "okdir", output_root=root, check_entries=True)
    with pytest.raises(toolsandbox_host.ProgramLocationRefused):
        toolsandbox_host.check_host_dir_nofollow(root / "sub", output_root=root, check_entries=True)

    (root / "link_drive_rel").symlink_to("./C:evil")
    with pytest.raises(beneath_io.BeneathPathError):
        beneath_io.stat_beneath(root, "link_drive_rel")

    assert beneath_io.readlink_entry(root, "sub/file_esc").endswith("secret.txt")
    with beneath_io.open_root(root / "sub", anchor=root) as sfd:
        st = beneath_io.stat_entry(sfd, "file_esc", follow=False)
        assert stat.S_ISLNK(st.st_mode)


def test_atomic_runner_proc_run_io_and_auto_resume_without_dir_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_dir_fd(monkeypatch)
    beneath_io.ensure_root_dir(tmp_path)
    out_dir = tmp_path / "run_1"
    with beneath_io.anchor_scope(tmp_path):
        runner_proc._create_run_dir_strict(out_dir)
        assert out_dir.is_dir()
        with pytest.raises(ValueError, match="already has an output directory"):
            runner_proc._create_run_dir_strict(out_dir)
        with beneath_io.open_root(out_dir) as rfd, atomic.atomic_write("cfg.yaml", dst_dir_fd=rfd) as fh:
            fh.write(b"x: 1\n")
        assert (out_dir / "cfg.yaml").read_bytes() == b"x: 1\n"

        next_dir = auto_resume.next_attempt_dir(out_dir)
        assert next_dir.name == "run_1.attempt-1"
        res = auto_resume.prepare_resume_step_dir(out_dir, workspace_root=tmp_path)
        assert res == out_dir and (tmp_path / "run_1.attempt-1" / "cfg.yaml").is_file()
        run_io.rmtree_beneath(tmp_path, "run_1.attempt-1")
        assert not (tmp_path / "run_1.attempt-1").exists()


def test_split_rel_and_rel_from_path_backslash_platform_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    assert os.name == "nt" or pytest.raises(beneath_io.BeneathPathError, beneath_io.split_rel, r"a\b")
    monkeypatch.setattr(beneath_io, "_ACCEPT_BACKSLASH", True)
    assert beneath_io.split_rel(r"a\b\c") == ("a", "b", "c")
    with pytest.raises(beneath_io.BeneathPathError):
        beneath_io.split_rel(r"C:\evil")
    with pytest.raises(beneath_io.BeneathPathError):
        beneath_io.split_rel(r"a\..\b")
    assert beneath_io.rel_from_path(r"D:\ws\run", r"D:\ws\run\Sub\Out.tsv") == "Sub/Out.tsv"


def test_open_dir_handle_windows_rejects_reparse_point(monkeypatch: pytest.MonkeyPatch) -> None:
    if os.name == "nt":
        return
    import ctypes
    import sys

    fake_msvcrt = SimpleNamespace(open_osfhandle=lambda h, _f: int(h))
    closed: list[int] = []

    def _create_file(*_a):
        return 77

    def _get_info(_h, ptr):
        ptr._obj.dwFileAttributes = 0x410  # DIRECTORY | REPARSE_POINT
        return 1

    def _close(h):
        closed.append(int(h))
        return 1

    class _Fn:
        def __init__(self, fn):
            self._fn = fn
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            return self._fn(*args)

    fake_win = SimpleNamespace(
        CreateFileW=_Fn(_create_file),
        GetFileInformationByHandle=_Fn(_get_info),
        CloseHandle=_Fn(_close),
    )
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_a, **_k: fake_win, raising=False)
    monkeypatch.setitem(sys.modules, "msvcrt", fake_msvcrt)
    with pytest.raises(OSError) as exc_info:
        fd_helpers.open_dir_handle_windows(r"D:\junc")
    assert exc_info.value.errno == errno.ELOOP
    assert closed == [77]


def test_ensure_root_dir_posix_with_is_windows_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if os.name == "nt":
        return
    from topdown_agent import platform_layer

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    target = tmp_path / "out" / "nested"
    beneath_io.ensure_root_dir(target, anchor=tmp_path)
    assert target.is_dir()


def test_stat_entry_reuses_open_int_fd_without_open_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    child = tmp_path / "item.txt"
    child.write_text("ok", encoding="utf-8")
    orig_open_root = beneath_io.open_root
    calls = 0

    def _counting_open_root(*a, **kw):
        nonlocal calls
        calls += 1
        return orig_open_root(*a, **kw)

    with orig_open_root(tmp_path) as rfd:
        monkeypatch.setattr(beneath_io, "open_root", _counting_open_root)
        st = beneath_io.stat_entry(rfd, "item.txt", follow=False)
    assert st.st_size == 2
    assert calls == 0


def test_search_harness_resolve_confined_output_backslash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from topdown_agent.runtime.search_harness.pipeline_executor import resolve_confined_output

    step_dir = tmp_path / "trial" / "search"
    (step_dir / "nested").mkdir(parents=True)
    out = step_dir / "nested" / "result.tsv"
    out.write_text("ok", encoding="utf-8")

    # On POSIX without _accept_backslash(), backslashes are rejected; on Windows they work natively.
    if os.name != "nt":
        with pytest.raises(beneath_io.BeneathPathError):
            resolve_confined_output(step_dir, "nested\\result.tsv", anchor=tmp_path)
    monkeypatch.setattr(beneath_io, "_ACCEPT_BACKSLASH", True)
    raw_out = str(out) if os.name == "nt" else "nested\\result.tsv"
    cand, rel = resolve_confined_output(step_dir, raw_out, anchor=tmp_path)
    assert rel == "nested/result.tsv" and cand == out
    for bad in ("nested\\..\\escape.tsv", "C:evil.tsv", str(tmp_path / "outside.tsv")):
        with pytest.raises(beneath_io.BeneathPathError):
            resolve_confined_output(step_dir, bad, anchor=tmp_path)


def test_search_harness_sav_baseline_tsv_backslash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from topdown_agent.runtime.search_harness.programs._sav_parser import _resolve_baseline_tsv_path

    base = tmp_path / "trials" / "base_0" / "search" / "out.tsv"
    base.parent.mkdir(parents=True)
    base.write_text("id\tseq\n", encoding="utf-8")
    ctx = {"root": tmp_path, "anchor": tmp_path}

    monkeypatch.setattr(beneath_io, "_ACCEPT_BACKSLASH", True)
    raw_in = str(base) if os.name == "nt" else r"trials\base_0\search\out.tsv"
    target, _root, _anc = _resolve_baseline_tsv_path(raw_in, ctx)
    assert target == base
    with pytest.raises(beneath_io.BeneathPathError):
        _resolve_baseline_tsv_path(r"trials\..\outside.tsv", ctx)
