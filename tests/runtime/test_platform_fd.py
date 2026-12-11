"""Tests for platform_layer.fd, fs.clone_fd, and fcntl-free module imports."""
from __future__ import annotations

import errno
import os
import subprocess
import sys
from pathlib import Path

import pytest

from topdown_agent.platform_layer import fd as fd_helpers
from topdown_agent.platform_layer import fs


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX fcntl test")
def test_dup_fd_above_sets_min_fd_and_cloexec() -> None:
    r_fd, w_fd = os.pipe()
    try:
        dup_clo = fd_helpers.dup_fd_above(r_fd, 10, cloexec=True)
        try:
            assert dup_clo >= 10
            assert os.get_inheritable(dup_clo) is False
        finally:
            os.close(dup_clo)

        dup_plain = fd_helpers.dup_fd_above(w_fd, 12, cloexec=False)
        try:
            assert dup_plain >= 12
        finally:
            os.close(dup_plain)
    finally:
        os.close(r_fd)
        os.close(w_fd)


def test_fd_real_path_resolves_and_rejects_unlinked(tmp_path: Path) -> None:
    target = tmp_path / "sample.txt"
    target.write_text("ok", encoding="utf-8")
    with open(target, "rb") as fh:
        resolved = fd_helpers.fd_real_path(fh.fileno())
        assert resolved == target.resolve()

    if sys.platform != "win32":
        ephemeral = tmp_path / "ephemeral.txt"
        ephemeral.write_text("gone", encoding="utf-8")
        with open(ephemeral, "rb") as fh:
            ephemeral.unlink()
            with pytest.raises(OSError) as exc_info:
                fd_helpers.fd_real_path(fh.fileno())
            assert exc_info.value.errno == errno.ENOENT


def test_open_shared_read_reads_regular_and_refuses_symlink(tmp_path: Path) -> None:
    target = tmp_path / "data.bin"
    target.write_bytes(b"hello")
    with fd_helpers.open_shared_read(target) as fh:
        assert fh.read() == b"hello"

    if sys.platform != "win32":
        link = tmp_path / "alias.bin"
        link.symlink_to(target)
        with pytest.raises(OSError):
            fd_helpers.open_shared_read(link)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pty/termios test")
def test_set_pty_winsize_on_pty_and_rejects_non_tty() -> None:
    import pty

    master, slave = pty.openpty()
    try:
        fd_helpers.set_pty_winsize(slave, 24, 80)
    finally:
        os.close(master)
        os.close(slave)

    r_fd, w_fd = os.pipe()
    try:
        with pytest.raises(OSError):
            fd_helpers.set_pty_winsize(r_fd, 24, 80)
    finally:
        os.close(r_fd)
        os.close(w_fd)


def test_clone_fd_returns_bool_and_false_on_non_linux(tmp_path: Path, monkeypatch) -> None:
    src = tmp_path / "src.bin"
    dst = tmp_path / "dst.bin"
    src.write_bytes(b"abc")
    dst.write_bytes(b"")
    with open(src, "rb") as s_fh, open(dst, "r+b") as d_fh:
        assert isinstance(fs.clone_fd(s_fh.fileno(), d_fh.fileno()), bool)
        monkeypatch.setattr(fs.sys, "platform", "win32")
        assert fs.clone_fd(s_fh.fileno(), d_fh.fileno()) is False


@pytest.mark.parametrize(
    "module_name",
    [
        "topdown_agent.agent.goal_replay",
        "topdown_agent.db.backup",
        "topdown_agent.runtime.compare_io",
        "topdown_agent.workspace.ledger",
    ],
)
def test_modules_import_without_fcntl(module_name: str) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    code = (
        "import importlib, sys; "
        "sys.modules['fcntl'] = None; "
        f"importlib.import_module({module_name!r})"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
