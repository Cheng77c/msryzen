"""Tests for platform_layer.process_ops, sacprobe.long_paths_enabled, and M3 clean imports."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import types
from pathlib import Path

import pytest

from topdown_agent.platform_layer import process_ops, sacprobe


def test_capability_probes_reflect_platform(monkeypatch) -> None:
    monkeypatch.setattr(process_ops, "IS_WINDOWS", False)
    assert process_ops.supports_pty() is True
    assert process_ops.supports_rlimits() is True
    assert process_ops.new_session_kwargs() == {"start_new_session": True}

    monkeypatch.setattr(process_ops, "IS_WINDOWS", True)
    assert process_ops.supports_pty() is False
    assert process_ops.supports_rlimits() is False
    assert process_ops.new_session_kwargs() == {}


def test_windows_refuses_pty_and_rlimits_explicitly(monkeypatch) -> None:
    monkeypatch.setattr(process_ops, "IS_WINDOWS", True)
    with pytest.raises(NotImplementedError):
        process_ops.open_pty()
    with pytest.raises(NotImplementedError):
        process_ops.build_rlimit_applier(core=0)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX PTY test")
def test_open_pty_sets_winsize_and_raw_output() -> None:
    import termios

    master_ws, slave_ws = process_ops.open_pty(rows=24, cols=80)
    try:
        assert master_ws >= 0 and slave_ws >= 0
        assert os.get_terminal_size(slave_ws) == os.terminal_size((80, 24))
    finally:
        os.close(master_ws)
        os.close(slave_ws)

    master_raw, slave_raw = process_ops.open_pty(raw_output=True)
    try:
        attrs = termios.tcgetattr(slave_raw)
        assert (attrs[1] & termios.OPOST) == 0
        assert (attrs[3] & (termios.ECHO | termios.ECHONL)) == 0
    finally:
        os.close(master_raw)
        os.close(slave_raw)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX PTY test")
def test_open_pty_closes_both_fds_on_winsize_error(monkeypatch) -> None:
    closed: list[int] = []
    real_close = os.close

    def _boom(_fd: int, _rows: int, _cols: int) -> None:
        raise OSError("boom")

    def _tracked_close(fd: int) -> None:
        closed.append(fd)
        real_close(fd)
        if len(closed) == 1:
            raise OSError("close fail")

    monkeypatch.setattr(process_ops.fd_helpers, "set_pty_winsize", _boom)
    monkeypatch.setattr(os, "close", _tracked_close)
    with pytest.raises(OSError, match="boom"):
        process_ops.open_pty(rows=24, cols=80)
    assert len(closed) == 2 and len(set(closed)) == 2


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-group test")
def test_process_group_guards_refuse_zero_init_and_self(monkeypatch) -> None:
    assert process_ops.process_group_id(0) is None
    assert process_ops.process_group_id(-5) is None

    sent: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: sent.append((pgid, sig)))
    assert process_ops.kill_process_group(os.getpid()) is False
    assert process_ops.terminate_process_group(os.getpgrp()) is False
    assert process_ops.terminate_process_group(os.getsid(0)) is False
    assert process_ops.terminate_process_group(1) is False
    assert process_ops.terminate_process_group(0) is False

    real_getpgid = os.getpgid
    monkeypatch.setattr(os, "getpgid", lambda p: 99999 if p == 12345 else real_getpgid(p))
    assert process_ops.kill_process_group(12345, leader_only=True) is False
    assert sent == []


def test_build_rlimit_applier_applies_all_dimensions(monkeypatch) -> None:
    monkeypatch.setattr(process_ops, "IS_WINDOWS", False)
    calls: list[tuple[int, tuple[int, int]]] = []
    fake_resource = types.SimpleNamespace(
        RLIMIT_CORE=1,
        RLIMIT_CPU=2,
        RLIMIT_FSIZE=3,
        RLIMIT_NPROC=4,
        setrlimit=lambda kind, pair: calls.append((kind, pair)),
    )
    monkeypatch.setitem(sys.modules, "resource", fake_resource)

    apply_fn = process_ops.build_rlimit_applier(
        core=0, cpu_seconds=10, cpu_hard_grace=5, fsize_bytes=1024, nproc=64,
    )
    apply_fn()
    assert calls == [
        (1, (0, 0)),
        (2, (10, 15)),
        (3, (1024, 1024)),
        (4, (64, 64)),
    ]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-group test")
def test_process_group_and_liveness_helpers_on_real_child(monkeypatch) -> None:
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    try:
        assert process_ops.pid_alive(proc.pid) is True
        pgid = process_ops.process_group_id(proc.pid)
        assert pgid == proc.pid
        assert process_ops.terminate_process_group(pgid) is True
        proc.wait(timeout=10)
        assert process_ops.pid_alive(proc.pid) is False
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)

    proc2 = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    try:
        assert process_ops.kill_process_group(proc2.pid, leader_only=True) is True
        rc = proc2.wait(timeout=10)
        assert rc == -signal.SIGKILL
    finally:
        if proc2.poll() is None:
            proc2.kill()
            proc2.wait(timeout=10)

    monkeypatch.setattr(process_ops, "IS_WINDOWS", True)
    assert process_ops.process_group_id(os.getpid()) is None
    assert process_ops.kill_process_group(os.getpid()) is False
    assert process_ops.terminate_process_group(os.getpid()) is False


def test_sacprobe_long_paths_enabled(monkeypatch) -> None:
    def make_winreg(val: int | None = None, err: Exception | None = None):
        class _Key:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        def open_key(_root, _subkey):
            if err is not None:
                raise err
            return _Key()

        return types.SimpleNamespace(
            HKEY_LOCAL_MACHINE=1,
            OpenKey=open_key,
            QueryValueEx=lambda _k, _name: (val, 4),
        )

    assert sacprobe.long_paths_enabled(winreg=make_winreg(1)) is True
    assert sacprobe.long_paths_enabled(winreg=make_winreg(0)) is False
    with pytest.raises(FileNotFoundError):
        sacprobe.long_paths_enabled(winreg=make_winreg(err=FileNotFoundError(2, "missing")))

    monkeypatch.setattr(sacprobe.sys, "platform", "linux")
    assert sacprobe.long_paths_enabled() is None


@pytest.mark.parametrize(
    "module_name",
    [
        "topdown_agent.agent.tools.terminal",
        "topdown_agent.service.execution.launch",
        "topdown_agent.service.limits",
        "topdown_agent.runtime.env_fingerprint",
        "topdown_agent.service.sac",
        "topdown_agent.runtime.background",
        "topdown_agent.service.kernel_host",
        "topdown_agent.runtime.experimentalist.runner_proc",
    ],
)
def test_m3_modules_import_without_os_only_stdlib(module_name: str) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    banned = ("fcntl", "msvcrt", "pty", "termios", "resource", "winreg", "pwd", "grp")
    code = (
        "import importlib, sys; "
        "import psutil; _ = psutil; "
        f"sys.modules.update({{m: None for m in {banned!r}}}); "
        f"importlib.import_module({module_name!r})"
    )
    if sys.platform == "win32":
        code = f"import importlib; importlib.import_module({module_name!r})"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_pid_alive_windows_branch(monkeypatch) -> None:
    import ctypes
    from unittest.mock import Mock

    handles = {42: (100, 1, 259), 43: (101, 1, 0), 44: (102, 0, 0)}
    errors = {5: 5, 99: 87}
    last_err = 0

    def open_proc(_access: int, _inherit: bool, pid: int) -> int:
        nonlocal last_err
        if pid in handles:
            last_err = 0
            return handles[pid][0]
        last_err = errors[pid]
        return 0

    def get_exit(handle: int, out_ptr) -> int:
        for h, ok, code in handles.values():
            if h == handle:
                out_ptr._obj.value = code
                return ok
        return 0

    kernel = types.SimpleNamespace(
        OpenProcess=Mock(side_effect=open_proc),
        GetExitCodeProcess=Mock(side_effect=get_exit),
        CloseHandle=Mock(return_value=1),
    )
    windll_factory = Mock(return_value=kernel)
    monkeypatch.setattr(process_ops, "_KERNEL32_CACHE", None)
    monkeypatch.setattr(process_ops, "IS_WINDOWS", True)
    monkeypatch.setattr(ctypes, "WinDLL", windll_factory, raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: last_err, raising=False)

    assert process_ops.pid_alive(42) is True
    assert process_ops.pid_alive(5) is True
    assert process_ops.pid_alive(99) is False
    assert process_ops.pid_alive(43) is False
    assert process_ops.pid_alive(44) is False
    assert process_ops.pid_alive(0) is False
    assert windll_factory.call_count == 1
    assert [c.args[0] for c in kernel.CloseHandle.call_args_list] == [100, 101, 102]
